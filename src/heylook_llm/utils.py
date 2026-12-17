# src/heylook_llm/utils.py
import base64
import io
import ipaddress
import logging
import socket
import threading
import urllib.parse
import requests
import requests.adapters
import time
import urllib3
import urllib3.connection
import urllib3.connectionpool
import urllib3.exceptions
import urllib3.util.connection
from PIL import Image
from typing import Optional

MAX_REMOTE_IMAGE_BYTES = 25 * 1024 * 1024
MAX_REMOTE_VIDEO_BYTES = 64 * 1024 * 1024
_MAX_REMOTE_IMAGE_REDIRECTS = 3
# Wall-clock bound on one client-URL download, redirects and body included.
# `requests`' `timeout` bounds each socket read, so without this a server
# sending a byte just inside it holds a worker thread indefinitely.
REMOTE_MEDIA_DEADLINE_S = 120.0
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _is_disallowed_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for any address a client-supplied URL may not reach.

    `not is_global` is what catches 100.64.0.0/10 (carrier-grade NAT, the
    Tailscale tailnet range), which `ipaddress` counts as neither private nor
    global (owner decision, v2.0.392: tailnet hosts are refused like LAN
    ones). The other predicates stay because `is_global` is true for
    multicast.
    """
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        if _is_disallowed_ip(addr.ipv4_mapped):
            return True
    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_remote_image_url(url: str) -> str:
    """Refuse a remote media URL on its shape alone (scheme, credentials, IP literal).

    A hostname is NOT resolved here: the address check that counts runs at
    connect time, in `_resolve_public_addresses`, on the one resolution the
    socket then uses. Resolving here too would be a second lookup a DNS
    rebinding answer can differ on.
    """
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported media URL scheme {scheme!r}; only http and https are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Media URLs with embedded credentials are not allowed")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Media URL is missing a hostname")

    try:
        literal = ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None and _is_disallowed_ip(literal):
        raise ValueError(f"Refusing to fetch media from non-public address {literal}")
    return url


def _resolve_public_addresses(host: str, port: int) -> list[str]:
    """Resolve ``host`` once and return the addresses to connect to, or raise ValueError.

    Every address the name resolves to must be public: a name with one
    private answer is refused outright rather than raced. The caller connects
    to the returned addresses itself, in resolver order, so nothing is sent to
    a host this check did not see (no second lookup, no packet to a refused
    address). All of them are returned, not the first, so a dual-stack name
    whose first answer is unreachable (an AAAA on a host with no IPv6 route)
    still falls back, as `socket.create_connection` does.
    """
    host = host.rstrip(".")
    try:
        literal = ipaddress.ip_address(host.strip("[]").split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None:
        if _is_disallowed_ip(literal):
            raise ValueError(f"Refusing to fetch media from non-public address {literal}")
        return [str(literal)]

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve media host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"Media host {host!r} resolved to no addresses")
    addrs = []
    for info in infos:
        # Strip an IPv6 zone identifier if present (e.g. fe80::1%en0).
        addr = ipaddress.ip_address(str(info[4][0]).split("%", 1)[0])
        if _is_disallowed_ip(addr):
            raise ValueError(
                f"Refusing to fetch media from {host!r}: resolves to non-public address {addr}"
            )
        if str(addr) not in addrs:
            addrs.append(str(addr))
    return addrs


def _public_new_conn(conn: urllib3.connection.HTTPConnection) -> socket.socket:
    """Open ``conn``'s socket to a validated public address (`_resolve_public_addresses`).

    `conn.host` (and so TLS SNI, certificate verification and the Host
    header) stays the URL's hostname; only the addresses the socket dials are
    pinned. Each validated address is tried in order and the last failure is
    raised, as urllib3's own `create_connection` does over its lookup; the
    error mapping mirrors `HTTPConnection._new_conn`.
    """
    last_exc: OSError | None = None
    for address in _resolve_public_addresses(conn._dns_host, conn.port):
        try:
            return urllib3.util.connection.create_connection(
                (address, conn.port),
                conn.timeout,
                source_address=conn.source_address,
                socket_options=conn.socket_options,
            )
        except OSError as exc:
            last_exc = exc
    if isinstance(last_exc, socket.timeout):
        raise urllib3.exceptions.ConnectTimeoutError(
            conn, f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})"
        ) from last_exc
    raise urllib3.exceptions.NewConnectionError(
        conn, f"Failed to establish a new connection: {last_exc}"
    ) from last_exc


class _PublicHTTPConnection(urllib3.connection.HTTPConnection):
    def _new_conn(self) -> socket.socket:
        return _public_new_conn(self)


class _PublicHTTPSConnection(urllib3.connection.HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _public_new_conn(self)


# The ignores are urllib3's typing, not ours: its own HTTPConnection is not
# assignable to its BaseHTTPConnection protocol under pyright (a Final
# `default_socket_options` against the protocol's mutable one), so no subclass
# is either. urllib3 makes the same assignment in connectionpool.py.
class _PublicHTTPConnectionPool(urllib3.connectionpool.HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection  # pyright: ignore[reportAssignmentType]


class _PublicHTTPSConnectionPool(urllib3.connectionpool.HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection  # pyright: ignore[reportAssignmentType]


class _PublicOnlyAdapter(requests.adapters.HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _PublicHTTPConnectionPool,
            "https": _PublicHTTPSConnectionPool,
        }


def _public_session() -> requests.Session:
    """A requests session whose every connection goes through the address check.

    `trust_env` is off: through an environment proxy the proxy would resolve
    the name, and the check would see only the proxy's address.
    """
    session = requests.Session()
    session.trust_env = False
    adapter = _PublicOnlyAdapter(max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _download_remote_media(
    source_str: str,
    *,
    max_bytes: int = MAX_REMOTE_IMAGE_BYTES,
    label: str = "image",
    timeout: int = 10,
) -> tuple[bytes, Optional[str]]:
    """Fetch caller-supplied http(s) media: public addresses only, capped, redirects re-checked.

    Returns the bytes and the response's media type (None when absent). Every
    remote fetch of a URL a client sent goes through here.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15'
    }
    current_url = _validate_remote_image_url(source_str)
    deadline = time.monotonic() + REMOTE_MEDIA_DEADLINE_S

    def _check_deadline() -> None:
        if time.monotonic() > deadline:
            raise ValueError(
                f"Remote {label} took longer than {REMOTE_MEDIA_DEADLINE_S:g} s to download"
            )

    with _public_session() as session:
        for _ in range(_MAX_REMOTE_IMAGE_REDIRECTS + 1):
            _check_deadline()
            with session.get(
                current_url,
                headers=headers,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
            ) as response:
                if response.status_code in _REDIRECT_STATUSES:
                    location = response.headers.get("Location") or response.headers.get("location")
                    if not location:
                        raise ValueError(f"{label.capitalize()} URL redirect ({response.status_code}) missing Location header")
                    current_url = _validate_remote_image_url(urllib.parse.urljoin(current_url, location))
                    continue

                response.raise_for_status()
                raw_len = response.headers.get("Content-Length") or response.headers.get("content-length")
                if raw_len is not None:
                    try:
                        declared = int(raw_len.strip())
                    except ValueError:
                        declared = 0
                    if declared > max_bytes:
                        raise ValueError(
                            f"Remote {label} exceeds {max_bytes // (1024 * 1024)} MiB limit"
                        )

                buf = bytearray()
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    _check_deadline()
                    if len(buf) > max_bytes:
                        raise ValueError(
                            f"Remote {label} exceeds {max_bytes // (1024 * 1024)} MiB limit"
                        )
                content_type = response.headers.get("Content-Type") or response.headers.get("content-type")
                media_type = content_type.split(";", 1)[0].strip().lower() if content_type else None
                return bytes(buf), (media_type or None)

    raise ValueError(f"Remote {label} exceeded maximum redirect limit ({_MAX_REMOTE_IMAGE_REDIRECTS})")


def _download_remote_media_bytes(
    source_str: str,
    *,
    max_bytes: int = MAX_REMOTE_IMAGE_BYTES,
    label: str = "image",
    timeout: int = 10,
) -> bytes:
    return _download_remote_media(source_str, max_bytes=max_bytes, label=label, timeout=timeout)[0]


def _download_remote_image_bytes(source_str: str) -> bytes:
    return _download_remote_media_bytes(
        source_str, max_bytes=MAX_REMOTE_IMAGE_BYTES, label="image", timeout=10
    )


MAX_BASE64_IMAGE_BYTES = MAX_REMOTE_IMAGE_BYTES
MAX_IMAGE_PIXELS = 40_000_000
MAX_REQUEST_DECODED_PIXELS = 128_000_000


def resolve_remote_media_to_base64(
    source_str: str,
    *,
    max_bytes: int = MAX_REMOTE_IMAGE_BYTES,
    label: str = "media",
    timeout: int = 10,
) -> tuple[str, Optional[str], int]:
    """Fetch and SSRF-validate an http(s) media URL, returning ``(b64, media_type, raw_len)``."""
    raw, media_type = _download_remote_media(
        source_str, max_bytes=max_bytes, label=label, timeout=timeout
    )
    return base64.b64encode(raw).decode("ascii"), media_type, len(raw)


def inline_remote_media_data_url(
    source_str: str,
    *,
    max_bytes: int = MAX_REMOTE_IMAGE_BYTES,
    label: str = "image",
    timeout: int = 10,
    default_media_type: str = "image/jpeg",
) -> tuple[str, int]:
    """Fetch and SSRF-validate an http(s) media URL, returning ``(data_url, raw_len)``."""
    b64, media_type, raw_len = resolve_remote_media_to_base64(
        source_str, max_bytes=max_bytes, label=label, timeout=timeout
    )
    return f"data:{media_type or default_media_type};base64,{b64}", raw_len


class PixelBudget:
    """Thread-safe cumulative decoded pixel budget checked before RGB expansion."""

    def __init__(self, limit: int = MAX_REQUEST_DECODED_PIXELS):
        self.limit = int(limit)
        self._used = 0
        self._lock = threading.Lock()

    def reserve(self, pixels: int) -> None:
        with self._lock:
            new_total = self._used + int(pixels)
            if new_total > self.limit:
                raise ValueError(
                    f"Total decoded image pixels ({new_total:,}) exceeds request limit "
                    f"({self.limit:,})"
                )
            self._used = new_total

    @property
    def used(self) -> int:
        with self._lock:
            return self._used


def _open_bounded_rgb_image(
    raw_bytes: bytes, *, pixel_budget: Optional[PixelBudget] = None
) -> Image.Image:
    """Open image bytes with a pixel-count ceiling before full RGB expansion."""
    img = Image.open(io.BytesIO(raw_bytes))
    pixels = int(img.width) * int(img.height)
    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image resolution {img.width}x{img.height} ({pixels:,} pixels) "
            f"exceeds maximum limit ({MAX_IMAGE_PIXELS:,} pixels)"
        )
    if pixel_budget is not None:
        pixel_budget.reserve(pixels)
    return img.convert("RGB")


def load_image(
    source_str: str, *, pixel_budget: Optional[PixelBudget] = None
) -> Image.Image:
    """Load an image from a data URL or an http(s) URL.

    A local file path is refused (owner decision 2026-09-24): any LAN client
    could otherwise make the server open image files on this machine's disk
    by naming them. Nothing heylook ships sends paths (the UI, the stored
    conversations and batch-labeler all embed images as data URLs).

    Remote http(s) URLs are SSRF-checked (non-public IPs refused on every
    redirect hop) and size-capped at ``MAX_REMOTE_IMAGE_BYTES``.

    Raises on anything it cannot read. Until 2026-09-24 every failure became
    a small red image (a 1x1 for bad base64, a 64x64 otherwise), so a model
    answered confidently about a red square and the request succeeded; the
    caller turns the error into a 400 that names the image."""
    start_time = time.time()
    if source_str.startswith("data:image"):
        _, encoded = source_str.split(",", 1)
        compact = "".join(encoded.split())
        max_b64_chars = ((MAX_BASE64_IMAGE_BYTES + 2) // 3) * 4
        if len(compact) > max_b64_chars:
            raise ValueError(
                f"Base64 image exceeds {MAX_BASE64_IMAGE_BYTES // (1024 * 1024)} MiB limit"
            )
        raw_bytes = base64.b64decode(compact)
        if len(raw_bytes) > MAX_BASE64_IMAGE_BYTES:
            raise ValueError(
                f"Base64 image exceeds {MAX_BASE64_IMAGE_BYTES // (1024 * 1024)} MiB limit"
            )
        image = _open_bounded_rgb_image(raw_bytes, pixel_budget=pixel_budget)
        logging.info(f"[IMAGE LOAD] Base64 image loaded | Size: {image.size} | "
                     f"Base64: {_format_bytes(len(raw_bytes))} | "
                     f"Load time: {(time.time() - start_time)*1000:.1f}ms")
        return image
    if source_str.startswith(("http://", "https://")):
        raw_bytes = _download_remote_image_bytes(source_str)
        content_size = len(raw_bytes)
        image = _open_bounded_rgb_image(raw_bytes, pixel_budget=pixel_budget)
        logging.info(f"[IMAGE LOAD] URL image loaded | Size: {image.size} | "
                     f"Download: {_format_bytes(content_size)} | "
                     f"Load time: {(time.time() - start_time)*1000:.1f}ms | "
                     f"URL: {source_str[:100]}...")
        return image
    raise ValueError(
        f"image source {source_str[:40]!r} is neither embedded data (data:image/...) "
        "nor an http(s) URL; local file paths are not accepted"
    )

def _format_bytes(bytes_count: float) -> str:
    """Convert bytes to human readable format."""
    for unit in ['B', 'KB', 'MB']:
        if bytes_count < 1024:
            return f"{bytes_count:.1f}{unit}"
        bytes_count /= 1024
    return f"{bytes_count:.1f}GB"

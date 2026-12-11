# src/heylook_llm/utils.py
import base64
import io
import ipaddress
import json
import logging
import socket
import urllib.parse
import requests
import requests.adapters
import time
import urllib3
import urllib3.connection
import urllib3.connectionpool
import urllib3.exceptions
import urllib3.util.connection
import os
from PIL import Image
from typing import Dict, Any, Optional
from dataclasses import dataclass

MAX_REMOTE_IMAGE_BYTES = 25 * 1024 * 1024
MAX_REMOTE_VIDEO_BYTES = 64 * 1024 * 1024
_MAX_REMOTE_IMAGE_REDIRECTS = 3
# Wall-clock bound on one client-URL download, redirects and body included.
# `requests`' `timeout` bounds each socket read, so without this a server
# sending a byte just inside it holds a worker thread indefinitely.
REMOTE_MEDIA_DEADLINE_S = 120.0
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

# Optional psutil import for system monitoring
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    psutil = None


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


def load_image(source_str: str) -> Image.Image:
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
        base64_size = len(encoded)
        image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
        logging.info(f"[IMAGE LOAD] Base64 image loaded | Size: {image.size} | "
                     f"Base64: {_format_bytes((base64_size * 3) // 4)} | "
                     f"Load time: {(time.time() - start_time)*1000:.1f}ms")
        return image
    if source_str.startswith(("http://", "https://")):
        raw_bytes = _download_remote_image_bytes(source_str)
        content_size = len(raw_bytes)
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        logging.info(f"[IMAGE LOAD] URL image loaded | Size: {image.size} | "
                     f"Download: {_format_bytes(content_size)} | "
                     f"Load time: {(time.time() - start_time)*1000:.1f}ms | "
                     f"URL: {source_str[:100]}...")
        return image
    raise ValueError(
        f"image source {source_str[:40]!r} is neither embedded data (data:image/...) "
        "nor an http(s) URL; local file paths are not accepted"
    )

def sanitize_request_for_debug(chat_request) -> str:
    """
    Create a debug-friendly JSON representation of a ChatRequest that truncates
    base64 image data to 1-2 lines max while preserving the actual data structure.

    Why: Full base64 image data can be massive (100KB+) and clutters debug logs.
    This shows the actual base64 data but truncated for readability.
    """
    # Convert to dict for manipulation
    request_dict = chat_request.model_dump()

    # Track image metadata for summary
    image_stats = _analyze_images_in_request(request_dict)

    # Process messages to handle image content
    if 'messages' in request_dict:
        for message in request_dict['messages']:
            if isinstance(message.get('content'), list):
                # Handle structured content with potential images
                for content_part in message['content']:
                    if (content_part.get('type') == 'image_url' and
                        'image_url' in content_part and
                        'url' in content_part['image_url']):

                        url = content_part['image_url']['url']
                        content_part['image_url']['url'] = _truncate_b64_field(url)

                    # Base64 audio blows up logs exactly like base64 images
                    elif (content_part.get('type') == 'input_audio' and
                          isinstance(content_part.get('input_audio'), dict) and
                          content_part['input_audio'].get('data')):
                        data = content_part['input_audio']['data']
                        content_part['input_audio']['data'] = _truncate_b64_field(data)

    # Add image summary to the top of the request for easy visibility
    if image_stats['count'] > 0:
        request_dict['_debug_image_summary'] = {
            'image_count': image_stats['count'],
            'total_size': image_stats['total_size'],
            'avg_size': image_stats['avg_size'],
            'sizes': image_stats['sizes']
        }

    return json.dumps(request_dict, indent=2)

def _analyze_images_in_request(request_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze images in a ChatRequest structure and return metadata.
    Returns count, sizes, and total size info.
    """
    image_stats = {'count': 0, 'sizes': [], 'total_size': '0B', 'avg_size': '0B'}
    total_bytes = 0
    
    if 'messages' in request_dict:
        for message in request_dict['messages']:
            if isinstance(message.get('content'), list):
                for content_part in message['content']:
                    if (content_part.get('type') == 'image_url' and
                        'image_url' in content_part and
                        'url' in content_part['image_url']):
                        
                        url = content_part['image_url']['url']
                        if url.startswith('data:image'):
                            try:
                                _, encoded = url.split(',', 1)
                                # Base64 to bytes approximation: len * 3/4
                                bytes_size = (len(encoded) * 3) // 4
                                total_bytes += bytes_size
                                image_stats['count'] += 1
                                image_stats['sizes'].append(_format_bytes(bytes_size))
                            except Exception:
                                pass
    
    if image_stats['count'] > 0:
        image_stats['total_size'] = _format_bytes(total_bytes)
        image_stats['avg_size'] = _format_bytes(total_bytes // image_stats['count'])
    
    return image_stats

def _truncate_b64_field(url: str, max_chars: int = 100) -> str:
    """
    Truncate a base64 payload (image data URL or raw audio base64) to show
    beginning and end, keeping it to 1-2 lines.

    Why: Preserves the actual data structure while making logs readable.
    Shows enough to verify the image is there without massive output.

    Set HEYLOOK_FULL_IMAGE_DEBUG=1 to see complete base64 data.
    """
    import os

    # Check for full image debug mode
    if os.getenv('HEYLOOK_FULL_IMAGE_DEBUG') == '1':
        return url  # Return full base64 data

    if url.startswith("data:image"):
        try:
            header, encoded = url.split(",", 1)
            encoded_size = len(encoded)

            # If it's already short enough, keep it as-is
            if encoded_size <= max_chars:
                return url

            # Truncate: show first 50 chars + size info + last 20 chars
            # This keeps it to about 1-2 lines in most terminals
            first_part = encoded[:50]
            last_part = encoded[-20:]
            size_info = f"...[{_format_bytes((encoded_size * 3) // 4)}]..."

            truncated_encoded = f"{first_part}{size_info}{last_part}"
            return f"{header},{truncated_encoded}"

        except Exception:
            # Fallback for malformed data URLs
            return url[:max_chars + 20] + "..." if len(url) > max_chars + 20 else url

    # For non-base64 URLs, just truncate if too long
    return url[:max_chars + 20] + "..." if len(url) > max_chars + 20 else url

def _format_bytes(bytes_count: float) -> str:
    """Convert bytes to human readable format."""
    for unit in ['B', 'KB', 'MB']:
        if bytes_count < 1024:
            return f"{bytes_count:.1f}{unit}"
        bytes_count /= 1024
    return f"{bytes_count:.1f}GB"

@dataclass
class RequestMetrics:
    """Container for tracking individual request performance."""
    request_id: str
    start_time: float
    model_id: str
    stage: str = "starting"
    prompt_tokens: int = 0
    generated_tokens: int = 0
    memory_mb: float = 0.0

    def elapsed_time(self) -> float:
        return time.time() - self.start_time

    def tokens_per_second(self) -> float:
        elapsed = self.elapsed_time()
        if elapsed == 0:
            return 0.0
        return self.generated_tokens / elapsed

class RealTimeLogger:
    """
    Real-time performance logger for request processing.

    Provides immediate visibility into what's happening during request processing.
    Why: User wants to see what's happening while it's happening, not just summaries.
    """

    def __init__(self):
        self.active_requests: Dict[str, RequestMetrics] = {}
        self._process = None

    def start_request(self, request_id: str, model_id: str) -> RequestMetrics:
        """Start tracking a new request."""
        metrics = RequestMetrics(
            request_id=request_id,
            start_time=time.time(),
            model_id=model_id
        )
        self.active_requests[request_id] = metrics

        # Log request start with system info
        memory_info = self._get_memory_info()
        logging.info(
            f"Request {request_id[:8]} started | Model: {model_id} | "
            f"Memory: {memory_info['used_gb']:.1f}GB/{memory_info['total_gb']:.1f}GB "
            f"({memory_info['percent']:.1f}%)"
        )
        return metrics

    def update_stage(self, request_id: str, stage: str, **kwargs):
        """Update request processing stage with optional metrics."""
        if request_id not in self.active_requests:
            return

        metrics = self.active_requests[request_id]
        metrics.stage = stage
        elapsed = metrics.elapsed_time()

        # Update any provided metrics
        for key, value in kwargs.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)

        # Stage-specific logging
        if stage == "model_loading":
            logging.info(f"Request {request_id[:8]} | Loading model... | {elapsed:.2f}s")
        elif stage == "prompt_processing":
            prompt_tokens = kwargs.get('prompt_tokens', metrics.prompt_tokens)
            logging.info(
                f"Request {request_id[:8]} | Processing prompt | {prompt_tokens} tokens | {elapsed:.2f}s"
            )
        elif stage == "generating":
            logging.info(f"Request {request_id[:8]} | Generating response... | {elapsed:.2f}s")
        elif stage == "streaming":
            tokens = metrics.generated_tokens
            tps = metrics.tokens_per_second()
            logging.info(
                f"Request {request_id[:8]} | Streaming | {tokens} tokens @ {tps:.1f} tok/s | {elapsed:.2f}s"
            )

    def update_tokens(self, request_id: str, generated_tokens: int):
        """Update token count for ongoing generation."""
        if request_id not in self.active_requests:
            return

        metrics = self.active_requests[request_id]
        metrics.generated_tokens = generated_tokens

        # Log periodic updates for long generations
        if generated_tokens > 0 and generated_tokens % 50 == 0:
            tps = metrics.tokens_per_second()
            elapsed = metrics.elapsed_time()
            logging.debug(
                f"Request {request_id[:8]} | {generated_tokens} tokens @ {tps:.1f} tok/s | {elapsed:.2f}s"
            )

    def complete_request(self, request_id: str, success: bool = True, error_msg: Optional[str] = None):
        """Mark request as complete and log final metrics."""
        if request_id not in self.active_requests:
            return

        metrics = self.active_requests[request_id]
        elapsed = metrics.elapsed_time()
        tps = metrics.tokens_per_second()

        if success:
            status_icon = "[SUCCESS]"
            status_msg = "completed"
        else:
            status_icon = "[ERROR]"
            status_msg = f"failed: {error_msg or 'unknown error'}"

        logging.info(
            f"{status_icon} Request {request_id[:8]} {status_msg} | "
            f"{metrics.generated_tokens} tokens @ {tps:.1f} tok/s | {elapsed:.2f}s total"
        )

        # Clean up
        del self.active_requests[request_id]

    def _get_memory_info(self) -> Dict[str, float]:
        """Get current memory usage information."""
        if not PSUTIL_AVAILABLE:
            return {'used_gb': 0.0, 'total_gb': 0.0, 'percent': 0.0}

        try:
            if self._process is None:
                self._process = psutil.Process(os.getpid())  # type: ignore[union-attr]

            memory_info = self._process.memory_info()
            virtual_memory = psutil.virtual_memory()  # type: ignore[union-attr]

            return {
                'used_gb': memory_info.rss / (1024**3),
                'total_gb': virtual_memory.total / (1024**3),
                'percent': virtual_memory.percent
            }
        except Exception:
            # Fallback if psutil fails
            return {'used_gb': 0.0, 'total_gb': 0.0, 'percent': 0.0}

# Global real-time logger instance
rt_logger = RealTimeLogger()

def log_request_start(request_id: str, model_id: str) -> RequestMetrics:
    """Start logging a new request."""
    return rt_logger.start_request(request_id, model_id)

def log_request_stage(request_id: str, stage: str, **kwargs):
    """Log request stage update."""
    rt_logger.update_stage(request_id, stage, **kwargs)

def log_token_update(request_id: str, generated_tokens: int):
    """Log token generation update."""
    rt_logger.update_tokens(request_id, generated_tokens)

def log_request_complete(request_id: str, success: bool = True, error_msg: Optional[str] = None):
    """Log request completion."""
    rt_logger.complete_request(request_id, success, error_msg)

def log_full_request_details(request_id: str, chat_request, response_text: "str | None" = None):
    """
    Log complete request and response details for full visibility.
    Includes sanitized request structure and response preview.
    """
    logging.info(f"REQUEST {request_id[:8]} DETAILS:")
    logging.info(f"Model: {chat_request.model}")
    logging.info(f"Temperature: {getattr(chat_request, 'temperature', 'default')}")
    logging.info(f"Max tokens: {getattr(chat_request, 'max_tokens', 'unlimited')}")
    logging.info(f"Stream: {getattr(chat_request, 'stream', False)}")
    
    # Log sanitized request structure
    sanitized_request = sanitize_request_for_debug(chat_request)
    logging.debug(f"Full request structure:\n{sanitized_request}")
    
    # Log response preview if available
    if response_text:
        response_preview = response_text[:200] + "..." if len(response_text) > 200 else response_text
        logging.info(f"RESPONSE {request_id[:8]} PREVIEW ({len(response_text)} chars):")
        logging.info(f"{response_preview}")

def log_request_summary(request_id: str, model_id: str, has_images: bool = False, image_count: int = 0, total_image_size: str = "0B"):
    """
    Log a concise request summary for easy scanning.
    """
    image_info = ""
    if has_images:
        image_info = f" | {image_count} images ({total_image_size})"
    
    logging.info(f"REQUEST {request_id[:8]} SUMMARY | Model: {model_id}{image_info}")

def log_response_summary(request_id: str, response_length: int, token_count: int = 0, processing_time: float = 0.0):
    """
    Log a concise response summary.
    """
    tokens_info = f" | {token_count} tokens" if token_count > 0 else ""
    time_info = f" | {processing_time:.2f}s" if processing_time > 0 else ""
    
    logging.info(f"RESPONSE {request_id[:8]} SUMMARY | {response_length} chars{tokens_info}{time_info}")

"""utils.load_image: every source decodes or raises; nothing becomes a
placeholder image (the red squares removed 2026-09-24)."""
import base64
import io

import pytest
from PIL import Image

from heylook_llm.utils import load_image


def _png_b64(wrap: bool) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 255)).save(buf, format="PNG")
    raw = buf.getvalue()
    enc = base64.encodebytes(raw).decode() if wrap else base64.b64encode(raw).decode()
    return "data:image/png;base64," + enc


@pytest.mark.unit
@pytest.mark.parametrize("wrap", [False, True])
def test_base64_images_decode_wrapped_or_not(wrap):
    # encodebytes wraps at 76 columns; those requests decoded before and must still
    img = load_image(_png_b64(wrap))
    assert img.size == (8, 8) and img.getpixel((0, 0)) == (0, 0, 255)


@pytest.mark.unit
def test_an_unreadable_image_raises():
    with pytest.raises(Exception):
        load_image("data:image/png;base64,bm90IGFuIGltYWdl")


@pytest.mark.unit
def test_a_local_file_path_is_refused_even_when_readable(tmp_path):
    # A LAN client must not be able to make the server open files on its disk.
    path = tmp_path / "real.png"
    Image.new("RGB", (8, 8)).save(path)
    with pytest.raises(ValueError, match="local file paths are not accepted"):
        load_image(str(path))


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/img.png",
        "http://192.168.1.122/img.png",
        "http://10.0.0.5/img.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/img.png",
        "http://[::ffff:127.0.0.1]/img.png",
        "http://user:pass@93.184.216.34/img.png",
    ],
)
def test_remote_image_refuses_non_public_and_credentialed_urls(url):
    with pytest.raises(ValueError):
        load_image(url)


@pytest.mark.unit
def test_remote_image_refuses_redirect_to_loopback(monkeypatch):
    import socket
    from heylook_llm import utils

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "public.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    class _FakeResp:
        status_code = 302
        headers = {"Location": "http://127.0.0.1:8000/secret.png"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(utils.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(utils.requests, "get", lambda *a, **kw: _FakeResp())

    with pytest.raises(ValueError, match="non-public address"):
        load_image("https://public.example/start.png")


@pytest.mark.unit
def test_remote_image_enforces_max_download_size(monkeypatch):
    import socket
    from heylook_llm import utils

    monkeypatch.setattr(
        utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    monkeypatch.setattr(utils, "MAX_REMOTE_IMAGE_BYTES", 1024)

    class _HugeResp:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=65536):
            yield b"a" * 600
            yield b"b" * 600

    monkeypatch.setattr(utils.requests, "get", lambda *a, **kw: _HugeResp())

    with pytest.raises(ValueError, match="exceeds"):
        load_image("https://public.example/huge.png")

"""Pruebas de ``scripts/fetch_ubfc_signals.py``.

Se usa un ZIP sintético servido por HTTP con soporte de ``Range``. El ZIP
incluye un vídeo grande para comprobar que el script **no** lo descarga: si
ignorara los rangos, el servidor enviaría varios MB y el test lo detectaría.
"""

from __future__ import annotations

import re
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_ubfc_signals as ubfc  # noqa: E402


class _RangeHandler(BaseHTTPRequestHandler):
    zip_bytes = b""
    requests_log: list[tuple[str | None, int]] = []
    range_supported = True
    forbidden = False
    error_body = b""

    def log_message(self, *args, **kwargs) -> None:  # noqa: D401
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.forbidden:
            body = self.error_body or b"<html>cookie requerida</html>"
            self.send_response(403)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.requests_log.append((self.headers.get("Range"), 0))
            return
        data = self.zip_bytes
        range_header = self.headers.get("Range")
        if not self.range_supported:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.requests_log.append((range_header, len(data)))
            return
        if not range_header:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.requests_log.append((range_header, len(data)))
            return
        match = re.match(r"bytes=(\d+)-(\d*)$", range_header)
        if not match:
            self.send_error(400, "Range inválido")
            return
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else len(data) - 1
        end = min(end, len(data) - 1)
        chunk = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(chunk)
        self.requests_log.append((range_header, len(chunk)))


def _make_zip(path: Path, *, omit: str | None = None) -> bytes:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("s99/info_s99.txt", "s99\nm\ntest\n2020_01_01\n10_00_00\n")
        for task in ("T1", "T2", "T3"):
            zf.writestr(f"s99/bvp_s99_{task}.csv", "1.0\n2.0\n3.0\n")
            if omit != f"eda_s99_{task}.csv":
                zf.writestr(f"s99/eda_s99_{task}.csv", "0.2\n0.3\n0.4\n")
        zf.writestr("s99/selfReportedAnx_s99.csv", "1.0,2.0\n2.0,3.0\n3.0,1.0\n")
        # 2 MB de vídeo: si el script lo leyera, el servidor enviaría ~2 MB.
        zf.writestr("s99/vid_s99_T1.avi", b"\0" * 2_000_000)
    return path.read_bytes()


def _server(
    zip_bytes: bytes,
    *,
    range_supported: bool = True,
    forbidden: bool = False,
    error_body: bytes = b"",
):
    handler = type(
        "Handler",
        (_RangeHandler,),
        {
            "zip_bytes": zip_bytes,
            "requests_log": [],
            "range_supported": range_supported,
            "forbidden": forbidden,
            "error_body": error_body,
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/s99.zip"
    return server, handler, url


@pytest.fixture()
def zip_server(tmp_path: Path):
    zip_path = tmp_path / "s99.zip"
    data = _make_zip(zip_path)
    server, handler, url = _server(data)
    try:
        yield url, handler, data
    finally:
        server.shutdown()
        server.server_close()


def test_subject_from_url() -> None:
    assert ubfc.subject_from_url("https://x/s1.zip") == "s1"
    assert ubfc.subject_from_url("https://x/download/s12.zip?token=abc") == "s12"
    assert ubfc.subject_from_url("https://x/no-subject.zip") is None
    # URL del endpoint de DataPort: el sujeto va en ``key`` (base64).
    assert (
        ubfc.subject_from_url(
            "https://ieee-dataport.org/dataport/s3-download-url/3658"
            "?key=b3Blbi80OTA5OS9zMi56aXA%3D&redirect=1"
        )
        == "s2"
    )


def test_build_session_sets_browser_defaults() -> None:
    session = ubfc.build_session(cookie="a=b; c=d")
    assert "Mozilla" in session.headers["User-Agent"]
    assert session.headers["Cookie"] == "a=b; c=d"


def test_subject_mismatch_rejected() -> None:
    with pytest.raises(SystemExit, match="s2"):
        ubfc._subject_for("https://x/s2.zip?X-Amz-Signature=abc", "s3")


def test_fetch_subject_extracts_only_small_files(zip_server, tmp_path: Path) -> None:
    url, handler, data = zip_server
    out_dir = tmp_path / "out"
    written = ubfc.fetch_subject(url, "s99", out_dir=out_dir)

    assert len(written) == 8
    assert (out_dir / "s99" / "info_s99.txt").read_text().startswith("s99")
    assert (out_dir / "s99" / "bvp_s99_T1.csv").read_text() == "1.0\n2.0\n3.0\n"
    assert not (out_dir / "s99" / "vid_s99_T1.avi").exists()

    served = sum(size for _, size in handler.requests_log)
    assert served < 200_000, f"se sirvieron {served} B de un ZIP de {len(data)} B"
    assert len(handler.requests_log) > 1


def test_dry_run_does_not_write(zip_server, tmp_path: Path) -> None:
    url, handler, _ = zip_server
    out_dir = tmp_path / "out"
    written = ubfc.fetch_subject(url, "s99", out_dir=out_dir, dry_run=True)
    assert written == []
    assert not (out_dir / "s99" / "info_s99.txt").exists()
    served = sum(size for _, size in handler.requests_log)
    assert served < 200_000


def test_range_not_supported_aborts_without_writing(tmp_path: Path) -> None:
    zip_path = tmp_path / "s99.zip"
    data = _make_zip(zip_path)
    server, _, url = _server(data, range_supported=False)
    try:
        with pytest.raises(ubfc.RangeNotSupported):
            ubfc.fetch_subject(url, "s99", out_dir=tmp_path / "out")
        assert not (tmp_path / "out" / "s99" / "info_s99.txt").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_403_explains_cookie(tmp_path: Path) -> None:
    zip_path = tmp_path / "s99.zip"
    data = _make_zip(zip_path)
    server, _, url = _server(data, forbidden=True)
    try:
        with pytest.raises(ubfc.DownloadError, match="403"):
            ubfc.fetch_subject(url, "s99", out_dir=tmp_path / "out")
    finally:
        server.shutdown()
        server.server_close()


def test_403_signature_mismatch_is_named(tmp_path: Path) -> None:
    zip_path = tmp_path / "s99.zip"
    data = _make_zip(zip_path)
    server, _, url = _server(
        data,
        forbidden=True,
        error_body=b"<Error><Code>SignatureDoesNotMatch</Code></Error>",
    )
    try:
        with pytest.raises(ubfc.DownloadError, match="SignatureDoesNotMatch"):
            ubfc.fetch_subject(url, "s99", out_dir=tmp_path / "out")
    finally:
        server.shutdown()
        server.server_close()


def test_missing_entries(tmp_path: Path) -> None:
    zip_path = tmp_path / "s99.zip"
    data = _make_zip(zip_path, omit="eda_s99_T3.csv")
    server, _, url = _server(data)
    try:
        with pytest.raises(ubfc.MissingEntries):
            ubfc.fetch_subject(url, "s99", out_dir=tmp_path / "out")
    finally:
        server.shutdown()
        server.server_close()

#!/usr/bin/env python
"""Descarga selectiva de las señales de UBFC-Phys desde un ZIP remoto.

Los ZIP de IEEE DataPort pesan 13–17 GB y contienen tres vídeos por sujeto.
Este script usa peticiones HTTP ``Range`` para leer el directorio central del
ZIP y extraer **solo** los ficheros pequeños:

- ``sN/info_sN.txt``
- ``sN/bvp_sN_T{1,2,3}.csv``
- ``sN/eda_sN_T{1,2,3}.csv``
- ``sN/selfReportedAnx_sN.csv``

No descarga los ``.avi``. El ZIP remoto es la fuente oficial; los CSV
extraídos son idénticos a los del ZIP.

Requisitos:

- Una URL firmada de descarga de IEEE DataPort. **Caduca** y es una credencial:
  no la commitees ni la pegues en documentación.
- El servidor debe aceptar ``Range`` (S3 lo hace). Si lo ignora, el script
  aborta antes de leer el cuerpo completo.

La URL puede ser la **final de S3** (firmada, no necesita cookie) o la del
**endpoint de DataPort** (``/dataport/s3-download-url/...``; necesita la cookie
de sesión). Para la segunda::

    python scripts/fetch_ubfc_signals.py --url "<DataPort>" --subject s2 --cookie "<valor de Cookie>" --dry-run

    # o resolver primero la URL final de S3 y usarla después
    python scripts/fetch_ubfc_signals.py --url "<DataPort>" --cookie-file cookies.txt --resolve

Uso normal::

    python scripts/fetch_ubfc_signals.py --url "<URL firmada>" --subject s1
    python scripts/fetch_ubfc_signals.py --url-file urls.txt --dry-run
    python scripts/fetch_ubfc_signals.py --url "<URL>" --subject s2 --force

El destino por defecto es ``results/input/UBFC``.
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Sequence
from urllib.parse import parse_qs, urlparse

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]

#: UA de navegador: IEEE DataPort rechaza el de ``python-requests`` en algunos
#: endpoints. No es una medida de seguridad, solo de compatibilidad.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


class RangeNotSupported(RuntimeError):
    """El servidor no responde con ``206`` a una petición ``Range``."""


class DownloadError(RuntimeError):
    """Error HTTP o de integridad durante la descarga."""


class MissingEntries(RuntimeError):
    """El ZIP no contiene todos los ficheros pequeños esperados."""


def subject_from_url(url: str) -> str | None:
    """Infiere ``sN`` del nombre del ZIP, de la ruta o del ``key`` de DataPort."""
    match = re.search(r"(?:^|/)(s\d+)(?:[./]|$)", url)
    if match:
        return match.group(1)
    # El endpoint de DataPort codifica la ruta en ``key`` (base64).
    try:
        key = parse_qs(urlparse(url).query).get("key", [""])[0]
        decoded = base64.b64decode(key, validate=False).decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001 - URL no base64: no hay sujeto
        decoded = ""
    match = re.search(r"(?:^|/)(s\d+)\.zip", decoded)
    return match.group(1) if match else None


def build_session(
    *,
    cookie: str | None = None,
    cookie_file: str | None = None,
    user_agent: str | None = None,
) -> requests.Session:
    """Sesión HTTP con UA de navegador y, opcionalmente, cookies.

    ``cookie`` es el valor crudo de la cabecera ``Cookie`` (el que se copia de
    DevTools). ``cookie_file`` admite un ``cookies.txt`` en formato Netscape
    (exportado por una extensión) o un fichero con una sola línea de cookies.
    La cookie solo hace falta para el endpoint de DataPort; la URL final de S3
    va firmada y no la necesita.
    """
    session = requests.Session()
    session.headers["User-Agent"] = user_agent or DEFAULT_USER_AGENT
    if cookie:
        session.headers["Cookie"] = cookie.removeprefix("Cookie:").strip()
    if cookie_file:
        text = Path(cookie_file).read_text(encoding="utf-8")
        if text.startswith("# Netscape") or "\t" in text:
            from http.cookiejar import MozillaCookieJar

            jar = MozillaCookieJar(cookie_file)
            jar.load(ignore_discard=True, ignore_expires=True)
            session.cookies.update(jar)
        else:
            line = next(
                (line.strip() for line in text.splitlines() if line.strip()),
                "",
            )
            if line:
                session.headers["Cookie"] = line.removeprefix("Cookie:").strip()
    return session


class HTTPRangeFile(io.RawIOBase):
    """Fichero de solo lectura sobre HTTP que usa peticiones ``Range``.

    Implementa lo mínimo que necesita :class:`zipfile.ZipFile`: ``read``,
    ``seek``, ``tell``, ``seekable`` y ``readable``. La comprobación inicial
    exige ``206`` y un ``Content-Range`` completo; si el servidor devuelve
    ``200`` se aborta **sin leer el cuerpo**.
    """

    def __init__(
        self,
        url: str,
        *,
        session: requests.Session | None = None,
        timeout: float = 60.0,
    ) -> None:
        super().__init__()
        self._url = url
        self._session = session or build_session()
        self._timeout = timeout
        self._pos = 0
        self._size = self._probe_size()

    @property
    def size(self) -> int:
        return self._size

    def _headers(self, first: int, last: int) -> dict[str, str]:
        return {
            "Range": f"bytes={first}-{last}",
            # Evita que el servidor comprima la respuesta: los rangos de bytes
            # se refieren al ZIP, no a una representación comprimida.
            "Accept-Encoding": "identity",
        }

    def _describe_403(self, response: requests.Response) -> str:
        """Mensaje de 403 que distingue S3 (firma) de DataPort (cookie)."""
        try:
            body = response.text
        except Exception:  # noqa: BLE001 - un 403 sin cuerpo no debe romper
            body = ""
        detail = ""
        if "SignatureDoesNotMatch" in body:
            detail = (
                " (SignatureDoesNotMatch: la URL está firmada para otra ruta; "
                "no cambies sN.zip de una URL ya firmada)"
            )
        elif "Request has expired" in body or "AccessDenied" in body:
            detail = " (URL caducada o sin permiso)"
        host = urlparse(self._url).netloc
        return (
            f"HTTP 403 en {host}{detail}: URL rechazada. En S3 la firma está "
            "ligada a la ruta exacta y caduca: genera una URL nueva para cada "
            "sujeto. En DataPort falta la cookie de sesión "
            "(--cookie/--cookie-file). Ver docs/datos_entrada.md"
        )

    def _probe_size(self) -> int:
        response = self._session.get(
            self._url,
            headers=self._headers(0, 0),
            stream=True,
            timeout=self._timeout,
            allow_redirects=True,
        )
        try:
            if response.status_code == 200:
                raise RangeNotSupported(
                    "el servidor ignoró Range y devolvió 200; no se descarga el ZIP completo"
                )
            if response.status_code == 403:
                raise DownloadError(self._describe_403(response))
            if response.status_code != 206:
                raise DownloadError(
                    f"HTTP {response.status_code} al comprobar el tamaño del ZIP"
                )
            content_range = response.headers.get("Content-Range", "")
            match = re.match(r"bytes 0-0/(\d+)$", content_range)
            if not match:
                raise RangeNotSupported(
                    f"Content-Range inesperado: {content_range!r}"
                )
            return int(match.group(1))
        finally:
            response.close()

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("read sobre un fichero cerrado")
        if size == 0:
            return b""
        if size < 0:
            size = self._size - self._pos
        if self._pos >= self._size:
            return b""
        last = min(self._pos + size - 1, self._size - 1)
        response = self._session.get(
            self._url,
            headers=self._headers(self._pos, last),
            stream=True,
            timeout=self._timeout,
            allow_redirects=True,
        )
        try:
            if response.status_code == 200:
                raise RangeNotSupported(
                    "el servidor ignoró Range durante la lectura; se aborta sin leer el cuerpo"
                )
            if response.status_code == 403:
                raise DownloadError(self._describe_403(response))
            if response.status_code != 206:
                raise DownloadError(
                    f"HTTP {response.status_code} al leer {self._pos}-{last}"
                )
            content_range = response.headers.get("Content-Range", "")
            match = re.match(r"bytes (\d+)-(\d+)/(\d+)$", content_range)
            if not match:
                raise RangeNotSupported(
                    f"Content-Range inesperado: {content_range!r}"
                )
            start, end, _ = (int(value) for value in match.groups())
            if start != self._pos or end != last:
                raise DownloadError(
                    f"rango inesperado: pedido {self._pos}-{last}, recibido {start}-{end}"
                )
            data = response.content
            expected = last - self._pos + 1
            if len(data) != expected:
                raise DownloadError(
                    f"tamaño inesperado en {self._pos}-{last}: {len(data)} != {expected}"
                )
            self._pos = last + 1
            return data
        finally:
            response.close()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"whence inválido: {whence}")
        if new_pos < 0:
            raise ValueError("posición negativa")
        self._pos = new_pos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def _entry_basename(name: str) -> str:
    return PurePosixPath(name).name


def _is_subject_entry(name: str, subject: str) -> bool:
    """Acepta ``s1/...`` y ``carpeta/s1/...``, pero no otro sujeto."""
    parts = PurePosixPath(name).parts
    return subject in parts[:-1]


def select_entries(zf: zipfile.ZipFile, subject: str) -> dict[str, str]:
    """Devuelve ``{nombre_en_zip: nombre_local}`` de los ficheros pequeños."""
    expected = {
        f"info_{subject}.txt": f"info_{subject}.txt",
        f"bvp_{subject}_T1.csv": f"bvp_{subject}_T1.csv",
        f"bvp_{subject}_T2.csv": f"bvp_{subject}_T2.csv",
        f"bvp_{subject}_T3.csv": f"bvp_{subject}_T3.csv",
        f"eda_{subject}_T1.csv": f"eda_{subject}_T1.csv",
        f"eda_{subject}_T2.csv": f"eda_{subject}_T2.csv",
        f"eda_{subject}_T3.csv": f"eda_{subject}_T3.csv",
        f"selfReportedAnx_{subject}.csv": f"selfReportedAnx_{subject}.csv",
    }
    selected: dict[str, str] = {}
    for name in zf.namelist():
        if not _is_subject_entry(name, subject):
            continue
        basename = _entry_basename(name)
        if basename in expected and basename not in selected:
            selected[name] = basename
    missing = sorted(set(expected.values()) - set(selected.values()))
    if missing:
        found = sorted(_entry_basename(name) for name in zf.namelist())
        raise MissingEntries(
            f"faltan {len(missing)} ficheros de {subject}: {missing}; "
            f"el ZIP contiene {found[:20]}"
        )
    return selected


def fetch_subject(
    url: str,
    subject: str,
    *,
    out_dir: Path,
    force: bool = False,
    dry_run: bool = False,
    timeout: float = 60.0,
    session: requests.Session | None = None,
) -> list[Path]:
    """Extrae los ficheros pequeños de ``subject`` desde el ZIP remoto."""
    remote = HTTPRangeFile(url, session=session, timeout=timeout)
    written: list[Path] = []
    try:
        with zipfile.ZipFile(remote) as zf:
            selected = select_entries(zf, subject)
            for name, basename in selected.items():
                info = zf.getinfo(name)
                target = out_dir / subject / basename
                print(
                    f"{subject}: {basename} "
                    f"({info.file_size} B, comprimido {info.compress_size} B)"
                )
                if dry_run:
                    continue
                if target.exists() and not force:
                    print(f"  ya existe: {target} (usa --force para sobrescribir)")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
                written.append(target)
    finally:
        remote.close()
    return written


def resolve_final_url(
    url: str,
    *,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> tuple[int, str]:
    """Sigue la redirección y devuelve ``(status, url_final)`` sin leer el cuerpo.

    Sirve para convertir la URL del endpoint de DataPort (que exige cookie) en
    la URL firmada de S3. La URL final caduca; úsala cuanto antes.
    """
    session = session or build_session()
    response = session.get(
        url,
        stream=True,
        timeout=timeout,
        allow_redirects=True,
    )
    try:
        return response.status_code, response.url
    finally:
        response.close()


def _subject_for(url: str, subject: str | None) -> str:
    """Valida que ``--subject`` coincida con el sujeto de la URL, si se conoce."""
    inferred = subject_from_url(url)
    if subject and inferred and inferred != subject:
        raise SystemExit(
            f"la URL es de {inferred}, pero --subject es {subject}: usa la URL "
            f"firmada de {subject} (no cambies sN.zip de una URL ya firmada)"
        )
    resolved = subject or inferred
    if not resolved:
        raise SystemExit("no se pudo inferir el sujeto de la URL; usa --subject sN")
    return resolved


def _read_urls(args: argparse.Namespace) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if args.url:
        for url in args.url:
            pairs.append((url, _subject_for(url, args.subject)))
    if args.url_file:
        for line in Path(args.url_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pairs.append((line, _subject_for(line, args.subject)))
    if not pairs:
        raise SystemExit("indica --url o --url-file")
    if args.subject and len({subject for _, subject in pairs}) > 1:
        raise SystemExit("--subject no puede usarse con varias URLs de sujetos distintos")
    return pairs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extrae info/BVP/EDA/autoinforme de un ZIP remoto de UBFC-Phys "
            "sin descargar los vídeos."
        )
    )
    parser.add_argument("--url", action="append", help="URL firmada de un ZIP")
    parser.add_argument(
        "--url-file",
        help="fichero con una URL por línea (admite comentarios con #)",
    )
    parser.add_argument("--subject", help="sN; si falta, se infiere de la URL")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "input" / "UBFC",
        help="destino (por defecto results/input/UBFC)",
    )
    parser.add_argument("--force", action="store_true", help="sobrescribe")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="lista los ficheros y tamaños sin escribir",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--cookie",
        help="valor crudo de la cabecera Cookie (DevTools); solo para DataPort",
    )
    parser.add_argument(
        "--cookie-file",
        help="cookies.txt Netscape o fichero con una línea Cookie:",
    )
    parser.add_argument("--user-agent", help="UA; por defecto uno de navegador")
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="solo imprime la URL final de S3 (sigue la redirección, no descarga)",
    )
    args = parser.parse_args(argv)

    session = build_session(
        cookie=args.cookie,
        cookie_file=args.cookie_file,
        user_agent=args.user_agent,
    )

    if args.resolve:
        urls: list[str] = list(args.url or [])
        if args.url_file:
            for line in Path(args.url_file).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)
        if not urls:
            raise SystemExit("indica --url o --url-file")
        failed = False
        for url in urls:
            status, final = resolve_final_url(
                url, session=session, timeout=args.timeout
            )
            print(f"HTTP {status}\n{final}")
            if status >= 400:
                print(
                    "ERROR: la URL de DataPort requiere cookie de sesión; "
                    "copia la URL final de S3 o pasa --cookie/--cookie-file",
                    file=sys.stderr,
                )
                failed = True
        return 2 if failed else 0

    pairs = _read_urls(args)
    failures: list[tuple[str, str]] = []
    for url, subject in pairs:
        print(f"\n== {subject} ==")
        try:
            written = fetch_subject(
                url,
                subject,
                out_dir=args.out_dir,
                force=args.force,
                dry_run=args.dry_run,
                timeout=args.timeout,
                session=session,
            )
        except (RangeNotSupported, DownloadError, MissingEntries) as exc:
            print(f"ERROR {subject}: {exc}", file=sys.stderr)
            failures.append((subject, str(exc)))
            continue
        if not args.dry_run:
            print(f"{subject}: {len(written)} ficheros escritos en {args.out_dir / subject}")
    if failures:
        print(f"\n{len(failures)} sujeto(s) con error", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

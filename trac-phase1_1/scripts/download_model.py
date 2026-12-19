"""python scripts/download_model.py - hindi zip bomb frfr"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from urllib.parse import urlparse
import urllib.request
import zipfile
from pathlib import Path

MODEL_NAME = "vosk-model-small-en-us-0.15"
DEFAULT_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "models"
MAX_ARCHIVE_FILES = 10_000
MAX_UNCOMPRESSED_BYTES = 2 * 1024**3
MAX_DOWNLOAD_BYTES = 1024**3


def _is_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root)
        return True
    except ValueError:
        return False


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != "https":
            raise RuntimeError("Model download redirected to a non-HTTPS URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_source(url: str):
    source = urlparse(url)
    if source.scheme == "file":
        # Offline fixtures use Path.as_uri(). Never send file URLs to a network handler.
        local = Path(urllib.request.url2pathname(source.path))
        if (source.netloc or not local.is_absolute() or local.drive.startswith("\\")
                or str(local).startswith("//") or local.as_uri() != url):
            raise ValueError("Expected a local file URI")
        return local.open("rb")
    if source.scheme != "https" or not source.hostname:
        raise ValueError("Model URL must use HTTPS")
    request = urllib.request.Request(url, headers={"User-Agent": "TRAC-model-downloader"})
    return urllib.request.build_opener(_HTTPSRedirect()).open(request, timeout=30)


def _has_model(folder: Path) -> bool:
    model = folder / "am" / "final.mdl"
    return model.is_file() and model.stat().st_size > 0


def download_and_extract(url: str, dest_dir: Path, model_name: str = MODEL_NAME) -> Path:
    """Install a model from HTTPS or a local test archive without replacing user files."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model_name) or model_name.endswith("."):
        raise ValueError("Invalid model folder name")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / model_name
    if _has_model(target):
        return target
    if target.exists():
        raise RuntimeError(f"Existing model folder is incomplete. Check {target} before reinstalling.")
    # Stage on the destination filesystem so a failed extraction cannot leave a partial install.
    with tempfile.TemporaryDirectory(dir=dest_dir) as tmp:
        archive = Path(tmp) / "model.zip"
        with _open_source(url) as response, archive.open("wb") as out:
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Model download exceeds the compressed size limit")
                out.write(chunk)
        with zipfile.ZipFile(archive) as zf:
            root = Path(tmp) / "unpacked"
            target_root = root / model_name
            members = zf.infolist()
            if len(members) > MAX_ARCHIVE_FILES:
                raise RuntimeError("Model archive contains too many files")
            if sum(member.file_size for member in members) > MAX_UNCOMPRESSED_BYTES:
                raise RuntimeError("Model archive exceeds the uncompressed size limit")
            for member in members:
                name = member.filename
                parts = name.removesuffix("/").split("/")
                if ("\\" in name or ":" in name or any(not p or p.endswith((".", " ")) for p in parts)):
                    raise RuntimeError(f"Unsafe path in archive: {member.filename}")
                if parts[0] != model_name:
                    raise RuntimeError(f"Archive layout mismatch, expected '{model_name}/'")
                if not _is_within(target_root, root / name):
                    raise RuntimeError(f"Unsafe path in archive: {name}")
            zf.extractall(root, members=members)
        if not _has_model(target_root):
            raise RuntimeError(f"Archive lacks the expected '{model_name}/am/final.mdl' file.")
        target_root.rename(target)
    return target


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Download the small English Vosk model")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = p.parse_args(argv)
    try:
        if urlparse(args.url).scheme != "https":
            raise ValueError("Model URL must use HTTPS")
        path = download_and_extract(args.url, args.dest)
    except Exception as exc:
        print(f"Download failed: {exc}\nManual option: download {DEFAULT_URL} in a browser, unzip it, and "
              f"put the '{MODEL_NAME}' folder in {args.dest}.", file=sys.stderr)
        return 1
    print(f"Model ready at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

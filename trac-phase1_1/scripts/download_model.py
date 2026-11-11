"""python scripts/download_model.py - hindi zip bomb frfr"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

MODEL_NAME = "vosk-model-small-en-us-0.15"
DEFAULT_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "models"


def _is_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def download_and_extract(url: str, dest_dir: Path, model_name: str = MODEL_NAME) -> Path:
    """Download ``url`` (a zip containing ``model_name/``) into ``dest_dir``. Returns the model path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / model_name
    if target.is_dir() and (target / "am").is_dir():
        return target
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            root = dest_dir.resolve()
            for member in zf.namelist():
                if not _is_within(root, root / member):
                    raise RuntimeError(f"Unsafe path in archive: {member}")
            zf.extractall(dest_dir)
    if not (target / "am").is_dir():
        shutil.rmtree(target, ignore_errors=True)
        raise RuntimeError(f"Archive did not contain the expected '{model_name}/am' folder.")
    return target


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Download the small English Vosk model")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = p.parse_args(argv)
    try:
        path = download_and_extract(args.url, args.dest)
    except Exception as exc:
        print(f"Download failed: {exc}\nManual option: download {DEFAULT_URL} in a browser, unzip it, and "
              f"put the '{MODEL_NAME}' folder in {args.dest}.", file=sys.stderr)
        return 1
    print(f"Model ready at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

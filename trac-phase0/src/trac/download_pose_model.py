"""One-time setup helper python -m trac.download_pose_model
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

from .config import PROJECT_ROOT

DEFAULT_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
DEFAULT_DEST = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
_MIN_BYTES = 1_000_000         


def download_model(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` (atomically). Raises RuntimeError with a clear message on failure."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "download.part"
        try:
            urllib.request.urlretrieve(url, part)
        except Exception as exc:
            raise RuntimeError(f"download failed: {exc}") from exc
        if part.stat().st_size < _MIN_BYTES:
            raise RuntimeError(f"downloaded file is only {part.stat().st_size} bytes: not a model bundle")
        part.replace(dest)
    return dest


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Download the MediaPipe pose model (lite)")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = p.parse_args(argv)
    if args.dest.is_file():
        print(f"Model already present: {args.dest}")
        return 0
    try:
        print(f"Downloading {args.url} ...")
        path = download_model(args.url, args.dest)
    except RuntimeError as exc:
        print(f"Error: {exc}\nSave the model manually at: {args.dest}", file=sys.stderr)
        return 1
    print(f"Saved {path} ({path.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

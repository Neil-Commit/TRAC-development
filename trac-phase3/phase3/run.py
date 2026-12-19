"""Run from a source checkout without installing the local packages."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trac_phase3.service import main

if __name__ == "__main__":
    main()

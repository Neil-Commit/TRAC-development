from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.registry import load_config

config = load_config()
for path in (ROOT / "webots/controllers/trac_bridge", config["phase0_root"] / "src",
             config["phase1_root"], config["phase1_root"] / "tests"):
    sys.path.insert(0, str(path))

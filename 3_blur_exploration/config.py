"""Settings for the blur scorer calibration experiment."""
from pathlib import Path

CAPSTONE = Path(r"C:\dsc180\DSC180-Capstone")
P48_OUT = Path(r"C:\dsc180\out\gsteer_4070")
OUT_DIR = Path(__file__).resolve().parent / "results"

# dev: team scenes; holdout: new scenes
SPLITS = ["dev", "holdout"]

# Blur amounts to test, in pixels.
APPLIED = [0, 0.5, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0]

SAVE_IMAGES = [0, 1.2, 3.0]

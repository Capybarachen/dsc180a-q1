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

# ---------------- Experiment B: grounding + NA-RFM (grounding.py) ----------------
# My 12 holdout scenes (seeds 301-312)
HOLDOUT = [
    ("a red parrot perched on a railing, a tropical garden with palm trees behind it", "parrot"),
    ("a chef in a white uniform holding a pan, a busy restaurant kitchen behind him", "chef"),
    ("a blue ceramic vase on a wooden shelf, a library with stacked books behind it", "vase"),
    ("a brown rabbit sitting in the grass, a flower meadow and bushes behind it", "rabbit"),
    ("an old woman knitting on a porch chair, a village street with houses behind her", "woman"),
    ("a green tractor parked in a field, a barn and rows of crops behind it", "tractor"),
    ("a glass of orange juice on a breakfast table, a sunny kitchen with plants behind it", "glass"),
    ("a deer standing at the edge of a forest, birch trees and ferns behind it", "deer"),
    ("a guitar leaning against an amplifier, a stage with lights and speakers behind it", "guitar"),
    ("a teenage boy riding a skateboard, a graffiti wall and a skate park behind him", "boy"),
    ("a yellow rubber duck on the edge of a bathtub, a tiled bathroom with shelves behind it", "rubber duck"),
    ("a penguin standing on a rock, an icy shore with snowy hills behind it", "penguin"),
]

STEER_SPLITS = ["dev", "holdout"]

# Strength multiples m (s = 4m, gamma = m); 0 = no push
STRENGTHS = [0, 2, 4, 8]

# With and without grounded self-attention
GROUNDED = [True, False]

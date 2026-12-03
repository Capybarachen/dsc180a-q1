"""Plot applied background blur against the scorer's measured blur.

Run after calibrate.py: python plot.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import config as CFG

TARGET, TOL, RESP = 3.0, 1.33, 1.0   # team's rules: common48.T_BLUR, common48.TOL, metrics48.RESP_R

with open(CFG.OUT_DIR / "calibration.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]

rows = [row for row in rows if row["measurable"] and np.isfinite(row["measured"])]
if not rows:
    raise ValueError("No measurable results found in calibration.jsonl")

FIG_DIR = CFG.OUT_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))
top = max(4.5, TARGET + TOL + 0.2, max(row["measured"] for row in rows) + 0.3)
right = max(4.0, max(row["applied"] for row in rows))
ax.axhspan(RESP, top, color="lightblue", alpha=0.2, label="Response (≥ 1 px)")
ax.axhspan(TARGET - TOL, TARGET + TOL, color="lightgreen", alpha=0.3, label="On target (3 ± 1.33 px)")
ax.plot([0, right], [0, right], "--", color="gray", label="Measured = applied")

rng = np.random.default_rng(0)
for split in sorted({row["split"] for row in rows}):
    group = [row for row in rows if row["split"] == split]
    x = [row["applied"] + rng.uniform(-0.04, 0.04) for row in group]
    y = [row["measured"] for row in group]
    ax.scatter(x, y, alpha=0.6, label=split)

for i, amount in enumerate(sorted({row["applied"] for row in rows})):
    scores = [row["measured"] for row in rows if row["applied"] == amount]
    ax.plot([amount - 0.1, amount + 0.1], [np.median(scores)] * 2, color="black",
            label="Median" if i == 0 else None)

ax.set_ylim(0, top)
ax.set_xlabel("Applied background blur (px)")
ax.set_ylabel("Measured blur (px)")
ax.set_title("Blur scorer calibration")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "calibration.png", dpi=200)
print("saved", FIG_DIR / "calibration.png")

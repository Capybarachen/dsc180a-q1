import json

import matplotlib.pyplot as plt
import numpy as np

import config as CFG

TARGET = 3.0
SCENE_MAX = 0.15
DE_MAX = 4.0

with open(CFG.OUT_DIR / "grounding.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]

if not rows:
    raise ValueError("No results found in grounding.jsonl")

FIG_DIR = CFG.OUT_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def summary(grounded, field, measurable_only=False):
    strengths = sorted({row["m"] for row in rows})
    medians = []
    for m in strengths:
        values = []
        for row in rows:
            if row["grounded"] != grounded or row["m"] != m:
                continue
            if measurable_only and not row["measurable"]:
                continue
            value = row.get(field)
            if value is not None and np.isfinite(value):
                values.append(value)
        medians.append(np.median(values) if values else np.nan)
    return strengths, medians


fig, axes = plt.subplots(1, 3, figsize=(12, 4))
plots = [
    ("r", "Background blur (higher = more blur)", "Measured blur (px)", TARGET, "3 px target", True),
    ("scene", "Scene change (lower = scene kept)", "Scene change", SCENE_MAX, "pass if below", False),
    ("de", "Color change (lower = colors kept)", "Color change (Delta E)", DE_MAX, "pass if below", False),
]
strengths_all = sorted({row["m"] for row in rows})

for ax, (field, title, ylabel, limit, limit_label, measurable_only) in zip(axes, plots):
    for grounded, label, color in [(True, "with grounding", "tab:blue"), (False, "without grounding", "tab:orange")]:
        strengths, medians = summary(grounded, field, measurable_only)
        ax.plot(strengths, medians, "o-", color=color, label=label)
    ax.axhline(limit, linestyle="--", color="gray", label=limit_label)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Steering strength m")
    ax.set_ylabel(ylabel)
    ax.set_xticks(strengths_all)
    ax.set_xlim(-0.5, max(strengths_all) + 0.5)
    ax.legend(fontsize=8, loc="upper left")

# Blur panel: how many of the scenes the median comes from, and why the orange line stops
n_scenes = len({(row["split"], row["case"]) for row in rows})
_, blur_meds = summary(True, "r", True)
for m, y in zip(strengths_all, blur_meds):
    n = sum(1 for row in rows if row["grounded"] and row["m"] == m and row["measurable"])
    if np.isfinite(y):
        offset = (8, -12) if 0.5 < y < TARGET else (8, 5)   # keep labels off the line and the target
        axes[0].annotate(f"{n}/{n_scenes} scenes", (m, y), textcoords="offset points", xytext=offset, fontsize=8,
                         color="tab:blue")
    else:
        axes[0].annotate(f"{n}/{n_scenes} scenes", (m, 0.1), textcoords="offset points", xytext=(-40, 0), fontsize=8,
                         color="tab:blue")
axes[0].text(2.3, 0.45, "without grounding: blur not measurable\nfor m >= 2 (the scene is redrawn)",
             color="tab:orange", fontsize=8)
axes[0].set_ylim(0, 4.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "grounding_sweep.png", dpi=200)
print("saved", FIG_DIR / "grounding_sweep.png")

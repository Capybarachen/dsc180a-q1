# Pilot experiments for Section 5.3

These are my pilot experiments for the background blur exploration (Section 5.3 and Table 5 in the report).
The code was written with Claude. I ran every experiment on my own GPU (RTX 4070 Ti SUPER) and used the
results to decide the next step. My own rewrite of the main method is `../grounding.py`.

| Folder | What I changed | Result |
|---|---|---|
| `gsteer/` | Grounded self-attention + NA-RFM (10 team scenes) | Scene kept much better (scene change 0.55 → 0.19), but color change above 4 in every scene |
| `gsteer2/` | Color transfer after generation | Color fixed, but some blur undone too |
| `gsteer3/` | Color transfer, chroma only | Best setting: 5/10 scenes on target and preserved |
| `gholdout/` | Best setting on 12 new scenes | Scene kept, but only about 1.2 px of blur; 0/10 on target and preserved |
| `gsteer4/` | Steering at other layers | Smearing or noise; subject destroyed |
| `gsteer5/`, `gsteer5b/` | Background-only blur direction | Blur too weak |
| `gsteer6/` | Locking low frequencies | Color fixed, but blur removed too |

Each folder has the script, `summary.json` (the numbers), `records.jsonl` (one line per image) and a contact
sheet of the images.

## How to run

These scripts use my teammate Evelyn Zhang's code (version used: branch `q2-pareto48`, commit `4ebf524`):

    git clone -b q2-pareto48 https://github.com/evelynzhang5/DSC180-Capstone.git

They were run from inside that repository, as `steering/<folder>/<script>.py`, with a Python environment
that has PyTorch and diffusers. The reference images and masks that `../calibrate.py` and `../grounding.py`
use come from these pilot runs:

    python steering/gsteer/gsteer.py refs        # 10 dev scenes
    python steering/gholdout/gholdout.py run     # also makes the 12 holdout scenes

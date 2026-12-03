"""Check whether the blur scorer measures small background blurs correctly.

Add a known amount of blur to each background, then compare it with the
score. Run with: python calibrate.py
Results are saved in results/calibration.jsonl.

The scorer and background blur code are from Evelyn Zhang's capstone repo
(branch q2-pareto48).
"""
import json
import os
import sys
import numpy as np
from PIL import Image
import config as CFG

os.environ["P48_OUT"] = str(CFG.P48_OUT)
sys.path.insert(0, str(CFG.CAPSTONE / "steering" / "pareto48"))
import common48 as C
import metrics48 as Mx
import blur40  # in bokeh/common/; common48 adds that folder to the path
import common40


def eligible_cases(split):
    out = []
    for js in sorted((CFG.P48_OUT / "regions" / split).glob("*.npz.json")):
        j = json.loads(js.read_text())
        if j["subj_area"] >= 0.005 and j["bg_area"] >= 0.02:
            out.append(js.name.split(".")[0])
    return out


def load_case(split, cid):
    ref = Mx.arr(Image.open(CFG.P48_OUT / "refs" / split / f"{cid}.png"))
    R = Mx.load_regions(CFG.P48_OUT / "regions" / split / f"{cid}.npz")
    return ref, R


def measure(ref, R, out, stack):
    m = stack.measure(out)
    return {
        "measured": m["r"],
        "measurable": bool(np.isfinite(m["r"])),
        "n_tiles_ok": m["n_good"],
        "dog_bg": Mx.dog_ratio(ref, out, R["background"]),
    }


def main():
    assert CFG.SPLITS and CFG.APPLIED, "fill in SPLITS and APPLIED in config.py first"
    CFG.OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in CFG.SPLITS:
        cases = eligible_cases(split)
        assert cases, f"no scorable scenes found in {CFG.P48_OUT / 'regions' / split}"
        print(f"{split}: {len(cases)} scenes")
        for cid in cases:
            ref, R = load_case(split, cid)
            if len(R["tiles"]) < common40.MIN_TILES:
                print(f"skip {split}/{cid}: only {len(R['tiles'])} background tiles")
                continue
            stack = blur40.TileStack(ref, R["tiles"])

            for r in CFG.APPLIED:
                out = Mx.posthoc(ref, R["subject"], r)
                m = measure(ref, R, out, stack)
                rows.append(dict(split=split, case=cid, applied=r, **m))

                if r in CFG.SAVE_IMAGES:
                    image_dir = CFG.OUT_DIR / "images"
                    image_dir.mkdir(parents=True, exist_ok=True)
                    image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
                    image.save(image_dir / f"{split}_{cid}_{r}px.png")

            print(f"done {split}/{cid}")

    with open(CFG.OUT_DIR / "calibration.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"\ntarget {C.T_BLUR} px, tolerance {C.TOL} px, response if measured >= {Mx.RESP_R} px")
    print("applied  n  measurable  median_measured  on_target  response")
    for r in CFG.APPLIED:
        sub = [x for x in rows if x["applied"] == r]
        ok = [x["measured"] for x in sub if x["measurable"]]
        med = np.median(ok) if ok else float("nan")
        on_t = sum(abs(v - C.T_BLUR) <= C.TOL for v in ok)
        resp = sum(v >= Mx.RESP_R for v in ok)
        print(f"{r:7.2f} {len(sub):2d} {len(ok):6d}      {med:10.2f}      {on_t:6d}   {resp:6d}")


if __name__ == "__main__":
    main()

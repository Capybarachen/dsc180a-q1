"""Experiment B: grounded self-attention + NA-RFM blur steering on Stable Diffusion 1.5 (my rewrite).

Idea. Generate the image once normally (the reference) and save every self-attention layer's queries Q and keys K.
Then generate it again with NA-RFM pushing toward blur, but inside each self-attention layer use the reference's
Q (and the reference's K next to the new K). Q and K decide WHERE things go (layout); V decides what they look
like. So the layout stays locked to the reference while the appearance can change. This is the grounded
self-attention of Bokeh Diffusion; Qingsong suggested combining it with NA-RFM.

This file is my rewrite of the pilot code (archive/gsteer). Check it reproduces the pilot first:
    python grounding.py smoke      # 1 scene: reference matches, grounded m=4 matches the pilot image
    python grounding.py run        # all scenes x settings in config.py (resumable), scored with the team's scorer

Reused, not rewritten: Stable Diffusion loading and the NA-RFM activation hook (Evelyn Zhang's common48.SD),
her learned blur direction and NA filters, and the team's scorer (metrics48). Paths are in config.py.
"""
import json
import sys
import time

import numpy as np
from PIL import Image

import config as CFG
from calibrate import eligible_cases

import torch
import torch.nn.functional as F
import common48 as C
import metrics48 as Mx
import prompts48 as PR
import run48 as RUN

LAYER = "mid"
W = C.W_HOOK
S_BASE = C.S_BASE
GAMMA0 = 1.0
OUT = CFG.OUT_DIR / "grounding"


class GroundedSelfAttention:
    """Replaces one self-attention layer of the UNet. Three modes, set in the shared dict `state`:
        "plain"   normal attention (nothing changed)
        "record"  normal attention, and also save this layer's Q and K into state["rec"][name]
        "ground"  grounded attention with the reference's Q, K from state["ref"][name]
    """

    def __init__(self, name, state):
        from diffusers.models.attention_processor import AttnProcessor2_0
        self.name, self.state, self.plain = name, state, AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *a, **kw):
        st = self.state
        if st["mode"] == "record":
            st["rec"][self.name] = (attn.to_q(hidden_states), attn.to_k(hidden_states))
        if st["mode"] != "ground":
            return self.plain(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *a, **kw)

        q_ref, k_ref = st["ref"][self.name]
        B, heads = hidden_states.shape[0], attn.heads

        if q_ref.shape[0] != B:
            raise ValueError(f"{self.name}: reference batch does not match")

        k_new = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)
        d = v.shape[-1] // heads

        def split_heads(x):
            return x.reshape(B, -1, heads, d).transpose(1, 2)

        q = split_heads(q_ref)
        k = torch.cat([split_heads(k_new), split_heads(k_ref)], dim=2)
        v = split_heads(v)
        values = torch.cat([v, v], dim=2)
        out = F.scaled_dot_product_attention(q, k, values)
        out = out.transpose(1, 2).reshape(B, -1, heads * d).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if attn.residual_connection:
            out = out + hidden_states
        st["applied"] += 1
        return out / attn.rescale_output_factor


def install(sd):
    """Put GroundedSelfAttention into every self-attention layer (names with '.attn1.'); keep cross-attention."""
    state = dict(mode="plain", rec={}, ref={}, applied=0)
    procs = {}
    for name, proc in sd.unet.attn_processors.items():
        procs[name] = GroundedSelfAttention(name, state) if ".attn1." in name else proc
    sd.unet.set_attn_processor(procs)
    return state


def ddim_step(sd, z, x0, k, t):
    """One DDIM step from the predicted clean latent x0 (same arithmetic as common48.SD.sample)."""
    a = sd.alpha_at(k)
    zf = z.float()
    eps = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    return sd.sched.step(eps, t, zf).prev_sample.to(sd.dt)


def predict_x0(sd, z, eps, k):
    """Predicted clean latent from a noise prediction: x0 = (z - sqrt(1 - a) eps) / sqrt(a)."""
    a = sd.alpha_at(k)
    return (z.float() - (1 - a) ** 0.5 * eps.float()) / a ** 0.5


@torch.no_grad()
def reference_pass(sd, state, prompt, seed):
    """Plain classifier-free guidance sampling. Returns (image, cache): cache[k] = {layer: (Q, K)} at step k,
    kept on the CPU (rows: [uncond, cond])."""
    emb = torch.cat([sd.embed([""]), sd.embed([prompt])])
    z = sd.init_latent(seed)
    cache = []
    for k, t in enumerate(sd.ts):
        state.update(mode="record", rec={})
        out = sd.eps(torch.cat([z, z]), t, emb)
        cache.append({name: (q.cpu(), key.cpu()) for name, (q, key) in state["rec"].items()})
        e_u, e_c = out[:1].float(), out[1:2].float()
        e = e_u + C.CFG * (e_c - e_u)
        z = ddim_step(sd, z, predict_x0(sd, z, e, k), k, t)
    state.update(mode="plain", rec={})
    return sd.to_uint8(z), cache


@torch.no_grad()
def steered_pass(sd, state, cache, prompt, seed, m, grounded, d, na):
    """m = strength multiple (s = S_BASE m, gamma = GAMMA0 m); steering and grounding at all 50 steps."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    hook = sd.hook(LAYER)
    hook.calls = hook.applied = 0
    s, gamma = S_BASE * m, GAMMA0 * m
    na_class, na_full = na
    state["applied"] = 0
    for k, t in enumerate(sd.ts):
        ref = {n: (q.to(sd.dev), kk.to(sd.dev)) for n, (q, kk) in cache[k].items()} if grounded else None
        try:
            state.update(mode="ground" if grounded else "plain", ref=ref or {})
            out = sd.eps(torch.cat([z, z]), t, emb)
            e_u, e_c = out[:1].float(), out[1:2].float()
            if grounded:
                state.update(ref={n: (q[1:2], kk[1:2]) for n, (q, kk) in ref.items()})
            hook.d, hook.w, hook.rows = d, W, (0, 1)
            try:
                e_h = sd.eps(z, t, cond).float()
            finally:
                hook.d, hook.rows = None, None
        finally:
            state.update(mode="plain", ref={})

        x0_cfg = predict_x0(sd, z, e_u + C.CFG * (e_c - e_u), k)
        x0_hook = predict_x0(sd, z, e_h, k)
        x0_cond = predict_x0(sd, z, e_c, k)

        x0 = x0_cfg + s * (x0_hook - x0_cond)
        if gamma != 0:
            a = sd.alpha_at(k)
            sigma = sd.sigma_at(k)
            xe = z.float() / a ** 0.5
            na_change = na_class.denoise(xe, sigma) - na_full.denoise(xe, sigma)
            x0 = x0 + gamma * na_change.view_as(x0)

        z = ddim_step(sd, z, x0, k, t)
    return sd.to_uint8(z), dict(attn_applied=state["applied"], hook_applied=hook.applied)


def scenes(split):
    """[(case_id, prompt, noun, seed)] for the scorable scenes of a split."""
    if split == "dev":
        allc = PR.cases("dev")
    elif split == "holdout":
        allc = [(f"h{i + 1:02d}", p + PR.SUFFIX, n, 301 + i) for i, (p, n) in enumerate(CFG.HOLDOUT)]
    else:
        raise ValueError(split)
    ok = set(eligible_cases(split))
    return [c for c in allc if c[0] in ok]


def load(ctx):
    sd = ctx.sd
    state = install(sd)
    d = ctx.dirs[LAYER].float().reshape(-1).to(sd.dev)
    return sd, state, d, ctx.na


def mean_abs_diff(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())


def cmd_smoke(ctx):
    """Check the rewrite against the pilot on one dev scene."""
    sd, state, d, na = load(ctx)
    cid, prompt, noun, seed = scenes("dev")[0]
    img_ref, cache = reference_pass(sd, state, prompt, seed)
    saved_ref = np.array(Image.open(CFG.P48_OUT / "refs" / "dev" / f"{cid}.png"))
    print(f"{cid}: reference vs saved reference, mean |diff| = {mean_abs_diff(img_ref, saved_ref):.3f} (want < 0.5)")
    t0 = time.time()
    img, info = steered_pass(sd, state, cache, prompt, seed, m=4, grounded=True, d=d, na=na)
    print(f"{cid}: grounded m=4 took {time.time() - t0:.0f}s, {info}")
    pilot = CFG.P48_OUT / "gsteer" / "images" / "gs_m4" / f"{cid}.png"
    if pilot.exists():
        print(f"{cid}: grounded m=4 vs pilot gs|m4, mean |diff| = {mean_abs_diff(img, np.array(Image.open(pilot))):.3f}"
              " (want < 0.5)")
    else:
        print("pilot image not found:", pilot)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(OUT / f"smoke_{cid}_gs_m4.png")


def done_keys(path):
    if not path.exists():
        return set()
    return {json.loads(line)["key"] for line in path.open() if line.strip()}


def cmd_run(ctx):
    assert CFG.STEER_SPLITS and CFG.STRENGTHS and CFG.GROUNDED, "fill in Experiment B settings in config.py"
    sd, state, d, na = load(ctx)
    rec_path = CFG.OUT_DIR / "grounding.jsonl"
    done = done_keys(rec_path)
    for split in CFG.STEER_SPLITS:
        for cid, prompt, noun, seed in scenes(split):
            todo = [(g, m) for g in CFG.GROUNDED for m in CFG.STRENGTHS if f"{split}|{cid}|g{int(g)}|m{m}" not in done]
            if not todo:
                continue
            _, cache = reference_pass(sd, state, prompt, seed)
            S = RUN.scorer(ctx, split, cid)
            for g, m in todo:
                key = f"{split}|{cid}|g{int(g)}|m{m}"
                t0 = time.time()
                img, info = steered_pass(sd, state, cache, prompt, seed, m, g, d, na)
                p = OUT / "images" / split / f"{cid}_g{int(g)}_m{m}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p)
                res = Mx.judge(S.score(img.astype(np.float64)), RUN.rules())
                row = dict(key=key, split=split, case=cid, grounded=g, m=m, wall_s=time.time() - t0, **info, **res)
                with rec_path.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                print(f"{key:22s} r={res['r']:.2f} scene={res['scene']:.3f} dE={res['de']:.2f} "
                      f"preserved={res['preserved']} on_target={res['on_target']}", flush=True)


if __name__ == "__main__":
    ctx = RUN.Ctx()
    dict(smoke=cmd_smoke, run=cmd_run)[sys.argv[1]](ctx)

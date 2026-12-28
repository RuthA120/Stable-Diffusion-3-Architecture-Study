"""
[Option A] Validation loss at fixed noise levels (SuperPOD, 1 GPU, ~20-40 min).

Question: did the shift-trained model learn the high-noise region (t near 1) better than the
control? Training losses can't answer that (the runs sampled different t's), so here every model
is scored on the SAME held-out images, the SAME noise and the SAME fixed t levels:

    x_t = (1 - t) * x0 + t * eps,  loss(t) = mean((v_pred - (eps - x0))^2)

Steps:
  1. encode : N held-out images from data/ft_512_val -> VAE latents + text embeddings (encoded the
              same way as in training: Gemma padding masked), one fixed noise sample per image.
              Cached to outputs/val_loss/cache.pt, so it only runs once.
  2. eval   : for each checkpoint, loss for every image at every t (no CFG dropout: full captions).
              Rows go to outputs/val_loss/losses.csv; finished models are skipped on rerun.
  3. analyze: mean loss per model and t with 95% bootstrap CIs, paired Wilcoxon tests per t
              (shifted vs control, control vs baseline, shifted vs baseline; Holm within each
              comparison's 8 t levels), summary.md and fig_val_loss.png.

Run from the repo root (src/ must hold the fine-tune code, as for training):
    python fine_tune_scripts/val_loss.py                 # all three steps
    python fine_tune_scripts/val_loss.py --n_images 32   # quick test first (~3 min)
    python fine_tune_scripts/val_loss.py --analyze_only  # redo tables/figure only
"""
import argparse
import csv
import glob
import io
import os
import random
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HOME", "./data/cache")

T_LEVELS = [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.95]
MODELS = {  # tag: (ckpt_dir, ckpt_file, params)
    "baseline": ("models/datav3_attempt5_8GPU_SoftFlash_RoPE2d_2AccSteps_40batchsize_stage2",
                 "model_ema_675000s.pkl", "model_params_675000s.json"),
    "control": ("final_ckpts/shift1.0", "model_ema_679000s.pkl", "model_params_679000s.json"),
    "shifted": ("final_ckpts/shift2.0", "model_ema_679000s.pkl", "model_params_679000s.json"),
}
FIELDS = ["model", "image_idx", "t", "loss"]


def build_model():
    from models.diff_model import diff_model
    return diff_model(inCh=16, class_dim=768, patch_size=2, dim=1216, hidden_scale=4.0, num_heads=19,
                      attn_type="softmax_flash", MLP_type="swiglu", num_blocks=19, device="gpu",
                      positional_encoding="RoPE2d", max_res_orig=256, max_res=512, update_max_res=True)


# ----------------------------------------------------------------------------- 1. encode
def encode(args, cache):
    import pyarrow.parquet as pq
    import torchvision.transforms.functional as TF
    from PIL import Image
    from helpers.VAE_T5_CLIP_inference import VAE_T5_CLIP_inference

    files = sorted(glob.glob(os.path.join(args.val_dir, "*.parquet")))
    assert files, f"no parquet files in {args.val_dir}"
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["image", "recaption", "recaption_short"]).to_pylist()
        rows += t
        if len(rows) >= args.n_images * 4:
            break
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[:args.n_images]
    print(f"encoding {len(rows)} validation images from {args.val_dir}", flush=True)

    enc = VAE_T5_CLIP_inference(torch.device("cuda"), mask_gemma_padding=True)  # match training
    gen = torch.Generator().manual_seed(args.seed)
    items = []
    for i, r in enumerate(rows):
        img = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        x = TF.to_tensor(Image.open(io.BytesIO(img)).convert("RGB")) * 2 - 1           # [-1, 1] like training
        cap = r["recaption"] if rng.random() < 0.5 else r["recaption_short"]             # training uses both 50/50
        with torch.inference_mode():
            x0 = enc.forward_VAE_and_sample(x[None].to("cuda", torch.bfloat16)).float().cpu()[0]
            hid, pooled = enc.text_to_embedding([cap.strip()])
        eps = torch.randn(x0.shape, generator=gen)
        items.append({"x0": x0.half(), "eps": eps.half(), "txt": hid[0].cpu(), "pooled": pooled[0].cpu(),
                      "caption": cap, "size": tuple(x.shape[1:])})
        if (i + 1) % 50 == 0:
            print(f"  encoded {i + 1}/{len(rows)}", flush=True)
    torch.save(items, cache)
    del enc
    torch.cuda.empty_cache()
    return items


# ----------------------------------------------------------------------------- 2. eval
def evaluate(args, items, out_csv):
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {r["model"] for r in csv.DictReader(f)}
    new = not os.path.exists(out_csv)
    f = open(out_csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    t_vec = torch.tensor(T_LEVELS, device="cuda")
    for tag in args.models:
        if tag in done:
            print(f"[{tag}] already in {out_csv}, skipped", flush=True)
            continue
        d, ck, pa = MODELS[tag]
        t0 = time.time()
        model = build_model()
        model.loadModel(d, ck, pa)
        model = model.cuda().eval()
        model.device = model.c_proj.weight.device
        no_null = torch.zeros(len(T_LEVELS), dtype=torch.bool, device="cuda")
        rows = []
        for i, it in enumerate(items):
            x0 = it["x0"].float().cuda()[None]
            eps = it["eps"].float().cuda()[None]
            x_t = (1 - t_vec[:, None, None, None]) * x0 + t_vec[:, None, None, None] * eps   # 8 t's at once
            txt = it["txt"].cuda()[None].expand(len(T_LEVELS), -1, -1)
            pooled = it["pooled"].cuda()[None].expand(len(T_LEVELS), -1)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = model(x_t, t_vec, txt, pooled, no_null, no_null, no_null)
            if isinstance(v, tuple):
                v = v[0]
            loss = ((v.float() - (eps - x0)) ** 2).flatten(1).mean(1).cpu().tolist()
            rows += [{"model": tag, "image_idx": i, "t": t, "loss": l} for t, l in zip(T_LEVELS, loss)]
        assert all(np.isfinite(r["loss"]) for r in rows), f"non-finite loss for {tag}"
        w.writerows(rows)
        f.flush()
        print(f"[{tag}] {len(items)} images x {len(T_LEVELS)} t in {time.time() - t0:.0f}s  "
              f"mean loss {np.mean([r['loss'] for r in rows]):.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    f.close()


# ----------------------------------------------------------------------------- 3. analyze
def analyze(out_dir):
    import pandas as pd
    from scipy.stats import wilcoxon

    df = pd.read_csv(os.path.join(out_dir, "losses.csv"))
    wide = df.pivot_table(index=["image_idx", "t"], columns="model", values="loss")
    rng = np.random.default_rng(0)

    def ci(v):
        m = v[rng.integers(0, len(v), (10_000, len(v)))].mean(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    def holm(p):
        p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
        for k, i in enumerate(o):
            run = max(run, (len(p) - k) * p[i]); adj[i] = min(1, run)
        return adj

    lines = ["# Validation loss at fixed t (auto-generated by val_loss.py)\n",
             f"{df.image_idx.nunique()} held-out images, one fixed noise sample each, same for every model.\n",
             "## Mean loss per t\n", "| t | " + " | ".join(wide.columns) + " |", "|---" * (len(wide.columns) + 1) + "|"]
    for t in T_LEVELS:
        sub = wide.xs(t, level="t")
        lines.append(f"| {t:.2f} | " + " | ".join(f"{sub[m].mean():.4f}" for m in wide.columns) + " |")

    pairs = [(a, b) for a, b in [("shifted", "control"), ("control", "baseline"), ("shifted", "baseline")]
             if a in wide.columns and b in wide.columns]
    comp = []
    for a, b in pairs:
        ps, recs = [], []
        for t in T_LEVELS:
            sub = wide.xs(t, level="t")
            d = (sub[a] - sub[b]).to_numpy()
            rel = d / sub[b].to_numpy() * 100
            lo, hi = ci(rel)
            p = float(wilcoxon(d).pvalue)
            ps.append(p)
            recs.append({"comparison": f"{a} vs {b}", "t": t, "mean_A": sub[a].mean(), "mean_B": sub[b].mean(),
                         "rel_diff_pct": rel.mean(), "ci_low_pct": lo, "ci_high_pct": hi,
                         "A_lower_share": float((d < 0).mean()), "p": p})
        for r, ph in zip(recs, holm(ps)):
            r["p_holm"] = ph
        comp += recs
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, "comparisons.csv"), index=False)
    lines += ["\n## Paired comparisons (negative % = A has LOWER loss = better)\n",
              "| Comparison | t | Diff % [95% CI] | Images where A lower | p (Holm over 8 t) |", "|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        p = "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
        lines.append(f"| {r.comparison} | {r.t:.2f} | {r.rel_diff_pct:+.2f}% [{r.ci_low_pct:+.2f}, {r.ci_high_pct:+.2f}] "
                     f"| {r.A_lower_share:.0%} | {p} |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"baseline": "#257de0", "control": "#f47230", "shifted": "#00b894"}
    ccol = {"shifted vs control": "#00b894", "control vs baseline": "#f47230", "shifted vs baseline": "#6a4ce2"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.set_xlabel("Noise level t", color="#666666")
    for m in wide.columns:
        a1.plot(T_LEVELS, [wide.xs(t, level="t")[m].mean() for t in T_LEVELS], marker="o", lw=2,
                color=color.get(m, "#666666"), label=m)
    a1.set_title("Validation loss by noise level", loc="left", fontsize=10); a1.legend(frameon=False, fontsize=9)
    a2.axhline(0, color="#999999", lw=1)
    for name, g in comp.groupby("comparison"):
        a2.errorbar(g.t, g.rel_diff_pct, yerr=[g.rel_diff_pct - g.ci_low_pct, g.ci_high_pct - g.rel_diff_pct],
                    marker="o", lw=2, color=ccol.get(name, "#666666"), label=name, capsize=0)
    a2.set_title("Loss difference A vs B (%; below 0 = A better)", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=9)
    fig.text(0.01, -0.03, "Right: mean relative difference per image with 95% bootstrap CI.", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_val_loss.png"), dpi=200, bbox_inches="tight")
    print(f"\nwrote summary.md, comparisons.csv, fig_val_loss.png in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_dir", default="data/ft_512_val")
    ap.add_argument("--n_images", type=int, default=500)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out_dir", default="outputs/val_loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analyze_only", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir if args.n_images == 500 else f"{args.out_dir}_n{args.n_images}"
    os.makedirs(out_dir, exist_ok=True)
    if not args.analyze_only:
        assert torch.cuda.is_available(), "No GPU visible. Run inside an sbatch/srun job with -G1."
        for tag in args.models:
            d, ck, pa = MODELS[tag]
            for p in (os.path.join(d, ck), os.path.join(d, pa)):
                assert os.path.isfile(p), f"missing {p}"
        cache = os.path.join(out_dir, "cache.pt")
        items = torch.load(cache, weights_only=False) if os.path.exists(cache) else encode(args, cache)
        evaluate(args, items, os.path.join(out_dir, "losses.csv"))
    analyze(out_dir)


if __name__ == "__main__":
    main()

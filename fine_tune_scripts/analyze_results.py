"""
[Option A] Statistical analysis of the LLM-judge scores for the report.

Design: 3 models (baseline 675k, control = fine-tuned without shift, shifted = fine-tuned with
alpha=2) x 2 sampling shifts (alpha 1, 2) x 40 prompts x 2 seeds. Every cell uses the same prompts
and seeds, so all comparisons are PAIRED.

Unit of analysis = the prompt (n = 40). The two seeds of one prompt are not independent, so the
main tests average the seeds within each prompt first. Image-level (n = 80) results are also given.

Tests
  1. Scores (adherence, appeal: 1-10; hallucination count; image brightness):
       Wilcoxon signed-rank on per-prompt mean differences, 95% bootstrap CI of the mean
       difference (resampling prompts), matched-pairs rank-biserial effect size.
  2. Pass/fail outcomes (adherent = adherence >= 7, appealing = appeal >= 7,
       clean = no hallucinations, dark = mean brightness < 50/255):
       exact McNemar test on the discordant image pairs, with a prompt-bootstrap CI of the
       difference in rates (the CI accounts for seeds sharing a prompt; McNemar itself does not).
  3. Interaction: does training with the shift change how much the model gains from sampling
       with alpha=2?  Per prompt: (shifted a2 - shifted a1) - (control a2 - control a1).
  Holm correction within the PRIMARY family (shifted vs control at a=1, at a=2, interaction,
  for the 3 judge metrics). Secondary comparisons get their own Holm family.

Run from the repo root:
    python fine_tune_scripts/analyze_results.py            (writes fine_tune_scripts/eval/analysis/)
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest, spearmanr, wilcoxon

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL = os.path.join(REPO, "fine_tune_scripts", "eval")

MODELS = ["baseline", "control", "shifted"]
LABEL = {"baseline": "Baseline (675k)", "control": "Control (no training shift)",
         "shifted": "Shifted (training α=2)"}
COLOR = {"baseline": "#257de0", "control": "#f47230", "shifted": "#00b894"}  # validated slots 1-3
SCORES = {"adherence": "Prompt adherence (1-10)", "appeal": "Visual appeal (1-10)",
          "hallucination_count": "Hallucinations per image", "brightness": "Mean brightness (0-255)"}
LOWER_BETTER = {"hallucination_count"}
BINARY = {"adherent": ("adherence", lambda x: x >= 7, "Adherent (adherence ≥ 7)"),
          "appealing": ("appeal", lambda x: x >= 7, "Appealing (appeal ≥ 7)"),
          "clean": ("hallucination_count", lambda x: x == 0, "No hallucinations"),
          "dark": ("brightness", lambda x: x < 50, "Very dark (brightness < 50)")}
BIN_LOWER_BETTER = {"dark"}
JUDGE_METRICS = ["adherence", "appeal", "hallucination_count"]
RNG = np.random.default_rng(0)
N_BOOT = 10_000


# ----------------------------------------------------------------------------- data
def load(seeds):
    df = pd.read_csv(os.path.join(EVAL, "judge_scores.csv"))
    df = df[df.status == "OK"].drop_duplicates(["folder", "file"], keep="last")
    df = df[df.seed_index.isin(seeds)].copy()
    for c in ["adherence", "appeal", "hallucination_count", "time_shift", "prompt_id", "seed_index"]:
        df[c] = pd.to_numeric(df[c])
    df["brightness"] = [np.asarray(Image.open(os.path.join(EVAL, f, n)).convert("L"), dtype=np.float32).mean()
                        for f, n in zip(df.folder, df.file)]
    for b, (src, fn, _) in BINARY.items():
        df[b] = fn(df[src]).astype(int)
    counts = df.groupby(["run_tag", "time_shift"]).size()
    assert counts.nunique() == 1, f"cells have different sizes:\n{counts}"
    return df


def cell(df, model, alpha):
    return df[(df.run_tag == model) & (df.time_shift == alpha)].set_index(["prompt_id", "seed_index"]).sort_index()


# ----------------------------------------------------------------------------- stats helpers
def boot_ci(per_prompt):
    """95% percentile CI of the mean, resampling prompts."""
    v = np.asarray(per_prompt, dtype=float)
    idx = RNG.integers(0, len(v), size=(N_BOOT, len(v)))
    m = v[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="wilcox").pvalue)


def rank_biserial(d):
    """Matched-pairs rank-biserial r in [-1, 1]: (sum of positive ranks - negative ranks) / total."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def score_test(diff_img, metric):
    """diff_img: Series indexed by (prompt_id, seed_index), A - B."""
    per_prompt = diff_img.groupby(level="prompt_id").mean()
    lo, hi = boot_ci(per_prompt)
    better = -1 if metric in LOWER_BETTER else 1
    return {"mean_diff": per_prompt.mean(), "ci_low": lo, "ci_high": hi,
            "rank_biserial": rank_biserial(per_prompt),
            "A_better_prompts": int((np.sign(per_prompt) == better).sum()),
            "B_better_prompts": int((np.sign(per_prompt) == -better).sum()),
            "tied_prompts": int((per_prompt == 0).sum()),
            "p_prompt": wilcoxon_p(per_prompt), "p_image": wilcoxon_p(diff_img)}


def mcnemar(a, b, name):
    """a, b: 0/1 Series aligned on (prompt_id, seed_index). Exact McNemar + prompt-bootstrap CI."""
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
    per_prompt = (a - b).groupby(level="prompt_id").mean()
    lo, hi = boot_ci(per_prompt)
    return {"rate_A": a.mean(), "rate_B": b.mean(), "diff": a.mean() - b.mean(), "ci_low": lo, "ci_high": hi,
            "only_A": only_a, "only_B": only_b, "both": int(((a == 1) & (b == 1)).sum()),
            "neither": int(((a == 0) & (b == 0)).sum()), "p_mcnemar": float(p)}


# ----------------------------------------------------------------------------- comparisons
def comparisons():
    prim = [("shifted", 1.0, "control", 1.0, "Shifted vs Control @ α=1"),
            ("shifted", 2.0, "control", 2.0, "Shifted vs Control @ α=2")]
    sec = [(m, 2.0, m, 1.0, f"{m.capitalize()}: α=2 vs α=1") for m in MODELS]
    sec += [("control", a, "baseline", a, f"Control vs Baseline @ α={a:g}") for a in (1.0, 2.0)]
    sec += [("shifted", a, "baseline", a, f"Shifted vs Baseline @ α={a:g}") for a in (1.0, 2.0)]
    return prim, sec


def run(df):
    prim, sec = comparisons()
    score_rows, bin_rows = [], []
    for family, comps in (("primary", prim), ("secondary", sec)):
        for (ma, aa, mb, ab, label) in comps:
            A, B = cell(df, ma, aa), cell(df, mb, ab)
            for m in SCORES:
                score_rows.append({"family": family if m in JUDGE_METRICS else "objective",
                                   "comparison": label, "metric": m, "mean_A": A[m].mean(), "mean_B": B[m].mean(),
                                   **score_test(A[m] - B[m], m)})
            for b in BINARY:
                bin_rows.append({"comparison": label, "family": family, "outcome": b, **mcnemar(A[b], B[b], b)})
    # interaction (difference in differences), primary family
    for m in SCORES:
        s1, s2, c1, c2 = (cell(df, "shifted", 1.0)[m], cell(df, "shifted", 2.0)[m],
                          cell(df, "control", 1.0)[m], cell(df, "control", 2.0)[m])
        did = (s2 - s1) - (c2 - c1)
        score_rows.append({"family": "primary" if m in JUDGE_METRICS else "objective",
                           "comparison": "Interaction: (Shifted α-gain) - (Control α-gain)",
                           "metric": m, "mean_A": (s2 - s1).mean(), "mean_B": (c2 - c1).mean(),
                           **score_test(did, m)})
    scores = pd.DataFrame(score_rows)
    bins = pd.DataFrame(bin_rows)
    scores["p_holm"] = np.nan
    for fam in ("primary", "secondary"):
        mask = scores.family == fam
        scores.loc[mask, "p_holm"] = holm(scores.loc[mask, "p_prompt"])
    bins["p_holm"] = np.nan
    for fam in ("primary", "secondary"):
        mask = (bins.family == fam) & (bins.outcome != "dark")
        bins.loc[mask, "p_holm"] = holm(bins.loc[mask, "p_mcnemar"])
    return scores, bins


def cell_table(df):
    rows = []
    for m in MODELS:
        for a in (1.0, 2.0):
            C = cell(df, m, a)
            pp = C.groupby(level="prompt_id")
            r = {"model": m, "alpha": a, "n_images": len(C)}
            for k in SCORES:
                lo, hi = boot_ci(pp[k].mean())
                r[k] = C[k].mean()
                r[f"{k}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
            for b in BINARY:
                r[f"{b}_rate"] = C[b].mean()
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b3b3b3")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_interaction(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    dodge = {"baseline": -0.04, "control": 0.0, "shifted": 0.04}
    for ax, (k, title) in zip(axes, SCORES.items()):
        style(ax)
        for m in MODELS:
            xs, ys, los, his = [], [], [], []
            for a in (1.0, 2.0):
                pp = cell(df, m, a).groupby(level="prompt_id")[k].mean()
                lo, hi = boot_ci(pp)
                xs.append(a + dodge[m]); ys.append(pp.mean()); los.append(pp.mean() - lo); his.append(hi - pp.mean())
            ax.errorbar(xs, ys, yerr=[los, his], color=COLOR[m], linewidth=2, marker="o", markersize=7,
                        markeredgecolor="white", markeredgewidth=1.5, capsize=0, elinewidth=1.5, label=LABEL[m])
        ax.set_xticks([1, 2], ["α = 1", "α = 2"])
        ax.set_xlim(0.8, 2.2)
        ax.set_title(title + (" (lower = better)" if k in LOWER_BETTER else ""), fontsize=10, color="#191919", loc="left")
        ax.set_xlabel("Sampling shift", fontsize=9, color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "Points: mean over 40 prompts (2 seeds each). Bars: 95% bootstrap CI over prompts. "
             "Brightness is measured from the pixels, not judged.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_forest(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comps = list(dict.fromkeys(scores.comparison))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(comps) + 1.4), sharey=True)
    for ax, k in zip(axes, JUDGE_METRICS):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        sub = scores[scores.metric == k].set_index("comparison").loc[comps]
        y = np.arange(len(comps))[::-1]
        sig = sub.p_holm < 0.05
        ax.axvline(0, color="#999999", linewidth=1)
        ax.hlines(y, sub.ci_low, sub.ci_high, color="#257de0", linewidth=2)
        ax.scatter(sub.mean_diff[~sig], y[~sig], s=40, color="white", edgecolor="#257de0", linewidth=2, zorder=3)
        ax.scatter(sub.mean_diff[sig], y[sig], s=70, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(SCORES[k] + ("\n(negative = A better)" if k in LOWER_BETTER else "\n(positive = A better)"),
                     fontsize=10, color="#191919", loc="left")
        ax.set_xlabel("Mean difference A − B (per prompt)", fontsize=9, color="#666666")
    axes[0].set_yticks(np.arange(len(comps))[::-1], comps, fontsize=9)
    fig.text(0.01, -0.03, "Lines: 95% bootstrap CI over 40 prompts. Filled dot: Holm-adjusted Wilcoxon p < 0.05 "
             "within its family; hollow: not significant.", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_markdown(df, cells, scores, bins, path):
    L = ["# Results (auto-generated by analyze_results.py)\n",
         f"Judge: {', '.join(df.judge_model.unique())}. {len(df)} images: 3 models x 2 sampling shifts x "
         f"{df.prompt_id.nunique()} prompts x {df.seed_index.nunique()} seeds.\n",
         "## Cell means (95% bootstrap CI over prompts)\n",
         "| Model | α | Adherence | Appeal | Hallucinations | Brightness | Adherent | Appealing | Clean | Very dark |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in cells.iterrows():
        L.append(f"| {r.model} | {r.alpha:g} | {r.adherence:.2f} {r.adherence_ci} | {r.appeal:.2f} {r.appeal_ci} | "
                 f"{r.hallucination_count:.2f} {r.hallucination_count_ci} | {r.brightness:.1f} | {r.adherent_rate:.0%} | "
                 f"{r.appealing_rate:.0%} | {r.clean_rate:.0%} | {r.dark_rate:.0%} |")
    L += ["\n## Paired score tests (A − B; unit = prompt, n = 40)\n",
          "| Family | Comparison | Metric | Mean A | Mean B | Diff [95% CI] | r_rb | Prompts A/B/tie | p | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in scores.iterrows():
        holm_s = "" if np.isnan(r.p_holm) else fmt_p(r.p_holm)
        L.append(f"| {r.family} | {r.comparison} | {r.metric} | {r.mean_A:.2f} | {r.mean_B:.2f} | "
                 f"{r.mean_diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] | {r.rank_biserial:+.2f} | "
                 f"{r.A_better_prompts}/{r.B_better_prompts}/{r.tied_prompts} | {fmt_p(r.p_prompt)} | {holm_s} |")
    L += ["\n## McNemar tests on pass/fail outcomes (unit = image, n = 80 pairs)\n",
          "| Family | Comparison | Outcome | Rate A | Rate B | Diff [95% CI] | Only A | Only B | p (exact) | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in bins.iterrows():
        holm_s = "" if np.isnan(r.p_holm) else fmt_p(r.p_holm)
        L.append(f"| {r.family} | {r.comparison} | {r.outcome} | {r.rate_A:.0%} | {r.rate_B:.0%} | "
                 f"{r['diff']:+.0%} [{r.ci_low:+.0%}, {r.ci_high:+.0%}] | {r.only_A} | {r.only_B} | "
                 f"{fmt_p(r.p_mcnemar)} | {holm_s} |")
    rho_a, p_a = spearmanr(df.brightness, df.appeal)
    rho_h, p_h = spearmanr(df.adherence, df.appeal)
    L += ["\n## Judge sanity checks\n",
          f"- Spearman(brightness, appeal) = {rho_a:.2f} (p = {fmt_p(p_a)}): how strongly the judge's appeal "
          "score tracks exposure.",
          f"- Spearman(adherence, appeal) = {rho_h:.2f} (p = {fmt_p(p_h)}): high values mean the two scores are "
          "not fully independent.",
          "- Seed-to-seed agreement (same prompt, same cell): " + ", ".join(
              f"{k} r = {seed_corr(df, k):.2f}" for k in JUDGE_METRICS)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def seed_corr(df, k):
    w = df.pivot_table(index=["run_tag", "time_shift", "prompt_id"], columns="seed_index", values=k)
    return spearmanr(w.iloc[:, 0], w.iloc[:, 1]).statistic if w.shape[1] >= 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()
    out = os.path.join(EVAL, "analysis")
    os.makedirs(out, exist_ok=True)
    df = load(args.seeds)
    cells = cell_table(df)
    scores, bins = run(df)
    cells.to_csv(os.path.join(out, "cell_means.csv"), index=False)
    scores.to_csv(os.path.join(out, "paired_score_tests.csv"), index=False)
    bins.to_csv(os.path.join(out, "mcnemar_tests.csv"), index=False)
    write_markdown(df, cells, scores, bins, os.path.join(out, "results.md"))
    fig_interaction(df, os.path.join(out, "fig_interaction.png"))
    fig_forest(scores[scores.family != "objective"], os.path.join(out, "fig_paired_differences.png"))
    print(f"wrote {out}/: results.md, cell_means.csv, paired_score_tests.csv, mcnemar_tests.csv, "
          f"fig_interaction.png, fig_paired_differences.png")


if __name__ == "__main__":
    main()

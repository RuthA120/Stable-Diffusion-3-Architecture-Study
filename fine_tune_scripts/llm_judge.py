"""
LLM-as-a-judge for the evaluation images (Gemini).

Two steps:

  1. score    - send every image + its prompt to Gemini, one call per image, and save
                adherence (1-10), visual appeal (1-10) and a hallucination count to
                <eval_dir>/judge_scores.csv. The judge never sees which model made the image.
                Images already scored are skipped, so you can stop and rerun at any time.

  2. analyze  - per-folder means, the training-shift x sampling-shift table, and paired
                comparisons (same prompt + same seed) with Wilcoxon signed-rank tests.
                Writes <eval_dir>/judge_summary.csv and judge_comparisons.csv.

Run from the repo root (on the Mac; no GPU needed):
    python fine_tune_scripts/llm_judge.py score --limit 4          # quick test, 4 images
    python fine_tune_scripts/llm_judge.py score                    # everything (all 4 seeds)
    python fine_tune_scripts/llm_judge.py score --seeds 0 1        # only seeds 0 and 1
    python fine_tune_scripts/llm_judge.py analyze

API key: GEMINI_API_KEY in the environment, or the "gemini-token" entry in the repo's .env.
"""
import argparse
import csv
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_EVAL = os.path.join(REPO, "fine_tune_scripts", "eval")

SCORE_FIELDS = ["folder", "run_tag", "time_shift", "prompt_id", "seed_index", "seed", "file", "prompt",
                "judge_model", "adherence", "appeal", "hallucination_count", "hallucinations",
                "missing_elements", "comment", "status"]

JUDGE_INSTRUCTIONS = """You are a strict, consistent evaluator of AI-generated images.
You will see one 512x512 image and the text prompt it was generated from. Judge only what is
visible. Do not reward or punish an art style unless the prompt asks for one.

Score on these criteria:

1. adherence (integer 1-10): how completely and correctly the image shows what the prompt asks for:
   every requested subject, count, attribute (color, material, clothing), action, relationship
   and setting, and any requested text spelled correctly.
   10 = everything present and correct; 7 = main subject right, minor details missing or wrong;
   4 = main subject present but important parts missing or wrong; 1 = unrelated to the prompt.

2. appeal (integer 1-10): visual quality regardless of the prompt: composition, lighting and
   exposure, color, sharpness, coherent shapes and anatomy, absence of artifacts and noise.
   10 = professional quality; 7 = good with small flaws; 4 = clearly flawed (e.g. very dark,
   blurry, distorted); 1 = unusable.

3. hallucinations: list each visible error that the prompt did not ask for: malformed or extra
   body parts, fused or duplicated objects, garbled or misspelled text, objects or attributes that
   contradict the prompt. Do NOT list harmless, plausible background details. Give
   hallucination_count = the length of that list.

4. missing_elements: list what the prompt asked for that is absent.

5. comment: one short sentence explaining the scores.
"""


# ----------------------------------------------------------------------------- helpers
def api_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        from dotenv import dotenv_values
        key = dotenv_values(os.path.join(REPO, ".env")).get("gemini-token")
    if not key:
        raise SystemExit("No Gemini key: set GEMINI_API_KEY or add gemini-token=... to .env")
    return key


def find_folders(eval_dir, names):
    folders = names or sorted(d for d in os.listdir(eval_dir)
                              if os.path.isfile(os.path.join(eval_dir, d, "results.csv")))
    if not folders:
        raise SystemExit(f"No folders with results.csv in {eval_dir}")
    return folders


def load_jobs(eval_dir, folders, seeds):
    jobs = []
    for folder in folders:
        with open(os.path.join(eval_dir, folder, "results.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["status"] != "OK" or int(r["seed_index"]) not in seeds:
                    continue
                if not os.path.isfile(os.path.join(eval_dir, folder, r["file"])):
                    continue
                jobs.append({"folder": folder, "run_tag": r["run_tag"], "time_shift": r["time_shift"],
                             "prompt_id": r["prompt_id"], "seed_index": r["seed_index"], "seed": r["seed"],
                             "file": r["file"], "prompt": r["prompt"]})
    return jobs


# ----------------------------------------------------------------------------- score
def cmd_score(args):
    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field

    class Verdict(BaseModel):
        adherence: int = Field(ge=1, le=10)
        appeal: int = Field(ge=1, le=10)
        hallucinations: list[str]
        hallucination_count: int = Field(ge=0)
        missing_elements: list[str]
        comment: str

    logging.getLogger("google_genai.types").setLevel(logging.ERROR)  # harmless "thought_signature" warning
    client = genai.Client(api_key=api_key())
    config = types.GenerateContentConfig(
        system_instruction=JUDGE_INSTRUCTIONS,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=Verdict,
    )

    out_path = os.path.join(args.eval_dir, args.out)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {(r["folder"], r["file"]) for r in csv.DictReader(f) if r["status"] == "OK"}

    folders = find_folders(args.eval_dir, args.folders)
    jobs = [j for j in load_jobs(args.eval_dir, folders, set(args.seeds)) if (j["folder"], j["file"]) not in done]
    random.Random(0).shuffle(jobs)          # mix folders so drift or rate limits don't hit one model
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(done)} already scored, {len(jobs)} to score | folders {folders} | seeds {args.seeds} | "
          f"model {args.model} | {args.workers} workers", flush=True)
    if not jobs:
        return

    lock = threading.Lock()
    new_file = not os.path.exists(out_path)
    f = open(out_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
    if new_file:
        writer.writeheader()

    def judge(job):
        with open(os.path.join(args.eval_dir, job["folder"], job["file"]), "rb") as img:
            data = img.read()
        contents = [types.Part.from_bytes(data=data, mime_type="image/png"), f'Prompt: "{job["prompt"]}"']
        for attempt in range(6):
            try:
                resp = client.models.generate_content(model=args.model, contents=contents, config=config)
                v = resp.parsed
                if v is None:  # e.g. Gemma adds ``` around or after the JSON: keep only the {...} part
                    text = resp.text or ""
                    v = Verdict.model_validate_json(text[text.find("{"): text.rfind("}") + 1])
                return {**job, "judge_model": args.model, "adherence": v.adherence, "appeal": v.appeal,
                        "hallucination_count": len(v.hallucinations),   # count the list itself, not the claim
                        "hallucinations": " | ".join(v.hallucinations),
                        "missing_elements": " | ".join(v.missing_elements),
                        "comment": v.comment, "status": "OK"}
            except Exception as exc:          # rate limits, timeouts, bad JSON: back off and retry
                err = f"{type(exc).__name__}: {str(exc)[:200]}"
                code = getattr(exc, "code", None)
                if code in (400, 401, 403, 404):  # bad model name / key: retrying will not help
                    break
                time.sleep(min(60, 2 ** attempt + random.random()))
        return {**job, "judge_model": args.model, "status": err}

    n_ok = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(judge, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                writer.writerow(row)
                f.flush()
            n_ok += row["status"] == "OK"
            if row["status"] != "OK" or i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {row['folder']}/{row['file']}: "
                      f"{'adh %s app %s hal %s' % (row['adherence'], row['appeal'], row['hallucination_count']) if row['status'] == 'OK' else row['status']}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
    f.close()
    print(f"done: {n_ok}/{len(jobs)} OK -> {out_path}" +
          ("" if n_ok == len(jobs) else "  (rerun the same command to retry the failures)"))


# ----------------------------------------------------------------------------- analyze
def cmd_analyze(args):
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    df = pd.read_csv(os.path.join(args.eval_dir, args.out))
    df = df[df["status"] == "OK"].drop_duplicates(["folder", "file"], keep="last")
    df = df[df["seed_index"].isin(args.seeds)]
    metrics = ["adherence", "appeal", "hallucination_count"]
    for m in metrics:
        df[m] = pd.to_numeric(df[m])

    # --- per-folder means
    g = df.groupby(["run_tag", "time_shift"])
    summary = g[metrics].agg(["mean", "sem"]).round(3)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "n_images", g.size())
    summary.to_csv(os.path.join(args.eval_dir, "judge_summary.csv"))
    print(f"\n=== Mean +- standard error per model and sampling shift (seeds {args.seeds}) ===")
    print(summary.to_string())

    for m in metrics:
        print(f"\n--- {m}: rows = model (training), columns = sampling shift alpha ---")
        print(df.pivot_table(index="run_tag", columns="time_shift", values=m, aggfunc="mean").round(2).to_string())

    # --- paired comparisons on the same prompt + seed
    cells = sorted({(t, s) for t, s in zip(df["run_tag"], df["time_shift"])})
    tags = sorted({t for t, _ in cells})
    shifts = sorted({s for _, s in cells})
    pairs = []
    for t in tags:                                             # sampling shift effect within a model
        for s in shifts[1:]:
            pairs.append(((t, s), (t, shifts[0]), f"{t}: sample a={s} vs a={shifts[0]}"))
    order = [x for x in ("shifted", "control", "baseline") if x in tags] + [x for x in tags
                                                                           if x not in ("shifted", "control", "baseline")]
    for i, a in enumerate(order):                              # model effect at a fixed sampling shift
        for b in order[i + 1:]:
            for s in shifts:
                pairs.append(((a, s), (b, s), f"{a} vs {b} @ a={s}"))

    key = ["prompt_id", "seed_index"]
    rows = []
    for (a, b, label) in pairs:
        A = df[(df.run_tag == a[0]) & (df.time_shift == a[1])].set_index(key)
        B = df[(df.run_tag == b[0]) & (df.time_shift == b[1])].set_index(key)
        common = A.index.intersection(B.index)
        if len(common) == 0:
            continue
        for m in metrics:
            d = (A.loc[common, m] - B.loc[common, m])
            # main test: average the seeds within each prompt first -> 40 independent pairs
            dp = d.groupby(level="prompt_id").mean()
            p_prompt = wilcoxon(dp).pvalue if (dp != 0).any() else 1.0
            p_image = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            rows.append({"comparison": label, "metric": m, "n_images": len(d), "n_prompts": len(dp),
                         "mean_A": round(A.loc[common, m].mean(), 3), "mean_B": round(B.loc[common, m].mean(), 3),
                         "mean_diff": round(d.mean(), 3),
                         "A_better": int((d < 0).sum() if m == "hallucination_count" else (d > 0).sum()),
                         "ties": int((d == 0).sum()),
                         "B_better": int((d > 0).sum() if m == "hallucination_count" else (d < 0).sum()),
                         "p_prompt_level": round(float(p_prompt), 4), "p_image_level": round(float(p_image), 4)})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.eval_dir, "judge_comparisons.csv"), index=False)
    print("\n=== Paired comparisons (A minus B; for hallucination_count lower is better) ===")
    print("p_prompt_level: Wilcoxon over per-prompt means (use this one; seeds of one prompt are not independent)")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(comp.to_string(index=False))
    print(f"\nwrote judge_summary.csv and judge_comparisons.csv in {args.eval_dir}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--eval_dir", default=DEFAULT_EVAL)
        p.add_argument("--out", default="judge_scores.csv")
        p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
        if name == "score":
            p.add_argument("--folders", nargs="+", default=None, help="default: every folder with a results.csv")
            p.add_argument("--model", default="gemini-3.5-flash", help="keep the same model for every folder")
            p.add_argument("--workers", type=int, default=4, help="parallel requests; lower it if you hit rate limits")
            p.add_argument("--limit", type=int, default=None, help="score only N images (test run)")
    args = ap.parse_args()
    cmd_score(args) if args.cmd == "score" else cmd_analyze(args)


if __name__ == "__main__":
    main()

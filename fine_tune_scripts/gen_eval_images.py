"""
[Option A] Generate the evaluation images on a SuperPOD GPU (script version of
SD3_Prompt_Batch.ipynb, so it can run under sbatch without a notebook).

One call = one checkpoint. The model and text encoders are loaded once, then every
prompt in prompts.txt is generated for every sampling shift and every seed:

    outputs/eval/<tag>_shift<alpha>/prompt_0001_s0.png ... prompt_0040_s3.png
    outputs/eval/<tag>_shift<alpha>/results.csv          (one row per image)

Same settings as the baseline notebook: euler, 30 steps, CFG 6.0, 512x512,
seed = 42 + prompt_id - 1 + 1000 * seed_index (seed_index 0 = the original baseline seed).

Run from the repo root (src/ must hold the fine-tune code, which has time_shift):
    python fine_tune_scripts/gen_eval_images.py --tag baseline \
        --ckpt_dir models/datav3_attempt5_8GPU_SoftFlash_RoPE2d_2AccSteps_40batchsize_stage2 \
        --ckpt_file model_ema_675000s.pkl --params model_params_675000s.json
    python fine_tune_scripts/gen_eval_images.py --tag control \
        --ckpt_dir final_ckpts/shift1.0 --ckpt_file model_ema_679000s.pkl --params model_params_679000s.json

Already-saved images are skipped, so a job that stops early can simply be run again.
"""
import argparse
import csv
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))   # same import style as train.py / the notebook
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HOME", "./data/cache")

from PIL import Image                              # noqa: E402
from models.diff_model import diff_model           # noqa: E402

FIELDS = ["run_tag", "time_shift", "checkpoint", "prompt_id", "prompt", "seed_index", "seed",
          "sampler", "steps", "guidance", "width", "height", "status", "seconds", "file"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="model name used in folder names: baseline, control, shifted, ...")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ckpt_file", required=True, help="e.g. model_ema_679000s.pkl (EMA) or model_679000s.pkl (raw)")
    ap.add_argument("--params", required=True, help="e.g. model_params_679000s.json")
    ap.add_argument("--shifts", type=float, nargs="+", default=[1.0, 2.0], help="sampling shifts (alpha)")
    ap.add_argument("--n_seeds", type=int, default=4)
    ap.add_argument("--prompts", default="prompts.txt")
    ap.add_argument("--max_prompts", type=int, default=None, help="small test run, e.g. 2")
    ap.add_argument("--out_root", default="outputs/eval")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask_gemma_padding", action="store_true",
                    help="keep OFF for every compared run (the baseline was made without it)")
    return ap.parse_args()


def read_prompts(path, limit):
    with open(path, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
    return prompts if limit is None else prompts[:limit]


def to_png(img):
    arr = ((img.detach().float().cpu() + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(arr.permute(1, 2, 0).numpy())


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "No GPU visible. Run inside an srun/sbatch job with -G1."
    prompts = read_prompts(args.prompts, args.max_prompts)
    ckpt_path = os.path.join(args.ckpt_dir, args.ckpt_file)
    for p in (ckpt_path, os.path.join(args.ckpt_dir, args.params)):
        assert os.path.isfile(p), f"Not found: {p}"
    print(f"[{args.tag}] {len(prompts)} prompts x {args.n_seeds} seeds x shifts {args.shifts}  "
          f"= {len(prompts) * args.n_seeds * len(args.shifts)} images  |  {ckpt_path}  |  "
          f"GPU {torch.cuda.get_device_name(0)}", flush=True)

    # Same architecture as train.py; loadModel() then reads the checkpoint's params json
    t0 = time.time()
    model = diff_model(
        inCh=16, class_dim=768, patch_size=2, dim=1216, hidden_scale=4.0, num_heads=19,
        attn_type="softmax_flash", MLP_type="swiglu", num_blocks=19, device="gpu",
        positional_encoding="RoPE2d", max_res_orig=256, max_res=512, update_max_res=True,
    )
    model.loadModel(args.ckpt_dir, args.ckpt_file, args.params)
    model = model.cuda()
    model.device = model.c_proj.weight.device
    model.load_text_encoders(mask_gemma_padding=args.mask_gemma_padding)
    print(f"loaded model + text encoders in {time.time() - t0:.0f}s  (start_step={model.start_step})", flush=True)

    for shift in args.shifts:
        out_dir = os.path.join(args.out_root, f"{args.tag}_shift{shift}")
        os.makedirs(out_dir, exist_ok=True)
        manifest = os.path.join(out_dir, "results.csv")
        new_file = not os.path.exists(manifest)
        with open(manifest, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for prompt_id, prompt in enumerate(prompts, start=1):
                for seed_index in range(args.n_seeds):
                    name = f"prompt_{prompt_id:04d}_s{seed_index}.png"
                    path = os.path.join(out_dir, name)
                    if os.path.exists(path):
                        continue
                    seed = args.seed + prompt_id - 1 + 1000 * seed_index
                    # CPU generator: sample_imgs draws the starting noise on the CPU, so the same
                    # seed gives the same starting noise on any GPU (T4, A100, ...).
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    rec = {"run_tag": args.tag, "time_shift": shift, "checkpoint": args.ckpt_file,
                           "prompt_id": prompt_id, "prompt": prompt, "seed_index": seed_index, "seed": seed,
                           "sampler": args.sampler, "steps": args.steps, "guidance": args.guidance,
                           "width": args.size, "height": args.size, "file": name}
                    t1 = time.time()
                    try:
                        with torch.inference_mode():
                            img = model.sample_imgs(1, args.steps, prompt, cfg_scale=args.guidance,
                                                    width=args.size, height=args.size, sampler=args.sampler,
                                                    generator=gen, time_shift=shift)
                        to_png(img[0]).save(path)
                        rec["status"] = "OK"
                    except Exception as exc:  # keep going; the failure is recorded in results.csv
                        rec["status"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    rec["seconds"] = round(time.time() - t1, 1)
                    writer.writerow(rec)
                    f.flush()
                    print(f"[{args.tag} a={shift}] {name} {rec['status']} ({rec['seconds']}s)", flush=True)
        n_ok = len([n for n in os.listdir(out_dir) if n.endswith(".png")])
        print(f"== {out_dir}: {n_ok} images", flush=True)


if __name__ == "__main__":
    main()

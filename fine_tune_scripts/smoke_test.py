"""
[Option A] Smoke test on ONE GPU, before submitting the real 2-GPU training jobs.

It checks, in about 5-10 minutes:
  1. The timestep-shift math (no GPU).
  2. The checkpoint loads with the fine-tuning settings (512, RoPE2d).
  3. A few full training steps (bf16 forward + backward + AdamW) run at the real
     per-GPU batch size without running out of memory, and the loss is finite.
     Uses random latents/text, so it does NOT need the dataset or the loader GPU.
  4. Sampling works with time_shift=1.0 and 2.0 (saves two small images).
  5. (Optional) The fine-tuning subset can be read, if data/ft_512_subset exists.

Run from the repo root AFTER copying fine_tune_scripts/src/* into src/:
    python fine_tune_scripts/smoke_test.py

Settings via environment variables (defaults in brackets):
    CKPT_DIR   [src/models]                 folder with the checkpoint
    CKPT_FILE  [model_ema_675000s.pkl]      raw model_675000s.pkl also works
    PARAMS     [model_params_675000s.json]
    BATCH      [32]                         per-GPU batch used in train.py
    SKIP_TRAIN / SKIP_SAMPLE  [0]           set to 1 to skip a part
"""
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))   # same import style as train.py / the notebook
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HOME", "./data/cache")

from models.diff_model import diff_model           # noqa: E402
from helpers.TimeSampler import TimeSampler, shift_timesteps  # noqa: E402

CKPT_DIR = os.environ.get("CKPT_DIR", "src/models")
CKPT_FILE = os.environ.get("CKPT_FILE", "model_ema_675000s.pkl")
PARAMS = os.environ.get("PARAMS", "model_params_675000s.json")
BATCH = int(os.environ.get("BATCH", "32"))
SKIP_TRAIN = os.environ.get("SKIP_TRAIN", "0") == "1"
SKIP_SAMPLE = os.environ.get("SKIP_SAMPLE", "0") == "1"
OUT_DIR = "outputs/smoke_test"

results = {}


def section(name):
    print(f"\n=== {name} ===", flush=True)


# ---------------------------------------------------------------- 1. shift math
section("1. Timestep shift")
t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
print("t        :", t.tolist())
print("shift 2.0:", [round(x, 3) for x in shift_timesteps(t, 2.0).tolist()], "(expect 0, 0.4, 0.667, 0.857, 1)")
torch.manual_seed(0)
med1 = TimeSampler(weighted=True, shift=1.0)(200_000).median().item()
med2 = TimeSampler(weighted=True, shift=2.0)(200_000).median().item()
print(f"median t: shift1.0={med1:.3f} (expect ~0.50)  shift2.0={med2:.3f} (expect ~0.67)")
results["shift math"] = abs(med1 - 0.5) < 0.01 and abs(med2 - 2 / 3) < 0.01

# ---------------------------------------------------------------- 2. load model
section("2. Load checkpoint")
assert torch.cuda.is_available(), "No GPU visible. Run this inside an srun/salloc session with --gres=gpu:1."
print("GPU:", torch.cuda.get_device_name(0))
t0 = time.time()
model = diff_model(
    inCh=16, class_dim=768, patch_size=2, dim=1216, hidden_scale=4.0, num_heads=19,
    attn_type="softmax_flash", MLP_type="swiglu", num_blocks=19, device="gpu",
    positional_encoding="RoPE2d", max_res_orig=256, max_res=512, update_max_res=True,
    checkpoint_MLP=True, checkpoint_attn=True,
)
model.loadModel(CKPT_DIR, CKPT_FILE, PARAMS)
model = model.cuda()
model.device = model.c_proj.weight.device
n_params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"loaded {CKPT_FILE} in {time.time() - t0:.0f}s  params={n_params:.2f}B  start_step={model.start_step}")
results["load"] = True

# ---------------------------------------------------------------- 3. train steps
if not SKIP_TRAIN:
    section(f"3. Training steps (random data, batch {BATCH})")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, eps=1e-8, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    sampler = TimeSampler(weighted=True, shift=2.0)
    torch.cuda.reset_peak_memory_stats()
    ok = True
    for step in range(3):
        x0 = torch.randn(BATCH, 16, 64, 64, device="cuda")          # 512px -> 64x64 latents
        txt = torch.randn(BATCH, 154, 2304, device="cuda")          # 77 Gemma + 77 BERT tokens
        pooled = torch.randn(BATCH, 768, device="cuda")             # CLIP pooled
        t_vals = sampler(BATCH)
        null = torch.rand(BATCH, device="cuda") < 0.1
        x_t, eps = model.noise_batch(x0, t_vals)
        t1 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_pred = model(x_t.detach(), t_vals, txt, pooled, null, null, null)
            loss = torch.nn.functional.mse_loss(v_pred.float(), (eps - x0).float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ok = ok and torch.isfinite(loss).item()
        print(f"step {step}: loss={loss.item():.4f}  {time.time() - t1:.2f}s/step  "
              f"peak mem={torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    print("(Loss on random data is meaningless; it only has to be finite. Speed and memory are what matter.)")
    results["train steps"] = ok
    del opt, scaler
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- 4. sampling
if not SKIP_SAMPLE:
    section("4. Sampling with time_shift 1.0 and 2.0")
    from PIL import Image
    os.makedirs(OUT_DIR, exist_ok=True)
    model.load_text_encoders(mask_gemma_padding=False)
    prompt = "A red bicycle leaning against a blue door"
    for shift in (1.0, 2.0):
        g = torch.Generator(device="cpu").manual_seed(42)
        t1 = time.time()
        with torch.no_grad():
            img = model.sample_imgs(1, 20, prompt, cfg_scale=6.0, width=512, height=512,
                                    sampler="euler", generator=g, time_shift=shift)
        arr = ((img[0].float().cpu().permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).byte().numpy()
        path = f"{OUT_DIR}/shift{shift}.png"
        Image.fromarray(arr).save(path)
        print(f"shift {shift}: saved {path} in {time.time() - t1:.1f}s")
    results["sampling"] = True

# ---------------------------------------------------------------- 5. data
section("5. Fine-tuning subset")
data_dir = "data/ft_512_subset"
files = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet")) if os.path.isdir(data_dir) else []
if files:
    import pyarrow.parquet as pq
    meta = pq.ParquetFile(os.path.join(data_dir, files[0]))
    print(f"{len(files)} parquet files; first has {meta.metadata.num_rows} rows, columns {meta.schema_arrow.names}")
    need = {"image", "recaption", "recaption_short", "bucket_size"}
    results["data columns"] = need.issubset(meta.schema_arrow.names)
else:
    print(f"{data_dir} not found yet; skipped (build it with data/make_finetune_subset.py).")

# ---------------------------------------------------------------- summary
section("Summary")
for k, v in results.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")
sys.exit(0 if all(results.values()) else 1)

# [Option A] Build the fine-tuning subset (train + held-out validation) for the
# timestep-shift experiment.
#
# Why this script exists:
#   The 512 bucketed dataset the README points to (gmongaras/CC12M_and_Imagenet21K_Recap_Highqual_512)
#   and its parent "_Highqual" dataset were deleted by the author (Hugging Face storage limits).
#   Only the full-resolution superset is still online:
#       gmongaras/CC12M_and_Imagenet21K_Recap   (~8,700 parquet shards, ~22.7M rows, ~11.7 TB)
#   Columns: image (raw PNG bytes), class, id, recaption, recaption_short
#
#   So this script recreates a small slice of the stage-2 (512) training data itself:
#     1. Download shards one at a time (random order, fixed seed) and delete each one after use,
#        so only a few GB of temporary disk are ever needed.
#     2. Apply the author's "Highqual" caption cleanup (data/filter_lowres_parquets.py):
#        strip repeated openings ("the image shows ..."), capitalize, drop captions < 10 chars.
#     3. Resize images the way the model expects (multiples of 16 px, max 512).
#     4. Write parquet files with exactly the columns the training loader reads
#        (image, recaption, recaption_short, bucket_size) plus height/width/aspect_ratio.
#
# Two modes:
#   --mode square (default, recommended for Option A)
#       Center-crop to a square and resize to 512x512. Every image has the same pixel count,
#       so the timestep shift alpha = 2 is exact for every sample, and the bucket sampler only
#       sees one bucket (avoids the small-bucket crash in RandomBucketSampler).
#       Only images whose shorter side is >= --min_side (default 512, i.e. no upscaling) and
#       whose aspect ratio is <= --max_aspect (default 1.5, so the crop removes at most 1/6
#       per side and captions still describe what is left) are kept.
#   --mode aspect
#       Reproduces data/create_phase.py with max_resolution=512: keep the aspect ratio, longest
#       side <= 512, both sides rounded to multiples of 16, one bucket per size. Closest to the
#       author's real stage-2 data, but pixel counts vary between buckets.
#
# Validation rows come from different shards than training rows, so there is no overlap.
#
# Usage (from the repo root; a CPU node is fine, no GPU needed):
#   python data/make_finetune_subset.py --n_train 40000 --n_val 2000 --workers 16
# Then build the bucket index:
#   python -m src.create_indices
#
# Re-running resumes: shards already written to the output folders are counted, not redone.

import os
os.environ.setdefault("HF_HOME", "data/cache")
import io
import re
import json
import time
import random
import shutil
import argparse
import concurrent.futures

import pandas as pd
from PIL import Image, PngImagePlugin
from huggingface_hub import HfApi, hf_hub_download

# Needed to prevent error with large text chunks (same setting as the repo's data scripts)
PngImagePlugin.MAX_TEXT_CHUNK = 999999 * (1024**2)
# Some source images are very large; they come from a trusted dataset, so disable the bomb check
Image.MAX_IMAGE_PIXELS = None


# Same list as data/filter_lowres_parquets.py (the author's "Highqual" cleanup)
REPEATED_OPENINGS = [
    ('the image showcases ', ''),
    ('the image portrays ', ''),
    ('the image appears to be ', ''),
    ('the image is ', ''),
    ('the image depicts ', ''),
    ('the image features ', ''),
    ('the image captures ', ''),
    ('the image shows ', ''),
    ('the image displays ', ''),
    ('the image presents ', ''),
    ('this image showcases ', ''),
    ('this image portrays ', ''),
    ('this image appears to be ', ''),
    ('this image is ', ''),
    ('this image depicts ', ''),
    ('this image features ', ''),
    ('this image captures ', ''),
    ('this image shows ', ''),
    ('this image displays ', ''),
    ('this image presents ', ''),
    ('in this picture, ', ''),
    ('in this artwork, ', 'artwork of '),
    ('in this illustration, ', 'illustration of '),
    ('in this depiction, ', ''),
    ('in this piece, ', ''),
    ('in this image, ', ''),
    ('in this art piece, ', 'art of '),
    ('in this scene, ', ''),
    ('in the picture, ', ''),
    ('in the artwork, ', 'artwork of '),
    ('in the illustration, ', 'illustration of '),
    ('in the depiction, ', ''),
    ('in the piece, ', ''),
    ('in the image, ', ''),
    ('in the art piece, ', 'art of '),
    ('in the scene, ', ''),
]

# ImageNet-21K ids look like "n00021939_8363"; anything else is counted as CC12M.
# Used only to report the source mix in the manifest (useful for the write-up).
IMAGENET_ID = re.compile(r"^n\d{8}_\d+$")


def clean_caption(text):
    """The author's Highqual caption cleanup. Note str.capitalize() lowercases everything
    after the first letter; the model was trained on captions processed this way, so we
    keep it to stay in-distribution."""
    if not isinstance(text, str):
        return ""
    for opening, replacement in REPEATED_OPENINGS:
        text = text.replace(opening, replacement)
    return text.strip().capitalize()


def nearest_multiple(x, m):
    """Round x to the nearest multiple of m (same rounding as data/create_phase.py)."""
    r = x % m
    return x + (m - r) if (m - r) < r else x - r


def transform_square(img, res, min_side, max_aspect):
    """Center-crop to a square, resize to res x res. Returns (image, reason_if_dropped)."""
    w, h = img.size
    short, long = min(w, h), max(w, h)
    if short < min_side:
        return None, "too_small"
    if long / short > max_aspect:
        return None, "too_elongated"
    left = (w - short) // 2
    top = (h - short) // 2
    img = img.crop((left, top, left + short, top + short))
    if short != res:
        img = img.resize((res, res), resample=Image.Resampling.LANCZOS)
    return img, None


def transform_aspect(img, res, patch):
    """Reproduces data/create_phase.py (max_resolution=res, patch_size=patch) plus the
    Highqual size filter from data/filter_lowres_parquets.py."""
    w, h = img.size
    # Highqual filter: the author kept rows where either side is >= 256
    if w < 256 and h < 256:
        return None, "too_small"
    if w > res or h > res:
        if w > h:
            new_w = res
            new_h = nearest_multiple(int(h * (res / w)), patch)
        else:
            new_h = res
            new_w = nearest_multiple(int(w * (res / h)), patch)
    else:
        new_w = nearest_multiple(w, patch)
        new_h = nearest_multiple(h, patch)
    if new_w <= 0 or new_h <= 0:
        return None, "too_elongated"
    img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    return img, None


def image_to_png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def process_shard(job):
    """Download one shard, filter/resize it, write the result, delete the download.
    Runs in a worker process. Returns a small stats dict."""
    repo, fname, out_dir, tmp_dir, cfg, token = job
    out_file = os.path.join(out_dir, os.path.basename(fname))
    stats = {"shard": fname, "seen": 0, "kept": 0, "imagenet": 0, "dropped": {}}

    # Each worker downloads into its own folder so deleting it can't touch another worker's file
    work_dir = os.path.join(tmp_dir, f"w{os.getpid()}")
    os.makedirs(work_dir, exist_ok=True)
    local = None
    for attempt in range(5):
        try:
            local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset",
                                    local_dir=work_dir, token=token)
            break
        except Exception as e:
            if attempt == 4:
                stats["error"] = f"download failed: {type(e).__name__}: {e}"[:300]
                return stats
            time.sleep(10 * (attempt + 1))

    try:
        df = pd.read_parquet(local)
        if "id" not in df.columns:          # be tolerant of shards without an id column
            df["id"] = ""
        rows = []
        for r in df.itertuples(index=False):
            stats["seen"] += 1
            rec = clean_caption(r.recaption)
            rec_s = clean_caption(r.recaption_short)
            if len(rec) < 10 or len(rec_s) < 10:
                stats["dropped"]["short_caption"] = stats["dropped"].get("short_caption", 0) + 1
                continue
            try:
                img = Image.open(io.BytesIO(r.image))
                img.load()
                # Training stacks tensors with 3 channels; grayscale/RGBA/palette PNGs would break it
                img = img.convert("RGB")
            except Exception:
                stats["dropped"]["bad_image"] = stats["dropped"].get("bad_image", 0) + 1
                continue
            if cfg["mode"] == "square":
                img, why = transform_square(img, cfg["res"], cfg["min_side"], cfg["max_aspect"])
            else:
                img, why = transform_aspect(img, cfg["res"], cfg["patch"])
            if img is None:
                stats["dropped"][why] = stats["dropped"].get(why, 0) + 1
                continue
            w, h = img.size
            rows.append({
                "image": image_to_png_bytes(img),
                "id": r.id,
                "recaption": rec,
                "recaption_short": rec_s,
                # Same column names as create_phase.py. The author stored PIL's (width, height)
                # under the names height/width and built bucket_size as f"{w}x{h}"; we keep that
                # convention so existing tools read these files the same way.
                "height": w,
                "width": h,
                "aspect_ratio": h / w,
                "bucket_size": f"{w}x{h}",
            })
            if IMAGENET_ID.match(str(r.id)):
                stats["imagenet"] += 1
        del df
        if rows:
            out = pd.DataFrame(rows)
            tmp_out = out_file + ".partial"
            out.to_parquet(tmp_out, index=False)
            os.replace(tmp_out, out_file)   # atomic: a crash never leaves a half-written shard
        stats["kept"] = len(rows)
    except Exception as e:
        stats["error"] = f"processing failed: {type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return stats


def read_token():
    """Optional HF token from the repo's .env (same convention as the text-encoder code).
    The dataset is public; a token only raises the download rate limit."""
    for p in (".env", "../.env"):
        if os.path.exists(p):
            with open(p) as f:
                tok = f.read().strip()
            return tok or None
    return None


def build_split(name, shards, target, out_dir, args, cfg, token):
    """Process shards in order until at least `target` rows are kept, then trim to exactly
    `target`, keeping only a prefix of the shard order so the result is reproducible."""
    os.makedirs(out_dir, exist_ok=True)
    results = {}   # shard -> stats

    # Resume: shards already written count toward the target without reprocessing
    def existing_rows(fname):
        p = os.path.join(out_dir, os.path.basename(fname))
        return len(pd.read_parquet(p, columns=["id"])) if os.path.exists(p) else None

    def total_kept_prefix():
        """Rows kept by the longest fully-processed prefix of the shard order."""
        n = 0
        for s in shards:
            if s not in results:
                break
            n += results[s]["kept"]
        return n

    pending = iter(shards)
    in_flight = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        def submit_next():
            for s in pending:
                done_rows = existing_rows(s)
                if done_rows is not None:
                    results[s] = {"shard": s, "kept": done_rows, "seen": None, "resumed": True}
                    if total_kept_prefix() >= target:
                        return False
                    continue
                fut = ex.submit(process_shard, (args.repo, s, out_dir, args.tmp_dir, cfg, token))
                in_flight[fut] = s
                return True
            return False

        for _ in range(args.workers):
            if total_kept_prefix() >= target or not submit_next():
                break

        while in_flight:
            done, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                s = in_flight.pop(fut)
                st = fut.result()
                results[s] = st
                if "error" in st:
                    print(f"[{name}] ERROR {s}: {st['error']}")
                else:
                    print(f"[{name}] {s}: kept {st['kept']}/{st['seen']}  "
                          f"(total so far {total_kept_prefix()}/{target})  dropped={st['dropped']}")
                if total_kept_prefix() < target:
                    submit_next()

    # Trim to exactly `target` rows, using a prefix of the shard order
    kept_total, used = 0, []
    for s in shards:
        if s not in results:
            break
        p = os.path.join(out_dir, os.path.basename(s))
        if not os.path.exists(p) or results[s].get("kept", 0) == 0:
            continue
        if kept_total >= target:
            os.remove(p)   # processed but not needed
            continue
        need = target - kept_total
        if results[s]["kept"] > need:
            df = pd.read_parquet(p).head(need)
            df.to_parquet(p, index=False)
            results[s]["kept_after_trim"] = need
            kept_total += need
        else:
            kept_total += results[s]["kept"]
        used.append(s)
    # Remove outputs from shards beyond the prefix (finished out of order)
    for s, st in results.items():
        if s not in used:
            p = os.path.join(out_dir, os.path.basename(s))
            if os.path.exists(p):
                os.remove(p)

    if kept_total < target:
        print(f"[{name}] WARNING: only {kept_total} rows kept (target {target}). "
              f"Ran out of shards or downloads failed; re-run to resume.")

    seen = sum((results[s].get("seen") or 0) for s in used)
    imagenet = sum((results[s].get("imagenet") or 0) for s in used)
    manifest = {
        "split": name,
        "rows": kept_total,
        "target": target,
        "source_repo": args.repo,
        "settings": cfg,
        "seed": args.seed,
        "shards_used": used,
        "rows_seen_in_used_shards": seen,
        "imagenet_rows_counted": imagenet,
        "note": "imagenet_rows_counted only covers shards processed in this run (not resumed ones)",
        "per_shard": [results[s] for s in used],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[{name}] done: {kept_total} rows in {len(used)} shard files -> {out_dir}")
    return kept_total


def main():
    ap = argparse.ArgumentParser(description="Build the Option A fine-tuning subset.")
    ap.add_argument("--repo", default="gmongaras/CC12M_and_Imagenet21K_Recap")
    ap.add_argument("--out_train", default="data/ft_512_subset")
    ap.add_argument("--out_val", default="data/ft_512_val")
    ap.add_argument("--n_train", type=int, default=40000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--mode", choices=["square", "aspect"], default="square")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--patch", type=int, default=16, help="aspect mode: sides rounded to this multiple")
    ap.add_argument("--min_side", type=int, default=512, help="square mode: shortest allowed side (no upscaling at 512)")
    ap.add_argument("--max_aspect", type=float, default=1.5, help="square mode: longest/shortest side limit")
    ap.add_argument("--workers", type=int, default=8, help="parallel shards (each needs ~1.5 GB temp disk and 3-4 GB RAM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tmp_dir", default="data/_shard_tmp")
    args = ap.parse_args()

    assert args.res % 16 == 0, "res must be a multiple of 16 (8x VAE downsample x 2x patch)"
    cfg = {"mode": args.mode, "res": args.res, "patch": args.patch,
           "min_side": args.min_side, "max_aspect": args.max_aspect}
    token = read_token()

    # The shard names are irregular (uploaded in batches: ...-of-00015, ...-of-00030, ...),
    # so list them from the Hub instead of building names.
    files = sorted(f for f in HfApi().list_repo_files(args.repo, repo_type="dataset", token=token)
                   if f.endswith(".parquet"))
    print(f"{len(files)} shards in {args.repo}")
    # Fixed-seed shuffle mixes ImageNet-21K and CC12M shards and makes the subset reproducible.
    random.Random(args.seed).shuffle(files)
    # Disjoint shard pools: validation draws from the front, training from the rest.
    val_pool, train_pool = files[:200], files[200:]

    os.makedirs(args.tmp_dir, exist_ok=True)
    build_split("val", val_pool, args.n_val, args.out_val, args, cfg, token)
    build_split("train", train_pool, args.n_train, args.out_train, args, cfg, token)
    shutil.rmtree(args.tmp_dir, ignore_errors=True)
    print("Next: python -m src.create_indices   (uses data/ft_512_subset -> data/bucket_indices_512_ft.npy)")


if __name__ == "__main__":
    main()

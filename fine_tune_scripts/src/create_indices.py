import os
os.environ["HF_DATASETS_CACHE"] = "data/cache"
os.environ["HF_HUB_CACHE"] = "data/cache"
os.environ["HF_HOME"] = "data/cache"
from PIL import PngImagePlugin
import src.helpers.dataset_utils as dataset_utils
import datasets

# [Option A] Run from the repo root as:  python -m src.create_indices
# (`python src/create_indices.py` puts src/ on the path instead of the repo root,
#  so `import src.helpers...` can fail.)

# Needed to prevent error with large text chunks - I just set it to a shit ton
PngImagePlugin.MAX_TEXT_CHUNK = 1000000 * 1024 * 1024

# [Option A] Point at the fine-tuning subset instead of the full 1024 dataset.
# data/ft_512_subset should hold a few parquet shards of
# gmongaras/CC12M_and_Imagenet21K_Recap_Highqual_512, filtered to bucket_size == "512x512"
# (about 30-40k rows). Columns needed by the training pipeline: image, recaption,
# recaption_short, bucket_size. Keep 1-2k extra rows OUT of this folder for validation.
# With ~40k rows this takes minutes, not the ~day the README quotes for the full dataset.
# The output path must match bucket_indices_path in src/train.py.
bucket_indices_path = "data/bucket_indices_512_ft.npy"
data_parquet_folder = "data/ft_512_subset"
n_proc = 8

dataset = datasets.load_dataset("parquet", data_files=f"{data_parquet_folder}/*.parquet", cache_dir="data/cache", split="train", num_proc=64)
# [Option A] Quick sanity check before indexing: the sampler needs these columns, and the
# bucket sampler drops buckets with <= 3x the loader batch, so one big 512x512 bucket is safest.
print(f"[Option A] {len(dataset)} rows, columns: {dataset.column_names}")
dataset_utils.load_indices(bucket_indices_path, dataset, n_proc)

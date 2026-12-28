#!/bin/bash

# [Option A] Build the fine-tuning subset on a CPU node (no GPU needed).
# Fill in your allocation/partition. 16 workers x ~4 GB RAM and ~1.5 GB temp disk each.
#SBATCH -A <your_allocation>
#SBATCH --job-name=sd3_subset
#SBATCH -p <cpu_partition>
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o make_finetune_subset_%j.out

cd /path/to/your/Stable_Diffusion_3
source SD3Venv/bin/activate
export HF_HOME="./data/cache"

# Try a small run first:  --n_train 200 --n_val 50 --workers 2
python data/make_finetune_subset.py --n_train 40000 --n_val 2000 --workers 16 --mode square

# Bucket index for training (data/ft_512_subset -> data/bucket_indices_512_ft.npy)
python -m src.create_indices

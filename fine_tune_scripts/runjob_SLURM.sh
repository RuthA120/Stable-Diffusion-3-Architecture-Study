#!/bin/bash

# [Option A] SLURM header. Fill in the values for your cluster/allocation
# (check partition and GPU names with:  sinfo -o "%P %G %D").
#SBATCH -A <your_allocation>
#SBATCH --job-name=sd3_optionA
#SBATCH -p <gpu_partition>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH -o runjob_optionA_%j.out

# [Option A] Which arm to run. Submit the script twice:
#   sbatch --export=ALL,TIME_SHIFT=1.0 runjob_SLURM.sh   (control run)
#   sbatch --export=ALL,TIME_SHIFT=2.0 runjob_SLURM.sh   (shifted run)
# src/train.py reads TIME_SHIFT and SEED; the seed stays the same for both runs.
export TIME_SHIFT=${TIME_SHIFT:-1.0}
export SEED=${SEED:-0}
echo "[Option A] TIME_SHIFT=$TIME_SHIFT SEED=$SEED"


# Number of nodes
nnodes=1
# Number of tasks per node
# [Option A] 2 = 1 data-loader GPU + 1 model GPU (matches loader_to_model_gpu = {0: [1]} in train.py)
nproc_per_node=2

export HF_HOME="./data/cache"

# export NCCL_BLOCKING_WAIT=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_TIMEOUT=1200  # Increase timeout to 20 minutes

# # Debugging
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL
# export CUDA_LAUNCH_BLOCKING=1

# Optimizations
export NCCL_SHM_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=2400

nodes=( $( scontrol show hostnames $SLURM_JOB_NODELIST ) )
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

echo Node IP: $head_node_ip
export LOGLEVEL=INFO

# [Option A] Your copy of the repo and your own Python environment (the original paths
# pointed to the author's project folder and miniconda install).
cd /path/to/your/Stable_Diffusion_3
source SD3Venv/bin/activate
# [Option A] If both arms ever run on the SAME node at once, give the second job a
# different --rdzv_endpoint port (e.g. 29505) so the two torchrun launches don't collide.
# [Option A] Only the 2 GPUs SLURM gave this job. (Was 0-17 for the author's multi-node runs.)
CUDA_VISIBLE_DEVICES=0,1 srun torchrun \
--nnodes $nnodes \
--nproc_per_node $nproc_per_node \
--rdzv_id $RANDOM \
--rdzv_backend c10d \
--rdzv_endpoint $head_node_ip:29504 \
src/train.py

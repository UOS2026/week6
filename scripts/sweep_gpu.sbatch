#!/bin/bash
#SBATCH --job-name=w6gpu
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Validation-only sweep on one GPU: batch size 1 keeps each run launch-bound, so several
# configs share the GPU (one CPU core each). Configs with "_cpu": true run on the CPU instead.
# Usage: CONFIGS=configs_bench.json PARALLEL=6 sbatch sweep_gpu.sbatch
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w6"
export TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; lscpu | grep -E "Model name"; echo "node $(hostname)"
python sweep.py "${CONFIGS:-configs_bench.json}" "${PARALLEL:-8}"
echo "=== end $(date) ==="

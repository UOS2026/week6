#!/bin/bash
#SBATCH --job-name=w6sweep
#SBATCH --partition=cpu2
#SBATCH --cpus-per-task=18
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Validation-only sweep: every config runs in its own single-threaded kernel (batch size 1 GRU,
# so one CPU core per config). Usage: CONFIGS=configs_s1.json sbatch sweep.sbatch
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w6"
export TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lscpu | grep -E "Model name" ; echo "node $(hostname)"
python sweep.py "${CONFIGS:-configs_smoke.json}" "${PARALLEL:-16}"
echo "=== end $(date) ==="

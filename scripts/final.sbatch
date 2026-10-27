#!/bin/bash
#SBATCH --job-name=w6final
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Runs the complete notebook ONCE, including the FINAL TEST EVALUATION cell.
# Same GPU type (RTX 3090, gpu1) and environment as the validation sweep, so training is reproduced.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w6/final"
export TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "node $(hostname)"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 final_template.ipynb --output AILAB_w6_executed.ipynb
echo "=== end $(date) ==="

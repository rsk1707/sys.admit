#!/bin/bash
#SBATCH --job-name=cad-dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --partition=standard
#SBATCH --account=eecs542w26s001_class
#SBATCH --array=0-143%8
#SBATCH --output=logs/cad_%A_%a.out
#SBATCH --error=logs/cad_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p dataset/experiments


set +u
source ~/.bashrc
conda activate cad
set -u

export PYTHONPATH=src
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

python scripts/generate_experiments.py --task-id "${SLURM_ARRAY_TASK_ID}"

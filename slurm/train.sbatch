#!/bin/bash
#SBATCH --job-name=cad-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --partition=standard
#SBATCH --account=eecs542w26s001_class
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

set +u
source ~/.bashrc
conda activate cad
set -u

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

python scripts/train.py --targets all --device cpu --epochs 1000 --patience 50
python scripts/train.py --targets hits --device cpu --epochs 1000 --patience 50
python scripts/train.py --targets bytes --device cpu --epochs 1000 --patience 50
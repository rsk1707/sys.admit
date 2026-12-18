#!/bin/bash
#SBATCH --job-name=p1-churn-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --array=0-143%8
#SBATCH --output=logs/p1_churn_gen_%A_%a.out
#SBATCH --error=logs/p1_churn_gen_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs dataset/experiments_churn

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

# Same 144 (split, seed, alpha, capacity, size_dist) workload families as the
# original non-churn dataset, written to a SEPARATE root so nothing here
# touches the existing dataset/experiments/ traces -- churn_phases/one_hit_fraction
# are baked into the filename stem, so the two trees stay directly comparable
# trace-for-trace (same seed = same base popularity draw, churn applied on top).
python scripts/generate_experiments.py --task-id "${SLURM_ARRAY_TASK_ID}" \
    --churn-phases 5 --one-hit-fraction 0.2 \
    --output-root dataset/experiments_churn

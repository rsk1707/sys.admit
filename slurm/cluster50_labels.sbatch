#!/bin/bash
#SBATCH --job-name=cluster50-labels
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --account=dkoutra0
#SBATCH --partition=standard
#SBATCH --output=logs/cluster50_labels_%j.out
#SBATCH --error=logs/cluster50_labels_%j.err

# Verify --time against this partition's actual max before relying on it:
#   sinfo -p standard -o "%P %l"
# If 8 hours isn't enough, just resubmit this same script after it's cut
# off -- generate_real_labels.py resumes automatically from wherever
# results/real_trace/cluster50_horizon500.csv currently leaves off.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

python scripts/generate_real_labels.py \
    --trace /scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100/cluster50.oracleGeneral.sample100.zst \
    --capacity 3550914 \
    --horizon 500 \
    --max-records 500000 \
    --output results/real_trace/cluster50_horizon500.csv

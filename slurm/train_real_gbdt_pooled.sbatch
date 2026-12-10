#!/bin/bash
#SBATCH --job-name=train-gbdt-pooled
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=dkoutra0
#SBATCH --partition=standard
#SBATCH --output=logs/train_gbdt_pooled_%j.out
#SBATCH --error=logs/train_gbdt_pooled_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:-/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100}"

# GBDT counterpart to train_real_pooled.py (decision_log.md Finding 31/32,
# run there for the MLP). Trains on cluster3+cluster45 pooled; only
# cluster10 remains genuinely held-out. Writes a SEPARATE checkpoint --
# the single-cluster GBDT (Finding 33/34) is untouched.
python scripts/train_real_gbdt_pooled.py

python scripts/evaluate_decisions.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_pooled_v1.joblib \
    --out results/real_trace/real_decision_evaluation_gbdt_pooled.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_gbdt_pooled.csv

python scripts/evaluate_real_policies.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_pooled_v1.joblib \
    --out results/real_trace/real_policy_evaluation_gbdt_pooled.csv

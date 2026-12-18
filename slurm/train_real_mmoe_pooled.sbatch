#!/bin/bash
#SBATCH --job-name=train-mmoe-pooled
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_mmoe_pooled_%j.out
#SBATCH --error=logs/train_mmoe_pooled_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# MMoE counterpart to train_real_pooled.py (MLP) and
# train_real_gbdt_pooled.py (GBDT) -- closes the symmetry gap flagged in
# decision_log.md Finding 42 (MMoE had no pooled variant). Trains on
# cluster3+cluster45 pooled; only cluster10 remains genuinely held-out.
# Writes a SEPARATE checkpoint -- the single-cluster MMoE (Finding
# 39/41) is untouched.
python scripts/train_real_mmoe_pooled.py

python scripts/evaluate_decisions.py --model-type mmoe \
    --checkpoint models/mmoe_real_multioutput_pooled_v1.pt \
    --out results/real_trace/real_decision_evaluation_mmoe_pooled.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_mmoe_pooled.csv

python scripts/evaluate_real_policies.py --model-type mmoe \
    --checkpoint models/mmoe_real_multioutput_pooled_v1.pt \
    --out results/real_trace/real_policy_evaluation_mmoe_pooled.csv

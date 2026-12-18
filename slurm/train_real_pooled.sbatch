#!/bin/bash
#SBATCH --job-name=train-real-pooled
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_real_pooled_%j.out
#SBATCH --error=logs/train_real_pooled_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# Pooled-training experiment (decision_log.md Finding 31): train on
# cluster3+cluster45 pooled, only cluster10 held out. Writes a SEPARATE
# checkpoint -- does not touch models/mlp_real_multioutput_v1.pt, so the
# single-cluster baseline (Finding 24) stays directly comparable.
python scripts/train_real_pooled.py

# Same two evaluations Finding 24 used for the single-cluster model,
# pointed at the new pooled checkpoint, for an apples-to-apples
# comparison. cluster3/cluster45 are now in-sample (not a transfer test
# any more); cluster10 is the one genuinely held-out comparison that
# matters for "did pooling help."
python scripts/evaluate_decisions.py \
    --checkpoint models/mlp_real_multioutput_pooled_v1.pt \
    --out results/real_trace/real_decision_evaluation_pooled.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_pooled.csv

python scripts/evaluate_real_policies.py \
    --checkpoint models/mlp_real_multioutput_pooled_v1.pt \
    --out results/real_trace/real_policy_evaluation_pooled.csv

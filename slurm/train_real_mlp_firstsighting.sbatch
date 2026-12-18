#!/bin/bash
#SBATCH --job-name=train-mlp-firstsighting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_mlp_firstsighting_%j.out
#SBATCH --error=logs/train_mlp_firstsighting_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# Finding 37 extended to the MLP (user: budget relaxed to "a few hours",
# so test both architectures rather than just the cheapest one). Finding
# 36 flagged this confound as "plausibly affecting the MLP too, just
# expressed differently" -- this is the actual test of that claim, not
# an assumption. Same cluster3-only training data, same held-out
# discipline as the baseline MLP (Finding 24). Writes a SEPARATE
# checkpoint; the baseline MLP is untouched.
python scripts/train_real.py --feature-set first_sighting

python scripts/evaluate_decisions.py --model-type mlp \
    --checkpoint models/mlp_real_multioutput_firstsighting_v1.pt \
    --out results/real_trace/real_decision_evaluation_mlp_firstsighting.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_mlp_firstsighting.csv

python scripts/evaluate_real_policies.py --model-type mlp \
    --checkpoint models/mlp_real_multioutput_firstsighting_v1.pt \
    --out results/real_trace/real_policy_evaluation_mlp_firstsighting.csv

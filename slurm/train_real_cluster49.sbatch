#!/bin/bash
#SBATCH --job-name=train-real-cluster49
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_real_cluster49_%j.out
#SBATCH --error=logs/train_real_cluster49_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs models

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# decision_log.md Finding 54/55: trains on cluster49 instead of cluster3 --
# cluster49 has by far the strongest intrinsic object_size/net_byte_hit_benefit
# correlation of any cluster checked (0.8746 vs. cluster3's 0.0399), making
# it the cleanest test of whether training where size genuinely drives the
# byte objective avoids the leaked-hidden-layer-sensitivity mechanism
# documented in Finding 26/33. --train-cluster writes to a SEPARATE
# checkpoint (models/mlp_real_multioutput_cluster49_v1.pt) -- this does NOT
# touch models/mlp_real_multioutput_v1.pt (theta_0), so it is safe to run
# without affecting blend_weights_mlp.py or anything else that loads theta_0.
# 30-minute walltime: train_real.sbatch's cluster3 run needed well under
# 15 minutes; this run also checks against 5 held-out clusters instead of
# 2, which adds a handful of cheap forward passes, not meaningful training
# time -- the extra margin is headroom, not a measured requirement.
python scripts/train_real.py --train-cluster cluster49

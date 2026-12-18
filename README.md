# Learned Multi-Objective Cache Admission

A Python implementation of a byte-capacity cache simulator, synthetic workload generation, counterfactual dataset construction, learned admission policies, and experimental evaluation — on both synthetic Zipf traces and real production cache traces (Twitter's anonymized `oracleGeneral` cluster traces).

Developed for CSE 598: Learning-Enabled Systems at the University of Michigan.

This repository has two largely independent pipelines:

- **Synthetic pipeline** — fully self-contained; generates its own workloads, so it runs end to end with nothing beyond this repository and the Python environment below.
- **Real-trace pipeline** — trains and evaluates on Twitter's production cache traces. The counterfactual-label CSVs and most result CSVs produced from those traces are already committed to this repository (see [Data and Checkpoints Included in This Repository](#data-and-checkpoints-included-in-this-repository)), so **training and label-based evaluation do not require re-obtaining the raw traces**. Only the live-replay scripts (policy evaluation, the objective-switch demo, inference-cost measurement, and the weight-space-interpolation experiment — listed under [Evaluation](#3-evaluation) below) replay the raw trace files directly and need separate access to them — see [Real-Trace Data Access](#real-trace-data-access).

## Getting Started

### Requirements

- Python 3.11 recommended locally; the Great Lakes Slurm scripts load `python/3.12.1` (see [Running on Slurm](#running-on-slurm))
- Conda (recommended) or a Python virtual environment
- Slurm (optional, for running jobs on a compute cluster)

### Installation

Clone the repository

Create and activate the environment:

```bash
conda create -n cad python=3.11
conda activate cad
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the Python module path:

```bash
export PYTHONPATH=src
```

Verify the installation:

```bash
python -m unittest discover -s tests -v
```

**All commands below assume you are in the repository root with the `cad` environment activated and `PYTHONPATH=src` set.**

**If you intend to run any part of the real-trace (Twitter) pipeline** — Part B below — there is one more one-time setup step: copy `env.example.sh` to `env.sh` and edit it to point at your own copy of the traces. See [Real-Trace Data Access](#real-trace-data-access) for where to get them and exactly what to edit. This step is not needed for the synthetic pipeline (Part A).

## Repository Structure

```text
sys.admit/
├── src/
│   └── cache_research/
│       ├── core.py          # LRU cache, admission policies, O(1) FeatureTracker, replay
│       ├── synthetic.py     # Synthetic request-trace generation
│       ├── dataset.py       # Feature extraction and counterfactual dataset generation
│       ├── features.py      # Shared feature derivation helpers
│       ├── learned.py       # LearnedAdmissionPolicy, NumpyMLP, checkpoint/scale loading
│       ├── gbdt_model.py    # GBDT consequence-predictor training/inference helpers
│       ├── mmoe_model.py    # MMoE (multi-gate mixture-of-experts) model
│       └── real_trace.py    # oracleGeneral binary trace decoder (Twitter traces)
├── scripts/                 # One script per pipeline stage; see below
├── slurm/                   # One .sbatch job per script, for Great Lakes
├── tests/
├── dataset/
│   ├── experiments/         # Synthetic datasets (train/val/test)
│   └── experiments_churn/   # Synthetic datasets with churn (Checkpoint 1 feedback item 2)
├── models/                  # Trained checkpoints (.pt / .joblib)
├── results/
│   ├── real_trace/          # Real-trace label CSVs and all real-data result CSVs
│   ├── objectives/, policies/, figures/, horizon/
├── docs/
│   └── decision_log.md      # Running record of assumptions, commands, results, and findings
├── logs/                    # Slurm job output (not committed)
├── env.example.sh           # Template for env.sh; see Real-Trace Data Access
├── requirements.txt
└── README.md
```

### Main Components

| File | Purpose |
|---|---|
| `src/cache_research/core.py` | LRU cache implementation, admission policies, metrics, and replay functionality |
| `src/cache_research/synthetic.py` | Synthetic request-trace generation |
| `src/cache_research/dataset.py` | Feature extraction and counterfactual dataset generation |
| `src/cache_research/learned.py` | Learned admission policy: loads a checkpoint, computes decision-layer utility, applies the admission rule |
| `src/cache_research/gbdt_model.py` | GBDT consequence-predictor fit/predict helpers (no feature normalization) |
| `src/cache_research/mmoe_model.py` | MMoE multi-output consequence predictor |
| `src/cache_research/real_trace.py` | Streaming decoder for the `oracleGeneral` binary trace format used by the real-data pipeline |
| `scripts/generate_experiments.py` | Generate configured synthetic experiment datasets |
| `scripts/audit.py` | Validate synthetic experiment artifacts and metadata |
| `scripts/analyze_objectives.py` | Analyze synthetic consequence labels and generate normalization scales |
| `scripts/train.py` | Train single-target or multi-output neural networks on synthetic data |
| `scripts/evaluate_policies.py` | Replay and evaluate admission policies on synthetic data |
| `scripts/make_figures.py` | Generate synthetic-pipeline evaluation figures |
| `scripts/generate_real_labels.py` | Generate real-trace counterfactual labels from a raw `oracleGeneral` trace file (resumable) |
| `scripts/analyze_real_objectives.py` | Correlation/sign-disagreement analysis of real-trace labels |
| `scripts/train_real.py`, `train_real_gbdt.py`, `train_real_mmoe.py` | Train the MLP / GBDT / MMoE consequence predictor on a single cluster's real-trace labels |
| `scripts/train_real_pooled.py`, `train_real_gbdt_pooled.py`, `train_real_mmoe_pooled.py` | Train the pooled (cluster3+cluster45) variant of each architecture |
| `scripts/evaluate_decisions.py` | Decision-level match-rate/AUC diagnostics from label CSVs only (no trace replay) |
| `scripts/evaluate_real_policies.py` | Live-replay policy evaluation across all six real clusters (requires raw traces) |
| `scripts/evaluate_objective_switch.py` | RQ1 mid-replay objective-switch demonstration (requires raw trace) |
| `scripts/blend_weights_mlp.py` | Weight-space interpolation (WiSE-FT-style) between the frozen and fine-tuned checkpoints (requires raw trace) |
| `scripts/measure_inference_cost.py` | Model/feature-extraction latency and memory-footprint measurement (requires raw trace) |
| `scripts/plot_cluster_sizes.py` | Per-cluster object-size-distribution figure, read directly from the committed label CSVs |
| `scripts/plot_presentation_figures.py` | Report/presentation figures; several panels encode final numbers transcribed from `docs/decision_log.md` rather than recomputing them live — see the note in [Generating Report Figures](#generating-report-figures) |

## Part A: Synthetic Pipeline

The main workflow is:

```text
Generate datasets
        |
        v
   Audit datasets
        |
        +------------------+
        |                  |
        v                  v
  Train models      Analyze objectives
        |                  |
        |           Normalization scales
        |                  |
        +---------+--------+
                  |
                  v
          Evaluate policies
                  |
                  v
           Generate figures
```

### 1. Generate Datasets

List all configured experiments:

```bash
python scripts/generate_experiments.py --list-tasks
```

Generate one experiment:

```bash
python scripts/generate_experiments.py --task-id 0
```

The current configuration contains 144 experiment tasks, numbered `0` through `143`.

To generate all datasets locally:

```bash
for i in $(seq 0 143); do
    python scripts/generate_experiments.py --task-id "$i"
done
```

For cluster execution:

```bash
mkdir -p logs
sbatch slurm/generate_experiments.sbatch
```

The Slurm script uses a job array for parallel dataset generation.

Generated files are stored in:

```text
dataset/experiments/
├── train/
├── val/
└── test/
```

Each experiment produces a CSV dataset and a JSON metadata file.

### 2. Audit Datasets

Once generation is complete:

```bash
python scripts/audit.py
```

This checks experiment completeness, metadata consistency, and dataset integrity.

The script writes:

```text
dataset/experiments/audit_manifest.csv
```

### 3. Analyze Objective Labels

Generate training-derived normalization scales:

```bash
python scripts/analyze_objectives.py --split train
```

Analyze validation labels:

```bash
python scripts/analyze_objectives.py --split val
```

Results are saved under:

```text
results/objectives/
├── train/
└── val/
```

The policy evaluator expects the normalization file:

```text
results/objectives/train/scales.json
```

### 4. Train Models

Train the shared two-output predictor:

```bash
python scripts/train.py \
    --targets all \
    --device cpu \
    --epochs 1000 \
    --patience 50
```

Train the hit-only predictor:

```bash
python scripts/train.py \
    --targets hits \
    --device cpu \
    --epochs 1000 \
    --patience 50
```

Train the byte-hit-only predictor:

```bash
python scripts/train.py \
    --targets bytes \
    --device cpu \
    --epochs 1000 \
    --patience 50
```

For CUDA-enabled systems, use `--device cuda`.

The training script monitors validation error and supports best-checkpoint selection with patience-based early stopping.

Models are written to:

```text
models/
├── mlp_multioutput_v1.pt
├── mlp_hits_v1.pt
└── mlp_bytes_v1.pt
```

For available training options:

```bash
python scripts/train.py --help
```

#### Training on Slurm

Submit shared-model training:

```bash
mkdir -p logs
sbatch slurm/train.sbatch
```

The supplied batch script trains the shared model on CPU. Edit the training command to run a different model configuration.

### 5. Evaluate Policies

After training the shared model and generating normalization scales:

```bash
python scripts/evaluate_policies.py --split val
```

For a quick evaluation on two traces:

```bash
python scripts/evaluate_policies.py \
    --split val \
    --max-traces 2
```

The evaluator compares learned admission configurations with the initial Always Admit and FrequencyThreshold(3) policies.

Results are written to:

```text
results/policies/val/
├── per_trace.csv
├── summary.csv
└── experiment.json
```

The current evaluation script supports the validation split. The held-out test split is not enabled in this script.

#### Evaluation on Slurm

```bash
mkdir -p logs
sbatch slurm/evaluate_policies.sbatch
```

Job output and error logs are written under `logs/`.

### 6. Generate Figures

After running objective analysis and policy evaluation:

```bash
python scripts/make_figures.py
```

The script reads the validation analysis, training metrics, and policy results, and generates the figures under:

```text
results/figures/
```

Figures are saved in PNG and PDF formats.

## Part B: Real-Trace (Twitter) Pipeline

This pipeline trains and evaluates the same consequence-predictor architectures on six clusters from Twitter's anonymized production cache traces (`cluster3`, `cluster10`, `cluster45`, `cluster49`, `cluster50`, `cluster53`), replayed through `src/cache_research/real_trace.py`'s decoder for the `oracleGeneral` binary trace format (one 24-byte little-endian record per request: `timestamp`, `obj_id`, `obj_size`, `next_access_vtime`). All six clusters use the `sample100` object-ID-sampled files (confirmed object-ID-based, not request-based, sampling — see `docs/decision_log.md` Finding 2), not the full raw traces.

### Real-Trace Data Access

**This repository does not include the raw trace files**, but they are freely downloadable with no account or credentials. CMU's Parallel Data Lab (PDL) publicly mirrors Twitter's anonymized production cache traces, in libCacheSim's compact `oracleGeneral` binary format, at:

```text
https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/twitter/
```

That directory holds the raw trace for all 54 clusters (`cluster<N>.oracleGeneral.zst`, 0.8GB-131GB each) plus two pre-sampled subdirectories, `sample10/` (10%) and `sample100/` (1%), each covering all 54 clusters at a fraction of the size. This project uses only the `sample100/` files, confirmed to be libCacheSim's own `traceConv -s 0.01` object-ID-based subsampling (full request sequences retained for ~1% of objects, not naive 1-in-100 request subsampling — verified empirically in `docs/decision_log.md` Finding 2, since that distinction matters directly for frequency/recency-dependent features and labels).

To fetch the six clusters this project uses, from wherever you intend to point `TWITTER_TRACE_ROOT` at:

```bash
mkdir -p twitter_traces/sample100 && cd twitter_traces/sample100
for c in cluster3 cluster10 cluster45 cluster49 cluster50 cluster53; do
    wget "https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/twitter/sample100/${c}.oracleGeneral.sample100.zst"
done
cd -
```

(To list every cluster available instead of just these six: `wget -q -O - https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/twitter/sample100/ | grep -oP 'cluster\d+\.oracleGeneral\.sample100\.zst'`.)

Then point every script at the directory you downloaded into. This is the one thing you need to configure for the whole real-trace pipeline, and it's centralized in a single gitignored file so you never have to touch individual scripts:

```bash
cp env.example.sh env.sh
```

Edit `env.sh` and set `TWITTER_TRACE_ROOT` to the absolute path of the directory you downloaded the six `.zst` files into:

```bash
export TWITTER_TRACE_ROOT="/absolute/path/to/twitter_traces/sample100"
```

Every `.sbatch` job under `slurm/` that touches the raw traces sources `env.sh` automatically if it exists (right after `cd "${SLURM_SUBMIT_DIR}"`) and will fail immediately with a clear message if `TWITTER_TRACE_ROOT` is still unset — it will not silently fall back to any hardcoded path. If you're running a script directly instead of via `sbatch`, source it yourself first:

```bash
source env.sh
python scripts/evaluate_real_policies.py
```

Scripts expect files named `<cluster>.oracleGeneral.sample100.zst` directly under `$TWITTER_TRACE_ROOT`.

Cache capacities used throughout (bytes), matched to each cluster's own working set:

| Cluster | Capacity (bytes) |
|---|---:|
| cluster3 | 12,673 |
| cluster10 | 55,068 |
| cluster45 | 96,548 |
| cluster49 | 541,789 |
| cluster50 | 3,550,914 |
| cluster53 | 921,373 |

### 1. Generate Real-Trace Counterfactual Labels (optional — already provided)

The counterfactual-label CSVs for all six clusters are already committed under `results/real_trace/` (see [Data and Checkpoints Included in This Repository](#data-and-checkpoints-included-in-this-repository)), so this step is only needed if you want to regenerate them from the raw traces yourself. Requires `TWITTER_TRACE_ROOT` set as above.

```bash
python scripts/generate_real_labels.py \
    --trace "$TWITTER_TRACE_ROOT/cluster3.oracleGeneral.sample100.zst" \
    --capacity 12673 \
    --horizon 500 \
    --max-records 500000 \
    --output results/real_trace/cluster3_horizon500.csv
```

Repeat per cluster with its own capacity from the table above. The script streams rows to disk and resumes automatically if interrupted (e.g., by a Slurm walltime cutoff) — re-running the identical command continues from the last completed row rather than restarting. `--horizon 500` matches what was used throughout this project's real-data results (500-request counterfactual continuation, versus 100 for the synthetic pipeline — see the report's Appendix on counterfactual labeling for why).

Corresponding Slurm jobs (one per cluster, or a combined one for cluster3/cluster10): `slurm/real_trace_labels.sbatch`, `slurm/cluster45_labels.sbatch`, `slurm/cluster49_labels.sbatch`, `slurm/cluster50_labels.sbatch`, `slurm/cluster53_labels.sbatch`, `slurm/cluster45_finish.sbatch`, `slurm/cluster10_finish.sbatch`, `slurm/cluster10_budget.sbatch`.

### 2. Train Models (no raw trace access needed)

These scripts read only the already-committed label CSVs under `results/real_trace/` and do not need `TWITTER_TRACE_ROOT` or the raw traces at all. This is normally the fastest way to reproduce a missing checkpoint (see [Data and Checkpoints Included in This Repository](#data-and-checkpoints-included-in-this-repository) for which checkpoints are not already committed).

Single-cluster MLP (trained on cluster3, early-stopped on a held-out slice of cluster3's own rows — cluster10/cluster45 are genuinely unseen):

```bash
python scripts/train_real.py
```

Writes `models/mlp_real_multioutput_v1.pt`.

GBDT, same training/held-out discipline, architecture-only change:

```bash
python scripts/train_real_gbdt.py
# or, with the is_first_sighting feature added:
python scripts/train_real_gbdt.py --feature-set first_sighting
```

Writes `models/gbdt_real_multioutput_v1.joblib` (or `..._firstsighting_v1.joblib`).

MMoE (same discipline; per-task gating over a shared expert pool):

```bash
python scripts/train_real_mmoe.py
```

Pooled variants (cluster3+cluster45 in training; cluster45 is then in-sample, not a held-out comparison, for that specific checkpoint — see the report's RQ3 discussion and the zero-shot table's single-cluster restriction):

```bash
python scripts/train_real_pooled.py
python scripts/train_real_gbdt_pooled.py
python scripts/train_real_mmoe_pooled.py
```

Corresponding Slurm jobs: `slurm/train_real.sbatch`, `slurm/train_real_gbdt.sbatch`, `slurm/train_real_gbdt_firstsighting.sbatch`, `slurm/train_real_mlp_firstsighting.sbatch`, `slurm/train_real_mmoe.sbatch`, `slurm/train_real_pooled.sbatch`, `slurm/train_real_gbdt_pooled.sbatch`, `slurm/train_real_mmoe_pooled.sbatch`, `slurm/train_real_cluster49.sbatch`.

### 3. Evaluation

**Label-only diagnostics (no raw trace needed):**

```bash
python scripts/analyze_real_objectives.py
python scripts/evaluate_decisions.py
```

**Live-replay evaluation (requires raw traces and `TWITTER_TRACE_ROOT`):**

```bash
python scripts/evaluate_real_policies.py
python scripts/evaluate_objective_switch.py
python scripts/measure_inference_cost.py
python scripts/blend_weights_mlp.py
```

`blend_weights_mlp.py` additionally requires `models/mlp_real_multioutput_v1.pt` to already exist (train it first via `scripts/train_real.py`); it fine-tunes that checkpoint on a slice of cluster10 and interpolates between the two in weight space.

Corresponding Slurm jobs: `slurm/evaluate_real_policies.sbatch`, `slurm/p0_evaluate_real_policies.sbatch`, `slurm/p0_evaluate_decisions.sbatch`, `slurm/p0_evaluate_objective_switch.sbatch`, `slurm/p0_measure_inference_cost.sbatch`, `slurm/blend_weights_mlp.sbatch`.

### Generating Report Figures

```bash
python scripts/plot_cluster_sizes.py
python scripts/plot_presentation_figures.py
```

`plot_cluster_sizes.py` reads the committed label CSVs directly and will reflect any change you make to them.

**`plot_presentation_figures.py` does not recompute its numbers from the result CSVs — several of its panels hardcode specific values transcribed by hand from the corresponding finding in `docs/decision_log.md`** (each plotting function's docstring names the finding it came from). If you re-run the pipeline and get different numbers, this script will keep plotting the old ones until you update its hardcoded arrays to match; it will not silently stay correct on its own.

## Data and Checkpoints Included in This Repository

Per the assignment's requirement to include "model checkpoints (or a script that reproduces them)," the table below is the authoritative list of what's already committed versus what must be regenerated using the commands above before a dependent script will run.

**Already committed (no action needed):**
- `results/real_trace/<cluster>_horizon500*.csv` — counterfactual labels for all six clusters.
- All real-data result/diagnostic CSVs under `results/real_trace/` (policy evaluations, AUC diagnostics, feature correlations, inference-cost measurements, etc.) and all synthetic results under `results/`.
- `models/mlp_multioutput_v1.pt`, `models/mlp_hits_v1.pt`, `models/mlp_bytes_v1.pt`, `models/mlp_frequency3.pt` — synthetic-pipeline checkpoints.
- `models/gbdt_real_multioutput_v1.joblib`, `models/gbdt_real_multioutput_firstsighting_v1.joblib`, `models/gbdt_real_multioutput_pooled_v1.joblib` — real-data GBDT checkpoints.

**Not committed — regenerate before running a script that loads them** (`.pt`/`.pth`/`.ckpt` checkpoints are gitignored; these were trained during the project but the checkpoint files themselves were not kept in version control):
- `models/mlp_real_multioutput_v1.pt` — the primary real-data MLP used throughout RQ1–RQ3 and by `blend_weights_mlp.py`. Regenerate with `python scripts/train_real.py` (needs only the committed label CSVs, no raw trace).
- Any MMoE or pooled-MLP checkpoint (`train_real_mmoe.py`, `train_real_pooled.py`, `train_real_mmoe_pooled.py`, `train_real_cluster49.sbatch`'s cluster49-trained checkpoint) — regenerate with the corresponding script in step 2 above, same no-raw-trace-needed caveat.

## Configuration

Most experiment settings are defined in the corresponding Python scripts or exposed as command-line arguments.

| Setting | Where to change it |
|---|---|
| Workload configurations and seeds | `scripts/generate_experiments.py` |
| Request count and counterfactual horizon | `generate_experiments.py` CLI |
| Cache and admission-policy behavior | `src/cache_research/core.py` |
| Feature extraction and labels | `src/cache_research/dataset.py` |
| Model architecture and training parameters | `scripts/train.py`, `scripts/train_real*.py` |
| Objective preferences and write penalties | `scripts/evaluate_policies.py`, `scripts/evaluate_real_policies.py` |
| Real-trace file locations | `env.sh` (`TWITTER_TRACE_ROOT`) — see [Real-Trace Data Access](#real-trace-data-access) |
| Figure formatting and output paths | `scripts/make_figures.py`, `scripts/plot_cluster_sizes.py`, `scripts/plot_presentation_figures.py` |

Inspect available command-line arguments with:

```bash
python scripts/generate_experiments.py --help
python scripts/train.py --help
python scripts/analyze_objectives.py --help
python scripts/evaluate_policies.py --help
python scripts/generate_real_labels.py --help
python scripts/train_real_gbdt.py --help
```

## Tests

Run all available unit tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover core cache behavior, frequency-based admission, the O(1) FeatureTracker, and counterfactual functionality.

Run the tests after modifying cache logic, admission policies, or dataset generation.

## Running on Slurm

The `slurm/` directory has one `.sbatch` job per script above (synthetic-pipeline scripts use `conda activate cad`; real-trace-pipeline scripts use a plain virtualenv at `~/cad-venv` with `module load python/3.12.1` — either environment works as long as `requirements.txt` is installed into it, set up whichever matches the script you're submitting).

**Before submitting any job, you must fill in your own account:** every script's `#SBATCH --account=YOUR_ACCOUNT_HERE` line is a placeholder — replace it with your own Great Lakes (or other Slurm cluster) allocation name, and adjust `--partition` if needed. This was intentionally scrubbed from the scripts before submission.

```bash
mkdir -p logs
sbatch slurm/<script_name>.sbatch
```

Job output and error logs are written under `logs/`.

## Common Issues

**`ModuleNotFoundError: cache_research`**

Run commands from the repository root and set:

```bash
export PYTHONPATH=src
```

**Missing experiment files**

Generate the datasets, then run:

```bash
python scripts/audit.py
```

**Missing model checkpoint**

For the synthetic pipeline, train the shared model first:

```bash
python scripts/train.py --targets all --device cpu
```

For the real-trace pipeline, see [Data and Checkpoints Included in This Repository](#data-and-checkpoints-included-in-this-repository) — most missing checkpoints can be regenerated with `python scripts/train_real.py` (or the corresponding `train_real_*.py` script) using only the already-committed label CSVs, no raw trace access needed.

**Missing normalization scales**

Run:

```bash
python scripts/analyze_objectives.py --split train
```

**`${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh...}: parameter null or not set`**

You haven't created `env.sh` yet, or ran a script directly without sourcing it first. See [Real-Trace Data Access](#real-trace-data-access): `cp env.example.sh env.sh`, edit it, then either resubmit the Slurm job (which sources it automatically) or `source env.sh` before running the script directly.

**`FileNotFoundError` pointing at a trace path you don't recognize**

`TWITTER_TRACE_ROOT` in your `env.sh` doesn't point at a directory containing the expected `<cluster>.oracleGeneral.sample100.zst` files. Double-check the path and that the six clusters were actually downloaded there — see [Real-Trace Data Access](#real-trace-data-access).

**CUDA is unavailable**

Use:

```bash
--device cpu
```

**Slurm job fails during submission**

Check the `--account` (must be filled in — see [Running on Slurm](#running-on-slurm)), `--partition`, resource requests, and environment-activation command in the `.sbatch` file. The supplied scripts are configured for the University of Michigan Great Lakes cluster and may require further adjustment elsewhere.

**Figures cannot be generated**

Check that the required objective analysis, model-training results, and policy evaluations have been generated first. For `plot_presentation_figures.py` specifically, note that most panels are hand-transcribed from `docs/decision_log.md` rather than read live from the result CSVs (see [Generating Report Figures](#generating-report-figures)).

## Contributing and Development

When modifying the project:

- Make cache or admission-policy changes in `core.py`.
- Make trace-generation changes in `synthetic.py`.
- Update dataset features and labels in `dataset.py` (synthetic) or `generate_real_labels.py` (real trace).
- Update model architecture and training in `train.py`, `train_real.py`, `train_real_gbdt.py`, or `train_real_mmoe.py`.
- Update policy comparisons and evaluation metrics in `evaluate_policies.py` or `evaluate_real_policies.py`.
- Run unit tests before regenerating dependent artifacts.

Keep generated datasets, checkpoints, results, and logs separate from source changes when committing to Git.

## Further Documentation

- `docs/decision_log.md` — running record of assumptions, commands, results, and findings, including the exact derivation of every number reported in the final report.
- The final report (separate repository, not part of this bundle) explains the research questions, design decisions, results, and limitations in full.

---
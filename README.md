# Learned Multi-Objective Cache Admission

A Python implementation of a byte-capacity cache simulator, synthetic workload generation, counterfactual dataset construction, learned admission policies, and experimental evaluation.

Developed for CSE 598: Learning-Enabled Systems at the University of Michigan.

## Getting Started

### Requirements

- Python 3.11 recommended
- Conda (recommended) or a Python virtual environment
- Slurm (optional, for running jobs on a compute cluster)

### Installation

Clone the repository:

```bash
git clone https://github.com/rsk1707/sys.admit.git
cd sys.admit
```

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

## Repository Structure

```text
cache-admission/
├── src/
│   └── cache_research/
│       ├── core.py
│       ├── synthetic.py
│       └── dataset.py
├── scripts/
│   ├── generate_experiments.py
│   ├── audit.py
│   ├── analyze_objectives.py
│   ├── train.py
│   ├── evaluate_policies.py
│   └── make_figures.py
├── slurm/
│   ├── generate_experiments.sbatch
│   ├── train.sbatch
│   └── evaluate_policies.sbatch
├── tests/
├── dataset/
│   └── experiments/
│       ├── train/
│       ├── val/
│       └── test/
├── models/
├── results/
├── logs/
├── requirements.txt
└── README.md
```

### Main Components

| File | Purpose |
|---|---|
| `src/cache_research/core.py` | LRU cache implementation, admission policies, metrics, and replay functionality |
| `src/cache_research/synthetic.py` | Synthetic request-trace generation |
| `src/cache_research/dataset.py` | Feature extraction and counterfactual dataset generation |
| `scripts/generate_experiments.py` | Generate configured experiment datasets |
| `scripts/audit.py` | Validate experiment artifacts and metadata |
| `scripts/analyze_objectives.py` | Analyze consequence labels and generate normalization scales |
| `scripts/train.py` | Train single-target or multi-output neural networks |
| `scripts/evaluate_policies.py` | Replay and evaluate admission policies |
| `scripts/make_figures.py` | Generate evaluation figures |

## Running the Project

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

## Configuration

Most experiment settings are defined in the corresponding Python scripts or exposed as command-line arguments.

| Setting | Where to change it |
|---|---|
| Workload configurations and seeds | `scripts/generate_experiments.py` |
| Request count and counterfactual horizon | `generate_experiments.py` CLI |
| Cache and admission-policy behavior | `src/cache_research/core.py` |
| Feature extraction and labels | `src/cache_research/dataset.py` |
| Model architecture and training parameters | `scripts/train.py` |
| Objective preferences and write penalties | `scripts/evaluate_policies.py` |
| Figure formatting and output paths | `scripts/make_figures.py` |

Inspect available command-line arguments with:

```bash
python scripts/generate_experiments.py --help
python scripts/train.py --help
python scripts/analyze_objectives.py --help
python scripts/evaluate_policies.py --help
```

## Tests

Run all available unit tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover core cache behavior, frequency-based admission, and counterfactual functionality.

Run the tests after modifying cache logic, admission policies, or dataset generation.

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

Train the shared model first:

```bash
python scripts/train.py --targets all --device cpu
```

**Missing normalization scales**

Run:

```bash
python scripts/analyze_objectives.py --split train
```

**CUDA is unavailable**

Use:

```bash
--device cpu
```

**Slurm job fails during submission**

Check the `--account`, `--partition`, resource requests, and Conda activation commands in the appropriate `.sbatch` file. The supplied scripts are configured for the University of Michigan cluster environment and may require adjustments elsewhere.

**Figures cannot be generated**

Check that the required objective analysis, model-training results, and validation policy evaluations have been generated.

## Contributing and Development

When modifying the project:

- Make cache or admission-policy changes in `core.py`.
- Make trace-generation changes in `synthetic.py`.
- Update dataset features and labels in `dataset.py`.
- Update model architecture and training in `train.py`.
- Update policy comparisons and evaluation metrics in `evaluate_policies.py`.
- Run unit tests before regenerating dependent artifacts.

Keep generated datasets, checkpoints, results, and logs separate from source changes when committing to Git.

---

**Repository:** https://github.com/rsk1707/sys.admit

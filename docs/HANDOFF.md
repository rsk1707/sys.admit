# Handoff: `feedback/chkpt2-final-experiments`

What this branch changed after Checkpoint 2, what is deferred, what still blocks reproduction, and what to do next.

---

## P0 — Done (professor Checkpoint 2 feedback)

| Item | What changed |
|---|---|
| Tuned frequency / size baselines | Real (and synthetic) policy eval sweeps Always Admit, `frequency_k` for k=1..5, and size percentiles — not only `FrequencyThreshold(3)` |
| Decision-level AUC hygiene | Class balance per cluster; frequency-alone AUC; zeros handled the same way for every scorer (`evaluate_decisions.py` + diagnostics CSV) |
| Byte proxy `ΔB̂ = ΔĤ × size` | `--byte-proxy` on decision / policy / switch scripts (no retrain) |
| Mid-trace switch collapse | Utility threshold calibration (`U > τ`) so hits-only does not admit nothing; uncalibrated ablation retained |
| Feature extraction cost | O(1) `FeatureTracker` (per-object hash state) instead of full-history scan; wired into learned policy and label generation |
| Inference cost realism | NumPy forward pass vs Torch; tracker vs scan scaling curves (`measure_inference_cost.py`) |

---

## P1 — Done (presentability / C1–C2 promises)

| Item | What changed |
|---|---|
| Held-out synthetic **test** split | `evaluate_policies.py --split test` (previously val-only) |
| Synthetic churn | `churn_phases` / `one_hit_fraction` in the Zipf generator + `generate_experiments.py` flags |
| Horizon vs eviction age | `analyze_eviction_horizon.py` compares label horizons (100 / 500) to observed LRU eviction ages |
| Longer real policy windows | Feasible now that features are O(1); same real policy script, larger `--window` |

---

## P2 — Deferred

| Item | Why deferred |
|---|---|
| Full libCacheSim integration | Custom LRU + `oracleGeneral` already supports the evaluation story; not required to answer C2 feedback |
| Meta CacheLib flash traces | Write cost remains an application-level admitted-bytes proxy on Twitter DRAM traces |
| Pool multi-cluster training | Useful for RQ3 breadth; not needed for P0 |
| TinyLFU / AdaptSize via libCacheSim | Same as libCacheSim defer; tuned frequency/size sweeps are the baseline pack here |
| Full real-label regeneration | Existing horizon-500 CSVs are the expensive artifact; `FeatureTracker` matches `extract_features` (unit-tested) |

---

## Blockers for reproducing real-trace runs

The existing `main` alone is not enough to re-run Checkpoint 2 real-trace numbers. The same gaps blocked local runs on this machine and would block anyone who only clones the git tree:

- **Twitter** `sample100` **traces** — input to policy / switch / cost / horizon scripts. Intended location: e.g. `.../twitter_traces/sample100/cluster{3,10,45}.oracleGeneral.sample100.zst` (`TRACE_ROOT` is still hardcoded in several scripts).
- **Real label CSVs** — scales, decision AUC, switch calibration. Intended location: `results/real_trace/cluster3_horizon500.csv`, `cluster10_horizon500_budget.csv`, `cluster45_horizon500.csv`.
- **Real model checkpoint** — frozen predictor for all real eval. Intended location: `models/mlp_real_multioutput_v1.pt`.
- `zstandard` — decode `.zst` oracleGeneral files. Now listed in `requirements.txt`; must be installed in the env.

Synthetic path is largely self-contained in-repo (`dataset/experiments/`, `models/mlp_multioutput_v1.pt`, `results/objectives/train/scales.json`).

---

## What to do Next !!

P0/P1 are **implemented on this branch**; the remaining work is mostly **run + land artifacts**, not more feature code.

1. **Pull this branch** and confirm the blockers above are satisfied on your machine (traces readable, label CSVs + `mlp_real_multioutput_v1.pt` in place, `zstandard` installed).
2. **Run P0 evals and push results** under `results/real_trace/`:
   - `evaluate_decisions.py` (with and without `--byte-proxy`)
   - `evaluate_real_policies.py` (with and without `--byte-proxy`)
   - `evaluate_objective_switch.py` (calibrated, plus `--no-calibrate` ablation)
   - `measure_inference_cost.py`
3. **Run P1 if time**:
   - synthetic held-out test: `evaluate_policies.py --split test`
   - optional churn generate/eval
   - `analyze_eviction_horizon.py` on synthetic + real clusters
   - optional larger `--window` on real policy eval
4. **Skip P2** unless P0/P1 runs are done and there is spare walltime.
5. **Optional follow-up**: make `TRACE_ROOT` an env var / CLI flag so paths are not hardcoded to one scratch tree; commit or document where labels/checkpoint live so `main`+artifacts can reproduce.

**Watch for:** learned vs `frequency_1` / `frequency_2` / `always_admit` on cluster10; calibrated hits-only write ratio not stuck near 0; frequency-alone AUC vs model AUC on cluster10; NumPy ≪ Torch and tracker flat vs history length.

---

## Code index (this branch)

| Path | Role |
|---|---|
| `src/cache_research/core.py` | `FeatureTracker` |
| `src/cache_research/learned.py` | Shared policy, NumPy MLP, threshold calibration |
| `src/cache_research/synthetic.py` | Churn / one-hit Zipf |
| `scripts/evaluate_*.py`, `measure_inference_cost.py` | P0 real + synthetic eval updates |
| `scripts/generate_experiments.py`, `generate_real_labels.py` | Churn flags; tracker in labeling |
| `scripts/analyze_eviction_horizon.py` | P1 horizon diagnostic |
| `tests/test_feature_tracker.py`, `tests/test_synthetic_churn.py` | Equivalence / churn smoke tests |
| `requirements.txt` | Adds `zstandard` |

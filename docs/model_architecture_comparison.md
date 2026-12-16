# Model Architecture Comparison: MLP, GBDT, MMoE

Summary of the architecture-experimentation work on `rsk-model-experimentation`,
written for folding into the final report. Full blow-by-blow (every run,
every bug, every intermediate number) is in `docs/decision_log.md`,
Findings 26-45; this document is the distilled, report-ready version.

## 1. Motivation

The baseline shared predictor (Checkpoint 2) is a single MLP with one
hidden layer feeding both `net_hit_benefit` and `net_byte_hit_benefit`
heads. Diagnostics after Checkpoint 2 (decision_log.md Finding 28) traced
part of its uneven generalization to that shared layer: both targets are
forced through one fixed combination of hidden units, so a held-out
cluster whose object-size distribution differs in shape from the training
cluster gets whatever mixture happened to suit training, not something
tuned to its own shape.

This motivated testing two alternative architectures behind the same
decision layer and evaluation pipeline, to see whether the choice of
*predictor* architecture -- independent of the decision layer, which is
unchanged throughout -- affects how well RQ1's "one shared representation,
many objectives" claim holds up:

- **GBDT**: two independent `HistGradientBoostingRegressor`s (one per
  target). No shared representation at all -- this also doubles as the
  "separate objective-specific learned models" baseline the proposal asks
  for, but does not test RQ1's shared-representation claim the way the
  MLP or MMoE does.
- **MMoE** (Ma et al., 2018): a shared pool of 8 expert subnetworks
  (`Linear(9,32)->ReLU` each), with a separate gating network per target
  that learns to mix the shared experts differently per objective. Still
  "one shared representation" in RQ1's sense -- only the per-task
  *combination* of it is allowed to differ.

Both were also tried under two training regimes:
- **Single-cluster**: trained on `cluster3` only (the same data and split
  discipline as the original MLP baseline); `cluster10` and `cluster45`
  both genuinely held out.
- **Pooled**: trained on `cluster3`+`cluster45` concatenated; only
  `cluster10` remains genuinely held out. A real trade-off, decided
  explicitly rather than defaulted: pooling buys more training diversity
  at the cost of one fewer held-out cluster for RQ3.

All five resulting variants (MLP single/pooled, GBDT single/pooled, MMoE
single/pooled) share the same 9 input features, the same counterfactual
labels, the same decision layer, and the same evaluation scripts -- only
the predictor itself changes between them.

One feature-engineering idea (`is_first_sighting`, a derived boolean
flagging never-before-seen objects) was also tried for both MLP and GBDT,
targeting a specific sentinel-value confound diagnosed in
`time_since_last_access`. It is **not** part of the architecture
comparison below because it did not clear the bar on either architecture
it was tried on (Section 5).

## 2. Headline result: no learned variant beats `always_admit` on a genuinely held-out cluster

This is the single most important finding from this round of work and
should be stated plainly in the report, not buried. Across all three
architectures, both training regimes, and both the `hits` and `bytes`
decision-layer objectives, **every learned variant underperforms the
trivial `always_admit` baseline on every cluster that was not in its own
training data.** The only cluster where any learned model wins is
`cluster3`, the common training cluster, where GBDT (single-cluster) is
consistently the strongest.

### Table 1: Live-replay policy outcomes, `write_weight=0.0` (no write-cost penalty)

**`hits` preference (`hit_rate`):**

| cluster | always\_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | MMoE pooled |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.6405 | 0.7107 | 0.6891 | **0.7202** | 0.7105 | 0.6946 | 0.6915 |
| cluster10 (held out) | 0.5001 | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* |
| cluster45 (held out / in-sample for pooled†) | 0.4735 | 0.4574 | 0.4720 | 0.4569 | 0.4687† | 0.4628 | 0.4727† |

**`bytes` preference (`byte_hit_rate`):**

| cluster | always\_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | MMoE pooled |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.5685 | 0.5942 | 0.5739 | **0.6022** | 0.5926 | 0.5780 | 0.5680 |
| cluster10 (held out) | 0.5001 | 0.1150 | 0.4800 | 0.1145 | 0.5001‡ | 0.1251 | 0.4447 |
| cluster45 (held out / in-sample for pooled†) | **0.4535** | 0.3405 | 0.4376 | 0.3606 | 0.4410† | 0.3818 | 0.4512† |

\* Pre-existing collapse to an `always_admit`-equivalent decision, present
in every variant -- not newly introduced by any of this round's changes.
† Pooled-training numbers on `cluster45` are in-sample (it is training
data for the pooled variant), not a held-out comparison -- shown for
completeness, not as a counterexample to the headline claim.
‡ Degenerate: this number matches `always_admit` because the policy
accepts literally every request (`accepted_decision_rate=1.0`), not
because it made a good decision. See Section 4.

### Table 2: Live-replay policy outcomes, `write_weight=1.0` (write-cost penalized)

Under write-cost pressure the picture changes shape rather than simply
scaling down. On the `bytes` preference, every architecture's held-out
write-volume collapses toward **zero admission** on both held-out
clusters -- not a meaningful cost/benefit trade-off, a shutdown.

| cluster | metric | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single |
|---|---|---|---|---|---|---|
| cluster3 (train) | byte\_hit\_rate, write\_ratio | **0.346, 0.0028** | 0.287, 0.0014 | 0.0, 0.0 | 0.0, 0.0 | 0.273, 0.0012 |
| cluster10 (held out) | byte\_hit\_rate, write\_ratio | 0.074, 0.074 | 0.0, 0.0 | 0.0, 0.0 | 0.0, 0.0 | 0.0, 0.0 |
| cluster45 (held out / in-sample†) | byte\_hit\_rate, write\_ratio | 0.048, 0.039 | 0.013, 0.006 | 0.0015, 0.0007 | ~0, ~0 | 0.0023, 0.0005 |

The one genuine, non-degenerate write-cost trade-off in the entire sweep
is **MLP (single-cluster) on its own training cluster**: a 99.3%
write-volume reduction versus `always_admit` (0.0028 vs. 0.4315) while
retaining 61% of its byte-hit-rate (0.346 vs. 0.569). GBDT collapses to
rejecting everything on this same cell instead -- a real architecture
difference, not noise.

On `cluster10`'s `hits` preference at `write_weight=1.0`, several
variants (MLP single, MMoE single) land on the *losing* side of the
trade-off: write volume barely drops from the `always_admit` baseline
(0.4998 vs. 0.4999) while hit rate collapses (0.147-0.162 vs. 0.500) --
paying almost the full write cost for a much worse hit rate.

## 3. Row-level AUC is not a reliable proxy for policy quality -- two distinct mechanisms, not one

The project's row-level diagnostic (AUC of predicted vs. true
counterfactual benefit) was repeatedly a poor predictor of live-replay
outcome in this round, in both directions, via two different mechanisms.
Both are worth separating clearly in the report, since "AUC doesn't
predict policy quality" is not a single finding here -- it is at least
two different failure modes.

**Mechanism A -- degenerate output scale masks a real ranking skill.**
Pooling `cluster45` into GBDT's training data moved `cluster10`'s
byte-benefit AUC from 0.126 (catastrophic) to **0.997** (the single
largest AUC movement anywhere in the project). At the live-replay level
this improvement is completely wasted: the policy at the standard
zero-threshold accepts **100% of requests** (`accepted_decision_rate=1.0`),
numerically identical to `always_admit`. Root cause, confirmed from the
labels directly: `cluster10`'s byte-benefit target has **zero true
negative rows** (every row is positive-benefit or exactly zero), and the
pooled GBDT predicts a positive value for every single row. AUC only has
to rank the zero-labeled rows below the positive ones to score well --
it says nothing about whether the predicted values straddle zero in a
way a threshold rule can use. Even an oracle-calibrated threshold (using
the true labels directly) could not recover a real decision boundary
from this output distribution (`match_rate_oracle_tau` = 0.5006, barely
above chance).

**Mechanism B -- AUC and live outcome diverge in the model's favor, not
against it.** MMoE's whole architectural motivation (Section 1) was
improving `cluster45`'s byte-benefit AUC. It did not: 0.597 (MLP) ->
0.531 (MMoE), slightly worse. But at the live-replay level, MMoE is the
**best-performing architecture on cluster45** across `hits`, `bytes`,
and `balanced` at `write_weight=0.0` (e.g. `byte_hit_rate` 0.382 vs.
MLP's 0.340 and GBDT's 0.361) -- despite having the worst AUC of the
three there. The row-level comparison would have missed this win
entirely. (Caveat: MMoE is sized at ~3-4k parameters vs. the baseline
MLP's 770, not parameter-matched, so this result conflates "gating
helped" with "more capacity helped" -- it is a real, measured result
either way, just not a clean isolation of the architectural idea alone.)

**Recommendation for the report:** lead any architecture or training-regime
comparison with the live-replay policy table, and present AUC as a
secondary diagnostic, not the other way around.

## 4. A cross-architecture decision-layer degeneracy, confirmed independently three times

Under `balanced`/`hits` preferences at `write_weight=1.0` on `cluster45`,
**three independently trained models across two architectures** --
GBDT (single-cluster), GBDT (pooled), and MMoE (pooled) -- converge on
**bit-identical** admission decisions, which are themselves bit-identical
to the plain `size_p25_10` heuristic baseline (admit only if object size
is below the 25th percentile). Likely mechanism: `object_size` enters
the decision-layer utility linearly through the write-cost term; once
`write_weight` is large enough relative to the predicted benefit terms'
own scale, the admission rule reduces to a pure size threshold regardless
of what any model's benefit head predicts. This is a property of the
**decision layer's utility formula**, not of any one predictor's
quality -- worth reporting as a clean illustration of a weighted-sum
decision rule degenerating under one extreme of its own weight range,
independent of architecture.

## 5. Rejected fix: `is_first_sighting` feature

A sentinel-value confound was diagnosed in `time_since_last_access`
(decision_log.md Finding 36): the same encoded value means "genuinely
stale" on `cluster3` but "never seen before" on `cluster10`, and the
model learns `cluster3`'s meaning. A derived boolean feature
(`is_first_sighting = (historical_frequency == 0)`) was added to both MLP
and GBDT to disambiguate the two cases, using data already present (no
new labels needed). Result on both architectures: **rejected.**

- **GBDT**: a complete no-op -- every output value bit-identical to the
  baseline. Likely explanation: the derived feature is a deterministic
  threshold function of `historical_frequency`, which the model already
  had; a tree splitter can already isolate exactly that subset by
  splitting the raw feature, so the engineered column adds no reachable
  partition it didn't already have.
- **MLP**: a real regression. `cluster10`'s byte-benefit AUC -- the
  single strongest number anywhere in the project -- fell from 0.970 to
  0.551 (near-random), and the live-replay outcome moved the same
  direction (not just a row-level artifact).

Not adopted for either architecture. Not treated as "needs more tuning" --
logged and closed as a negative result.

## 6. What is and isn't symmetric across the three architectures

| | single-cluster | pooled (cluster3+45) | is\_first\_sighting |
|---|---|---|---|
| MLP | done | done | done (rejected: regression) |
| GBDT | done | done | done (rejected: no-op) |
| MMoE | done | done | n/a (not tried; rejected on the other two) |

The comparison grid above (Tables 1-2) is now complete across all three
architectures and both training regimes.

## 7. Suggested framing for the final report

- Lead with Section 2's headline (`always_admit` wins on every held-out
  cluster) as a primary, not secondary, result -- it directly bears on
  RQ1/RQ3 and is exactly the kind of negative finding the project's
  methodology asks to report rather than tune away.
- Use Section 3's two mechanisms as RQ2 evidence that aggregate ranking
  metrics and deployed decision quality can diverge in either direction,
  not just that "AUC is imperfect."
- Section 4's decision-layer degeneracy is report-worthy independent of
  which predictor architecture is chosen -- it's a property of the
  weighted-sum utility formula CLAUDE.md already flagged as unproven
  ("do not assume a weighted sum is best").
- GBDT (single-cluster) is the strongest predictor on the training
  cluster specifically, across both preferences -- worth naming as the
  practical pick if a single architecture must be chosen for cluster3-like
  workloads, while being explicit that this is not a generalization
  claim.

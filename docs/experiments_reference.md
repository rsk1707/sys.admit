This is a lot of ground — eleven distinct experiments/tests across synthetic and real data. I'll group them as: synthetic RQ-tests (3), real-data infrastructure/validation tests (5), and real-data RQ-tests (3), each with your seven questions answered in order.

# Synthetic data

## 1. RQ1 — Shared vs. specialized vs. constant-mean models

**1. What/how:** Trained three model variants on the pooled 54-trace synthetic training split (18 workload configs × seeds): a shared two-output MLP predicting both `net_hit_benefit` and `net_byte_hit_benefit` jointly, two separate single-output MLPs (same hidden width, one per target), and a constant-mean baseline. Evaluated all three on the 36-trace validation split.

**2. Purpose:** Test whether one model can carry both consequences without an accuracy cost — a precondition for the whole "decouple prediction from decision" architecture being worth building.

**3. Metrics:** RMSE and MAE (root-mean-squared / mean-absolute error) between predicted and actual labels, in native units (hits, bytes). Lower is better; RMSE penalizes large misses more.

**4. Expected:** Positive = shared RMSE ≈ specialized RMSE (sharing nearly free). Negative = shared model meaningfully worse (sharing costs real accuracy, weakening RQ1's premise).

**5. Actual:** Shared: 0.5294 (hit) / 26.8692 (byte), 834 params. Specialized: 0.5293 / 26.8895, 1,538 params combined. Constant: 0.5787 / 28.8098. Shared ≈ specialized, both beat constant.

**6. Takeaway:** Sharing costs essentially nothing here, at roughly half the parameters.

**7. Next steps:** Established the shared model as the default architecture for everything downstream, including the real-data proof of concept. Explicitly left open whether this holds on unseen workloads/end-to-end decisions — tested separately (items 3, 10 below).

## 2. RQ2 — Label-level correlation (hit vs. byte benefit)

**1. What/how:** For each of 36 validation traces, computed Pearson correlation between `net_hit_benefit` and `net_byte_hit_benefit` across all labeled examples, plus sign-disagreement rate (fraction where the two labels' signs differ, including zero-vs-nonzero).

**2. Purpose:** Test RQ2's core premise directly — are the two objectives actually distinct, or redundant?

**3. Metrics:** Pearson correlation (−1 to 1); sign-disagreement % (how often admitting helps one objective and hurts the other).

**4. Expected:** Moderate correlation with real disagreement = objectives related-but-distinct, justifying multi-objective modeling. Correlation near 1.0 = objectives nearly redundant on this data.

**5. Actual:** Median correlation ~0.84; median sign-disagreement ~0.20%; disagreement more pronounced at smaller capacities.

**6. Takeaway:** Related but not identical — enough signal to justify separate modeling, but high enough correlation that checkpoint 1 flagged it as a limitation ("hard to tell when multi-objective prediction clearly beats the alternative").

**7. Next steps:** Directly motivated the professor's feedback (is this an artifact of synthetic data?) and the real-data equivalent (item 9), which answered it.

## 3. RQ2 — End-to-end admission policy sweep

**1. What/how:** Used the frozen shared model as a *live* admission policy — at each miss, extract features, predict ∆H/∆B, combine with preference weights (hit/byte/balanced) and a write-cost weight (0, 0.25, 0.5, 1, 2) into a utility score, admit if positive. Replayed across all 36 val traces, LRU eviction fixed, vs. `Always Admit` and `FrequencyThreshold(3)`.

**2. Purpose:** Test whether the decision layer actually works — does changing weights alone (no retraining) move behavior sensibly? Strongest practical test of RQ1 and RQ2 together.

**3. Metrics:** Object hit rate (OHR), byte-hit rate (BHR), admitted-byte ratio (write-cost proxy).

**4. Expected:** Positive = weights move OHR/BHR/write-ratio in sensible directions, competitive with baselines. Negative = weights have little effect, or model underperforms simple heuristics broadly.

**5. Actual:** Zero penalty: hit-focused OHR 75.95%, byte-focused BHR 72.53%, balanced OHR 75.37%/BHR 72.22%/write-ratio 2.58%, vs. `FrequencyThreshold(3)`'s 68.44%/67.57%/19.99%. Raising write-weight 0→1 (balanced): write-ratio 2.58%→0.34%, OHR 75.37%→62.57%.

**6. Takeaway:** Weights alone produced real, directionally sensible operating points with no retraining — supports RQ1; beat an untuned baseline at default weighting — a real, if preliminary, RQ2 result.

**7. Next steps:** Templated directly for the real-data equivalent (item 11). Checkpoint explicitly noted this doesn't establish superiority over *tuned* baselines — still open.

---

# Real data — infrastructure & validation

## 4. Decoder correctness check

**1. What/how:** Decoded the first 10 records of raw `cluster10` using the custom struct decoder; checked whether each record's `next_access_vtime` field correctly pointed to the position of that object's actual next occurrence in the stream.

**2. Purpose:** Verify the binary format assumption before trusting anything built on top of it.

**3. Metrics:** Not numeric — a logical consistency check (does a claimed value match an independently observable fact).

**4. Expected:** Positive = every multi-occurrence object's pointer matches its real next occurrence. Negative = uncorrelated values (wrong struct layout/byte order).

**5. Actual:** Matched exactly for every multi-occurrence object checked (4 pairs, 0-based indexing).

**6. Takeaway:** Decoder is correct — stronger evidence than "values look plausible."

**7. Next steps:** Unblocked every subsequent real-data step.

## 5. Sampling methodology validation

**1. What/how:** Decoded both raw `cluster10` and its `sample100` pre-sampled version; compared total requests, unique objects, mean requests/object.

**2. Purpose:** Determine if `sample100` (used for most of the work, since raw files are 10-100x larger) preserves per-object frequency structure or destroys it.

**3. Metrics:** Ratio of requests dropped vs. ratio of unique objects dropped; stability of mean-reqs/object.

**4. Expected:** Safe = objects and requests drop by the same factor, mean reqs/object unchanged. Unsafe = objects barely drop while mean reqs/object collapses toward 1.

**5. Actual:** Raw: 139,150,615 requests / 69,561,281 objects / mean 2.0004. Sample100: 1,390,771 / 695,235 / mean 2.0004. Both dropped ~100.05x; mean unchanged.

**6. Takeaway:** Confirmed object-ID-based sampling — safe to use.

**7. Next steps:** Enabled using the much smaller `sample100` files for everything downstream.

## 6. Workload characterization (churn + object-size profiling)

**1. What/how:** Decoded the first 500,000 requests of each candidate cluster's `sample100` file; computed cumulative-unique-objects per 50k-request chunk (churn) and object-size mean/stddev/min/max. Run on `cluster10`/`cluster3` first, then 6 more candidates to pick a third cluster.

**2. Purpose:** Deliberately select clusters spanning real workload diversity, responding to feedback item 2 and giving RQ2 genuine variation to test against.

**3. Metrics:** New-object rate per chunk (churn); mean size and coefficient of variation (size diversity).

**4. Expected:** Exploratory — no single correct outcome, just needed real, measurable differences between candidates.

**5. Actual:** `cluster10`: flat 50% new-object rate, mean size ~22B (near-uniform). `cluster3`: churn decays 6.4%→~1.5%, mean size 111.2B (heavy-tailed). `cluster45` (chosen third): churn decays gradually 44.6%→32.5%, mean size 53.3B — intermediate on both raw inputs.

**6. Takeaway:** Real clusters vary enormously — one cluster can't represent "Twitter workloads." (`cluster45`'s later downstream results turned out *not* to be intermediate — a separate, important finding, items 9-11.)

**7. Next steps:** Determined which three clusters every subsequent real-data experiment used.

## 7. Horizon grounding via eviction-age measurement

**1. What/how:** Ran plain LRU replay (no labeling) over real requests at several capacities (1%, 5%, 10%, 25% of working-set size) per cluster, recording request-count-until-eviction for every evicted object. Computed median/p90 per (cluster, capacity).

**2. Purpose:** Test feedback item 7 directly — is horizon=100 (inherited from synthetic) long enough for real eviction dynamics?

**3. Metrics:** Median and p90 eviction age, in requests.

**4. Expected:** Adequate if median/p90 ≈ 100 or less; inadequate if much longer.

**5. Actual:** Even at the smallest capacity per cluster, median eviction age was 5,006 (`cluster10`) and 281 (`cluster3`) — 3-50x longer than 100. `cluster10` was near-FIFO (median≈p90); `cluster3` showed real LRU variability.

**6. Takeaway:** horizon=100 badly undercaptures real eviction consequences everywhere tested. Chose horizon=500 — grounded, tractable, explicitly disclosed as still undercapturing `cluster10` at larger capacities.

**7. Next steps:** horizon=500 used for every real-data label-generation run.

## 8. Real counterfactual label-generation pipeline (systems test)

**1. What/how:** Ran the real-data label pipeline (same `counterfactual()` logic as synthetic, horizon=500) at scale. First attempt (unmodified `copy.deepcopy`-based cloning) took 8,194s on `cluster3` alone and never progressed on `cluster10`. Diagnosed via `top` (CPU ~100%, memory tiny — genuinely computing, not stuck); traced to deepcopy of a growing frequency `Counter`; fixed with shallow copies (verified by the full test suite); rebuilt to stream output with progress logging.

**2. Purpose:** Determine whether real-scale label generation is tractable, and build infrastructure to actually produce it reliably.

**3. Metrics:** Wall-clock time to completion / position reached within a walltime budget; examples generated per unit time.

**4. Expected:** Hoped for roughly linear scaling from the fast synthetic (10k-request) runs.

**5. Actual:** Unfixed: `cluster3` 8,194s (completed, 133,153 examples); `cluster10` never finished. Fixed: cost still grows with trace depth (Counter keeps growing); `cluster10`'s full window projected at 50-70+ hours — infeasible; budget-capped run reached 57% (285,004/500,000 requests, 285,000 examples) in 11 hours. `cluster45`, capped at 1.5h, reached 95,000 examples.

**6. Takeaway:** Cost is driven by trace depth (via policy state size), not just request count — highly cluster-dependent. Streaming + walltime caps turn an unpredictable all-or-nothing process into one that reliably yields usable partial data.

**7. Next steps:** `cluster10`/`cluster45` partial windows are now a named, disclosed limitation. Root cause of a second instance of this problem (`extract_features()`, used in policy evaluation) found but deliberately not fixed — flagged as future/paper-relevant work.

---

# Real data — RQ tests

## 9. RQ2 — Real-data label correlation/sign-disagreement/sparsity

**1. What/how:** Same analysis as item 2, run on real labels for `cluster3`, `cluster10`, `cluster45`.

**2. Purpose:** Test whether real data shows the same hit/byte-benefit relationship synthetic data did — direct answer to feedback items 2 and 3.

**3. Metrics:** Same as item 2 — correlation, sign-disagreement %, zero-label %.

**4. Expected:** Given the professor's suspicion, a plausible result was lower/more variable correlation than synthetic's 0.84, and higher zero-label rates.

**5. Actual:** `cluster10`: correlation 1.0000, sign-disagreement 0.00%, zero-labels 50.00%. `cluster3`: 0.459, 2.01%, 54.79%/53.05%. `cluster45`: 0.5442, 0.0295%, 61.52%/61.50% — not simply intermediate across metrics.

**6. Takeaway:** Real data shows a far wider range than synthetic's single figure. Near-uniform sizes (`cluster10`) collapse the objectives entirely; real diversity (`cluster3`) roughly halves correlation, raises disagreement 10x. Zero-label rates confirm real data is at least as sparse as synthetic. `cluster45` shows the workload→objective-divergence relationship is more complex than churn/size alone predict.

**7. Next steps:** Likely your central RQ2 finding. Motivates studying which workload properties actually drive divergence, and evaluating on multiple real clusters as standard practice, not one.

## 10. RQ1/RQ3 — Real-data proof-of-concept consequence model

**1. What/how:** Trained the same shared-MLP recipe on `cluster3`'s complete real labels (`cache_capacity` excluded after an initial run produced catastrophic nonsense — see below), checked against `cluster3` itself, `cluster10`, and `cluster45`.

**2. Purpose:** Illustrative test of RQ1 (does the architecture work on real data) and RQ3 (does it transfer) — explicitly scoped given only one training cluster.

**3. Metrics:** RMSE/MAE, MLP vs. constant-mean, per target per cluster.

**4. Expected:** Clean positive = beats baseline everywhere. Plausible negative = fails to beat baseline on unseen clusters, especially dissimilar ones.

**5. Actual:** `cluster3` (train): modest wins both targets (1.02 vs 1.09 hit; 256.3 vs 256.8 byte). `cluster10`: hit-benefit strong win (0.34 vs 0.66, 48%); byte-benefit bad loss (76.3 vs 11.7, 6.5x). `cluster45`: modest loss on *both* targets (~5% each) — a third pattern, not a midpoint.

**6. Takeaway:** Hit-benefit shows real transfer; byte-benefit is sensitive to object-size shift, but the clean `cluster10`-only mechanism doesn't fully hold with a third data point. Also surfaced a real lesson: `cache_capacity` is constant per cluster, so it's uninformative in training and catastrophically miscalibrated across clusters — a genuine feature-engineering finding, not just a bug.

**7. Next steps:** Explicitly illustrative, not a generalization claim. Points to needing multiple *training* clusters, not just check clusters, before any real generalization claim is defensible.

## 11. RQ2 — Real-data end-to-end policy evaluation

**1. What/how:** Same structure as item 3, using the real model, swept preferences × write-weights {0, 1.0}, replayed over a 15,000-request window per cluster (deliberately small — `extract_features()` has the same unfixed O(n)-shaped scaling risk as item 8) vs. `Always Admit`/`FrequencyThreshold(3)`.

**2. Purpose:** Real-data analogue of item 3 — does the model/decision-layer combination produce sensible, differentiated behavior end-to-end, with actual admission outcomes rather than just label statistics?

**3. Metrics:** OHR, BHR, write ratio, per policy per cluster.

**4. Expected:** Sensible, weight-responsive operating points competitive with baselines; also genuinely open question how standard heuristics perform on real, varied workloads.

**5. Actual:** `cluster10`: `FrequencyThreshold(3)` = exactly 0.0000 hit rate (vs. `always_admit`'s 0.5001) — total failure, since mean ~2 requests/object means almost nothing reaches the 3-sighting threshold. Learned policy never collapsed to zero (worst case 0.1588). `cluster45`: same heuristic reached 20.51% (below always-admit, not a collapse). `cluster3`: heuristic roughly matched always-admit (0.6448 vs 0.6405). Also: `hit_rate == byte_hit_rate` exactly on `cluster10` for every policy, but diverged on `cluster3`/`cluster45` — third independent confirmation of the size-driven objective-collapse finding.

**6. Takeaway:** Real workloads can break standard heuristics outright, in ways synthetic Zipf data never would — vivid, concrete motivation for the project. The `cluster45` contrast proves this is workload-specific, not a general "real data breaks heuristics" claim.

**7. Next steps:** Strong headline result. Motivates the still-open decision-level evaluation metric (feedback 6) and underscores that `extract_features()`'s scaling problem currently bottlenecks full-scale real-data policy evaluation, same as it did label generation.

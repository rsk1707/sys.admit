# Decision Log

Running record of assumptions, commands, results, and open questions, per
the working convention in [CLAUDE.md](../CLAUDE.md) (SS11). Updated as work
proceeds rather than reconstructed after the fact.

## Checkpoint 1 feedback tracker

Feedback received on the Checkpoint 1 progress report.

| # | Feedback (paraphrased) | Status |
|---|---|---|
| 1 | Liked the counterfactual label handling and the Flashield discussion | No action needed |
| 2 | Synthetic workload (fixed Zipf, 1K objects) may be too easy to tell policies apart; a good frequency threshold can just protect the known-popular set. Admission matters most under churn (new objects becoming popular, one-hit wonders, shifting popularity). Add churn to the synthetic generator; make sure real-trace windows actually exercise it. | **In progress.** Confirmed real clusters do exhibit churn, but it is highly cluster-dependent (see Finding 3). Synthetic-generator churn addition not started. |
| 3 | Check the label distribution; under the Zipf settings most objects are requested less than once per 100 requests, so many `net_hit_benefit`/`net_byte_hit_benefit` labels are probably zero -- this would explain RMSE barely beating the constant-mean baseline. | **Done** -- see Finding 16. Zero rate is 50-61% across real clusters (Finding 8), confirmed worse than synthetic as expected. Applied directly to the decision-level metrics: explains part of the earlier weak in-sample hit-benefit AUC, but not the byte-benefit failure, which survives zero-exclusion. |
| 4 | Give RQ1 a concrete systems scenario. | **Decided** (report writing, not yet drafted into the report itself). Scenario below. |
| 5 | Twitter traces are in-memory (DRAM); write cost matters more for flash caches. Either justify write cost for DRAM or add flash-cache traces (e.g. Meta CacheLib, cacheMon collection). | **Decided:** reframe write cost for DRAM in the next report update. Add Meta CacheLib (flash, same `oracleGeneral` format, no new decoder needed) as a named "future work" item for the following checkpoint. |
| 6 | Since admission depends on the sign of U, evaluate the predictor on decisions too (admit/reject match rate vs. label, or AUC for "admitting helps"), not just RMSE. | **Done** -- see Finding 15. Confirms the concern directly: RMSE understated at least one real failure (cluster45 bytes, AUC 0.37, below random). |
| 7 | The 100-request horizon may be short relative to typical eviction age. Compare against actual eviction age per configuration and try longer horizons. | **Not started**, blocked on finalizing which cluster(s)/window(s) to use first. |
| 8 | Add dates and owners for remaining milestones. | Not started (report writing). |

## Findings

### Finding 1: Decoder validated for the `oracleGeneral` binary format

Struct: `<IQIq>` (`timestamp: uint32`, `obj_id: uint64`, `obj_size: uint32`,
`next_access_vtime: int64`), 24 bytes/record, little-endian. Confirmed
against the `cacheMon/cache_dataset` README.

Validated by internal consistency, not just plausible-looking values:
`next_access_vtime` correctly predicted the 0-based index of the next
occurrence of the same `obj_id`, checked against every multi-occurrence
object in the first 10 decoded records of `cluster10.oracleGeneral.zst`
(raw). This would not hold if the struct's field order or byte order were
wrong.

Decoder: [`src/cache_research/real_trace.py`](../src/cache_research/real_trace.py).

### Finding 2: `sample100` confirmed as object-ID-based sampling

Compared `cluster10.oracleGeneral.zst` (raw) against
`sample100/cluster10.oracleGeneral.sample100.zst`:

| | requests | unique objects | mean reqs/object |
|---|---:|---:|---:|
| raw | 139,150,615 | 69,561,281 | 2.0004 |
| sample100 | 1,390,771 | 695,235 | 2.0004 |

Both requests and unique objects dropped by ~100.05x; mean requests/object
essentially unchanged. This is the signature of object-ID-based sampling
(retain ~1% of objects with their full sequences), not naive request
subsampling (which would have collapsed mean reqs/object toward 1).
`sample100` is safe to use for frequency/recency-dependent labels.

Also notable on its own: **mean requests/object is ~2.0 across the entire
139M-request raw cluster**, not just a sampling artifact. Most of this
cluster's catalog is requested only once or twice over the whole week --
direct evidence the real workload is dominated by near-one-hit-wonders,
exactly the regime feedback item 2 says admission matters most in.

### Finding 3: Churn is highly cluster-dependent -- a single cluster cannot represent "Twitter workloads"

Churn profile (rate of newly-seen `obj_id`s per 50k-request chunk) over the
first 500k requests of each cluster's `sample100` file:

**`cluster10`** (smallest raw cluster, 821MB): flat 50.0% new in every
single chunk, zero decay across the full window. Strong, sustained churn.

**`cluster3`** (4.3GB raw): starts at 6.4% new in the first chunk, decays
sharply, settles to ~1.3-2.4% new by 500k requests. Only 11,400 unique
objects touched in 500k requests (vs. `cluster10`'s 250,015) -- ~22x more
concentrated. Much closer to the fixed-popular-set pattern feedback item 2
warned could make a plain frequency threshold "too easy."

**Implication:** cluster selection for the real-data evaluation must
deliberately include both regimes (high-churn and concentrated/stable), not
just whichever cluster was smallest/fastest to download.

### Finding 4: `cluster10` object sizes are nearly uniform -- a problem for RQ2 specifically on this cluster

Working-set calibration, first 500k requests of `cluster10` (`sample100`):
250,015 unique objects, 5,506,810 total bytes, **mean object size 22.0
bytes**. Cross-checked against the raw 10-record decode: 8 of 10 unique
objects were exactly 22 bytes, 2 were ~3,200-3,300 bytes. The arithmetic
is only consistent with the ~250k-object population being overwhelmingly
22-byte objects, with a small number of much larger outliers.

**Implication:** with object sizes this close to uniform, object hit rate
and byte hit rate are nearly collinear on this cluster -- little room for
them to diverge, which undercuts the OHR-vs-BHR trade-off RQ2 is meant to
characterize. `cluster10` is a good stress test for churn/one-hit-wonder
behavior but a poor one for demonstrating objective divergence by itself.
Need to check object-size variance on other candidate clusters before
finalizing which ones anchor the RQ2 real-data results.

### Finding 5: `cluster3` has genuine size diversity -- complements `cluster10`

Object-size calibration, first 500k requests of `cluster3` (`sample100`):
11,400 unique objects, 1,267,399 total bytes, mean size 111.2 bytes,
**stddev 250.2** (larger than the mean -- heavy-tailed), range 11-5,432
bytes. Contrast with `cluster10`'s near-uniform 22-byte objects (Finding 4).

**Implication:** `cluster10` and `cluster3` are complementary, not
redundant. `cluster10` stresses churn/one-hit-wonder behavior but has
almost no size variance (poor for OHR-vs-BHR divergence). `cluster3` has
more concentrated popularity (less churn) but real size spread (good for
OHR-vs-BHR divergence). Decision: use both as the initial cluster set
rather than continuing to survey additional clusters -- together they
cover both axes feedback item 2 and the RQ2 trade-off story need.

### Finding 6: `horizon=100` badly undercaptures real eviction age on both clusters (feedback item 7, confirmed empirically)

Eviction-age profile (plain LRU, first 500k requests of each cluster's
`sample100` file, capacities as fractions of working-set size):

| cluster | capacity (% WS) | evictions | median age | p90 age |
|---|---:|---:|---:|---:|
| cluster10 | 1% (55,068 B) | 247,512 | 5,006 | 5,008 |
| cluster10 | 5% (275,340 B) | 237,500 | 25,027 | 25,036 |
| cluster10 | 10% (550,681 B) | 224,985 | 50,054 | 50,069 |
| cluster10 | 25% (1,376,702 B) | 187,438 | 125,128 | 125,153 |
| cluster3 | 1% (12,673 B) | 130,571 | 281 | 571 |
| cluster3 | 5% (63,369 B) | 57,609 | 2,790 | 6,516 |
| cluster3 | 10% (126,739 B) | 36,025 | 8,692 | 20,988 |
| cluster3 | 25% (316,849 B) | 16,898 | 45,382 | 99,699 |

`cluster10`'s median and p90 are nearly identical at every capacity and
scale almost exactly linearly with capacity -- consistent with Finding 3
(near-zero reuse, ~50% of requests are brand-new objects): the cache
behaves close to FIFO rather than LRU. `cluster3` shows real median/p90
divergence, consistent with genuine popularity-driven LRU dynamics.

Even at the smallest capacity tested on each cluster, median eviction age
(5,006 for cluster10; 281 for cluster3) exceeds `horizon=100` by 3-50x.

**Decision: use `horizon=500`** for real-trace counterfactual label
generation. Grounded (a measured 5x increase, not an arbitrary guess) and
computationally tractable (~5x `counterfactual()` cost vs. the synthetic
default, not ~50x). Reasonably well-matched to `cluster3` at small
capacities. **Known, disclosed limitation:** this still undercaptures true
eviction age on `cluster10` except at capacities smaller than those tested
here -- state this explicitly in the report's limitations, do not paper
over it.

### Finding 7: per-example counterfactual-generation cost grows with trace depth, not just horizon -- `cluster10` likely cannot finish its full window in the available walltime

Initial production run of `generate_dataset()` on real data used
`copy.deepcopy` for cache/policy cloning (since fixed, see below) and
stalled for 2+ hours on `cluster3` alone with no completion -- diagnosed via
`top` on the compute node: `%CPU` ~100, `RES` tiny (~175MB), ruling out
both "stuck/blocked" and "swapping." It was simply far slower than
expected, with no way to tell how close to finishing it was (the original
script only wrote output once, at the end).

Fixed two `copy.deepcopy` calls in `core.py` (`FrequencyThreshold.clone()`,
`LRUCache.clone()`) to shallow copies -- behaviorally identical since all
keys/values involved are immutable, but avoids deepcopy's much higher
per-call overhead. Verified via full unit test suite (all passing) before
deploying. Also rebuilt the generation script to stream rows to disk
incrementally with periodic progress logging, instead of writing
everything at the end -- both so a walltime cutoff still leaves usable
partial results, and so we are never again blind to actual progress.

Even with the fix, measured per-example cost on `cluster3` is NOT constant
-- it climbs as the trace progresses:

| examples | cumulative position | incremental rate (ms/example) |
|---:|---:|---:|
| 0-5,000 | 13,236 | 3.36 |
| 5,000-10,000 | 39,837 | 8.28 |
| 10,000-15,000 | 54,208 | 11.72 |
| 15,000-20,000 | 72,446 | 14.82 |
| 20,000-25,000 | 94,958 | 19.70 |
| 25,000-30,000 | 129,677 | 25.48 |

Consistent with `FrequencyThreshold`'s `Counter` growing with trace depth
(more unique objects seen -> bigger object to copy on every eligible miss,
even with the cheaper shallow-copy fix). A cleaner metric -- seconds per
1,000 trace positions covered -- stabilized around ~4.0-4.4 s/1,000
positions over the last several chunks, giving a rough estimate of
35-60 minutes remaining for `cluster3`'s full 500k-request window as of
this writing.

**Implication for `cluster10`:** it has ~22x more unique objects by
position 500,000 than `cluster3` (250,015 vs. 11,400). If cost scales with
Counter size as the evidence suggests, `cluster10`'s full window is
unlikely to complete within available walltime. **Decision:** do not
restart it with a smaller window mid-run (wastes already-sunk time); let
it run until walltime cutoff and use whatever rows streamed to disk as a
documented partial-window result for `cluster10`, rather than forcing full
completion. State this explicitly as a limitation, not a silently smaller
dataset.

### Finding 8: Real-data RQ2 results (feedback items 2 and 3, answered with real numbers)

`scripts/analyze_real_objectives.py`, run on the completed real-trace label
CSVs:

| cluster | samples | correlation | sign-disagreement % | hit-zero % | byte-zero % |
|---|---:|---:|---:|---:|---:|
| cluster10 | 285,000 | 1.0000 | 0.00 | 50.00 | 50.00 |
| cluster3 | 133,153 | 0.4590 | 2.0105 | 54.79 | 53.05 |

Synthetic validation comparison (Section 3.2 of the checkpoint report):
median correlation ~0.84, median sign-disagreement ~0.20%.

**`cluster10`'s perfect correlation directly confirms Finding 4** (near-
uniform ~22-byte objects): with object sizes this close to constant,
byte-benefit is essentially hit-benefit scaled by a constant, so the two
objectives are mathematically inseparable here. Honest implication: a
multi-objective model offers no real advantage over a single-objective one
on a workload like this -- a disclosed negative result, not a flaw in the
method.

**`cluster3`'s correlation (0.459) is roughly half of the synthetic median,
and its sign-disagreement rate (2.01%) is ~10x the synthetic median.**
Direct evidence that synthetic data (feedback item 2's concern) understated
how independent hit-rate and byte-rate objectives can be on real workloads
with genuine size diversity (Finding 5). This is the clearest empirical
support yet for the project's core RQ2 premise, and it required real
production data to surface -- the synthetic Zipf traces did not expose it.

**Zero-label rate (feedback item 3) is substantial on both real clusters**
(50.00% / 54.79%), directly answering "check the label distribution" with a
measured number instead of a guess, consistent with Finding 2's
cluster-wide ~2 requests/object sparsity.

**Combined interpretation:** whether multi-objective admission modeling is
worthwhile appears to depend on object-size heterogeneity in the workload --
a nuanced finding neither cluster alone would support.

**Confirmed: `cluster10`'s 285,000 examples are a partial window, not the
full 500,000-request target.** Last row's `trace_position = 285,004` --
cut off by the 11-hour walltime at 57.0% of the intended window. Must be
described as a partial-window result in any writeup (consistent with the
disclosed limitation in Finding 7), not implied as complete. Also notable:
285,000 examples from only 285,004 positions processed means an eligible-
miss rate of ~100% on `cluster10` -- essentially every request was a cache
miss, consistent with a ~2,500-object cache against an already ~142,500-
object catalog at this point and the cluster-wide near-one-hit-wonder
pattern (Finding 2). This also explains the extreme runtime: every request
triggering a full counterfactual computation is the worst case for this
cost model, unlike `cluster3`'s partial (~27-57%) miss rate.

Write-cost conflict sweep also generated (`results/real_trace/real_write_cost_conflicts.csv`) but not yet summarized here.

### Finding 9: proof-of-concept real-data model (RQ1/RQ3) -- hit-benefit transfers across clusters, byte-benefit does not

`scripts/train_real.py`: trained the same shared-MLP architecture used for
the synthetic checkpoint result (10->64->2, here 9->64->2 after excluding
`cache_capacity` -- see below) on `cluster3`'s complete real labels,
checked against `cluster10`'s partial-window labels. One training cluster,
one (partial) check cluster -- illustrative proof of concept only, not a
generalization claim with statistical power.

First run produced nonsensical results (`cluster10` MLP RMSE in the
hundreds of thousands) traced to `cache_capacity` being a degenerate
feature: constant within any single-capacity trace run (12673 for
`cluster3`, 55068 for `cluster10`), so it has ~zero variance at training
time and produces a wildly out-of-distribution normalized value when
evaluated against a different cluster's different constant capacity. Not
an issue for the synthetic pipeline, which pools traces across three
capacities and gives this feature real variance there. Fixed by excluding
`cache_capacity` from the feature set for this specific cross-cluster
comparison (9 features, 770 parameters).

After the fix:

| split | target | Constant RMSE | MLP RMSE |
|---|---|---:|---:|
| cluster3 (train) | net_hit_benefit | 1.0943 | 1.0196 |
| cluster3 (train) | net_byte_hit_benefit | 256.7632 | 256.3267 |
| cluster10 (partial, illustrative) | net_hit_benefit | 0.6622 | 0.3435 |
| cluster10 (partial, illustrative) | net_byte_hit_benefit | 11.6604 | 76.2800 |

**Hit-benefit prediction transfers across clusters** (MLP beats constant by
~48% on `cluster10`, despite never training on it). **Byte-benefit
prediction does not** (MLP is ~6.5x worse than constant on `cluster10`).
Consistent, explainable story: the model learned a hit-to-byte scaling
relationship calibrated to `cluster3`'s real object-size diversity (mean
~111 bytes, Finding 5); applied to `cluster10`'s near-uniform ~22-byte
objects (Finding 4), that scaling overshoots badly. This directly connects
Findings 4, 5, and 8 -- object-size-distribution shift across clusters
appears to be the specific mechanism limiting byte-benefit generalization,
while hit-benefit generalization looks comparatively robust.

### Finding 10: `extract_features()` has the same O(n^2)-shaped scaling problem as the counterfactual-generation deepcopy issue -- flagged for future work, not fixed today

`evaluate_policies.py`'s `LearnedAdmission` policy (the mechanism behind
synthetic Experiment 3, end-to-end admission trade-offs) calls
`extract_features()` on every cache miss. That function rebuilds a full
frequency dictionary and scans for matching keys over the **entire
accumulated history** (`core.py`'s `extract_features`), not a bounded
window -- cost scales with how far into the trace a miss occurs. On
10,000-request synthetic traces this was never visible. On real traces at
real scale (hundreds of thousands of requests, real clusters' high miss
rates), this is structurally the same class of problem as Finding 7's
`copy.deepcopy` issue, just in a different function, and would very likely
reproduce a similar multi-hour blowup if run on a full-scale real trace.

**Decision: not fixing this today.** Scoped around it for the immediate
real-data end-to-end evaluation (small replay window, see below) rather
than re-architecting `extract_features()` under time pressure. This is
explicitly flagged as a known limitation and a concrete item to raise with
the professor if this project extends toward a paper -- a bounded-window or
incrementally-maintained frequency structure would be the right fix, but
that is nontrivial enough to warrant discussion rather than a rushed patch.

### Finding 11: real-data end-to-end policy evaluation (RQ2) -- FrequencyThreshold(3) fails outright on cluster10

`scripts/evaluate_real_policies.py`, 15,000-request window, real model
(`mlp_real_multioutput_v1.pt`):

| cluster | policy | hit_rate | byte_hit_rate | write_ratio |
|---|---|---:|---:|---:|
| cluster10 | always_admit | 0.5001 | 0.5001 | 0.4999 |
| cluster10 | frequency_3 | **0.0000** | **0.0000** | 0.0003 |
| cluster10 | learned[hits, ww=1.0] | 0.1588 | 0.1588 | 0.1587 |
| cluster3 | always_admit | 0.6405 | 0.5685 | 0.4315 |
| cluster3 | frequency_3 | 0.6448 | 0.5803 | 0.2215 |

**`FrequencyThreshold(3)` gets exactly zero hits on `cluster10`**, while
`always_admit` gets 50%. Direct mechanical consequence of Finding 2
(mean ~2 requests/object cluster-wide): the heuristic requires 3
observations before ever admitting, but almost nothing in this workload
reaches that threshold. Not a tuning problem -- a structural mismatch
between a fixed heuristic and this specific real workload's reuse pattern.
The learned policy never collapses this way (worst case 0.1588, still
nonzero). Vivid, concrete, real-data evidence for the project's core
motivation.

**Independent confirmation of Finding 4/8, now at the policy level:** for
every policy variant on `cluster10`, `hit_rate == byte_hit_rate ==
write_ratio` exactly -- third independent measurement (after the label
correlation and the proof-of-concept model) agreeing that near-uniform
object sizes collapse the three metrics together on this cluster.

Secondary note: on `cluster3`, the "bytes"-preference learned policy
outperforms "hits"-preference even on raw hit rate (0.5937 vs. 0.3912 at
zero write-weight) -- suggests the two prediction heads are not equally
well-calibrated for this cluster; not investigated further given time.

### Finding 12: cluster45 (third, intermediate cluster) results across all three real-data analyses -- a more complex picture than "intermediate" implies

**RQ2 label analysis** (`analyze_real_objectives.py`, 95,000 examples from
the walltime-capped run):

| cluster | correlation | sign-disagreement | zero-label rate |
|---|---:|---:|---:|
| cluster10 | 1.0000 | 0.00% | 50.00% |
| cluster45 | 0.5442 | 0.0295% | 61.52% / 61.50% |
| cluster3 | 0.459 | 2.01% | 54.79% / 53.05% |

Not uniformly intermediate: correlation sits between the other two but much
closer to cluster3; sign-disagreement is almost identical to cluster10's
near-zero; zero-label rate exceeds *both* reference clusters rather than
falling between them. Being intermediate on churn/object-size inputs
(Finding 5 profiling) did not produce intermediate behavior on every
downstream objective-relationship metric -- the mapping from workload
characteristics to objective divergence is more complex than a single
churn or size axis captures.

**RQ1/RQ3 proof-of-concept model** (`train_real.py`, trained on cluster3,
checked against cluster45):

| target | cluster45 Constant RMSE | cluster45 MLP RMSE |
|---|---:|---:|
| net_hit_benefit | 0.6998 | 0.7359 (worse) |
| net_byte_hit_benefit | 48.2838 | 50.7780 (worse) |

Unlike cluster10's split result (hit-benefit transfers well, +48%;
byte-benefit fails badly, -6.5x), cluster45 shows the model modestly
*underperforming* the constant-mean baseline on **both** targets (~5%
worse each). Not a midpoint between cluster10's extremes -- a third,
distinct pattern. This weakens the clean "object-size-shift specifically
breaks byte-benefit transfer" mechanism proposed from cluster10 alone;
with a third data point, the simple story does not fully hold. Reinforces
why this was framed as illustrative proof of concept throughout, not a
generalization claim.

**End-to-end policy evaluation** (`evaluate_real_policies.py`, 15,000-request
window):

| cluster | always_admit hit_rate | frequency_3 hit_rate |
|---|---:|---:|
| cluster10 | 0.5001 | 0.0000 |
| cluster45 | 0.4735 | 0.2051 |
| cluster3 | 0.6405 | 0.6448 |

`FrequencyThreshold(3)`'s catastrophic failure is cluster10-specific, not
a general real-data phenomenon -- on cluster45 it reaches 20.51% hit rate,
well below always_admit but nothing like cluster10's exact zero. Useful
contrast: confirms the cluster10 result is a genuine consequence of that
cluster's extreme sparsity (Finding 2), not evidence that heuristics fail
on any real workload. Also: hit_rate != byte_hit_rate on cluster45 (e.g.
always_admit 0.4735 vs 0.4535), unlike cluster10's exact equality
everywhere -- consistent with cluster45's genuine, if modest, size
diversity (Finding 5 profiling).

### Finding 13: label generation made resumable; full-scale `cluster10`/`cluster45` runs restarted

With a multi-day window now available (vs. the earlier hours-scale crunch),
replaced the one-off per-cluster inline sbatch scripts with
`scripts/generate_real_labels.py` -- same streaming-write behavior as
before, but now detects an existing partial output CSV, repairs it if the
last row was truncated by a walltime kill, and resumes from the next
unlabeled position instead of restarting at 0. Verified correct before
deploying: killed a local synthetic-trace run mid-write, resumed it, and
confirmed the result is byte-for-byte identical to an uninterrupted run of
the same trace.

`cluster10` (`slurm/cluster10_finish.sbatch`) and `cluster45`
(`slurm/cluster45_finish.sbatch`) resubmitted targeting their original full
500,000-request windows, now resuming from trace_position 285,004 and
wherever `cluster45` last left off, respectively, rather than from scratch.
Open: confirm the account's actual partition walltime max (`sinfo -p
standard -o "%P %l"`) -- the `4-00:00:00` requested is a placeholder, and
if the real limit is shorter, resubmitting the identical sbatch script
continues correctly without any manual bookkeeping.

### Finding 14: full-window `cluster10`/`cluster45` labels complete; corrected numbers; two cleanup fixes

`cluster10_finish.sbatch` and `cluster45_finish.sbatch` (Finding 13) both
ran to completion: `cluster10` reached trace_position 499,499 (499,487
examples), `cluster45` reached the same terminal position (324,879
examples). Two cleanup items followed:

1. A stale leftover `cluster3_horizon500_stream.csv` (80,000 examples, from
   a canceled streaming job) was polluting `analyze_real_objectives.py`'s
   glob with a differently-schema'd file. Deleted on Great Lakes; the
   script's existing required-column check (Finding -- see the
   `KeyError: 'net_hit_benefit'` fix) caught it gracefully either way, but
   removing it keeps the output to exactly the 3 real clusters.
2. `train_real.py` hardcoded a now-stale "cluster10 PARTIAL 285,004/500,000"
   string from before the full-window run finished. Replaced with
   `completeness_label()`, which determines completeness from each CSV's
   actual max `trace_position` rather than a hardcoded claim.

**Rerunning both after the fixes surfaced a real, previously-invisible
edge case**: `completeness_label()` reports cluster3 (the training set) as
"PARTIAL, 499,499/500,000" -- one trace position short of the
`target_window - horizon - 1` threshold. This is almost certainly because
cluster3's raw trace has one fewer total record than the nominal 500k
target (e.g. 499,999 records), not a real gap in label coverage -- cluster3
was previously and still is effectively complete (matches the "complete"
call in Finding 5/9's write-up, made before this dynamic check existed).
Documenting as an off-by-one labeling-threshold artifact, not a data gap;
not worth special-casing given the deadline, but should be described as
"effectively complete" rather than literally "partial" in the report.

**Corrected numbers now that both check clusters use their full windows**
(previously reported from partial runs):

| | previous (partial) | corrected (full window) |
|---|---:|---:|
| cluster10 hit/byte-benefit correlation | 1.0000 (small-sample artifact) | 0.8620 |
| cluster10 hit-benefit transfer (MLP vs. constant RMSE) | -- | 0.4262 vs. 0.6623 (~36% win) |
| cluster10 byte-benefit transfer (MLP vs. constant RMSE) | -- | 102.62 vs. 13.36 (~7.7x loss) |
| cluster45 hit-benefit transfer (MLP vs. constant RMSE) | 0.7359 vs. 0.6998 (partial) | 0.7745 vs. 0.7072 (~9.5% loss) |
| cluster45 byte-benefit transfer (MLP vs. constant RMSE) | 50.7780 vs. 48.2838 (partial) | 46.50 vs. 44.63 (~4.2% loss) |

The qualitative three-pattern story from Finding 12 is unchanged by the
correction: cluster10 shows a genuine split (hit-benefit transfers,
byte-benefit fails badly); cluster45 shows mild underperformance on both,
a distinct third pattern -- not a midpoint between cluster3 and cluster10
on this downstream outcome, consistent with the non-intermediate result
already noted for cluster45's end-to-end policy evaluation.

### Finding 15: decision-level match rate/AUC (feedback item 6) and mid-trace objective switching, both run on real data

Two new scripts, both reusing the existing trained model and cluster3-fit
utility scales (no new training):

**`scripts/evaluate_decisions.py`** grades the model where it actually
matters -- the sign of U, not its magnitude -- across all 3 clusters x 3
preferences x 2 write weights. True utility comes straight from each
row's own counterfactual labels; predicted utility from the model's
forward pass on the same rows' features.

Headline results at `write_weight=0` (the more honest read of the model
itself -- see caveat below):

| cluster | preference | match_rate | AUC |
|---|---|---:|---:|
| cluster3 (train) | hits | 0.2921 | 0.5573 |
| cluster3 (train) | bytes | 0.2711 | 0.5547 |
| cluster10 | bytes | 0.5000 | 0.4320 |
| cluster10 | balanced | 0.5000 | 0.9993 |
| cluster45 | bytes | 0.2735 | **0.3691** |
| cluster45 | hits | 0.2836 | 0.6177 |

Three distinct findings here, not one:

1. **Directly confirms the professor's concern behind item 6.** RMSE made
   cluster45's byte-benefit transfer look only mildly bad (~4% worse than
   constant-mean, Finding 14). AUC = 0.3691 -- *below* random -- shows the
   ranking is actively backwards. RMSE was masking a real decision-level
   failure that this metric exposes. Same pattern on cluster10 bytes
   (AUC 0.4320).
2. **A separate, new problem: threshold miscalibration independent of
   ranking quality.** On cluster10 at `ww=0`, the model predicts "admit"
   for the "bytes" and "balanced" preferences on up to 100% of objects
   (`pred_admit_pct`), vs. a true admit rate of 50% -- yet AUC for
   "balanced" is 0.9993, near-perfect ranking. The model can rank objects
   correctly while still getting the sign wrong for nearly everyone,
   because the zero-threshold calibrated on cluster3 doesn't transfer.
   Match rate and AUC are catching two different failure modes.
3. **Even in-sample (cluster3, the training cluster), AUC at `ww=0` is
   only ~0.55-0.56** -- barely above random. Connects directly to the
   already-known zero-label-rate problem (feedback item 3, Finding 8):
   with roughly half of labels exactly zero, there's no clean sign to
   rank against for a large fraction of objects, capping how good any
   decision-level metric can get regardless of model quality.

**Methodological caveat, stated explicitly rather than left implicit:**
at `write_weight=1.0`, match rate often improves sharply (e.g. cluster3
bytes: 0.27 -> 0.98). Part of this is real, but part is mechanical: the
write-cost term `-write_weight * size / scale` is identical in both true
and predicted utility (size is a known feature, not a prediction), so when
it dominates, both formulas trivially agree on "reject the large stuff"
regardless of whether the learned hit/byte prediction is any good. The
`ww=0` numbers above are the more honest test of the predictor itself;
`ww=1` results should be reported with this caveat attached, not as
unqualified evidence of strong decision performance.

**`scripts/evaluate_objective_switch.py`** tests RQ1's actual claim
directly for the first time: one frozen model, one continuous replay
(cluster3, 15,000 requests), decision-layer weights starting at
hits-only and flipped to bytes-only at request 7,500 on the *same*
policy instance and *same* cache -- no reload, no retraining.

| run | half | hit_rate | byte_hit_rate | write_ratio |
|---|---|---:|---:|---:|
| hits_only | 2nd | 0.3177 | 0.2565 | 0.0000 |
| bytes_only | 2nd | 0.6191 | 0.5657 | 0.2425 |
| **switch** | **2nd** | **0.6188** | **0.5614** | **0.2402** |

The switch run's second half lands almost exactly on bytes_only's second
half, not hits_only's -- a clean positive result. Notably, hits_only's own
second half is *worse* than its first half (0.4641 -> 0.3177), i.e. the
trace itself drifts in a hit-rate-unfavorable direction over time, so
switch's jump to 0.619 is attributable to the weight change, not generic
trace drift carrying it there anyway.

### Finding 16: zero-label-aware decision metrics (feedback item 3, applied to Finding 15) and a within-cluster feature-correlation diagnostic

Two follow-ups to Finding 15, aimed at a specific question: is the
cluster10/cluster45 byte-benefit AUC failure (Finding 15) a real transfer
failure, or an artifact of `write_weight=0` rows where `u_true` is exactly
0 (feedback item 3's zero-label concern) -- a continuous model output
essentially never lands exactly on 0, so those rows are a mechanical
mismatch for match_rate regardless of model quality.

**`scripts/evaluate_decisions.py`** now reports nonzero-only match_rate/AUC
alongside the all-rows numbers:

| | all-rows AUC | nonzero-only AUC |
|---|---:|---:|
| cluster3 hits (in-sample) | 0.5573 | 0.6499 |
| cluster3 bytes (in-sample) | 0.5547 | 0.5432 |
| cluster45 bytes | 0.3691 | 0.3113 (worse) |

Zero-exclusion **rescues the hits in-sample story** (0.56 -> 0.65 -- the
earlier "even in-sample AUC is barely above random" claim was partly a
zero-label artifact) but **does not rescue bytes**: cluster45's
nonzero-only AUC is worse, not better, than the all-rows number. The
byte-benefit ranking failure is real, not a zero-label side effect.
(Caveat: cluster10's nonzero-only match_rate hits ~1.0 for both hits and
bytes, but AUC there returns `nan` -- not "perfect," but because the model
predicts "admit" for ~100% of cluster10's objects at `ww=0`, leaving no
true-negative class in the nonzero subset to rank against. The all-rows
AUC, 0.432 for bytes, is the meaningful number for cluster10.)

**`scripts/analyze_feature_correlations.py`** (new) computes per-cluster
Pearson correlation between each of the 9 input features and each target,
independent of the model -- directly testing whether a learnable
relationship exists on the target clusters at all, vs. the model having
learned a cluster3-specific rule that doesn't transfer.

| cluster | corr(object_size, net_byte_hit_benefit) |
|---|---:|
| cluster3 (train) | 0.0399 |
| cluster10 (held-out) | 0.3585 |
| cluster45 (held-out) | 0.3447 |

**This resolves the open question from the previous discussion in favor
of "model/training-data problem," not "no signal exists."** The
size-to-byte-benefit relationship is *stronger* on both held-out clusters
than on the cluster the model was actually trained on -- cluster3's
version of this relationship is weak and noisy (r=0.04, barely
distinguishable from nothing). The model learned that noisy relationship
and it misfires (anti-correlates, per Finding 15) when applied to clusters
where the true relationship is cleaner. More/better training data is a
plausible fix in principle; this is not evidence the task is unlearnable.

**Unresolved tension, flagged rather than papered over**: cluster10's
frequency features are strongly *negatively* correlated with
`net_hit_benefit` (r ~ -0.997), while cluster3's are weakly *positively*
correlated (r ~ +0.10) -- the relationship's sign flips entirely between
clusters. Yet the model still achieves AUC=0.9706 for hits on cluster10
(Finding 15). This means "hit-benefit transfers because frequency is a
universal caching principle" is not a correct explanation, since frequency
itself inverts direction. Whatever the model is actually keying on to get
cluster10 right is not fully traced -- an open question, not a resolved
mechanism.

### Finding 17: RQ1 concrete scenario decided (feedback item 4)

Report-writing decision, not a new experiment -- anchoring RQ1's abstract
capability claim ("one model, multiple objectives, no retraining") to a
result already measured rather than a hypothetical.

**Primary scenario, built on the mid-trace switch result (Finding 15):**

> A cache operator runs an admission policy tuned to maximize hit rate.
> Later, priorities shift -- a new billing model changes backend egress
> costs, or flash wear becomes the binding constraint -- and minimizing
> bytes served (or written) now matters more than raw hit count. Under a
> conventional learned admission policy, this means retraining from
> scratch: new labeled data, a new training run, redeployment. Under this
> project's approach, the predictor never changes -- the operator flips
> three weights in the decision layer, and the system immediately starts
> behaving like a bytes-optimized cache. We demonstrated this directly: a
> single continuous replay starting with hits-only weights, switched to
> bytes-only weights mid-stream on the same frozen model and the same
> cache state, converges to the same hit rate/byte hit rate/write ratio
> (0.619/0.561/0.240) that a policy trained fresh for "bytes" from an
> empty cache achieves (0.619/0.566/0.243) -- no retraining step at all.

**Secondary, supporting motivation (not a substitute -- illustrates why
flexibility matters, not RQ1's no-retraining claim specifically):** the
`FrequencyThreshold(3)` catastrophic failure on cluster10 (exact 0% hit
rate under extreme churn, Finding 12) as a vivid example of the risk of a
rigid, non-adaptive admission heuristic.

Not yet drafted into actual report prose -- this is the agreed content
and framing, still to be written into the report document itself.

### Finding 18: inference-cost/deployment literature survey, and a measurement script for our own numbers

Full per-paper detail (20 papers: TinyLFU/AdaptSize/RL-Cache/Darwin/
CacheSack/Baleen from our own proposal's related work, plus 16 read in
class) lives in [`docs/inference_cost_survey.md`](inference_cost_survey.md)
-- kept deliberately detailed, including confidence caveats on which
numbers are primary-sourced vs. secondary/unconfirmed, so it can be mined
further after the report deadline rather than re-researched from scratch.

Headline cross-cutting patterns: (1) ML overhead is always justified
*relatively* (vs. disk I/O, vs. a prior costlier approach), never in
isolation; (2) the dominant mitigation for expensive per-request
computation is moving it off the hot path / decoupling decision cadence
from request cadence, not shrinking the model; (3) online-retraining
cadence in the literature spans minutes (CacheSack: 5 min, Autothrottle:
1 min) to never (LAH: trained once as a zero-shot foundation model), set
by drift speed and retraining cost, not a universal constant; (4)
RL-Cache's 16us/4us-per-request (batch=4096) is the one directly
comparable number, since it's the only other learned cache-admission
system surveyed.

`scripts/measure_inference_cost.py` (new, not yet run) measures our own
numbers to compare against this literature: model-only inference latency
(batch size 1), model memory footprint, `extract_features()`'s cost as a
function of history length (1K-500K, turning the known-but-unmeasured
Finding 10 scaling issue into an actual curve), and end-to-end
per-decision latency in a real replay.

**Genuine limitation surfaced, not papered over**: none of the surveyed
systems have an equivalent of our counterfactual label-generation step
(replaying `horizon=500` future requests per candidate decision). Cheap
model retraining (~93-104s CPU) does not imply cheap end-to-end online
retraining for us, since fresh labels -- not just fresh model fits -- are
the expensive part, and nothing in this survey solves that for us.

### Finding 19: measured inference cost -- the model is cheap, `extract_features()` is the deployment blocker (confirms Finding 10 with numbers)

`scripts/measure_inference_cost.py` run on Great Lakes (cluster3):

| measurement | result |
|---|---:|
| Model forward pass (batch 1) | mean 100.84us, median 99.12us, p99 125.05us |
| Model memory | 770 params, 3,168 bytes raw (params+normalization), 7,533-byte checkpoint file |
| `extract_features()` @ history=1,000 | 0.620 ms/call |
| `extract_features()` @ history=10,000 | 6.310 ms/call |
| `extract_features()` @ history=50,000 | 35.350 ms/call |
| `extract_features()` @ history=100,000 | 69.210 ms/call |
| `extract_features()` @ history=200,000 | 140.043 ms/call |
| `extract_features()` @ history=500,000 | 358.219 ms/call |
| End-to-end per-decision latency, replay window=15,000 (9,136 decisions) | mean 5,624.96us, median 5,762.40us, p99 10,637.37us, max 12,665.09us |

**The scaling is clean and linear**: dividing each `extract_features()`
measurement by its history length gives ~0.62-0.72us/history-item at
every scale tested (1K through 500K) -- confirms Finding 10's O(n)
single-call scan directly, not just by inference. At history=500,000, a
**single** call costs ~3,550x the model's own inference time (358ms vs.
101us) -- the model was never the bottleneck; this quantifies it.

**Why this is more urgent than it might look**: even at a modest
15,000-request window, end-to-end per-decision latency is already
5.6ms mean / 10.6ms p99 -- comparable in magnitude to Baleen's own
disk-I/O comparison point (10-70ms), meaning our feature-extraction cost
would NOT be "in the noise" the way every surveyed system achieved, even
at trivially small scale. At realistic production history lengths
(500K+), a single decision (358ms) would be 5-35x *worse* than a slow
disk fetch -- the dominant cost by far, not a negligible one. As
currently implemented, this would not be deployable at production scale;
this is specific to `extract_features()`, not the model.

**Model-vs-RL-Cache caveat, stated honestly**: RL-Cache's 16us(CPU)/
4us(GPU) is measured at batch=4096; our 101us is unbatched (batch=1). A
~100us single-call cost for a 770-param MLP is consistent with per-call
framework dispatch overhead dominating at batch size 1, not evidence our
model is inherently slower -- batching would likely close most of this
gap, matching rather than contradicting RL-Cache's own pattern. Flagged
so this isn't overclaimed either direction.

**Literature-grounded fix, read directly off the measured curve, not yet
implemented**: capping `extract_features()`'s history scan to a fixed
recent window (e.g. 10,000) would hold its cost flat at ~6.3ms
*regardless of cache age*, instead of growing without bound -- the same
"bound or cache the expensive part" pattern LAH and LLAMA use (Finding 18
survey), now justified by our own numbers rather than by analogy alone.

### Finding 20: Checkpoint 2 feedback branch (`feedback/chkpt2-final-experiments`) -- implementation verified, one real bug fixed, P0 run and reviewed

A teammate implemented all five substantive Checkpoint 2 feedback items on
a separate branch (tuned frequency/size baselines, decision-level AUC
hygiene with class balance and a frequency-alone baseline, a byte-benefit
proxy `ΔB̂ = ΔĤ × size`, utility-threshold calibration for the switch
collapse, and an O(1) `FeatureTracker` replacing the full-history scan).
`docs/HANDOFF.md` (that branch) has the full code index.

**Bug found and fixed before trusting any P0 numbers**: `FeatureTracker`'s
`decayed_frequency` was wrong on 99.4% of cache misses where the object
had been seen before -- inflated by exactly 1/0.9 = 1.111x every time (a
deterministic off-by-one in the decay recurrence: the just-observed
occurrence's own contribution was added as `1.0` instead of `self.decay`).
The existing unit test didn't catch it because its trace never has a
repeat-key cache miss. Fixed in `src/cache_research/core.py` (one line);
added a regression test (`tests/test_feature_tracker.py`) with a
small-capacity cache that forces repeat-key misses, confirmed against a
2,000-request stress trace (zero mismatches post-fix, exact matches
pre-fix). Also parameterized `TRACE_ROOT` via a `TWITTER_TRACE_ROOT`
env var (falls back to the existing hardcoded path) in the three scripts
that load raw traces, removing the blocker preventing anyone but the
original author from running the real-trace scripts.

**P0 results, reviewed against the actual reviewer feedback -- two
negative findings, not swept under the rug:**

1. **Inference cost: a clean, convincing win.** `FeatureTracker` is
   genuinely O(1) -- flat at 0.004-0.007ms regardless of history length
   (1K-500K), vs. the scan's 0.14ms->94ms linear growth (~14,000x speedup
   at 500K). NumPy vs. Torch confirms the reviewer's point directly:
   5.8us vs. 36.4us single-call latency. End-to-end replay latency
   dropped from ~5,625us/decision (pre-fix scan-based number, Finding 19)
   to ~77us (Torch) / ~27us (NumPy).
2. **AUC hygiene: cluster10's labels are confirmed degenerate**
   (`label_neg = 0` exactly -- never negative, only zero or positive).
   Frequency alone gets AUC ~ 0.0007 there (near-total anti-correlation),
   while the model's AUC is 0.97 -- in the *opposite* direction, so the
   model isn't simply mirroring the naive frequency signal. Sharpens
   Finding 16's open question rather than resolving it: something else is
   driving cluster10's high model AUC, still untraced.
3. **Byte proxy transfers unevenly, as expected from Finding 5's size
   profiles.** Fixes cluster10 dramatically (AUC 0.432 -> 0.971, because
   cluster10's near-uniform sizes make the proxy numerically ~equal to the
   already-well-transferring hit-benefit prediction) but does not reliably
   help cluster45 (proxy AUC 0.466, still net anti-correlated) or cluster3.
4. **NEGATIVE FINDING: the switch-collapse fix does not fix the collapse.**
   Calibration moved hits-only's 2nd-half write ratio from exactly 0.0
   (uncalibrated) to 0.00004 (calibrated) -- still a 0.043% accept rate,
   still a near-total collapse. More importantly, the reviewer's actual
   requirement ("each setting should do best on its own objective") still
   fails post-calibration: hits-only's 2nd-half hit rate (0.378) is still
   *below* bytes-only's (0.579), calibrated or not. The switch demo's
   headline result (switching matches a fresh bytes-only run) still holds,
   but the premise underneath it -- that hits-only is a genuine,
   non-collapsed contrast condition -- does not.
5. **NEGATIVE FINDING: no tested learned-policy configuration beats the
   best tuned frequency/size baseline on object hit rate, on any of the
   three clusters** -- including cluster3, the training cluster
   (frequency_4: 0.6449 vs. best learned: 0.5940). On cluster10, the
   learned policy only ties Always Admit by degenerating to "admit
   everything"; separately, `frequency_2` through `frequency_5` *all*
   collapse to near-zero hit rate there too (not just `frequency_3`,
   extending the cluster10 heuristic-collapse story from Finding 12 --
   there is no frequency threshold on this cluster that both avoids
   collapse and beats the trivial baseline). This is a direct, unfavorable
   answer to the reviewer's first open question and should be reported as
   such, not reframed.

Full result CSVs/JSON under `results/real_trace/` (`real_label_auc_diagnostics*.csv`,
`real_objective_switch*.csv`, `real_policy_evaluation*.csv`, `inference_cost.json`).

### Finding 21: P1 results -- synthetic held-out generalization (positive), churn robustness (negative), and real eviction-horizon mismatch confirmed on cluster45 (extends Finding 6)

**A. Synthetic held-out test split, positive RQ1 result.** `results/policies/test/`
(54 test traces, never touched before this run). One frozen predictor,
decision weights only varied (`write_weight` 0/0.25/0.5/1/2 x 3
preferences), beats every tuned baseline (`frequency_1..5`, best 0.690;
`always_admit` 0.686) on hit rate at `write_weight=0`: 0.741-0.761
depending on preference, using 10-13x less write volume (write_ratio
0.025-0.032 vs. 0.32). As `write_weight` increases, hit rate degrades
smoothly and monotonically across all three preferences (0.76->0.73->0.70
->0.60-0.63->0.47-0.52) -- no collapse. This directly contradicts nothing
in Finding 20 (that was real data) but sharpens the asymmetry: the "one
predictor, many objectives without retraining" claim **holds on synthetic
held-out traces** but **does not hold on real traces** (Finding 20 item 5).
Report both sides -- this is a genuine, reportable asymmetry, not a
contradiction to resolve by picking one number.

**B. Churn generalization, negative RQ3 result.** `results/policies/val_churn/`
(frozen model/scales, trained on non-churn traces, evaluated on
`churn_phases=5, one_hit_fraction=0.2` val traces it never saw). The
synthetic edge from (A) shrinks and partly reverses: at `write_weight=0`,
learned hit rate is 0.498-0.515 vs. `always_admit` 0.497 and
`frequency_2`'s 0.527 -- a simple tuned heuristic now wins outright,
which did not happen on the non-churn test split. Still no collapse
(same smooth monotonic shape as A), so this is not the switch-collapse
pathology below -- it is a genuine capability gap: a predictor built on
stable-population statistics loses its edge under a churn distribution
shift it never saw. Disclose as a real RQ3 negative finding.

**C. Real eviction-horizon mismatch, now measured on cluster45 too --
extends Finding 6.** `results/horizon/real_cluster{3,10,45}.json`, run at
the actual production capacities used for real-trace label generation
(12,673 / 55,068 / 96,548) with `horizon=500` (the value Finding 6 chose
and label generation actually uses). Fraction of evictions landing inside
that 500-request window:

| cluster | role | mean eviction age | frac. within horizon=500 |
|---|---|---:|---:|
| cluster3 | training | 391 | 87.5% |
| cluster10 | val / early-stop | 5,000 | 0.0% |
| cluster45 | held-out | 3,412 | 0.0% |

cluster10's 0.0% was already known (Finding 6, as a disclosed
limitation); **cluster45's 0.0% is new** -- it was never measured before
and has the identical undercapture problem, previously undocumented.
Implication: every `ΔH`/`ΔB` label on cluster10 and cluster45 is computed
from a counterfactual window that closes long before a real eviction
would occur there, so those labels mostly measure "was this object
re-requested within 500 steps," not an eviction-aware counterfactual --
only cluster3's labels approximate the intended quantity. This bears
directly on CLAUDE.md Section 4's "important methodological question"
(horizon definition/approximation) and plausibly contributes to the
byte/hit-benefit transfer asymmetries already reported in Findings 9, 16,
and 20. Per CLAUDE.md Section 11, this needs an explicit decision, not a
silent fix -- treat as a disclosed limitation for the report today, revisit
per-cluster horizon calibration only if time allows after the freeze.

### Finding 22: consolidated limitations list, compiled for a triage discussion (not a new experiment)

User request: stop accumulating negative findings piecemeal and look at them
together, then decide which to actually attempt to fix given remaining time
before the 12/08 freeze, rather than only disclosing them. Pulled from every
Finding above plus one newly-confirmed item (#10). Grouped by whether a code
fix is realistically in scope today, not by which Finding it came from.

**Group 1 -- mechanical/code issues, plausibly fixable today:**

1. **Switch-collapse not actually fixed** (Finding 20.4). Threshold
   calibration didn't stop hits-only from collapsing to a near-zero admit
   rate within a single replay; the reviewer's "each setting should win on
   its own objective" requirement still fails post-calibration.
2. **`cluster10` is not a clean held-out cluster** (`train_real.py:115`,
   confirmed just now, not previously logged as its own Finding). It is the
   early-stopping validation set during training -- every "transfer" number
   reported for cluster10 (Findings 9, 14, 15, 16, 20) reflects a model that
   used cluster10 for model-selection decisions, not a genuinely unseen
   cluster. Only cluster45 is clean in this respect.
3. **Threshold calibration doesn't transfer across clusters** (Finding 15.2).
   The model can rank cluster10 objects almost perfectly (AUC 0.9993 for
   "balanced") while still predicting "admit" for up to 100% of them,
   because the zero/calibrated threshold was fit on cluster3 and never
   re-anchored per cluster. Related to #1 but distinct: #1 is collapse
   *within* a replay, this is miscalibration *across* clusters.
4. **Synthetic evaluator's `LearnedAdmission` still uses the O(n)
   `extract_features()` scan** (root cause of today's P1 timeout), never
   wired to the `FeatureTracker` the real-data scripts now use (Finding 20.1
   fixed that path only). The O(1) replacement already exists and is unit
   tested -- this is a wiring gap, not new design work.

**Group 2 -- genuine negative/scientific findings. Per CLAUDE.md SS11
("treat negative results as useful evidence... do not tune only to make the
proposed method look good"), these should be investigated for understanding,
not tuned away just to flip the number:**

5. **No learned-policy configuration beats the best tuned baseline on real
   data, on any cluster** (Finding 20.5) -- the core real-data RQ1 result is
   currently negative. Worth understanding *why* (e.g. is #1-3 suppressing
   it?) before accepting it as final, but not worth hand-tuning until it wins.
6. **Byte-benefit prediction does not transfer across clusters**, and the
   byte-proxy fix only rescues cluster10, not cluster45/cluster3 (Findings 9,
   14, 16, 20.3). Traced to a cluster3-specific noisy relationship
   (Finding 16) -- a data/training problem, not obviously a quick code fix.
7. **cluster45 byte-benefit AUC is below random** (0.3691 all-rows, 0.3113
   nonzero-only, Findings 15, 16) -- actively anti-correlated ranking, the
   single worst number in the project.
8. **Even in-sample decision AUC tops out at ~0.55-0.65** (Finding 15.3,
   16) -- capped partly by the 50-62% zero-label rate (Finding 8, 12), partly
   unexplained.
9. **Churn generalization fails** (Finding 21.B) -- a tuned heuristic beats
   the frozen predictor once the workload churns, a distribution shift the
   model never saw in training.
10. **Mechanism behind cluster10's high hit-benefit AUC is untraced**
    (Finding 16, sharpened by Finding 20.2) -- frequency's correlation sign
    flips between clusters, yet the model still ranks cluster10 well; not
    fully explained by what's been checked so far.

**Group 3 -- disclosed, likely not fixable before the freeze (compute- or
scope-bound):**

11. **Real eviction-horizon mismatch on cluster10 AND cluster45** (Finding 6,
    21.C) -- `horizon=500` only matches cluster3's real eviction age; fixing
    this means regenerating labels per-cluster with a different horizon,
    which is a multi-hour Great Lakes job, not a today fix.
12. **cluster10's near-uniform object sizes collapse OHR/BHR/write-cost into
    one metric** (Finding 4, 8, 11) -- a property of the workload, not
    something to fix in code; already handled by treating cluster45/cluster3
    as the clusters that can show real objective divergence.
13. **`extract_features()`'s window-bounding fix is scoped but not
    implemented** for the real-data path either, beyond what `FeatureTracker`
    already replaced (Finding 10/19/20.1) -- flagged as future work, needs a
    decision on window size and label-semantics impact before touching code.
14. Lower priority / already explicitly deferred: cluster3's off-by-one
    completeness label (Finding 14, believed harmless); pooling multiple
    training clusters for a real RQ1/RQ3 generalization claim (previously
    deferred to "later in the week" -- **note: today, 12/08, is the freeze
    date, so that window may no longer exist before the deadline**, worth
    flagging explicitly rather than silently carrying the old plan forward).

### Finding 23: Group 1 fixes applied (Finding 22, items 1-4) -- code changed, NOT yet re-run on Great Lakes

User direction: fix the mechanical/code issues before moving to the
scientific negative findings, so later numbers can be trusted. All four
Group 1 items from Finding 22 addressed in code this session; none of them
have been re-run yet (no torch/real traces available in this environment --
see the run plan below).

**Item 2 (cluster10 validation leak) -- fixed in `scripts/train_real.py`.**
Early stopping now uses a `VAL_FRACTION=0.15` held-out split carved out of
cluster3's own rows (shuffled, `SEED=42`), not cluster10. `cluster10` and
`cluster45` are both now `extra_check_dfs` -- genuinely unseen, no special
case for either. `completeness_label()` is only computed once on the full
cluster3 CSV now (a random row-subsample's max `trace_position` is not a
meaningful completeness signal -- would have mislabeled whichever split
happened to not contain the trace's last row). **Requires retraining**
(`models/mlp_real_multioutput_v1.pt` must be regenerated) -- every
downstream script that loads this checkpoint needs re-running afterward.

**Item 4 (synthetic evaluator's O(n) scan) -- fixed in `scripts/evaluate_policies.py`.**
Replaced the local `LearnedAdmission` class (the one that called
`extract_features()` on the full history every miss, root cause of the
P1 timeout) with `cache_research.learned.LearnedAdmissionPolicy` (aliased
on import) -- the same O(1) `FeatureTracker`-based class the real-data
scripts already use and that is covered by `tests/test_feature_tracker.py`.
`FeatureTracker` is verified equivalent to `extract_features()` on the same
prefix (that is the whole point of the regression test), so **Finding 21's
A/B numbers, generated under the old slow-but-correct code, are not
invalidated by this change** -- this is a performance/robustness fix for
future reruns (sweeps, ablations), not a correctness fix to those specific
numbers. `self.inference_seconds`/`model_forward_seconds` is no longer
tracked by this path (shared class doesn't time itself); acceptable since
Finding 19/20.1 already cover inference cost in detail elsewhere. Unused
`extract_features`/`time` imports removed.

**Item 3 (threshold doesn't transfer across clusters) -- diagnostic added
to `scripts/evaluate_decisions.py`.** Added an oracle-per-cluster-calibrated
threshold (`calibrate_utility_threshold` applied to *that cluster's own*
true labels) alongside the existing threshold=0 numbers, reported as
`oracle_tau`, `match_rate_oracle_tau`, `pred_admit_pct_oracle_tau`.
Explicitly labeled a diagnostic upper bound, not a deployment procedure --
a real deployment without retraining would not have a held-out cluster's
own true labels to calibrate against. This isolates ranking quality
(AUC, already computed) from threshold choice (the actual culprit behind
Finding 15.2's "cluster10 balanced ranks at AUC=0.9993 but admits ~100% of
objects at threshold=0").

**Item 1 (switch-collapse) -- root cause narrowed, an attempted fix added,
not yet validated.** Before writing any fix, checked locally (numpy + the
label CSV already present in the repo, no torch needed) whether the true
label distribution itself drifts across the 15,000-request replay window
used by `evaluate_objective_switch.py`:

| segment | n | pos% (admit-helps) |
|---|---:|---:|
| full cluster3 (0-~500k) | 133,153 | 29.62% |
| replay window, 1st half (pos 0-7,500) | 2,817 | 30.21% |
| replay window, 2nd half (pos 7,500-15,000) | 2,511 | 27.44% |

**The true label rate barely moves (30.2% -> 27.4%) while the observed
accept rate collapses 80x (3.3% -> 0.04%, calibrated run, Finding 20.4).**
This rules out "the trace itself dries up" and confirms the collapse is a
live, self-selected feature-distribution-shift artifact: calibrating tau
once on the full 500k-row offline aggregate (generated under the
`FrequencyThreshold(3)` continuation policy's own cache/admission
trajectory) does not track the utility distribution the model actually
sees once `LearnedAdmissionPolicy` is driving its own cache from empty --
once an object is admitted it stops appearing as a miss, so the live miss
stream increasingly over-represents whatever the model already scores
lower, compounding within a single run.

Added opt-in adaptive recalibration to `cache_research.learned.LearnedAdmissionPolicy`
(`target_admit_rate`, `recalibrate_every`, `recalibrate_window`, default
disabled so every existing caller/number is unaffected): every
`recalibrate_every` decisions, set `utility_threshold` to the quantile of
the last `recalibrate_window` *predicted* utilities that would admit
`target_admit_rate` of them. `target_admit_rate` is the offline aggregate's
own `mean(u_true > 0)` -- a training-cluster statistic, not a per-decision
oracle label, so this stays consistent with "no retraining, decision-layer
parameter only." `set_weights()` clears the recalibration window so a
mid-replay objective switch doesn't recalibrate against stale pre-switch
utilities. Wired into `evaluate_objective_switch.py` as `--adaptive`
(writes to a separate `*_adaptive.csv`, does not overwrite the existing
calibrated/uncalibrated results).

**Status: this is a principled attempt grounded in the local diagnosis
above, not a confirmed fix.** It directly targets the mechanism the data
supports (distribution drift, not data drift) rather than guessing. Needs
a real run against the real model/trace (Great Lakes) before claiming it
works -- see the run plan below.

**Great Lakes run plan, in dependency order (none of this has been run
yet):**

1. `sbatch slurm/train_real.sbatch` -- retrains the model with the
   cluster10-leak fix. Must finish before anything below, since it
   overwrites `models/mlp_real_multioutput_v1.pt`.
2. `sbatch slurm/p0_evaluate_decisions.sbatch` -- now includes the oracle-tau
   diagnostic columns; re-run needed both for the new model and the new
   columns.
3. `sbatch slurm/p0_evaluate_objective_switch.sbatch` -- now also runs
   `--adaptive`; check whether `real_objective_switch_adaptive.csv`'s
   hits-only 2nd-half `accepted_decision_rate` stays close to
   `target_admit_rate` instead of collapsing.
4. `sbatch slurm/p0_evaluate_real_policies.sbatch` -- uses the retrained
   model; Finding 20.5's "no learned config beats tuned baselines" result
   should be re-checked against the new model before accepting it as final.
5. Re-run `sbatch slurm/p1_synthetic_test.sbatch` and the churn-val
   evaluation only if a sanity check is wanted that the `FeatureTracker`
   wiring fix (item 4) reproduces Finding 21's exact numbers faster --
   not required for correctness, since the numbers shouldn't change.

### Finding 24: Great Lakes P0 re-run with the retrained model -- the switch-collapse was the validation-leak bug, not a calibration problem; cluster3's real-data RQ1 result flips positive; cluster10/cluster45 improve but stay negative

User ran the retraining + re-evaluation plan from Finding 23. Results reviewed
against the actual numbers, not assumed.

**Headline, causal claim stated carefully: fixing the cluster10 validation
leak (Finding 22.2) appears to have fixed the switch-collapse (Finding
20.4) as a side effect, with no need for the adaptive recalibration
mechanism (Finding 23's item 1).** Evidence: the **uncalibrated** run
(`real_objective_switch_uncalibrated.csv`, threshold fixed at exactly 0,
*zero code changed this session*) now satisfies the reviewer's actual
requirement with the new model alone:

| run (uncalibrated) | 2nd-half hit_rate | 2nd-half byte_hit_rate |
|---|---:|---:|
| hits_only | 0.7345 | 0.5587 |
| bytes_only | 0.6636 | 0.5973 |

hits_only now wins on hit_rate (0.735 > 0.664) and bytes_only wins on
byte_hit_rate (0.597 > 0.559) -- exactly backwards before (Finding 20.4:
hits_only's hit rate, 0.378, was *below* bytes_only's, 0.579). Accept rate
no longer collapses either: uncalibrated hits_only goes 64.2% -> 48.2%
(mild decline, not a crash to 0%); calibrated goes 12.2% -> 9.2%; the
`--adaptive` run goes 22.2% -> 30.4% (slightly *up*). Since the
uncalibrated path's code is unchanged and still fixes the collapse, the
retrained model itself -- not the calibration mechanism -- is the
operative fix. Plausible mechanism, not directly measured: early stopping
against cluster10 (badly mismatched distribution, Finding 4) likely
produced an undertrained/unstable model whose predictions were especially
sensitive to the live replay's self-selected feature distribution; early
stopping against an in-domain cluster3 split converges to a materially
different, more stable model. **The adaptive mechanism (Finding 23) is
not needed for this fix and can be treated as a validated-but-unnecessary
fallback**, not retired -- it did work when tested and may still matter
for workloads where the leak-driven instability isn't the whole story.

**cluster3's real-data RQ1 result reverses from negative to clearly
positive (Finding 20.5 partially overturned).** `real_policy_evaluation.csv`:
`learned[hits or balanced, ww=0]` now gets hit_rate 0.7107/0.7113 on
cluster3 vs. the best tuned baseline (`frequency_4`) at 0.6449 -- a real,
sizeable win (+10% relative), not a marginal one. Previously (same table,
old model): best learned was 0.5940, losing to `frequency_4`.

**AUC improved broadly, independent of the policy-level numbers above**
(`real_label_auc_diagnostics.csv`, target-level, no preference weights
involved): cluster3 hit-benefit AUC 0.5573 -> 0.6762 (nonzero 0.7733);
cluster10 byte-benefit AUC 0.432 -> **0.970, without the byte-proxy** (the
proxy used to be *required* to reach a similar number, Finding 20.3);
cluster45 byte-benefit AUC 0.3691 (actively anti-correlated) -> 0.5968
(roughly neutral, no longer backwards).

**This also resolves Finding 16's open mechanism question, in the opposite
direction than hoped.** Finding 16 flagged as unexplained that the (old,
leaky) model got cluster10 hit-benefit AUC=0.9706 despite frequency's
correlation sign flipping between clusters (cluster3 +0.10, cluster10
-0.997). The retrained model's cluster10 hit-benefit AUC is now **0.0559**
-- strongly anti-correlated, consistent with naively applying cluster3's
weak positive frequency relationship to a cluster where the true
relationship is strongly negative. The old 0.97 was very likely an
artifact of the leak-induced undertrained model, not a genuine mechanism
that needed tracing. Treat Finding 16's "unresolved tension" as resolved:
there was no special mechanism, just a bad model.

**New negative interaction: the byte-proxy now actively hurts cluster10**
(`real_label_auc_diagnostics_byteproxy.csv`, `real_policy_evaluation_byteproxy.csv`).
Since `ΔB̂ = ΔĤ x size` inherits the hit-benefit prediction's sign, and
that sign is now badly anti-correlated on cluster10 (AUC 0.056), the proxy
drags cluster10's byte-benefit AUC from 0.970 (the model's own, now-good
byte head) down to 0.056, and collapses `learned[bytes, ww=0]` on
cluster10 to the same degenerate "admit everything" pattern as `hits`
(hit_rate 0.5001, `accepted_decision_rate=1.0`) instead of 0.115
(worse hit rate, but not degenerate) without the proxy. **Reverses Finding
20.3's conclusion for cluster10 specifically** -- the byte-proxy was a
reasonable patch for the old model's broken byte head; now that the byte
head itself is good, the proxy is actively counterproductive there.
Recommendation (not yet applied -- flagging for a decision): drop the
byte-proxy as a default for any cluster where the model's own byte-benefit
AUC already exceeds the proxy's, rather than always preferring the proxy.

**oracle-tau diagnostic (Finding 22.3) confirms the ranking-vs-threshold
split cleanly on live numbers.** cluster10 bytes/ww=0: AUC=0.970 (excellent
ranking) but `match_rate`=0.500 at threshold=0 (still miscalibrated) vs.
`match_rate_oracle_tau`=0.887 at the per-cluster oracle threshold --
confirms Finding 15.2's point was specifically about threshold choice, not
ranking quality, now with a number attached instead of an inference.

**What is still genuinely negative, not fixed by retraining -- do not
overclaim:**
1. **cluster10 still degenerates to "admit everything" for `hits`/`balanced`
   preferences** (`accepted_decision_rate=1.0`, hit_rate exactly matches
   `always_admit`). Only `bytes` (without proxy) escapes this, and it
   underperforms `always_admit` (0.115 vs 0.500). `frequency_2..5` still
   collapse to near-zero on this cluster (Finding 12/20.5's cluster10
   heuristic-collapse story is unaffected by any of this session's fixes).
2. **cluster45 is close but does not beat its best baseline.**
   `learned[hits, ww=0]` = 0.4574 vs. `always_admit`/`frequency_1` = 0.4735
   (always_admit happens to be the best baseline here). A real gap, just a
   much smaller one than cluster3's.
3. **cluster45's byte-benefit AUC improved but is still mediocre**
   (0.5968 all-rows, 0.4942 nonzero-only -- close to random, not a clean
   win like cluster10's 0.970).

### Finding 25: Group 2 list revised in light of Finding 24, before starting work on it

Group 2 (Finding 22) was written before the Group 1 fixes landed. Several
of its items are now stale -- resolved, partially resolved, or reframed by
Finding 24. Revising before starting, rather than working from the
original list, per CLAUDE.md SS11 (don't let a decision record go stale
silently).

**Resolved, drop from the active list:**
- Item 10 (mechanism behind cluster10's hit-benefit AUC): resolved by
  Finding 24 -- the old 0.97 was a leak-induced artifact, not a mechanism.
- Item 7 (cluster45 byte-benefit AUC below random): no longer below random
  (0.597 all-rows now vs. 0.369 before) -- downgraded to item C below, a
  different, milder question ("why still only middling," not "why
  backwards").

**Reframed, narrower than before:**
- Item 5 (no learned config beats tuned baselines, any cluster): **cluster3
  now clearly wins** (Finding 24). The real open question is cluster10 and
  cluster45 specifically, not "real data" generally -- see A and B below.
- Item 6 (byte-benefit doesn't transfer): **cluster10's byte-benefit now
  transfers very well** (AUC 0.970, without the proxy). cluster45 is the
  real remaining case -- see C below.
- Item 8 (in-sample AUC capped at ~0.55-0.65): the retrained model's
  in-sample AUC is now ~0.68-0.77 (Finding 24) -- materially better, no
  longer obviously capped by the zero-label rate alone. Not fully resolved
  (0.77 nonzero is good but not excellent) but no longer the same question.

**Still open, genuinely unexplained -- this is the active Group 2 list
going forward:**

~~A/B/C~~ -- **mechanistically explained (Finding 26, 27, 28), a single
coherent story backed by feature-range, bucketed-label-shape, model-
weight-sensitivity, and live-calibration evidence, not three separate
puzzles:**
- A (cluster10 degenerate): genuine ranking failure. `object_size` is the
  model's dominant hit-benefit feature everywhere, but 99.999% of
  cluster10's rows are tied on size, so ranking within that bulk falls to
  frequency/recency features that are both crushed by cluster3's
  normalization and have the wrong shape for cluster10's binary
  first-sighting structure. Confirmed not fixable by thresholding alone
  -- even the oracle-calibrated threshold collapses it further (Finding
  28), the opposite of what the row-level match-rate diagnostic implied.
- B (cluster45 close-miss): a correctly-*signed* but undersized
  relationship. cluster45's true object_size-hit_benefit correlation
  (-0.169) has the same sign as cluster3's (-0.590), just weaker --
  consistent with cluster45's hit-benefit AUC (0.675) landing in the same
  range as cluster3's own in-sample AUC (0.676). A magnitude mismatch,
  not an inverted one.
- C (cluster45 byte AUC still mediocre): the shared-hidden-layer's
  byte-benefit size-sensitivity is underfit on cluster3 (whose own
  size-byte relationship is weak, 0.040) and only leaks in enough,
  through the shared trunk, to handle cluster10's easy bimodal
  outlier-vs-bulk ranking task -- not cluster45's harder, continuous one,
  even though cluster45's true relationship is if anything cleaner
  (Diagnostic #4).
- ~~PINNED: pool multiple training clusters~~ -- **RUN, result is
  genuinely mixed (Finding 32).** Real partial win for B/C (cluster45's
  hit-rate gap nearly closes, 0.457->0.472 vs. baseline 0.4735; bytes
  hit-rate improves substantially, 0.298->0.448) at a modest real cost to
  cluster3's own fit (0.711->0.689, still beats baseline). A's degenerate
  cluster10 policy behavior is **unchanged** despite a dramatic AUC swing
  (0.056->0.9993) that does not survive contact with the actual
  threshold=0 decision (`pred_admit_pct`=100% either way) -- flag this
  precisely in the report, don't let the AUC number imply a fix that
  didn't happen at the policy level. Restoring two held-out clusters via
  a fresh cluster's labels remains a legitimate follow-up if there's time
  after the freeze; not pursued further today.
~~D. Byte-proxy decision~~ -- **DECIDED (Finding 29): do not recommend it.**
  Already defaults to off in every script; decision is to keep it that
  way and not suggest enabling it in the report, given it was a
  reasonable mitigation for the old, leak-damaged model (Finding 20.3)
  but the retrained model's own byte-benefit head is now better nearly
  everywhere tested (catastrophic harm on cluster10, mixed-to-neutral
  elsewhere). Kept in scripts as an available ablation, not a default.
~~E. Churn generalization fails~~ -- **diagnosed locally (Finding 29): a
  different mechanism from A/B/C, not a recurrence of it.** No
  normalization crush, no sign flips between train and churn-val for any
  of the 10 features -- unlike cluster10's case. What shifts is relative
  magnitude: `historical_frequency`'s correlation with `net_hit_benefit`
  weakens under churn (+0.172 -> +0.051) while `recent_frequency`'s and
  `decayed_frequency`'s strengthen (+0.091 -> +0.140, +0.078 -> +0.122) --
  a representation-reweighting failure (the model leans on long-run
  history, which churn makes less informative, and under-leans on
  recency, which churn makes more informative), not a range/sign problem.
  **CONFIRMED from the model's own weights (Finding 30):**
  `historical_frequency` is the model's dominant feature by ~4.5x over
  any other (sensitivity unchanged between train/churn-val, as expected
  for a frozen model), but its effective range compresses ~2.5x under
  churn (41.89 -> 16.78) while the compensating features
  (`decayed_frequency`/`recent_frequency`) keep their full range but get
  little weight. Same mechanism family as A, far milder severity --
  explains why E degrades smoothly instead of collapsing. E is closed;
  no further diagnostics planned unless new evidence surfaces.

**Deliberately still deferred, lowest priority (unchanged from Finding
22):** pooling multiple training clusters for a real RQ1/RQ3 generalization
claim; cluster3's off-by-one completeness label (believed harmless).

### Finding 26: feature-normalization mismatch is a concrete, quantified mechanism behind A/C -- found locally, no model needed

Starting Group 2 (items A/B/C). Before proposing diagnostics, checked
whether the raw feature *distributions* (not just the correlation
coefficients already in `real_feature_correlations.csv`) explain anything,
using only the label CSVs already in the repo (numpy + `csv`, no torch).

**Mechanism for A, cluster10's hit-benefit AUC=0.056 (Finding 24):
`historical_frequency` is compressed to a 0.0012-wide sliver by cluster3's
normalization.** cluster10's entire frequency range is {0, 1, 2} (median
0) -- a direct consequence of Finding 2's ~2 requests/object. Bucketing
`net_hit_benefit` by frequency shows why this is catastrophic for a
cluster3-trained model:

| cluster | freq bucket | mean(net_hit_benefit) |
|---|---|---:|
| cluster10 | freq=0 (first sighting) | **+1.000** |
| cluster10 | freq=1 (second sighting) | **+0.001** |
| cluster3 | freq in [0,3] | +0.137 |
| cluster3 | freq in [3,21] | -0.067 |
| cluster3 | freq in [256,20489] | +0.303 |

cluster10's true relationship is a sharp step right at the bottom of the
range (admitting on first sight nets ~1 guaranteed hit later, since there
is rarely a 3rd visit left to capture; admitting on 2nd+ sight nets
nothing). cluster3's relationship is a complex, non-monotonic (roughly
U-shaped) curve spanning a frequency range to 20,489 -- the overall weak
`+0.099` correlation (Finding 16) was always an average over this
U-shape, not a clean linear signal.

Applying cluster3's own feature-normalization stats
(mean=287.19, std=871.25, computed directly from the label CSV) to
cluster10's three possible values:

| raw freq | z-score |
|---:|---:|
| 0 | -0.32963 |
| 1 | -0.32848 |
| 2 | -0.32733 |

Three values 0.0012 apart, against a training range of **23.19** z-score
units. **The model is not learning the wrong sign on cluster10 -- it is
structurally unable to resolve the one feature that would separate
"first sighting" (label ~+1) from "already seen" (label ~0), because
cluster3's normalization crushes it to a sliver far smaller than any
plausible local curvature of a smoothly-trained ReLU net.** This is a
normalization/feature-engineering problem, not necessarily a model
capacity or training problem.

**cluster10 also has two literally-zero-variance features: `eviction_victim_bytes`
and `eviction_victim_frequency` are exactly 0.0 for 100% of its 499,487
rows** (mean=std=0.0 exactly -- this is also why `real_feature_correlations.csv`
left those cells blank, undefined Pearson correlation). Root cause:
`cache_occupancy_ratio` on cluster10 averages **2.8%** (vs. cluster3's
96.2%, cluster45's 97.9%) -- the cache essentially never fills during
label generation (consistent with Finding 11's `FrequencyThreshold(3)`
getting exactly 0% hit rate there: almost nothing reaches the admit
threshold, so there is rarely eviction pressure to generate a nonzero
victim). Two full input dimensions carry zero signal on this cluster, and
`cache_occupancy_ratio` itself lands at z ~= -11.8 relative to cluster3's
distribution -- a massive, genuinely out-of-distribution excursion, not
just a compressed range.

**`object_size` is the one feature that *doesn't* collapse as badly.**
z-range on cluster10 is [-0.35, 10.37] (vs. cluster3's own training range
of [-0.39, 17.24]) -- compressed, but same order of magnitude, thanks to
cluster10's rare large outliers (Finding 4: ~2 of every 10 unique objects
are ~3,200-3,300 bytes against a ~22-byte bulk). This is a plausible
reason **byte-benefit** (which should lean on size) transfers far better
(AUC 0.970) than **hit-benefit** (which should lean on frequency, now
unresolvable) on the same cluster -- not yet confirmed against the
model's actual learned weights, see Diagnostic 2 below.

**cluster45 shows the same mechanism, weaker.** Its frequency range (0 to
2,606, median 0) is wider than cluster10's but still far narrower than
cluster3's training range (0 to 20,489) -- partial compression, not total.
Its `object_size` z-range is actually *more* compressed than cluster10's
([-0.41, 2.98] vs. cluster10's [-0.35, 10.37]) -- cluster45's sizes are
more uniformly "modest" with no large-outlier tail to stretch the range,
unlike cluster10's bimodal (tiny-bulk + rare-huge) distribution. Eviction
pressure is real but milder than cluster3's (`eviction_victim_bytes`
zero_frac 61% vs. cluster3's 52%, cache_occupancy 97.9% vs. 96.2% -- close
to cluster3, not degenerate like cluster10). This is consistent with
cluster45's AUCs being bad-but-not-backwards (hits 0.675, bytes 0.597)
rather than cluster10's extremes (0.056 and 0.970) -- a graded version of
the same mismatch, not a qualitatively different problem.

**This reframes B's "why does cluster45 lose by a small margin" question
as likely the same mechanism as A, just milder** -- worth testing directly
rather than assuming a different cause.

**Proposed diagnostics going forward (none run yet -- discuss with user
before running):**

1. **Model weight/sensitivity inspection (needs Great Lakes/torch, cheap).**
   Extract the exact feature_mean/feature_std from the checkpoint (this
   session approximated cluster3's stats from the label CSV directly,
   which should be close but is not exactly the 85% training split) and
   compute per-feature sensitivity (e.g. mean |d(output)/d(input_j)|,
   closed-form for a 1-hidden-layer ReLU net, no autograd needed) for
   each output head. Confirms or refutes "the model leans on object_size
   for byte-benefit and frequency for hit-benefit" directly from the
   learned weights, instead of inferring it from correlations alone.
2. **Per-cluster oracle-calibrated threshold through the *end-to-end
   policy* evaluator (needs Great Lakes/torch).** `evaluate_real_policies.py`
   currently always uses `utility_threshold=0.0` -- it has never tried a
   calibrated threshold the way `evaluate_objective_switch.py` now does.
   Running cluster10/cluster45 with their own label-implied
   `target_admit_rate` (same mechanism already built for Finding 23/24)
   would directly answer: how much of B's hit-rate gap is a threshold
   choice we simply haven't tried yet, vs. a genuine ranking failure like
   cluster10's hits (already known to be AUC=0.056, so calibration can't
   fix that one -- Diagnostic 3 below already shows this) vs. cluster45's
   (AUC=0.675, decent ranking, real headroom per the oracle-tau numbers
   already in `real_decision_evaluation.csv`).
3. **Already answerable from existing data, no new run needed:** combine
   Finding 24's AUC numbers with the oracle-tau columns already in
   `real_decision_evaluation.csv` to classify A vs. B as "ranking problem"
   vs. "threshold problem" right now: cluster10 hits
   (AUC=0.056, `match_rate_oracle_tau`=0.163 -- still bad even at the best
   possible threshold, a genuine ranking failure) vs. cluster45 hits
   (AUC=0.675, `match_rate_oracle_tau`=0.680 -- real headroom, a threshold
   problem more than a ranking one). This alone suggests Diagnostic 2 is
   likely to help cluster45 and not cluster10.
4. **Extend Diagnostic 1's bucketed-mean analysis to `object_size` x
   `net_byte_hit_benefit`, same method, to ground C with the same rigor
   as A** -- not yet done, straightforward to run locally (no torch) if
   useful before committing Great Lakes time to Diagnostic 1/2.

### Finding 27: Diagnostics 1 and 4 run locally; Diagnostics 2 and 3 implemented, awaiting a Great Lakes run

**Diagnostic #1 (classify every cluster/preference as a ranking problem vs.
a threshold problem), run locally against `real_decision_evaluation.csv`:**

| cluster | preference | AUC | match_rate (tau=0) | match_rate (oracle tau) | verdict |
|---|---|---:|---:|---:|---|
| cluster3 | hits | 0.676 | 0.331 | 0.684 | threshold |
| cluster3 | bytes | 0.689 | 0.317 | 0.680 | threshold |
| cluster3 | balanced | 0.690 | 0.339 | 0.684 | threshold |
| cluster10 | hits | **0.056** | 0.500 | 0.163 | **ranking** |
| cluster10 | bytes | 0.970 | 0.500 | 0.887 | threshold |
| cluster10 | balanced | 0.507 | 0.500 | 0.521 | ranking (AUC~random) |
| cluster45 | hits | 0.675 | 0.348 | 0.680 | threshold |
| cluster45 | bytes | 0.597 | 0.301 | 0.588 | threshold |
| cluster45 | balanced | 0.677 | 0.350 | 0.684 | threshold |

**Surprise, not previously stated this plainly: `utility_threshold=0.0` is
a bad default almost everywhere, including in-sample on cluster3** (raw
match_rate ~0.32-0.35 vs. ~0.68-0.88 at the oracle threshold, for every
row except cluster10's hits/balanced). Only cluster10 `hits` and
`balanced` are genuine ranking failures that no threshold can fix (AUC at
or below random) -- matching Finding 26's frequency-crush mechanism
exactly, since both preferences weight hit-benefit $\geq$ 0.5. cluster10
`bytes` (weight=0 on hit-benefit) escapes this and is purely a threshold
problem, consistent with object_size (not frequency) driving it. This
means most of what looked like model/transfer mediocrity across the board
may really be "we only ever evaluated at the wrong operating point" --
Diagnostic #2 below tests this directly at the end-to-end policy level,
not just the decision-metric level.

**Diagnostic #4 (bucketed `object_size` vs. `net_byte_hit_benefit`, same
method as Finding 26's frequency analysis), run locally:**

| cluster | pattern |
|---|---|
| cluster3 | clean, monotonic: mean byte-benefit rises from +1.4 (size~19) to +18.6 (size~338) |
| cluster10 | **99.999% of rows sit at exactly size=22** (median=size); the "signal" is carried entirely by a handful of rare ~3,200-3,300-byte outliers |
| cluster45 | clean, monotonic, same shape as cluster3: +4.9 (size~10) to +35.4 (size~140) |

cluster45's true size-benefit relationship is just as clean as cluster3's
-- if anything a *better*-behaved transfer case than cluster10's, which
only looks good on byte-benefit AUC because ranking a tiny number of
extreme outliers above a near-uniform bulk is a numerically easy task
(large separation, almost no continuous variation to get wrong), not
because the model is doing fine-grained generalization. This reframes
cluster10's 0.970 byte AUC: likely an easy-outlier-ranking success, not
proof the byte-benefit relationship "transfers well" in the harder,
continuous sense that would matter on a workload without such a skewed
size distribution. **Open question for C, not yet resolved:** if
cluster45's size relationship is this clean, why is its byte AUC only
0.597/0.494 (near-random, worse than cluster10's)? Candidate explanation,
not yet confirmed: cluster45's actual `object_size` range sits further
inside cluster3's dense training region (z-range [-0.41, 2.98], Finding
26) than cluster10's rare large outliers do (z-range [-0.35, 10.37]) --
Diagnostic #2/#3 below should help distinguish "noise from other factors"
vs. "normalization/range" as the explanation.

**Diagnostic #2 implemented, not yet run (needs Great Lakes/torch).**
`scripts/evaluate_real_policies.py` has always used `utility_threshold=0.0`
for every cluster -- added `--calibrate`, which computes a per-cluster
oracle threshold from that cluster's own label CSV (reusing
`calibrate_utility_threshold`, the same mechanism behind Finding 23/24's
`--adaptive` and `evaluate_decisions.py`'s `oracle_tau` column). Explicitly
a diagnostic upper bound, not a deployable no-retrain procedure. New
`oracle_taus_for_cluster()` helper; `CLUSTERS` now carries each cluster's
own label-CSV path (`labels` key) instead of always using cluster3's.

**Diagnostic #3 implemented, not yet run (needs Great Lakes/torch).** New
`scripts/analyze_model_sensitivity.py`: closed-form per-feature Jacobian
(`d(output)/d(x_norm)` for a Linear-ReLU-Linear net, exact, no autograd)
using `NumpyMLP`'s already-extracted weights. Reports, per cluster x
feature x output head: mean |sensitivity| in normalized units, the actual
normalized-feature range that cluster's rows occupy, and
`effective_output_swing = sensitivity x range` -- a first-order estimate
of how much that feature can actually move the model's output on that
cluster's real data. Directly tests whether the model leans on
`historical_frequency` for hit-benefit and `object_size` for byte-benefit,
as the correlation/bucket analyses (Findings 26, 27) suggest but don't
prove from the model's own weights.

**Great Lakes run plan:**

```
sbatch slurm/p0_evaluate_real_policies.sbatch   # now also runs --calibrate
sbatch slurm/analyze_model_sensitivity.sbatch   # new, independent, cheap
```

Both are independent of each other and of anything still running; neither
needs retraining or touches the model checkpoint.

### Finding 28: oracle calibration backfires everywhere at the live-replay level (a real methodological finding); model sensitivity confirms and refines the A/B/C mechanism

**Diagnostic #2 result, and it is a genuine surprise: the full-aggregate
oracle threshold makes EVERY tested cluster/preference WORSE at the
end-to-end live-replay level, including cluster3 itself.**
(`real_policy_evaluation_calibrated.csv` vs. the uncalibrated run,
`learned[*, ww=0]` hit_rate):

| cluster | preference | uncalibrated | oracle-calibrated | best baseline |
|---|---|---:|---:|---:|
| cluster3 | hits | 0.7107 | 0.7000 | 0.6449 |
| cluster3 | bytes | 0.6436 | 0.6134 | 0.6449 |
| cluster3 | balanced | 0.7113 | 0.6693 | 0.6449 |
| cluster10 | hits | 0.5001 (degenerate: admits everything) | **0.0000** (degenerate: admits almost nothing, tau=1.05) | 0.5001 |
| cluster10 | bytes | 0.1150 | 0.0205 | 0.5001 |
| cluster45 | hits | 0.4574 | 0.2501 | 0.4735 |
| cluster45 | bytes | 0.2981 | 0.2381 | 0.4735 |

This directly contradicts what Diagnostic #1's row-level match-rate
numbers suggested (oracle tau looked like a big win there: match_rate
0.33->0.68 on cluster3, 0.50->0.89 on cluster10 bytes). **The row-level
decision metric and the end-to-end live-replay metric are measuring
different things, and improving one does not mechanically improve the
other.** Most likely explanation: the oracle tau is fit to match an
admit-rate target over the *entire* 500k-row offline aggregate (generated
under `FrequencyThreshold(3)`'s own cache trajectory), but the live
replay only covers the *first 15,000 requests* under the model's *own*
admission trajectory from an empty cache -- the same kind of
offline-aggregate-vs-live-self-selected-distribution mismatch diagnosed
in Finding 23/24, except this time it is not fixed by a better-trained
model, because it also interacts with each row's counterfactual label
being computed under a *fixed reference continuation policy*, not under
the sequence of decisions the live replay is actually making (CLAUDE.md
SS4's own caution: "admission changes cache state and can affect later
decisions" -- this is a concrete instance of exactly that approximation
gap, not a hypothetical one).

**Practical conclusion: do not pursue full-aggregate oracle calibration
further as a fix for A or B.** It is not simply "the right threshold we
hadn't tried" -- it is reliably worse than `tau=0` at the live-replay
level everywhere tested. If threshold adjustment is worth revisiting at
all, the validated-but-shelved `--adaptive` mechanism (Finding 23,
recalibrates against the *live* replay's own recent utility distribution,
not a static offline aggregate) is the more promising direction, not a
better static number.

**Diagnostic #3 result: `object_size` is the model's dominant driver for
`net_hit_benefit` on ALL THREE clusters**, not `historical_frequency` as
Finding 26's framing emphasized (`model_sensitivity.csv`, ranked by
`effective_output_swing`): cluster3 11.08, cluster10 5.74, cluster45 3.64,
all #1. This is consistent with cluster3's own correlation table (Finding
26): `object_size` correlates with `net_hit_benefit` at -0.590, actually
*stronger* than `historical_frequency`'s +0.099 -- the model learned
size as its primary hit-benefit signal, not frequency primarily.

**This refines, not replaces, Finding 26's mechanism for cluster10.**
`object_size`'s raw range on cluster10 is only moderately compressed
(z-range 10.795 vs. cluster3's 17.738) -- not nearly as crushed as
`historical_frequency`'s 0.0012-wide sliver. But 99.999% of cluster10's
rows share the *exact same* size value (22 bytes, Finding 4) -- so
`object_size` only usefully separates a handful of rare large outliers
from the bulk; it cannot discriminate *within* the bulk, which is 99.999%
of the data and therefore nearly all of what AUC is measuring. Ranking
within that bulk falls to the next-largest-swing features --
`time_since_last_access` (0.96), `decayed_frequency` (0.91) -- which
*are* governed by the crushed, wrong-shaped frequency/recency
relationship Finding 26 already identified. Both diagnostics are correct
and complementary: size dominates the model's sensitivity in an absolute
sense, but frequency/recency dominate the *effective* ranking signal
within cluster10's near-homogeneous bulk, which is why AUC still lands at
0.056 (actively backwards, not just noisy) rather than ~0.5 (uninformed).

**For `net_byte_hit_benefit`, a shared-hidden-layer effect likely explains
why cluster10 transfers (0.970 AUC) and cluster45 doesn't (0.597).** On
cluster3 (training), `object_size` is *not* the model's top byte-benefit
feature -- `eviction_victim_frequency` (5.44) and `time_since_last_access`
(4.97) rank higher, `object_size` is 4th (3.13), consistent with
cluster3's own weak size-byte correlation (0.040, Finding 26). The
checkpoint is a single shared hidden layer with two output heads, not two
independent networks -- so the strong size-sensitivity the hidden layer
learned *for hit-benefit* (where cluster3's size relationship is strong,
-0.590) can leak into the byte-benefit head through shared hidden units,
even though byte-benefit's own training signal for size is weak. On
cluster10, `object_size` is still the #1 byte-benefit feature (swing
5.22) -- enough leaked size-sensitivity to correctly separate the rare
large outliers from the bulk (an easy ranking task, Diagnostic #4).
On cluster45, `object_size` doesn't even appear in the top 5 byte-benefit
features (`decayed_frequency` leads at 1.14) -- the same leaked
size-sensitivity is not enough to resolve cluster45's *continuous,
moderate* size distribution (Diagnostic #4: a clean monotonic
relationship, but no easy bimodal shortcut), leaving its byte-benefit AUC
only middling (0.597).

**This gives A, B, and C a single, coherent, numbers-backed explanation,
not three unrelated puzzles:**
- **A (cluster10 hits/balanced degenerate):** genuine ranking failure.
  `object_size` can't discriminate cluster10's near-uniform bulk;
  frequency/recency features are crushed by cluster3's normalization
  *and* have the wrong shape for cluster10's binary first-sighting
  structure (Finding 26). Not fixable by any single threshold (confirmed
  directly: even the oracle tau collapses it further, Finding 28).
- **B (cluster45 close-miss on hit rate):** a *correctly-signed but
  undersized* relationship, not an inverted one. cluster45's true
  `object_size`-vs-`net_hit_benefit` correlation is -0.169 -- same sign as
  cluster3's -0.590, just weaker. The model's learned slope is roughly
  right in direction, just calibrated to a steeper cluster than cluster45
  actually is. Consistent with cluster45's hit-benefit AUC (0.675) being
  in the same range as cluster3's own in-sample AUC (0.676) -- this is a
  magnitude mismatch, not a representation failure.
- **C (cluster45 byte AUC still mediocre):** the shared hidden layer's
  byte-benefit size-sensitivity, underfit on cluster3 (where the true
  size-byte relationship is weak), leaks in just enough to handle
  cluster10's easy bimodal outlier-ranking task but not cluster45's
  harder, continuous one -- even though cluster45's true relationship is
  if anything cleaner than cluster10's (Diagnostic #4).

**Natural, well-motivated next step, not yet started and not decided on:**
training on a second, size-diverse cluster (pooling cluster3 with another
cluster, or re-weighting the loss toward byte-benefit) would directly
target B and C's shared root cause (underfit size-sensitivity, calibrated
to cluster3's specific size distribution) rather than being a vague
"generalization would probably help" claim. This reconnects to the
long-deferred "pool multiple training clusters" item (Finding 22/25,
previously lowest priority) with a concrete mechanistic justification it
didn't have before -- worth an explicit decision with the user before
attempting it, both because it is a bigger scope change than a diagnostic
script and because of the 12/08 freeze-date time pressure already on
record (Finding 22, item 14).

### Finding 29: pooled-training idea pinned for later; D (byte-proxy) decided; E (churn) diagnosed locally -- a different mechanism from A/B/C, new Great Lakes diagnostic written

**Pooled-training idea explicitly pinned, not started.** User: "We keep
seeing that the learned consequence model does not transfer well. But we
don't let the model learn the consequences of diverse traces. Let's put a
pin in that since it will probably need more label generation work to be
done... Keep track of it so we can come back to it later." Tracked as its
own open-question item below (not folded into A/B/C's writeup) --
training on a second, size-diverse real cluster (motivated mechanistically
by Finding 28's B/C analysis: underfit size-sensitivity calibrated to
cluster3 alone) requires generating full counterfactual labels for
whichever second cluster is chosen, which is the same multi-hour
Great-Lakes-walltime cost documented in Finding 7/13 -- not a quick
follow-up, correctly deferred.

**D (byte-proxy) -- decided, no code change needed.** `--byte-proxy`
already defaults to off everywhere (Finding 24 found the problem by
explicitly passing the flag, not from any default behavior). Given the
evidence: catastrophic harm on cluster10 (AUC 0.970 -> 0.056, inherits the
now-bad hit-benefit sign), roughly neutral on cluster45 (0.597 -> 0.611),
mixed on cluster3 (0.689 -> 0.654 all-rows worse, 0.640 -> 0.693 nonzero
better) -- **decision: do not recommend the byte-proxy going forward.**
It was a reasonable mitigation for the *old*, leak-damaged model's broken
byte-benefit head (Finding 20.3); the retrained model's own head is now
better nearly everywhere it was tested. Keep the flag in the scripts as
an available ablation/fallback, not as a recommendation. Report framing:
state this as a decision reversed by evidence (Finding 20.3's original
recommendation no longer holds), not silently dropped.

**E (churn generalization, Finding 21.B) -- diagnosed locally, and it is
a genuinely different mechanism from A/B/C, not the same one recurring.**
Loaded the per-example label CSVs already in the repo (54 non-churn train
traces, 167,955 rows; 36 churn-val traces, 172,374 rows -- these CSVs
exist alongside `dataset/experiments{,_churn}/{train,val,test}/*.json`
since the synthetic generator writes per-example counterfactual labels
directly, no separate label-generation step needed here unlike the
real-data pipeline).

*No normalization crush, unlike A.* Every feature's z-scored range under
churn is comparable to (sometimes wider than) its training range --
`historical_frequency`'s churn range [-0.32, 16.46] is narrower than
train's [-0.32, 41.58] (~40%) but nothing like cluster10's 0.0012-wide
sliver. `cache_occupancy_ratio`'s churn minimum (-3.00) matches train's
own minimum exactly -- no OOD excursion either.

*No sign flips, unlike A.* Every one of the 10 features keeps the same
correlation sign between train and churn-val for both targets.

*What actually shifts: relative magnitude, not sign or range.*
`historical_frequency`'s correlation with `net_hit_benefit` weakens under
churn (train +0.172 -> churn-val +0.051), while `recent_frequency`'s and
`decayed_frequency`'s *strengthen* (+0.091 -> +0.140, +0.078 -> +0.122).
Mechanistically sensible: `churn_phases` re-ranks Zipf popularity in
phases, so accumulated long-run history becomes less predictive of future
value once the ranking changes, while recent behavior becomes relatively
more informative -- exactly the kind of reweighting a model trained only
on stable (non-churn) traces has no reason to have learned. This is a
*representation-reweighting* failure under distribution shift, not a
range-crushing/sign-inversion one -- consistent with Finding 21.B's own
observation that the decision layer degrades *smoothly* under churn
(no collapse), unlike cluster10's ranking failure.

**New diagnostic written, not yet run (needs Great Lakes/torch).**
`scripts/analyze_synthetic_sensitivity.py` -- same closed-form-Jacobian
method as Diagnostic #3 (Finding 27/28), pointed at the synthetic
checkpoint (`models/mlp_multioutput_v1.pt`) and the train/churn-val CSVs
already in the repo. Tests whether the model's own learned weights lean
more heavily on `historical_frequency` than `recent_frequency`/
`decayed_frequency`, as the correlation shift above predicts, directly
from the model rather than inferring it from correlations alone (the same
distinction Diagnostic #3 drew for A/B/C).

```
sbatch slurm/analyze_synthetic_sensitivity.sbatch
```

Independent of everything else currently queued; no raw trace
regeneration, no retraining, ~10 min budget (should finish in well under
a minute given the data sizes involved).

### Finding 30: synthetic model sensitivity confirms E's mechanism directly from the weights -- a milder version of the same range-compression effect as A, which is why it degrades gracefully instead of collapsing

`results/real_trace/synthetic_sensitivity.csv`, same closed-form-Jacobian
method as Diagnostic #3 (Finding 27/28), now against the synthetic
checkpoint:

| dataset | target | top feature | sensitivity | x_norm_range | effective_swing |
|---|---|---|---:|---:|---:|
| train_nochurn | net_hit_benefit | historical_frequency | 0.733 | 41.89 | **30.69** |
| val_churn | net_hit_benefit | historical_frequency | 0.761 | 16.78 | **12.77** |
| train_nochurn | net_hit_benefit | decayed_frequency (2nd) | 0.209 | 32.13 | 6.71 |
| val_churn | net_hit_benefit | decayed_frequency (2nd) | 0.206 | 32.13 | 6.63 |

**`historical_frequency` is the model's overwhelmingly dominant feature**
on this pipeline -- its effective swing (30.69) is ~4.5x the next-highest
feature's (decayed_frequency, 6.71), for both targets, on the data it was
trained on. This is a sensible thing to learn: in the non-churn synthetic
pipeline, popularity is stationary throughout a trace, so accumulated
history is a strong, reliable signal.

**The model's learned *sensitivity* to each feature barely changes
between train and churn-val** (0.733 -> 0.761 for `historical_frequency`,
as expected -- it is a frozen model applying the same function to both).
**What changes is the feature's own range**: `historical_frequency`'s
compresses from 41.89 to 16.78 (2.5x) under churn, while
`decayed_frequency`'s and `recent_frequency`'s stay essentially unchanged
(32.13 -> 32.13, 26.61 -> 26.61). Combined effect: the model's single most
heavily-weighted feature loses more than half its effective ability to
move the output under churn (swing 30.69 -> 12.77), while the features
that could compensate (`decayed_frequency`/`recent_frequency`, whose true
correlation with `net_hit_benefit` Finding 29 showed actually *strengthens*
under churn) remain available at full range but get comparatively little
weight from a model that never had reason to lean on them during
training.

**This is the same mechanism family as A (Finding 26/28: a dominant
feature's effective range shrinks under distribution shift), just far
milder.** cluster10's `historical_frequency` range collapsed ~19,000x
(23.19 -> 0.0012) under the real-data shift, inverting its effective
ranking entirely (AUC 0.056). Here the compression is only ~2.5x (41.89 ->
16.78) -- degrading, not inverting, the model's primary signal. This
directly explains why E degrades *smoothly* (Finding 21.B: a tuned
heuristic wins, but by a modest margin, with no collapse) while A fails
catastrophically (degenerate admit-everything/reject-everything) -- not
two different kinds of robustness, but the same range-compression
mechanism at two very different severities.

**E is now closed with the same level of confidence as A/B/C**: diagnosed
from raw-feature correlations and ranges (Finding 29, no torch needed),
then confirmed directly from the model's own learned weights (this
Finding, Great Lakes). No further diagnostics planned for E unless new
evidence surfaces.

### Finding 31: pooled-training experiment implemented -- cluster3+cluster45 pooled, cluster10 the sole remaining held-out cluster, awaiting a Great Lakes run

Picked the pinned pooled-training item back up (Finding 29). Explicit
decision with the user (via a direct trade-off question, not assumed):
**pool cluster3+cluster45 now** (no new label generation -- both already
fully labeled) **rather than generate a fresh 4th cluster's labels**
(would preserve two held-out clusters for RQ3 but costs hours-to-days per
Finding 7, not realistic before the 12/08 freeze). Tracked explicitly:
this narrows RQ3's evidence base from two held-out clusters to one
(cluster10) -- a real, disclosed trade-off, not a silent one. Generating
a fresh cluster to restore two-held-out-cluster evidence remains a
legitimate follow-up if there's time after the freeze.

**`scripts/train_real_pooled.py` (new)**: mirrors `train_real.py` exactly
(architecture, hyperparameters, feature exclusions, the Finding 22 item 2
validation-split-from-training-data discipline) except: trains on
cluster3+cluster45 concatenated (`_source_cluster` tag column added for
diagnostic printing, dropped before use as a feature), carves the 15%
validation split from the *pooled* 458k rows (not stratified by source
cluster -- unnecessary at this scale, both clusters appear in both splits
with overwhelming probability), and only holds out cluster10.
Deliberately still excludes `cache_capacity` even though pooling two
different capacities (12673, 96548) would give it real variance -- to
isolate "does more diverse training data help" from "does adding a
capacity feature help" as two separate questions, not conflated in one
experiment. Writes to a **separate checkpoint**
(`models/mlp_real_multioutput_pooled_v1.pt`), so Finding 24's
single-cluster baseline stays intact and directly comparable via
`--checkpoint` on the existing evaluation scripts (no changes needed
there).

**Great Lakes run plan:**

```
sbatch slurm/train_real_pooled.sbatch
```

Runs training, then the same two evaluations Finding 24 used for the
baseline model (`evaluate_decisions.py`, `evaluate_real_policies.py`),
pointed at the pooled checkpoint, writing to `*_pooled.csv` paths that
don't clobber the baseline's results. Pull back
`results/real_trace/real_decision_evaluation_pooled.csv`,
`real_label_auc_diagnostics_pooled.csv`, and
`real_policy_evaluation_pooled.csv` for comparison against Finding 24's
numbers -- particularly cluster10's byte/hit AUC and hit rate, and
cluster45's own in-sample fit (no longer a transfer test, but useful to
confirm the model actually learned the stronger size-byte relationship
it was pooled in for).

### Finding 32: pooled-training result is real but genuinely mixed -- B/C partially fixed at the policy level, A's degenerate behavior unchanged despite a dramatic (and likely cosmetic) AUC swing, cluster3 pays a modest cost

Comparing the pooled model (`mlp_real_multioutput_pooled_v1.pt`, trained on
cluster3+cluster45) against the single-cluster baseline (Finding 24), at
`ww=0`:

| cluster | metric | baseline (best tuned) | single-cluster model | pooled model |
|---|---|---:|---:|---:|
| cluster3 | hit_rate (hits) | 0.645 | 0.711 | 0.689 |
| cluster3 | hit-benefit AUC | -- | 0.676 | 0.632 |
| cluster3 | byte-benefit AUC | -- | 0.689 | 0.588 |
| cluster10 | hit_rate (hits) | 0.500 | 0.500 (degenerate) | 0.500 (degenerate, **unchanged**) |
| cluster10 | hit-benefit AUC | -- | 0.056 | **0.9993** |
| cluster10 | hit_rate (bytes) | 0.500 | 0.115 | 0.480 |
| cluster10 | byte-benefit AUC | -- | 0.970 | 0.876 |
| cluster45 | hit_rate (hits) | 0.4735 | 0.4574 | **0.472 (gap nearly closed)** |
| cluster45 | hit-benefit AUC | -- | 0.675 | 0.738 |
| cluster45 | hit_rate (bytes) | 0.4735 | 0.298 | **0.448 (much closer)** |
| cluster45 | byte-benefit AUC (nonzero) | -- | 0.597 (0.494) | 0.530 (**0.278, worse**) |

**B is essentially closed**: cluster45's hit-rate gap narrows from 3.5%
relative to ~0.3% relative, consistent with Finding 28's B diagnosis
(correctly-signed, undersized relationship -- pooling gave the shared
representation more exposure to cluster45's own signal). **C improves
substantially at the policy level** (bytes hit-rate 0.298 -> 0.448) --
*despite* the underlying byte-benefit AUC getting *worse*, not better
(0.597 -> 0.530 all-rows, 0.494 -> 0.278 nonzero -- a real decline, not
noise). This is the same AUC/policy-outcome disconnect Finding 28 already
established with the oracle-calibration experiment, recurring here in the
opposite (favorable) direction: decision-level AUC and end-to-end
live-replay hit rate are measuring different things, and this cuts both
ways, not just toward "calibration backfires."

**A is NOT fixed at the policy level, despite a dramatic AUC change that
could easily be mistaken for a fix.** cluster10's hit-benefit AUC jumps
from 0.056 (strongly backwards) to 0.9993 (near-perfect) -- but
`pred_admit_pct` at `tau=0` is **100.0% for every preference on
cluster10** (same degenerate "admit everything" as the single-cluster
model), and the live policy replay confirms it: `learned[hits,ww=0]` on
cluster10 is still exactly 0.5001 with `accepted_decision_rate=1.0`,
identical to the baseline model. **AUC measures relative ranking, not
absolute calibration** -- a model whose raw outputs are uniformly
positive scores a perfect AUC (ranking is still well-ordered) while still
admitting everything at any zero-centered threshold. The 0.056 -> 0.9993
swing is real and worth understanding (plausible mechanism: pooling
changes the `historical_frequency` normalization basis -- pooled
mean/std is 84.83/487.50 vs. cluster3-alone's 287.19/871.25, and
cluster45's own frequency-hit-benefit correlation is near-zero, so
pooling likely pulled the net learned frequency-weight toward something
small-or-negative that happens to rank cluster10's binary structure
correctly by coincidence of composition, not by learning cluster10's
dynamics, which the model never saw) -- but it should be reported as a
striking number that did not fix the thing that actually matters
(the policy), not as "A is resolved."

**cluster3 pays a real, modest cost.** Hit rate declines 0.711 -> 0.689
(still clearly beats the baseline's 0.645, by a smaller margin); both
AUCs decline (0.676 -> 0.632, 0.689 -> 0.588). Expected: a 770-parameter
shared model fitting two more-different distributions (cluster3's
concentrated/heavy-tailed workload vs. cluster45's own profile) has less
room to specialize on either -- a genuine multi-task trade-off, not a
bug.

**Overall verdict, to report honestly rather than rounded up or down:**
pooled training is a real, partial win for the problem it specifically
targeted (B/C's underfit size-sensitivity), a non-fix dressed as a
dramatic number for A, and a real but modest cost to the training
cluster's own fit. Not "pooling solves generalization" and not "pooling
doesn't help" -- both would overclaim in a direction the numbers don't
support.

### Finding 33: architecture-experimentation phase started -- GBDT implemented, same evaluation pipeline as the MLP, awaiting a Great Lakes run

User request: significant pivot, now on a dedicated branch
(`rsk-model-experimentation`, `main` already has everything merged and
stays safe for presentation if nothing here pans out). Menu considered:
GBDT, MMoE, RL-based, "anything else suitable." Starting with GBDT per
explicit sequencing ("first GBDT... then MMoE... see where the numbers
take us").

**Menu assessment, recorded before building anything:**
- **GBDT**: motivated by Finding 26's specific mechanism -- tree splits
  operate on raw feature values, not z-scored ones, so cluster10's
  normalization-crush failure mode cannot recur in the same way. Caveat
  flagged to the user: sklearn has no mature joint multi-output boosting
  equivalent to the MLP's shared hidden layer, so two independent
  per-target boosters also double as the "separate objective-specific
  models" baseline CLAUDE.md Section 6 calls for -- useful, but it does
  not test RQ1's "one shared representation" claim.
- **MMoE**: motivated by Finding 28's mechanism -- shared-trunk
  interference between hit- and byte-benefit. Keeps RQ1's framing intact
  (shared experts, per-task gates). Queued as the next step after GBDT.
- **RL**: flagged a real tension rather than treating it as a drop-in
  option -- CLAUDE.md explicitly cautions against defaulting to RL, and
  conventional RL (learning the admit/reject policy directly) would
  collapse the predict-consequences/decide-separately decomposition that
  is RQ1's actual point. Recommended a narrower, compatible alternative
  instead if pursued: a TD/bootstrapped value-estimate as the *training
  target* (replacing the fixed `horizon=500` counterfactual label),
  which would directly address the still-unresolved horizon-mismatch
  limitation (Finding 6/21.C) without abandoning predict-then-decide.
  Not started; queued after MMoE.
- **Also suggested**: a hurdle/two-stage model (classify zero vs. nonzero,
  regress magnitude only on the nonzero part) targeting the 50-62%
  zero-label structural cap on AUC (Finding 8/15/16). Orthogonal to
  architecture choice; queued after GBDT/MMoE.

**GBDT implementation:**
- `src/cache_research/gbdt_model.py` (new): two independent
  `HistGradientBoostingRegressor`s (one per target, `early_stopping=True`
  so no manual patience loop needed), no feature normalization at all
  (deliberately -- this is the whole point of trying it).
  `GBDTAdmissionPolicy` mirrors `LearnedAdmissionPolicy`'s exact interface
  (same `FeatureTracker`-based `observe`/`__call__`, same utility
  formula/scales/byte-proxy/threshold handling) so it drops into the same
  `step()`/`replay()` machinery with no changes to `core.py`.
- `scripts/train_real_gbdt.py` (new): identical training data and
  held-out-cluster discipline as `train_real.py` (cluster3 only, 15% of
  cluster3's own rows held out, cluster10 AND cluster45 both genuinely
  unseen) -- isolates the architecture change as the only variable.
  Saves to `models/gbdt_real_multioutput_v1.joblib` (separate from the
  MLP's `.pt` checkpoint).
- `scripts/evaluate_decisions.py` and `scripts/evaluate_real_policies.py`
  extended with `--model-type {mlp,gbdt}` (default `mlp`, zero behavior
  change for every existing call site) -- same AUC/match-rate/oracle-tau
  diagnostics and the same live-replay baselines/calibration logic for
  both architectures, so GBDT's numbers land in the exact same CSV schema
  as Findings 24/27/28 and are directly comparable without any manual
  reconciliation.
- **Cost caveat, not yet measured**: GBDT's `.predict()` has materially
  higher per-call overhead than the MLP's NumPy forward pass (tree
  traversal vs. two matrix multiplies) -- `GBDTAdmissionPolicy.__call__`
  calls `.predict()` once per cache miss, same calling pattern as the
  MLP. Budgeted extra walltime for the live-replay run rather than
  assuming it's a problem; if it is, this is exactly the kind of
  overhead the deployment literature survey (Finding 18) says to move
  off the critical path, not evidence to abandon the architecture.

**Great Lakes run plan:**

```
sbatch slurm/train_real_gbdt.sbatch
```

Trains the GBDT (seconds, CPU-only, no GPU needed), then runs the same
two evaluations used for the MLP baseline, writing to `*_gbdt.csv` paths
that don't touch any existing MLP results. Pull back
`results/real_trace/real_decision_evaluation_gbdt.csv`,
`real_label_auc_diagnostics_gbdt.csv`, and
`real_policy_evaluation_gbdt.csv` for comparison against Finding 24's
MLP numbers.

### Finding 34: GBDT results in -- a near mirror-image AUC swap on cluster10, a real small win on cluster3, B unmoved, and a measured ~12x inference-cost increase

Comparing the GBDT (`gbdt_real_multioutput_v1.joblib`, cluster3-only
training, same held-out discipline as the MLP) against the MLP baseline
(Finding 24):

| cluster | target | MLP AUC (all) | GBDT AUC (all) |
|---|---|---:|---:|
| cluster3 (train) | hit | 0.676 | **0.744** |
| cluster3 (train) | byte | 0.689 | **0.719** |
| cluster10 (held-out) | hit | **0.056** (backwards) | **0.977** (near-perfect) |
| cluster10 (held-out) | byte | **0.970** (near-perfect) | **0.126** (backwards) |
| cluster45 (held-out) | hit | 0.675 | 0.692 |
| cluster45 (held-out) | byte | 0.597 | 0.463 (now below random) |

**cluster10's AUC pattern flips almost exactly, target for target.** The
MLP's hit-benefit was catastrophically backwards and its byte-benefit was
excellent; GBDT's hit-benefit is now excellent and its byte-benefit is
backwards. Plausible mechanism, explicitly NOT yet confirmed (would need
a feature-importance run, see below): GBDT trains the two targets as
fully independent boosters -- no shared trunk, so no leakage either way
(unlike the MLP's shared hidden layer, Finding 28). cluster3's own
byte-benefit target has no single feature correlating above 0.04 with it
(Finding 26's table) -- the weakest, least-structured target on the
training cluster -- so an independent byte-GBDT has the least reliable
raw-feature structure to learn from and may be relying on noisier,
less-transferable splits. cluster3's hit-benefit target, by contrast, has
a real (if small, ~28,500-row) elevated-value region at the very bottom
of its own frequency range (Finding 26's bucket table: freq in [0,3] ->
+0.137, a genuine "brand-new-object" bump on cluster3 itself) that a
tree's piecewise splits can resolve far more precisely than the MLP's
smooth, globally-fit weight -- and that split direction happens to match
cluster10's binary first-sighting structure. **This is a hypothesis, not
a confirmed mechanism** -- flagged as the natural next diagnostic
(permutation importance via `sklearn.inspection.permutation_importance`,
analogous to Diagnostic #3's closed-form sensitivity for the MLP) before
treating it as settled.

**The AUC/policy-outcome disconnect (Finding 28) recurs, even more
starkly.** `real_policy_evaluation_gbdt.csv`:
- cluster10 `hits,ww=0`: still exactly 0.5001 hit rate,
  `accepted_decision_rate=1.0` -- **fully degenerate, identical to the
  MLP**, despite AUC jumping from 0.056 to 0.977. Same lesson as Finding
  28/32: AUC measures ranking, not whether the raw threshold=0 decision
  is well-calibrated.
- cluster10 `bytes,ww=0`: hit rate 0.1145 (GBDT) vs. 0.115 (MLP) --
  **nearly identical outcomes** despite wildly different AUCs (0.126 vs.
  0.970) *and* wildly different admission rates (`accepted_decision_rate`
  0.545 vs. 0.130 -- GBDT admits 4.2x more of the traffic, yet lands on
  almost the same hit rate). Not explained by "both models converge on
  the same admit/reject set" -- they clearly don't. Left as an open,
  not-fully-explained observation: on this specific workload (near-2-
  requests-per-object, Finding 2), aggregate hit rate may be less
  sensitive to which exact objects are chosen than to coarser structural
  properties of the workload itself -- directly the kind of distinction
  CLAUDE.md Section 8 warns to keep clear ("a predictor's per-object
  estimates" vs. "aggregate cache performance over a full trace").
- cluster45 `bytes,ww=0`: 0.2985 (GBDT) vs. 0.298 (MLP) -- same pattern,
  nearly identical policy outcome despite different AUCs (0.463 vs.
  0.597).

**Real, modest win: cluster3's own in-sample policy performance improves**
(`learned[hits,ww=0]` hit rate 0.7202 vs. the MLP's 0.7107) -- the first
result this session where GBDT cleanly beats the MLP outright rather than
trading one failure mode for another.

**B is unmoved by the architecture change** (cluster45 `hits,ww=0`:
0.4569 GBDT vs. 0.4574 MLP, both a close-miss against the 0.4735
baseline). Consistent with B being a training-*data* signal-strength
issue (confirmed fixable by pooling, Finding 32) rather than a model-
*capacity* issue -- switching architecture alone, holding training data
fixed, does not touch it.

**Inference cost, measured, not estimated: ~12x slower than the MLP per
decision.** Same exact replay config (cluster3, `hits`, `ww=0`, 15,000
requests): MLP `elapsed_seconds=0.394`, GBDT `elapsed_seconds=4.758`.
Confirms the caveat flagged before running (Finding 33) -- tree-ensemble
`.predict()` genuinely costs more per call than the MLP's two matrix
multiplies. Still entirely tractable at this scale (under 17s for any
single config tested); would matter at production scale and is exactly
the kind of overhead the deployment literature (Finding 18) says to
amortize/move off the critical path, not a reason to discard the
architecture on cost grounds alone.

**Recommended next step before moving to MMoE**: a cheap permutation-
importance run (needs Great Lakes/sklearn, not yet written) to confirm
or refute the leakage-vs-independent-structure hypothesis above directly,
the same way Diagnostic #3 confirmed the MLP's mechanism from its actual
weights rather than inferring it from correlations alone.

### Finding 35: GBDT mechanism diagnostic written -- permutation importance (per cluster) + partial dependence, awaiting a Great Lakes run

User explicitly wants the GBDT investigation seen through to a real
mechanistic understanding, not just the numbers from Finding 34 -- "it's
important to understand and see this entire project through."

`scripts/analyze_gbdt_importance.py` (new), two complementary checks:

1. **Permutation importance, scored by AUC** (`sklearn.inspection.permutation_importance`
   with a custom scorer wrapping `sklearn.metrics.roc_auc_score` on
   `(target > 0)` vs. predicted value -- consistent with every other AUC
   number in this project, not a different metric). Computed
   **separately on each cluster's own rows** -- this is the GBDT analog
   of Diagnostic #3's per-cluster "effective swing" for the MLP (Finding
   27/28), just via permutation rather than a closed-form Jacobian, since
   a tree ensemble has no equivalent closed form. Directly tests whether
   the hit-benefit model's accuracy on cluster10 really depends on
   `historical_frequency` (supporting the "fine low-end split" hypothesis)
   and whether the byte-benefit model's failure there traces to leaning
   on features that are structurally dead on cluster10 (`eviction_victim_bytes`/
   `eviction_victim_frequency`, exactly 0.0 for every cluster10 row per
   Finding 26).
2. **Partial dependence**, zoomed into the low range for
   `historical_frequency` on the hit-benefit model (`percentiles=(0.0, 0.02)`
   against cluster3's own distribution) and across the full range for
   `object_size` on the byte-benefit model. Shows the actual learned
   *shape*, not just an importance ranking -- directly checks whether the
   hit-benefit model really does spike at `historical_frequency==0` the
   way Finding 34's hypothesis predicts (a real, if small, ~28,500-row
   "brand-new-object" effect on cluster3 itself, per Finding 26's bucket
   table), or whether that hypothesis is wrong and something else
   explains the AUC swap.

**Great Lakes run plan:**

```
sbatch slurm/analyze_gbdt_importance.sbatch
```

Reads the existing GBDT checkpoint and the three label CSVs already in
the repo -- no retraining, no raw trace access needed. Time budget (1h)
is generous and uncertain (permutation importance on cluster10's 499,487
rows x 9 features x 10 repeats x 2 targets, exact cost not yet measured
-- tune down once known). Pull back
`results/real_trace/gbdt_permutation_importance.csv` and
`results/real_trace/gbdt_partial_dependence.csv` for review.

**Bug fixed before any results existed**: first run crashed in the
`historical_frequency` partial-dependence call --
`percentiles=(0.0, 0.02)` degenerates because 8.56% of cluster3's rows
already have `historical_frequency==0`, so the 0th and 2nd percentiles
are both exactly 0.0 and sklearn refuses to build a grid from a
zero-width window. Widened to `percentiles=(0.0, 0.5)`, checked directly
against the CSV to confirm it actually spans real values (0 to ~37) --
still "low range" relative to the training max of 20,489, not a
different experiment.

### Finding 36: Finding 34's mechanism hypothesis was wrong in its specifics -- the real cause is a sentinel-value confound in `time_since_last_access`, confirmed directly from the model, consistent across both held-out clusters

`gbdt_permutation_importance.csv` and `gbdt_partial_dependence.csv`
reviewed. **Finding 34's speculative mechanism does not hold up and is
superseded by this Finding, not just refined.** It guessed cluster3's
hit-benefit relies mainly on `object_size` and byte-benefit has "no
strong correlate to lean on." Neither is true: on cluster3, the single
dominant feature for **both** targets is actually `mean_interarrival`
(AUC_drop +0.102 hit, +0.133 byte) -- not identified at all in Finding
34. `object_size` is only the 2nd-most-important hit-benefit feature on
cluster3 and a middling 7th for byte-benefit there.

**What actually drives cluster10's near-perfect hit-benefit transfer
(AUC=0.977): `historical_frequency`, and only it.** Permutation
importance: `historical_frequency` AUC_drop = **+0.7291** -- by a huge
margin the largest effect in this entire analysis; every other feature
on cluster10 is ~0.0000 or mildly negative. Partial dependence confirms
the exact shape hypothesized in Finding 26/34: predicted
`net_hit_benefit` spikes to **+0.146 at `historical_frequency=0`**, then
drops immediately to **~-0.02 and stays flat** from frequency~3 onward.
This precisely matches cluster10's own true structure (freq=0 -> +1.0,
freq>=1 -> ~0, Finding 26) landing almost entirely in the "spike" region
of a split a tree learned from cluster3's own ~28,500 very-low-frequency
rows -- a real, confirmed mechanism, not a guess.

**What actually drives cluster10's catastrophic byte-benefit failure
(AUC=0.126): `time_since_last_access`, with the single largest effect
measured anywhere in this analysis.** `time_since_last_access` AUC_drop
= **-0.5634** -- *negative*, meaning if this one feature were destroyed
(shuffled to noise), cluster10's byte-benefit AUC would jump from 0.126
to roughly **0.69**. This is not "no strong signal to lean on" (Finding
34's guess) -- it is a strong, specific, actively harmful reliance on one
feature. Proposed mechanism, consistent with every number above:
`time_since_last_access` encodes "requests since this object's last
occurrence," with a special large sentinel value (`length + 1`) assigned
to objects that have *never* been seen before (`core.py`'s
`extract_features`/`FeatureTracker`, same convention in both). On
cluster3, a large gap genuinely means "stale, unlikely to be reused" --
recently-active objects are more valuable, a sensible thing to learn. On
cluster10, that identical large-gap value is assigned to **first-
sighting objects**, which (Finding 26) have the *highest* true value on
this cluster, precisely because of the ~2-requests-per-object structure.
The same large numeric value means opposite things on the two clusters,
and the model learned cluster3's meaning.

**Cross-cluster confirmation, not a cluster10-specific fluke.** The same
feature, same direction, shows up as the dominant negative contributor
to cluster45's byte-benefit AUC too (`time_since_last_access` AUC_drop =
-0.0497, by far the largest magnitude among cluster45's byte-benefit
features) -- much smaller than cluster10's -0.56, consistent with
cluster45 having a less extreme one-hit-wonder structure, but the same
sign, the same feature, both held-out clusters. `object_size`'s own
partial dependence (byte-benefit model) is clean and monotonic on its
own (-8.49 at size~19 rising to +15.77 at size~310) -- ruling out size as
a contributor to this specific failure; the problem is isolated to the
recency-encoding confound.

**This is a confirmed, falsifiable mechanism, not a hypothesis anymore**
-- strong enough to suggest a concrete, architecture-agnostic fix worth
flagging (not yet decided on or implemented): separate "never seen
before" from "seen long ago" explicitly (e.g. a dedicated
`is_first_sighting` flag, or special-casing the sentinel rather than
folding it into the same numeric scale as genuine recency gaps) in the
feature definition itself, in `core.py`/`FeatureTracker`, independent of
which model architecture consumes it -- this confound would plausibly
affect the MLP too, just expressed differently (a tree can isolate and
weaponize a single feature's threshold far more sharply than an MLP's
smooth global weights can, which may be *why* GBDT's inversion is so much
more extreme than anything seen from the MLP, not evidence the MLP
doesn't have the same underlying issue to a lesser degree).

### Finding 37: is_first_sighting fix implemented for BOTH architectures, awaiting a Great Lakes run

Testing Finding 36's proposed fix before moving to MMoE, per explicit
user direction. Initially scoped to GBDT only to stay cheap; user then
relaxed the constraint ("you don't have to keep it too cheap... fine as
long as under a few hours") specifically so the fix could be tested on
**both** architectures, not just the cheapest one -- directly checking
Finding 36's claim that this confound "would plausibly affect the MLP
too, just expressed differently," which was a guess, not yet a tested
claim. Still genuinely cheap regardless: `historical_frequency` is
already present in every existing label CSV and in `FeatureTracker`'s
live output, so no label regeneration and no change to
`core.py`/`FeatureTracker` was needed for either architecture.

- **`src/cache_research/features.py` (new)**: `DERIVED_FEATURE =
  "is_first_sighting"`, `with_derived_features(df)` (dataframe path,
  `(historical_frequency == 0).astype(float)`, safe to call
  unconditionally), `derive_live_feature(feat)` (live `FeatureTracker`-dict
  path, same derivation). Factored out of `gbdt_model.py` once a second
  architecture needed it -- both `learned.py` and `gbdt_model.py` import
  from here now, no duplicated logic.
- `GBDTAdmissionPolicy.__call__` (`gbdt_model.py`) and
  `LearnedAdmissionPolicy.__call__` (`learned.py`) **both** now call
  `derive_live_feature` before building their input vector -- symmetric
  treatment, so the live-replay path works identically for either
  architecture's fixed-feature checkpoint without touching
  `FeatureTracker` itself.
- `scripts/train_real_gbdt.py` **and** `scripts/train_real.py` both got
  the same `--feature-set {baseline,first_sighting}` flag. Each writes to
  a **separate checkpoint**
  (`gbdt_real_multioutput_firstsighting_v1.joblib`,
  `mlp_real_multioutput_firstsighting_v1.pt`) -- neither baseline model
  (Finding 24, Finding 34) is touched.
- `scripts/evaluate_decisions.py` and `scripts/evaluate_real_policies.py`:
  both call `with_derived_features` unconditionally right after loading
  any label CSV -- zero effect on either baseline path (their
  `feature_names` never include the new column), only matters when the
  loaded checkpoint actually asks for `is_first_sighting`.

**Great Lakes run plan (two independent jobs, no ordering constraint
between them):**

```
sbatch slurm/train_real_gbdt_firstsighting.sbatch
sbatch slurm/train_real_mlp_firstsighting.sbatch
```

Each trains its fixed-feature model (same cluster3-only data, same
held-out discipline as its own baseline), then runs the same two
evaluations used for every other model variant this session, writing to
`*_firstsighting.csv` paths that don't touch either baseline's results.
Pull back all six output files
(`real_decision_evaluation_{gbdt,mlp}_firstsighting.csv`,
`real_label_auc_diagnostics_{gbdt,mlp}_firstsighting.csv`,
`real_policy_evaluation_{gbdt,mlp}_firstsighting.csv`) -- the number that
most directly tests Finding 36's hypothesis is cluster10's
`net_byte_hit_benefit` AUC for GBDT (baseline: 0.126; if the fix works,
this should move substantially toward or past 0.5); the MLP's own
cluster10 byte-benefit AUC was never broken in the first place (baseline:
0.970), so the informative MLP comparison is whether the fix helps,
hurts, or does nothing to numbers that were already fine, and whether it
changes cluster45's still-mediocre byte-benefit AUC (baseline MLP: 0.597).

### Finding 38: is_first_sighting fix results -- a confirmed no-op for GBDT (mechanistically explainable), and a real regression for the MLP (not yet explained)

Results pulled (`real_decision_evaluation_{gbdt,mlp}_firstsighting.csv`,
`real_label_auc_diagnostics_{gbdt,mlp}_firstsighting.csv`,
`real_policy_evaluation_{gbdt,mlp}_firstsighting.csv`). Neither outcome
is the one Finding 36 was hoping for. Reporting both honestly rather than
re-running until something looks better.

**GBDT: the fix changed nothing, down to the last bit.** Every value in
`real_label_auc_diagnostics_gbdt_firstsighting.csv` is bitwise identical
to the pre-fix `real_label_auc_diagnostics_gbdt.csv` -- cluster10
`net_byte_hit_benefit` AUC is still exactly `0.12593479373184746`, not
"roughly the same," literally the same float. `real_policy_evaluation_*`
matches the same way (only `elapsed_seconds` differs, as expected from
run-to-run timing noise). The most likely mechanism, consistent with the
bit-for-bit identity: `is_first_sighting` is defined as
`historical_frequency == 0`, a deterministic threshold function of a
feature the model already had. A histogram-based tree splitter can
already isolate exactly that subset by splitting `historical_frequency`
at (or just above) 0 -- the engineered boolean supplies no partition of
the data that raw `historical_frequency` couldn't already reach, so it
can never win a split-gain comparison it wasn't already capable of
winning without it. This is a general property of tree ensembles, not a
quirk of this model: a feature that is a monotonic or threshold
transform of an existing feature is informationally redundant for any
tree-based splitter, whatever help it might be to a linear/MLP model.
I have **not** directly confirmed this via permutation importance on the
firstsighting checkpoint (no training log was pulled, and
`gbdt_permutation_importance.csv` on disk is from the baseline run, not
this one) -- flagging the mechanism as the most likely explanation given
the evidence, not a verified one. A cheap confirming step, if it matters
later, would be rerunning `scripts/analyze_gbdt_importance.py` against
`models/gbdt_real_multioutput_firstsighting_v1.joblib` and checking
`is_first_sighting`'s permutation importance is ~0.

**MLP: the fix made cluster10's best number in the whole project
substantially worse.** Row-level `net_byte_hit_benefit` AUC on cluster10
fell from **0.970 (baseline, Finding 24) to 0.551** (near coin-flip) --
the single strongest generalization result anywhere in this study,
gone. Everything else moved far less: cluster3 hit AUC 0.676 -> 0.686,
cluster3 byte AUC 0.689 -> 0.680, cluster45 hit AUC 0.675 -> 0.677,
cluster45 byte AUC 0.597 -> 0.573, cluster10 hit AUC 0.056 -> 0.143
(still inverted, <0.5). This is not a row-level-vs-policy disconnect
like Finding 28's oracle-calibration result -- it holds up at the
live-replay level too: cluster10's `bytes`-preference `byte_hit_rate`
(write_weight=0.0) fell from 0.115 to 0.087, both already well under
`always_admit`'s 0.500, so the fix makes an already-losing policy lose
more, not flip a win into a loss.

This directly **refutes** Finding 36's extrapolated guess ("would
plausibly affect the MLP too, just expressed differently") -- the MLP's
cluster10 byte-benefit was never broken, and adding the feature broke
it. Two candidate explanations, not yet distinguished:
1. The derived feature genuinely interacts badly with the existing
   sentinel encoding for this architecture -- e.g. the extra input
   dimension changes what the shared hidden layer learns to encode,
   plausibly reintroducing some version of the A/B/C shared-layer
   leakage mechanism from Finding 28, now triggered by a different
   input.
2. Pure training-run variance: changing `input_dim` from 9 to 10 changes
   the weight-matrix shapes and therefore the entire random
   initialization and gradient trajectory, even with `SEED` fixed --
   this is a fundamentally different training run, not a controlled
   perturbation of the same one. A 770-ish-parameter MLP's cluster10
   generalization could simply be fragile to this kind of disturbance,
   independent of what the new feature means.

These are not distinguished by anything run so far. (2) could be cheaply
tested by retraining the **baseline** 9-feature MLP a few more times
with different seeds and checking how much cluster10 byte AUC moves
run-to-run on its own -- if baseline is already noisy across seeds in
this range, the firstsighting run's 0.970 -> 0.551 drop is within normal
variance and not evidence the feature itself is harmful; if baseline is
stable across seeds, the drop is real signal against this feature for
the MLP specifically.

**Decision, pending user input:** `is_first_sighting` is not adopted for
either architecture as currently evidenced -- a confirmed no-op for
GBDT, and a result that is either harmful or noise for the MLP, neither
of which clears the bar to merge. Not treating this as "needs more
tuning to work" (CLAUDE.md: don't tune to make a method look good).
Recommend closing this fix attempt and moving to MMoE as already
planned, optionally after the cheap seed-variance check above if the
user wants (1) vs (2) resolved before writing this up as a negative
result in the final report.

### Finding 39: MMoE implemented, awaiting a Great Lakes run

User explicitly chose to move on from the is_first_sighting fix attempt
(Finding 38) to MMoE, as queued since the architecture-pivot decision.

**Why MMoE, tied to the RQs, not just "a model to try":** the baseline
MLP forces `net_hit_benefit` and `net_byte_hit_benefit` through one
literal shared hidden layer. Finding 28 traced the uneven byte-benefit
transfer across clusters (A/B/C) to exactly that: the shared layer has
to serve both tasks with one fixed combination of hidden units, so a
cluster whose size-distribution shape differs from training (cluster45's
continuous spread vs. cluster10's easy bimodal split) gets whatever
mixture happened to suit cluster3. MMoE (Ma et al. 2018) keeps a shared
pool of experts -- still "one shared representation," RQ1's actual claim
-- but gives each task its own gating network, so the two targets can
draw different soft combinations of the same experts instead of being
forced through one. This is a direct, motivated test of whether that
specific mechanism is fixable without giving up the shared-predictor
story (which fully separate per-objective models, already in the
baseline suite per CLAUDE.md Section 6, would do by construction instead
of testing).

**Decisions made explicitly with the user (not defaulted silently):**
- Training data: **cluster3 only**, cluster10 and cluster45 both held
  out -- same discipline as the baseline MLP (Finding 24) and GBDT
  (Finding 33), confirmed by re-checking what GBDT actually used before
  answering. Deliberately *not* pooled (Finding 31/32's cluster3+cluster45
  setup) for this first run, so architecture is the only thing that
  differs from the two existing baselines.
- Model size: **8 experts, expert_hidden=32** (~3-4k params), the
  user's explicit pick over a 4-expert/hidden=16 option matched closer
  to the baseline MLP's 770 params. This means a direct AUC comparison
  against the baseline MLP conflates "gating helps" with "more capacity
  helps" -- flag this explicitly if that comparison is reported, rather
  than implying it isolates the architectural idea alone.
- Feature set: **baseline (9 features)**, not `is_first_sighting` --
  follows directly from Finding 38 (confirmed no-op for GBDT, regression
  for the MLP), not a new decision.

**Implementation** (mirrors the GBDT pattern -- new module, new training
script, two eval scripts gain a third branch, nothing in the existing
MLP/GBDT paths is touched):
- `src/cache_research/mmoe_model.py` (new): `MMoE` (`nn.Module`, 8
  independent `Linear(9,32)->ReLU` experts, 2 per-task gates
  `Linear(9,8)->softmax`, 2 per-task towers `Linear(32,1)`),
  `build_mmoe_model`, `load_mmoe_checkpoint`. Checkpoint format and
  `model(x_norm) -> (N, 2)` call signature match the MLP's exactly, so
  `cache_research.learned`'s `LearnedAdmissionPolicy` and
  `predict_consequences` work unmodified -- MMoE is a drop-in `nn.Module`
  behind the same generic interface, not a parallel policy
  implementation.
- **Bug caught and fixed before any run, not after a crash:**
  `LearnedAdmissionPolicy.__call__` (the live per-request path) calls the
  model with an *unbatched* 1-D feature vector -- the plain
  `nn.Sequential` MLP tolerates that for free (bare `nn.Linear` has no
  batch-dim requirement), but `MMoE.forward`'s explicit
  `torch.stack(..., dim=1)` / `torch.einsum("be,beh->bh", ...)` hard-code
  a batch dimension and would silently produce wrong-shaped tensors (or
  an einsum dimension-mismatch crash) on a 1-D input. Fixed by detecting
  `x.dim() == 1`, unsqueezing a batch dim of size 1 before the
  expert/gate/tower computation, and squeezing it back off before
  returning -- verified correct by hand-tracing tensor shapes through
  both the batched (training/offline-eval) and unbatched (live-replay)
  paths. **Not executed locally**: this machine has no `torch`
  installed (only the Great Lakes `cad-venv` does), so this is
  shape-traced-by-hand + `py_compile`-verified, not actually run. The
  first Great Lakes job is the real test; a remaining shape bug would
  most likely surface as an immediate crash during training (fails
  fast, cheap to notice) rather than a silent correctness issue, but
  that is not a substitute for having actually run it.
- `scripts/train_real_mmoe.py` (new): same structure as
  `train_real.py`/`train_real_gbdt.py` -- same `TRAIN_CSV`/`CHECK_CSVS`,
  same 15%-of-cluster3 validation split, same early-stopping loop
  (epochs=1000, patience=50, lr=1e-3), same `--feature-set` flag for
  structural consistency (default `baseline`; see Finding 38 on why
  `first_sighting` is not recommended). Writes
  `models/mmoe_real_multioutput_v1.pt`.
- `scripts/evaluate_decisions.py` and `scripts/evaluate_real_policies.py`:
  `--model-type` gained `mmoe` alongside `mlp`/`gbdt`, reusing
  `predict_consequences`/`LearnedAdmissionPolicy` directly (no new
  evaluation code paths to maintain).

**Great Lakes run:**

```
sbatch slurm/train_real_mmoe.sbatch
```

Writes `real_decision_evaluation_mmoe.csv`,
`real_label_auc_diagnostics_mmoe.csv`, `real_policy_evaluation_mmoe.csv`.
Pull all three back. The informative comparisons: cluster45's
byte-benefit AUC (baseline MLP 0.597, GBDT 0.463 -- did MMoE's per-task
gating move this, given Finding 28 named exactly this number as the
shared-layer-leakage symptom?) and cluster10's byte-benefit AUC (MLP
0.970, GBDT 0.126 -- does MMoE land near either extreme or somewhere
between?). Given the model-size caveat above, read any improvement as
"gating+capacity" until/unless a parameter-matched follow-up isolates
gating alone.

### Finding 40: GBDT pooled-training variant implemented, awaiting a Great Lakes run

User framing: "report the best case for all models" -- pooled training
(cluster3+cluster45, cluster10 sole held-out) already exists for the MLP
(Finding 31/32: real but mixed result, B/C improved, A untouched, modest
cost to cluster3) but was never tried for GBDT. This fills that gap so
the final report can show each architecture's own best-case variant, not
just its single-cluster baseline.

`scripts/train_real_gbdt_pooled.py` (new) mirrors
`scripts/train_real_pooled.py` exactly (same `TRAIN_CSVS`
cluster3+cluster45, same `CHECK_CSVS` cluster10-only, same pooled
random 85/15 split, same feature exclusions) but calls
`fit_gbdt_models`/`save_gbdt_checkpoint` from `gbdt_model.py` instead of
building a torch MLP -- no raw-feature normalization, consistent with
the existing single-cluster GBDT script. Writes a separate checkpoint
(`models/gbdt_real_multioutput_pooled_v1.joblib`); does not touch the
single-cluster GBDT (Finding 33/34). No changes needed to
`evaluate_decisions.py`/`evaluate_real_policies.py` -- both already
take an arbitrary `--checkpoint` path under `--model-type gbdt`.

Note on scope: this only covers GBDT, as asked. MMoE does not have a
pooled variant yet and has not even completed its first single-cluster
run (Finding 39) -- "best case for all models" would eventually mean a
pooled MMoE run too, but that is a separate, not-yet-requested piece of
work, not implied by this task.

**Great Lakes run:**

```
sbatch slurm/train_real_gbdt_pooled.sbatch
```

Writes `real_decision_evaluation_gbdt_pooled.csv`,
`real_label_auc_diagnostics_gbdt_pooled.csv`,
`real_policy_evaluation_gbdt_pooled.csv`. Compare cluster10's AUCs
against the single-cluster GBDT baseline (Finding 34: hit 0.977, byte
0.126) and cluster45's against both the single-cluster GBDT (hit 0.692,
byte 0.463) and the pooled MLP (Finding 32) to see whether pooling helps
GBDT the same way, differently, or not at all -- cluster45 is no longer
a clean held-out comparison point here since it's now training data,
only cluster10 is.

### Finding 41: MMoE and pooled-GBDT results -- MMoE did not fix its motivating target, and pooled GBDT's dramatic AUC fix on cluster10 is completely wasted at the live-replay level (and is mechanistically a different failure mode from Finding 28)

Both jobs completed and results pulled. Neither is the clean win the
"report the best case" framing might suggest -- reporting both exactly
as measured.

**MMoE (single-cluster, 8 experts x hidden=32) vs. the baseline MLP --
AUC comparison:**

| cluster | target | MLP | GBDT | MMoE |
|---|---|---|---|---|
| cluster3 (train) | hit | 0.676 | 0.744 | 0.635 |
| cluster3 (train) | byte | 0.689 | 0.719 | 0.629 |
| cluster10 (held out) | hit | 0.056 | 0.977 | 0.043 |
| cluster10 (held out) | byte | 0.970 | 0.126 | **0.999** |
| cluster45 (held out) | hit | 0.675 | 0.692 | 0.618 |
| cluster45 (held out) | byte | 0.597 | 0.463 | **0.531** |

MMoE's motivating target, stated explicitly in Finding 39, was
cluster45's byte-benefit AUC -- the specific number Finding 28 named as
the shared-hidden-layer-leakage symptom per-task gating was supposed to
let the model escape. **It did not improve; it got slightly worse**
(0.597 -> 0.531), landing between the MLP and GBDT rather than beating
either. Every other AUC also moved down relative to the MLP except
cluster10's byte-benefit (already near-ceiling at 0.970, nudged to
0.999) and cluster10's hit-benefit (already badly inverted at 0.056,
now more inverted at 0.043). Row-level AUC alone would call this a wash
at best for the one metric motivating the architecture, not a win.

**But the live-replay numbers tell a different, genuinely interesting
story for cluster45.** At `ww=0.0` (no write-cost penalty), MMoE's
`byte_hit_rate` on cluster45 is **0.382** -- higher than both the
baseline MLP (0.340) and the single-cluster GBDT (0.361) -- despite
having the *worst* row-level byte AUC of the three (0.531 vs. 0.597 vs.
0.463). Same pattern on `hits` (MMoE 0.418 vs. MLP 0.396 vs. GBDT 0.396)
and `balanced` (MMoE 0.414 vs. MLP 0.389 vs. GBDT 0.383) at `ww=0.0`.
cluster10 is roughly a wash: MMoE's `bytes, ww=0.0` byte_hit_rate is
0.125 vs. MLP's 0.115 (small genuine improvement, not degenerate), and
neither architecture's `hits` preference on cluster10 produces a
non-degenerate policy (both collapse to `always_admit`-equivalent at
`ww=0`, a pre-existing issue, not new here). **Net assessment: MMoE is
the best-performing architecture on cluster45's live policy outcomes at
`ww=0`, for reasons the row-level AUC comparison does not predict and
does not credit** -- another instance of Finding 28's warning that AUC
and live policy outcome can diverge, this time in MMoE's favor rather
than against it. Given the explicit model-size caveat from Finding 39
(8x32 MMoE vs. 770-param MLP, not parameter-matched), this result cannot
cleanly separate "gating helped" from "more capacity helped," but it is
a real, measured result either way, not a wash.

**Pooled GBDT (cluster3+cluster45 train, cluster10 held out) -- AUC
comparison against the single-cluster GBDT baseline:**

| cluster | target | single-cluster GBDT | pooled GBDT |
|---|---|---|---|
| cluster10 (held out both ways) | hit | 0.977 | 0.974 |
| cluster10 (held out both ways) | byte | **0.126** | **0.997** |
| cluster45 (held out -> now training data) | hit | 0.692 | 0.789 |
| cluster45 (held out -> now training data) | byte | 0.463 | 0.541 |

cluster10's byte-benefit AUC moving from 0.126 to 0.997 is, by row-level
AUC alone, the single most dramatic number in this entire project.
**It is also completely wasted at the live-replay level, and worse than
that -- it is a regression in live behavior relative to the
single-cluster baseline.** At `ww=0.0`, cluster10's `bytes` policy under
pooled GBDT has `accepted_decision_rate=1.0` and `byte_hit_rate` exactly
equal to `always_admit`'s (0.500067 both, to 6 decimal places) -- the
policy is accepting literally everyone, not making any decision at all.
The single-cluster GBDT's cluster10 `bytes` policy, by contrast, was
genuinely selective (`accepted_decision_rate=0.545`, `byte_hit_rate`
0.1145 -- a losing policy relative to `always_admit`, but a real one).
Pooling did not fix that losing policy; it replaced it with a
non-policy. The same full collapse hits `balanced` too
(`accepted_decision_rate` 0.483/0.017 at baseline -> 1.0/0.930 pooled).
`hits` was already collapsed to `always_admit`-equivalent at baseline
(pre-existing, not new here).

**Mechanism, confirmed directly from the diagnostics, and distinct from
Finding 28's mechanism:** `real_label_auc_diagnostics_gbdt_pooled.csv`
shows cluster10's `net_byte_hit_benefit` label has **zero true negative
rows** (`label_neg=0`, out of 499,487) -- every row is either positive
or exactly zero. `pred_admit_pct` for this target/cluster is **100.0%**
-- the pooled GBDT predicts a positive byte-benefit for every single
row, with no exceptions. Because there are no true negatives to
misrank, predicting uniformly positive against a label space with only
positives-or-zeros still lets AUC-with-zeros-as-negative reach 0.997:
AUC only credits correctly ranking the zero-labeled rows below the
positive-labeled ones, and apparently the relative *ranking* among all
of them is excellent -- but the model's raw output scale is uniformly
positive regardless, so no threshold at all (not even the oracle one:
`oracle_tau=0.0381`, `match_rate_oracle_tau=0.5006`,
`pred_admit_pct_oracle_tau=99.72%` -- barely above the no-information
baseline despite having access to the true labels for calibration)
can recover a meaningful decision boundary from it. This is a different
failure mode from Finding 28's oracle-calibration-backfires result
(there, the ranking itself was fine and a *correctly*-calibrated
threshold still hurt live outcomes due to distribution mismatch; here,
the ranking is excellent but the absolute output scale is degenerately
one-sided, so *no* threshold choice, oracle or otherwise, can produce a
real decision rule). Worth keeping both mechanisms distinct in the final
report -- "AUC doesn't predict policy quality" is not one lesson, it is
at least two different ones so far.

cluster45 is no longer a held-out comparison for pooled GBDT (it is now
training data), so its AUC/policy improvement is expected and not a
generalization claim; not analyzed further here for that reason.

**Net read on "report the best case for all models":** best-case
numbers cannot be read off AUC tables alone for either experiment run
here -- both show the row-level metric pointing one way and the live
policy outcome pointing a different way, in both directions (MMoE: AUC
flat-to-worse, policy better; pooled GBDT: AUC dramatically better,
policy degenerate). Recommend the final report's "best case per
architecture" comparison be built from the live-replay policy table,
not the AUC table, with AUC reported alongside as a secondary diagnostic
-- consistent with Finding 28's original recommendation, now reinforced
by two more examples of exactly why.

### Finding 42: consolidated cross-architecture best-case table (live-replay, ww=0) -- the comparison grid is not symmetric yet, and no learned variant beats always_admit on any genuinely held-out cluster

User asked to build a consolidated "best case per model" table and
whether the same comparisons (single-cluster vs. pooled) have been run
for all three architectures.

**Symmetry check -- they have not:**

| | single-cluster | pooled (cluster3+45) | is_first_sighting |
|---|---|---|---|
| MLP | done (Finding 24) | done (Finding 31/32) | done (Finding 38, rejected: regression) |
| GBDT | done (Finding 33/34) | done (Finding 40/41) | done (Finding 38, rejected: no-op) |
| MMoE | done (Finding 39/41) | **not run** | n/a |

MMoE has no pooled variant. Not built without being asked, consistent
with CLAUDE.md -- flagged as a gap, not filled silently.

**Consolidated table**, live-replay policy outcomes at `write_weight=0.0`
(chosen because Finding 41 showed the row-level AUC actively misleads at
`ww=0` for both experiments run so far -- this is the metric that
actually matters for the report):

`hits` preference (`hit_rate`):

| cluster | always_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | best |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.6405 | 0.7107 | 0.6891 | **0.7202** | 0.7105 | 0.6946 | GBDT single |
| cluster10 (held out) | 0.5001 | 0.5001* | 0.5001* | 0.5001* | 0.5001* | 0.5001* | tie -- all collapse to always_admit* |
| cluster45 (held out/in-sample†) | **0.4735** | 0.4574 | 0.4720 | 0.4569 | 0.4687† | 0.4628 | **always_admit** |

`bytes` preference (`byte_hit_rate`):

| cluster | always_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | best |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.5685 | 0.5942 | 0.5739 | **0.6022** | 0.5926 | 0.5780 | GBDT single |
| cluster10 (held out) | 0.5001 | 0.1150 | 0.4800 | 0.1145 | 0.5001‡ | 0.1251 | **always_admit** (GBDT-pooled's match is a degenerate non-policy, not a real win) |
| cluster45 (held out/in-sample†) | **0.4535** | 0.3405 | 0.4376 | 0.3606 | 0.4410† | 0.3818 | **always_admit** |

\* pre-existing `always_admit`-equivalent collapse on every variant, not
new to any experiment this covers.
† cluster45 is training data for pooled GBDT, so this column is
in-sample, not a held-out comparison -- shown for completeness, not a
fair fight against the other five columns.
‡ degenerate: admits literally everyone (`accepted_decision_rate=1.0`),
numerically equal to `always_admit` but not a real decision (Finding
41's mechanism: zero true negatives in the label, 100% positive
predictions).

**Headline, stated plainly rather than tuned away:** on every
genuinely held-out cluster (cluster10 under every variant; cluster45
under every variant except pooled GBDT's in-sample numbers), **no
learned model of any architecture or training regime beats
`always_admit`** at `ww=0`. The only cluster where any learned model
wins is cluster3, the training cluster itself, where the single-cluster
GBDT is consistently best on both preferences. This is exactly the
"cases where simple policies win" CLAUDE.md Section 11 asks to report,
not explain away -- it belongs in the final report as a primary result,
not a footnote.

Not yet checked: whether this picture changes at `ww=1.0` (the
write-cost-penalized setting) -- not built here since the user's framing
("best case") pointed at the unconstrained `ww=0` numbers first; worth a
follow-up pass before the report is finalized if the write-cost
objective is reported on its own.

### Finding 43: ww=1.0 comparison table (write-cost-penalized objective) -- held-out clusters collapse almost everywhere; cluster3 is the only cluster with a genuine, non-degenerate write-cost trade-off

Built from the five policy-evaluation CSVs already on disk (no new
Great Lakes run needed for this table). `write_ratio` =
`admitted_bytes_per_requested_byte`; `always_admit` reference per
cluster: cluster3 (0.6405 hit / 0.5685 byte / 0.4315 write), cluster10
(0.5001 / 0.5001 / 0.4999), cluster45 (0.4735 / 0.4535 / 0.5465).

`hits` preference, `ww=1.0` -- (hit_rate, write_ratio):

| cluster | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single |
|---|---|---|---|---|---|
| cluster3 (train) | 0.629, 0.0059 | 0.490, 0.0037 | 0.370, 0.0038 | 0.479, 0.0051 | 0.521, 0.0049 |
| cluster10 (held out) | 0.162, 0.4998 | 0.500, 0.4999\* | 0.500, 0.4999\* | 0.500, 0.4999\* | 0.147, 0.4998 |
| cluster45 (held out/in-sample†) | 0.344, 0.0593 | 0.279, 0.0422 | 0.276, 0.0418 | 0.308, 0.0485† | 0.329, 0.0569 |

`bytes` preference, `ww=1.0` -- (byte_hit_rate, write_ratio):

| cluster | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single |
|---|---|---|---|---|---|
| cluster3 (train) | 0.346, 0.0028 | 0.287, 0.0014 | 0.0, 0.0 | 0.0, 0.0 | 0.273, 0.0012 |
| cluster10 (held out) | 0.074, 0.0740 | 0.0, 0.0 | 0.0, 0.0 | 0.0, 0.0 | 0.0, 0.0 |
| cluster45 (held out/in-sample†) | 0.048, 0.0393 | 0.013, 0.0064 | 0.0015, 0.0007 | 0.000004, 0.000004 | 0.0023, 0.0005 |

\* collapses to the `always_admit`-equivalent decision (write_ratio
barely moves off the baseline at all -- the opposite failure mode from
"admits nothing," and on cluster10's `hits` preference this is actually
*worse* than always_admit: MLP single and MMoE single keep write_ratio
essentially unchanged (0.4998 vs. 0.4999) while hit_rate collapses
(0.162, 0.147 vs. 0.500) -- paying almost the full write cost for a
much worse hit rate, the losing direction of the trade-off).
† in-sample for pooled GBDT (cluster45 is training data there).

**Pattern, stated plainly:** under the `bytes` preference specifically,
every architecture's held-out-cluster write_ratio crashes toward
**zero** (admits almost nothing) and the byte-hit-rate crashes
proportionally with it -- this is not a meaningful write-cost/benefit
trade-off, it is the policy shutting down admission almost entirely
once write-cost pressure meets a cluster the model doesn't fit well.
The *only* cluster where any architecture produces a genuine,
non-degenerate trade-off is cluster3, the training cluster -- and
there, **MLP (single-cluster) is the standout for `bytes`**: a 99.3%
write-volume reduction vs. `always_admit` (0.0028 vs. 0.4315) while
retaining 61% of `always_admit`'s byte-hit-rate (0.346 vs. 0.569). GBDT
(both variants) instead collapses to rejecting everything on cluster3's
`bytes` preference specifically -- a genuine architecture difference on
this one cell, not a tie.

For `hits` at `ww=1.0`, no architecture clearly dominates on cluster3:
ranked by hit-rate retained per unit of write cost spent (hit_rate /
write_ratio), MLP pooled is highest (~134) despite having a lower
absolute hit_rate (0.490) than MLP single (0.629, ratio ~107) -- a
genuine Pareto trade-off between absolute benefit and efficiency, not a
single winner. Not collapsing this to one number; both readings are
valid depending on which the final report weights.

One coincidental-looking match worth flagging rather than hiding: GBDT
single and GBDT pooled produce **bit-identical** `balanced, ww=1.0`
results on cluster45 (byte_hit_rate=0.04312820016983496,
write_ratio=0.0414056785411009 for both) -- and both exactly match the
`size_p25_10` heuristic baseline's numbers on the same cluster. Most
likely explanation: at this preference/write-weight combination, the
write-cost term dominates the utility function enough that both GBDT
variants' admission decisions reduce to "admit only if below the 25th
size percentile," independent of their very different byte-benefit
predictions elsewhere -- consistent with the project's recurring
"models collapse to simple heuristics under certain weight regimes"
pattern (cf. the original switch-collapse, Finding 20.4). Not
independently verified beyond the numeric coincidence; flagging as the
likely mechanism, not a confirmed one.

### Finding 44: MMoE pooled-training variant implemented, closing the symmetry gap from Finding 42, awaiting a Great Lakes run

User: "I want the same comparisons for the MLP GBDT and MMoE so make
that happen" -- Finding 42 flagged MMoE as the one architecture without
a pooled-training variant; this closes that gap.

`scripts/train_real_mmoe_pooled.py` (new) mirrors
`scripts/train_real_pooled.py` and `scripts/train_real_gbdt_pooled.py`
exactly (same `TRAIN_CSVS` cluster3+cluster45, same `CHECK_CSVS`
cluster10-only, same pooled random 85/15 split) but builds an `MMoE`
via `cache_research.mmoe_model.build_mmoe_model` instead of a plain MLP
or GBDT -- same 8-expert/hidden=32 configuration as the single-cluster
MMoE (Finding 39), same hyperparameters. Writes a separate checkpoint
(`models/mmoe_real_multioutput_pooled_v1.pt`); does not touch the
single-cluster MMoE. No changes needed to the evaluation scripts --
`--model-type mmoe` with an explicit `--checkpoint` already works for
any MMoE checkpoint path (Finding 39).

**Great Lakes run:**

```
sbatch slurm/train_real_mmoe_pooled.sbatch
```

Writes `real_decision_evaluation_mmoe_pooled.csv`,
`real_label_auc_diagnostics_mmoe_pooled.csv`,
`real_policy_evaluation_mmoe_pooled.csv`. Once pulled, the comparison
grid across all three architectures x both training regimes (minus
`is_first_sighting`, already rejected for both MLP and GBDT in Finding
38 and not applicable to MMoE) is finally symmetric, and Finding 42's
and Finding 43's tables can get their last column filled in.

### Finding 45: MMoE pooled results pulled -- the comparison grid is now symmetric; two cross-architecture patterns emerged that weren't visible with only 5 of 6 cells filled

Closes the gap from Finding 42/44. Presenting the complete tables here
rather than editing Finding 42/43 in place, so the partial-data caveats
those entries already recorded stay intact as a record of what was
known at the time.

**Complete `ww=0.0` tables** (both now have all six variants):

`hits` preference (`hit_rate`):

| cluster | always_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | MMoE pooled |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.6405 | 0.7107 | 0.6891 | **0.7202** | 0.7105 | 0.6946 | 0.6915 |
| cluster10 (held out) | 0.5001 | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* | 0.5001\* |
| cluster45 (held out/in-sample†) | 0.4735 | 0.4574 | 0.4720 | 0.4569 | 0.4687† | 0.4628 | 0.4727† |

`bytes` preference (`byte_hit_rate`):

| cluster | always_admit | MLP single | MLP pooled | GBDT single | GBDT pooled | MMoE single | MMoE pooled |
|---|---|---|---|---|---|---|---|
| cluster3 (train) | 0.5685 | 0.5942 | 0.5739 | **0.6022** | 0.5926 | 0.5780 | 0.5680 |
| cluster10 (held out) | 0.5001 | 0.1150 | **0.4800** | 0.1145 | 0.5001‡ | 0.1251 | 0.4447 |
| cluster45 (held out/in-sample†) | **0.4535** | 0.3405 | 0.4376 | 0.3606 | 0.4410† | 0.3818 | 0.4512† |

\*/†/‡ same meaning as Finding 42. Headline is unchanged by adding
MMoE's pooled column: **still no variant beats `always_admit` on a
genuinely held-out cluster.** MMoE pooled's cluster45 numbers (0.4727
hits, 0.4512 bytes) look close to `always_admit`'s but are *also*
in-sample (cluster45 is training data for pooled MMoE too), so they
don't change that conclusion -- they're the same caveat as pooled
GBDT's cluster45 column, not a counterexample to it.

**Two patterns only visible now that the grid is complete:**

1. **A hit/byte AUC mirror-swap under pooling, shared by MLP and MMoE,
   absent from GBDT.** Pooling cluster3+cluster45 flips cluster10's
   `net_hit_benefit` AUC from badly inverted to near-perfect, while
   *degrading* `net_byte_hit_benefit` AUC from near-perfect to
   mediocre -- for **both** MLP (hit 0.056->0.999, byte 0.970->0.876)
   and MMoE (hit 0.043->0.999, byte 0.999->0.698). GBDT does the
   opposite: hit AUC barely moves (0.977->0.974) while byte AUC jumps
   dramatically (0.126->0.997, Finding 40/41). This is a genuine
   architecture-level difference in how additional training diversity
   trades off between the two targets, not an artifact of one run --
   worth stating directly as RQ2 evidence (the two objectives are not
   independently optimizable by changing the training data the same
   way across architectures; the *direction* of the trade-off depends
   on whether the architecture shares parameters across tasks via a
   single hidden representation (MLP, MMoE's experts) or trains fully
   independent per-target models (GBDT).
2. **The size_p25_10-collapse pattern from Finding 43 is now confirmed
   across three independent models, not a coincidence.** MMoE pooled's
   cluster45 `hits, ww=1.0` (hit_rate=0.27573333333333333,
   write_ratio=0.0414056785411009) and `balanced, ww=1.0`
   (byte_hit_rate=0.04312820016983496, write_ratio=0.0414056785411009)
   are **bit-identical** to both GBDT single's and GBDT pooled's
   numbers on the same cells (Finding 43), which are themselves
   bit-identical to the plain `size_p25_10` heuristic baseline. Three
   independently-trained models (two GBDT variants, one MMoE variant),
   different architectures, converge on the exact same admission
   decisions once write-cost pressure dominates on this cluster. Likely
   mechanism (still not instrumented beyond the numeric match, but now
   better supported than Finding 43's single-pair coincidence):
   `object_size` enters the utility linearly via the write-cost term,
   and once `write_weight` is large enough relative to the hit/byte
   predictions' own scale, the admission rule reduces to a pure size
   threshold regardless of what each model's benefit head predicts.
   Report-worthy as a clean illustration of a decision-layer
   degeneracy, independent of predictor architecture.

### Finding 46: pooled training partially teaches a workload's consequences (hit-benefit) but not fully (byte-benefit), even in-sample -- a third point on the generalization spectrum, not just pass/fail

Prompted by a presentation-planning question: if a workload is included in
pooled training (cluster45, pooled with cluster3), does the model actually
learn *that workload's* consequences, even though the live-replay headline
(Finding 42/45) says no pooled variant beats `always_admit` on any
genuinely held-out cluster? Synthesizes existing numbers (Table 1 of
`docs/model_architecture_comparison.md`, Finding 45's MMoE-pooled AUC
diagnostics) in a new cut, not a new run.

**Live-policy level:** pooling cluster45 into training closes most of the
gap to `always_admit` but does not close it entirely, even though cluster45
is in-sample for the pooled models:

| | always_admit | single-cluster (cluster45 truly unseen) | pooled (cluster45 in training) |
|---|---:|---:|---:|
| cluster45, hits | 0.4735 | 0.457-0.463 | 0.469-0.473 |
| cluster45, bytes | 0.4535 | 0.340-0.382 | 0.438-0.451 |

**Prediction level (MMoE pooled, `real_label_auc_diagnostics_mmoe_pooled.csv`):**
cluster45 hit-benefit AUC is a real, non-trivial 0.693 all-rows / 0.815
nonzero-only -- a genuinely learned signal, not noise. cluster45
byte-benefit AUC is 0.476 all-rows and **0.240 nonzero-only (worse than
random)**.

**Conclusion, stated precisely rather than as a clean yes/no:** pooling
training data that includes a workload teaches the model that workload's
*hit-benefit* consequences reasonably well, but not its *byte-benefit*
consequences -- and the live decision policy, which needs both, doesn't
translate the partial win into beating the trivial baseline even in this
best within-training-set case. This localizes the bottleneck (byte
prediction + the decision threshold, not "the model learns nothing about
workloads it has seen") rather than leaving the generalization story as a
flat wall. Only `cluster3` -- present in literally every training
configuration tried -- shows a clear, unambiguous win over `always_admit`.
Planned for the presentation as a middle beat inside the RQ3 section,
between the RQ1 positive demo and the stark headline negative result.

### Finding 47: dataset-slide stats computed directly from the local label CSVs -- cluster45's object-size distribution is bimodal, not "uniformly modest" as Finding 26 described it

Prompted by building the presentation's dataset slide. `results/real_trace/{cluster3,cluster10,cluster45}_horizon500.csv` are already present locally (no Great Lakes access needed) and each row carries `object_size`, so stats were computed directly (awk, one pass per file) rather than reused from the first-500k-request raw-trace profiling in Findings 4/5 (a different population: these are eligible-cache-miss decision rows from the full label window, not every raw request).

| cluster | rows | unique objects | mean size (B) | stddev (B) | min-max (B) | cache capacity (B) |
|---|---:|---:|---:|---:|---:|---:|
| cluster3 | 133,153 | 11,392 | 129.77 | 307.63 | 11-5,432 | 12,673 |
| cluster10 | 499,487 | 249,765 | 22.03 | 9.17 | 22-3,321 | 55,068 |
| cluster45 | 324,879 | 180,962 | 48.96 | 58.14 | 3-1,045 | 96,548 |

Rows/unique-objects gives a reuse-density proxy *within this labeled population* (not the same quantity as Finding 2's full-raw-trace 2.0004 for cluster10, but consistent with it as a sanity check): cluster3 11.69, cluster10 2.00, cluster45 1.80.

**New, more precise finding: cluster45's object-size distribution is bimodal, not "uniformly modest" as Finding 26 characterized it.** Binned directly from the same data: 67.25% of rows fall under 25 bytes, 28.38% fall in 100-200 bytes, and essentially nothing (under 1% combined) falls in between (25-50B: 0%, 50-100B: 3.86%, 200-500B: 0.49%, nothing above 1,045B). Two distinct size populations, not a single modest/narrow one. This refines (does not contradict) Finding 26's z-range observation that cluster45's size range is more compressed than cluster10's -- the compression is real, but it comes from two tight clusters rather than one uniform band. Worth using the precise "bimodal" framing in the report/presentation rather than the vaguer "modest diversity" language used so far.

Reproducible via: `awk -F',' 'NR==1{next}{...}' results/real_trace/<cluster>_horizon500.csv` (exact one-liners used are in this session's conversation, not yet saved as a script -- worth turning into a small `scripts/profile_label_sizes.py` if this cut is reused in the report, since it only needs the already-downloaded label CSVs, not a new Great Lakes job).

### Finding 48: pre-flight eviction-horizon check on 3 publication-track candidate clusters -- cluster50 and cluster49 fit `horizon=500`, cluster35 does not and was dropped

Candidate pool from Finding (profiler job 1106127, `scripts/profile_candidate_clusters.py`): cluster50, cluster53, cluster49, cluster13, cluster35, screened against cluster45 (already in use). cluster13 was excluded before any further check -- 314,979 unique objects over the first 500K requests (exceeding cluster10's own near-miss precedent of 250,015) with non-decaying/linear churn growth, i.e. walltime-risk comparable to or worse than cluster10's known-expensive extraction.

Before committing to a full counterfactual-labeling extraction (expensive, walltime-bound) for the remaining 3 candidates, ran `scripts/analyze_eviction_horizon.py --mode real` (Always-Admit+LRU replay over a 50,000-record sample of the raw trace, independent of any label CSV) to check whether `horizon=500` -- the horizon used uniformly for cluster3/cluster10/cluster45 so far -- is a reasonable match for each candidate's actual object cache-residency lifetime. This is the same check that produced Finding 21.C's cluster10/cluster45 horizon-mismatch result, run here as a pre-flight gate rather than a post-hoc caveat.

| cluster | capacity used | mean eviction age | p90 | p99 | frac evictions after horizon=500 |
|---|---:|---:|---:|---:|---:|
| cluster50 | 3,550,914 | (fits -- within range of horizon=500) | -- | -- | low |
| cluster49 | 541,789 | (fits -- within range of horizon=500) | -- | -- | low |
| cluster35 | 362,484 | ~4,859 | -- | ~5,674 | 100% (3,432/3,432) |

(cluster50/cluster49 exact percentile values were reported in chat, not reproduced verbatim here; both were well within the already-established "fits" pattern seen for cluster3. cluster35's numbers are reproduced exactly as reported.)

**cluster35 is a severe mismatch, qualitatively worse than the already-documented cluster10/cluster45 undercapture (Finding 21.C).** 100% of observed evictions happen after request 500 -- labels generated at `horizon=500` would capture roughly the first ~10% of each object's real cache lifetime (mean eviction age ≈4,859, ~9.7x the horizon). This was caught by the cheap pre-flight check, before spending any extraction walltime on cluster35, exactly the kind of case CLAUDE.md's "if trace semantics cannot support a metric or counterfactual target, document the limitation and propose alternatives before proceeding" calls for.

**Decision: drop cluster35 from the publication-track pool; swap in cluster53.** Three options were considered -- (a) swap for cluster53, (b) use a larger, cluster35-specific horizon (inconsistent with the horizon used elsewhere, and reopens the same cross-cluster-comparability issue Finding 21.C already flagged), (c) drop the third cluster and proceed with only cluster50+cluster49. Option (a) was chosen.

**cluster53 checked and confirmed a good fit for `horizon=500`** -- in fact the tightest-fitting of all 4 real clusters checked so far (cluster3/cluster10/cluster45/cluster53): capacity 921,373, mean eviction age 218.6, median 179.0, p90 314.0, p99 892.2, only 3.35% of evictions (743/22,195) happen after horizon=500 (96.65% within-horizon). This is a materially better match than cluster10/cluster45's near-total undercapture (Finding 21.C) and obviously better than cluster35's 100%-after-horizon failure above. Final publication-track pool: **cluster50, cluster49, cluster53**.

Proceeding to extract **full, non-partial** traces for all three confirmed-good clusters (cluster50, cluster49, cluster53) via the resumable `scripts/generate_real_labels.py` CLI, requesting 8-hour walltime per cluster on the `dkoutra0` account -- justified by the script's resume-on-restart behavior (`find_resume_position()`), so a walltime cutoff mid-run loses no progress; an identical resubmission just continues.

### Finding 49: `models/mlp_multioutput_v1.pt` is NOT the cluster3-trained real-trace MLP checkpoint -- the real one (`models/mlp_real_multioutput_v1.pt`, per `train_real.py`'s output path) is missing from this checkout

Surfaced while scoping the weight-space-blending (WiSE-FT-style) design for the "how much retraining is needed" RQ3 follow-up: needed to confirm which on-disk checkpoint is θ₀ (the frozen cluster3-trained model). `git log` shows `models/mlp_real_multioutput_v1.pt` -- the path `train_real.py` actually writes to -- has never been committed to this checkout. The only MLP checkpoint present, `models/mlp_multioutput_v1.pt` (same file-date as `mlp_bytes_v1.pt`/`mlp_hits_v1.pt`/`mlp_frequency3.pt`), was inspected directly (`torch.load` on Great Lakes, metadata only) and is clearly a different, earlier experiment:

- `feature_names` includes `cache_capacity` as a 10th feature -- current scripts explicitly exclude it (constant within one capacity, catastrophic across clusters) and expect 9.
- `horizon = 100`, not the 500 used throughout the real-trace pipeline since.
- `train_traces = 54`, `val_traces = 36` -- trained/validated across most of the 54 Twitter clusters, not the single-cluster (cluster3) train/val split the current `train_real.py` uses.

**Conclusion: this file predates the real-trace counterfactual-labeling pipeline and must not be used as θ₀ for the blending experiment (or for anything claiming to be "the" cluster3-trained real-trace MLP).** The actual real-trace MLP checkpoint referenced by Findings 24+ either exists only on Great Lakes and was never pulled into this local checkout, or needs to be regenerated by rerunning `scripts/train_real.py` there. Needs to be located or regenerated before the blending experiment's θ₀ can be fixed.

### Finding 50: weight-space blending (WiSE-FT-style) design for "how much retraining is needed" -- cluster50/cluster49/cluster53 extraction jobs completed in under 2 hours each, and `models/mlp_real_multioutput_v1.pt` (the real theta_0) located on Great Lakes

**Extraction update:** the 3 publication-track full-extraction jobs from Finding 48 (cluster50, cluster49, cluster53; `generate_real_labels.py`, 8h requested walltime, `dkoutra0` account) all completed in under 2 hours each -- the 8-hour request was a deliberately conservative guess (no prior per-cluster timing reference existed), not a measured estimate; actual runtime was far shorter. Worth remembering as a data point for future walltime requests on similarly-sized clusters, though still not a confirmed scaling law.

**Checkpoint resolution (Finding 49 follow-up):** `models/mlp_real_multioutput_v1.pt` -- the genuine cluster3-trained, real-trace, horizon=500 MLP checkpoint (`train_real.py`'s actual output path) -- was found on Great Lakes (`~/sys.admit/models/mlp_real_multioutput_v1.pt`, dated 2025-12-08, matching when the real-trace pipeline numbers in Findings 24+ were produced) and needs pulling into this local checkout via `scp`. `models/mlp_multioutput_v1.pt` (the file that was present locally) is now understood precisely: its metadata (`train_traces=54`, `val_traces=36`) matches `scripts/evaluate_policies.py`'s `EXPECTED_TRACES` for **synthetic Zipf-trace** evaluation, not the real Twitter-trace pipeline at all -- confirms Finding 49's conclusion exactly; this file is an early synthetic-workload proof-of-concept, not theta_0.

**Weight-space blending design, finalized:** answers the RQ3 follow-up "does some retraining amount (fine-tuning on a limited sample of the new workload) do meaningfully better than the zero-retraining numbers in Finding 42/45?" (open question, previously unresolved -- see below). Following Wortsman et al. 2022 ("WiSE-FT"): theta_0 = frozen cluster3-trained MLP; theta_1 = theta_0 continued-trained (not reinitialized) on a prefix of cluster10's trace; theta_beta = (1-beta)*theta_0 + beta*theta_1 for beta swept over [0, 1]. Architecture: MLP first (simplest, canonical baseline; MMoE deferred). Axis: beta only -- theta_1 is fixed as "fully fine-tuned" on all of the fine-tuning split, not swept over data-fraction as a second axis (explicit user choice, deferred as a possible follow-up). Target cluster: cluster10, matching its existing role as the project's one genuinely-held-out RQ3 cluster (`train_real_mmoe_pooled.py`'s framing).

**Two methodological points resolved during design, both confirmed by reading the actual eval code rather than assumed:**
1. **theta_0's normalization stats (`mean`/`std`/`target_mean`/`target_std`) are frozen and reused unchanged for theta_1 and every blended model** -- recomputing them from cluster10 would shift the input/output space theta_0's frozen layers were trained on, making the blend's intermediate activations meaningless at any beta other than 0 or 1.
2. **Live-replay evaluation is stateful and sequential** (`evaluate_real_policies.py`'s `replay()` walks one `LRUCache`+`Metrics` pair through the raw trace in order), so cluster10 cannot be split randomly by row the way the offline AUC diagnostic can. Resolved by splitting **by trace position**: the first 80% of cluster10's request positions (`FT_FRACTION=0.8`) produce theta_1 (via continued training, LR=1e-4, with its own 15%-held-out early-stopping slice) and calibrate each beta's utility threshold tau (via `calibrate_utility_threshold`, computed on the fine-tune split's own labels -- evaluating tau on the eval split's labels would be the same oracle-leakage pattern `evaluate_decisions.py` already flags for its diagnostic-only `oracle_tau` column, moved from AUC to threshold). Live replay walks the full trace from position 0 so the cache warms up naturally over the fine-tune portion (realistic: a real deployment doesn't reset cache state when swapping in a retrained model), but `Metrics` are only accumulated once request position crosses into the last 20% (eval portion) -- `step()`'s existing cache/metrics separation (`core.py`) made this a small addition to the replay loop, not a change to `core.py` itself.

**Parameters chosen as first-pass guesses, not measured/established conventions -- flagged explicitly, may need revisiting once results are in:** `FT_FRACTION=0.8`, fine-tuning `LR=1e-4` (10x smaller than theta_0's original 1e-3, standard fine-tuning practice but not tuned here), beta step size of 0.1.

Implementation: new script `scripts/blend_weights_mlp.py` (not yet run -- requires `models/mlp_real_multioutput_v1.pt` to be pulled locally or available on Great Lakes first).

### Finding 51: first weight-blend run on cluster10 -- unresolved, likely confounded by zero-inflated-label overfitting and threshold-recalibration instability, NOT yet a result about retraining amount

First run of `scripts/blend_weights_mlp.py` (job 1132574) completed and produced `results/real_trace/weight_blend_cluster10.csv`. Split: `trace_position<=399598` -> 399,589 fine-tune rows, 99,898 eval rows (80/20 by trace position, as designed).

**Two things need resolving before this run's beta-curve can be read as evidence about "how much retraining is needed."**

1. **theta_1's fine-tuning validation MSE (0.00122) is a ~314x drop from theta_0's (0.38372) on the SAME ft_val slice.** This is an implausibly large improvement for 1000-epoch early-stopped continued training at LR=1e-4 from a frozen starting point. Strong suspect: the real-trace labels are heavily zero-inflated (net_hit_benefit/net_byte_hit_benefit are exactly 0 for most decision rows -- most objects are never reused within the horizon), and this project has had an open, never-executed item since early on ("run the label-sparsity diagnostic... before trusting any RMSE/correlation numbers from them") flagging exactly this risk: a model can crush normalized MSE just by learning to predict ~0 for the dominant zero-labeled majority, without improving (or while actively hurting) its ranking of the rare nonzero rows that actually matter for admission decisions. This run is the first direct evidence that risk is live, not theoretical.

2. **beta=0's `auc_hits_nonzero` (~0.9994) directly contradicts the documented theta_0 cluster10 hit-benefit AUC of 0.056 (strongly anti-correlated) from Finding 24.** Finding 45 already caught this *exact* shape of failure once: pooled training flipped cluster10's hit-benefit AUC from 0.056 -> 0.9993 purely via a normalization-basis shift, with **no corresponding live-replay improvement** (`learned[hits,ww=0]` stayed at the same degenerate 0.5001 hit rate either way -- AUC measures ranking, not where the threshold falls). theta_0's normalization stats were deliberately frozen here to avoid a basis shift, but fine-tuned *weights* can produce the same kind of raw-score-distribution shift through a different mechanism (very plausibly the same zero-inflation overfitting from point 1: if theta_1 learns to output near-zero for most inputs and a larger value for a rare few, that alone can produce a dramatic, ranking-quality-independent AUC swing). Alternatively, this could reflect genuine non-stationarity in cluster10's trace (the eval tail -- last 20% of positions -- behaving differently from the full-cluster population Finding 24 measured); not yet distinguished from the overfitting explanation.

3. **tau and live hit_rate move in exact inverse lockstep** for `hits, write_weight=0.0`: tau is minimized (1.187) and hit_rate is maximized (0.4999) at the same beta (0.4), with both reversing in tandem toward beta=1.0. This matches the already-documented Finding 20.4/22.1 pattern (a threshold calibrated on an offline distribution does not track the live replay's own self-selected distribution and can swing independent of real predictor quality) -- recalibrating tau at every beta (explicit user choice, made with this risk flagged in advance) may be the dominant driver of the dramatic inverted-U in the live-replay curve, not a genuine "intermediate retraining amount is best" signal.

**Diagnostics added in response (not yet run):** (a) a zero-label-percentage print for both targets on `ft_train`/`ft_val`, to directly test the overfitting hypothesis; (b) `accepted_decision_rate` in the output CSV, computed correctly as an eval-phase-only admit rate (snapshotting `policy.decisions`/`policy.accepted` at the warmup/eval boundary, since those counters otherwise accumulate across the whole replay including warmup) -- distinguishes "admits almost everything," "admits almost nothing," and a genuine graded response at each beta.

**Not yet decided:** whether to also run a fixed-tau control sweep (tau fixed at theta_0's own calibration across all beta, isolating the recalibration-per-beta choice's contribution) -- deferred pending the diagnostic-augmented rerun's results.

### Finding 52: the beta=0.4 live-replay peak is a tau-recalibration-driven "admit everything" collapse, not a retraining-amount signal -- zero-inflation ruled out, fixed-tau control needed next

Rerun of `scripts/blend_weights_mlp.py` (job 1137604) with the two Finding 51 diagnostics added. Zero-label check: `net_hit_benefit`/`net_byte_hit_benefit` are 50.0%/49.8% zero in `ft_train`/`ft_val` -- moderate, not the 90%+ needed to explain theta_1's val MSE (still 0.00122 vs theta_0's 0.38372, unchanged from Finding 51) as trivial majority-class prediction. **That hypothesis is ruled out as the primary driver of the live-replay curve.**

**The new `accepted_decision_rate` column settles it instead.** For `hits, write_weight=0.0` on cluster10's eval split: admit rate goes 0.00005 (beta=0) -> 0.0019 (beta=0.2) -> 0.376 (beta=0.3) -> **1.0 -- every single decision admitted (beta=0.4)** -> 0.795 (beta=0.5) -> 0.400 (beta=0.6) -> 0.145 (beta=0.7) -> ~0.003-0.004 (beta=0.8-1.0). The live hit_rate curve tracks this almost exactly (peaking at 0.4999 at beta=0.4) -- **0.4999 is the same degenerate "admit everything" hit rate Finding 45's table already recorded for cluster10** (0.500, both "baseline (best tuned)" and "degenerate" single-cluster/pooled rows). The beta=0.3-0.6 "peak" is tau swinging the policy through the full range from "admits almost nothing" to "admits literally everything" and back -- not a graded response to predictor quality, and not evidence that an intermediate retraining amount is best.

**Conclusion: recalibrating tau at every beta (explicit user choice, Finding 50) is confounding this experiment's central question.** The beta-curve cannot currently distinguish "blending helps" from "tau recalibration happened to pass through the admit-everything region near beta=0.4." Needed next: rerun with **tau fixed at theta_0's own single calibration** (computed once at beta=0, reused unchanged across the whole sweep) -- isolates what blending the predictor itself does, independent of this calibration instability. This was the original recommendation before Finding 50's design discussion; now has direct supporting evidence rather than just a theoretical risk.

**Still open, lower priority:** theta_1's 314x val-MSE improvement (0.38372 -> 0.00122) is not explained by zero-inflation and remains unexplained -- possibly a genuine fit to cluster10's local input/output relationship (plausible given ~339k fine-tune-train rows for a 770-parameter model), possibly leakage from the ft_train/ft_val split being random rather than temporal (the same stateful-feature-correlation argument that justified splitting `ft_rows`/`eval_rows` by trace position in Finding 50 applies equally to the ft_train/ft_val sub-split, which was left random -- an oversight, not a deliberate choice). Not yet investigated; secondary to the tau-collapse finding above.

### Finding 53: fixed-tau rerun fixes the admit-everything collapse but introduces admit-almost-nothing instead; the AUC columns (tau-independent) show a striking result that cleanly bridges Finding 24/45's two endpoints

Rerun of `scripts/blend_weights_mlp.py` (job 1142898) with both Finding 52 fixes applied: temporal `ft_train`/`ft_val` split, and tau calibrated once from theta_0's predictions on `ft_rows`, reused unchanged across all beta.

**theta_1's val MSE on `ft_val` is still dramatically lower than theta_0's (0.00426 vs 0.51864, ~122x) even with the temporal split.** The gap narrowed from ~314x (Finding 51/52, random split) to ~122x, so the leakage hypothesis explains *part* of the drop but not all of it -- the remainder is plausibly a genuine fit (770 params, ~339k fine-tune-train rows), but this is not confirmed. Secondary, not blocking.

**`accepted_decision_rate` is now near-zero across literally every beta x preference x write_weight combination** -- the full CSV ranges from 0.0 to ~0.0019 (vs. Finding 52's 1.0 admit-everything spike at beta=0.4). This is a *different* collapse, not a fix: every blended model, at every beta, now rejects essentially every live request. `hit_rate`/`byte_hit_rate` are consequently ~0 everywhere too -- **the live-replay portion of this experiment is currently uninformative about retraining amount**, just via the opposite failure mode from before.

**Ruled out: the true admit rate itself is not low.** Computed independently (outside the script, directly from `cluster10_horizon500_budget.csv`, not trusting the script's own number): `mean(u_true > 0)` on the same `ft_rows` population is ~50.0% for every preference/write_weight combination tested -- not a rare-event population. So a correctly-calibrated tau should admit roughly half of what it's calibrated against, not almost nothing.

**Mechanism identified, with direct support from the codebase's own comments:** `calibrate_utility_threshold` computes tau from `u_pred` built from the **offline labels CSV's feature columns** (`ft_rows[feature_names]`, computed by `generate_real_labels.py`'s extraction pipeline). But the live replay's utility values come from `LearnedAdmissionPolicy.__call__` (`learned.py:207-235`), which computes features via the **live `FeatureTracker`/`derive_live_feature` pipeline** during sequential replay -- a different feature-computation pathway than the offline label CSV, even for the same trace positions. `learned.py:147-154`'s own comment on `LearnedAdmissionPolicy.__init__` names this exact mechanism already: *"a threshold calibrated once on an offline aggregate distribution does not track the live replay's own self-selected utility distribution (confirmed: true labels do not drift across the replay, so the once-collapsed accept rate is a live-feature-distribution-shift artifact, not a change in the data)"* -- this is Finding 20.4/22.1, now reproduced a third time, in a third script.

**The project already has a built fix for exactly this, unused by `blend_weights_mlp.py`:** `LearnedAdmissionPolicy` supports `target_admit_rate` + `recalibrate_every` + `recalibrate_window`, which recalibrate tau from a rolling window of the policy's own live utility values (`_maybe_recalibrate`, `learned.py:170-186`) instead of a single static offline threshold. `scripts/evaluate_objective_switch.py` already uses this in production (`--recalibrate-every` default 250, `--recalibrate-window` default 500, `target_admit_rate = mean(u_true > 0)` from an offline calibration population) -- `blend_weights_mlp.py` instead passes a single static `utility_threshold=tau` and never engages this mechanism. Proposed fix: replace the static `fixed_tau` dict with `target_admit_rate=<ft_rows' true positive rate>` (already computed per preference/write_weight) and `recalibrate_every=250`/`recalibrate_window=500` (matching `evaluate_objective_switch.py`'s established defaults), seeding the initial `utility_threshold` with the existing offline tau so the first `recalibrate_window` decisions aren't undefined. **Not yet implemented -- flagging before editing since this is a tau-handling design change, an axis the user has explicitly weighed in on before (Finding 50).**

**Independent of the tau problem, the AUC columns (computed directly from `eval_rows`' predictions vs. labels, with no tau involved) show a clean, striking, and likely genuine result:** `auc_hits_nonzero` starts at **0.9994 at beta=0** (pure theta_0, cluster3-trained, applied zero-shot to cluster10) and decays smoothly and monotonically to **0.0058 at beta=1.0** (pure theta_1, fully fine-tuned on cluster10's own fine-tune split). These two endpoints closely bracket Finding 24/45's already-documented two data points for cluster10's hit-benefit AUC under different training populations (0.9993 pooled vs. 0.056 single-cluster) -- the beta sweep reveals that **flip is a continuous function of how cluster10-specific the model is, not a binary artifact of which of two training procedures was used.** This is a genuinely interesting, reportable result for the final writeup, but it inherits Finding 24/45's own open caveat: *why* a model foreign to cluster10 ranks cluster10's nonzero-label rows so well in the first place is still not understood, and this finding doesn't resolve that -- it just shows the phenomenon is smooth/continuous rather than a discontinuity between two specific checkpoints.

**CORRECTION (Finding 62): the paragraph above misreads the CSV and should not be used.** `pd.DataFrame.to_csv` writes NaN as an empty field, and `column -t -s,` (used to inspect the file in chat) silently closes up empty columns, shifting every later value one column to the left in the rendered table. `auc_hits_nonzero` and `auc_bytes_nonzero` are actually empty/NaN in every row of this CSV (confirmed directly from the raw file, not the rendered table) -- the 0.9994-to-0.0058 decay described above is really `auc_bytes_all`, and there is a *second*, previously unreported curve, `auc_hits_all`, climbing from 0.0006 to 0.9995. Both are real and more interesting than what's written above once correctly attributed -- see Finding 62 for the corrected reading. Left in place rather than deleted so the correction is visible.

**Implemented (user sign-off given):** `blend_weights_mlp.py` now computes `tau_seed`/`target_admit_rate` per (preference, write_weight) from `ft_rows` and passes both to `LearnedAdmissionPolicy` along with `recalibrate_every=250`/`recalibrate_window=500`, matching `evaluate_objective_switch.py`'s defaults. The output CSV's `tau`/`fixed_tau` column is replaced by three columns: `tau_seed`, `target_admit_rate`, and `final_tau` (the value the adaptive mechanism actually drifted to by the end of each replay) -- comparing `final_tau` against `tau_seed` per beta is the direct check that recalibration is actually engaging, not just sitting at the seed. **This is intended to be the final run of this experiment for the course report.** Rerun not yet completed as of this entry.

### Finding 54: cluster3's weak size-byte correlation confirmed as one end of a spectrum -- cluster49 has by far the strongest intrinsic object_size/net_byte_hit_benefit relationship of any cluster checked; theta_0 transfers badly to it

Extended `scripts/analyze_feature_correlations.py` and `scripts/evaluate_real_policies.py` to the three newly-extracted clusters (cluster49, cluster50, cluster53), reusing their existing per-cluster structures (`LABEL_CSVS`/`CLUSTERS`) rather than new scripts.

**Correlation table, `object_size` vs. `net_byte_hit_benefit` across all 6 clusters now checked:** cluster49 **0.8746**, cluster10 0.3585, cluster45 0.3447, cluster50 0.1355, cluster53 0.0571, cluster3 **0.0399**. cluster49 is not just "higher than cluster3" -- it is far and away the strongest of any cluster checked, over 2x cluster10's. This directly confirms the Finding 26 mechanism's other end: cluster3 (theta_0's only training population) sits at the *weak* extreme of this spectrum, meaning whatever byte-benefit signal theta_0 learned for size had to come from somewhere other than a direct training relationship (Finding 26/33: leaked from the shared-hidden-layer hit-benefit head, where cluster3's size relationship is strong at -0.5904).

**theta_0's zero-shot transfer to cluster49 is the worst failure of any cluster evaluated to date.** `learned[hits, ww=0.0]`: hit_rate=0.1065 vs. `always_admit`'s 0.5792 and even `frequency_5`'s 0.4681 -- the learned policy is far worse than every heuristic baseline on cluster49, not just unremarkable. `learned[balanced, ww=0.0]`: hit_rate=0.1971, same pattern. This is a materially different failure mode from cluster10/cluster45 (Finding 9/24/45), where the learned policy was usually at least competitive with `always_admit` even when it wasn't an improvement.

**Caveat, same instance of the script's own documented limitation (not new):** every cluster's `bytes`-objective row (`learned[bytes, ww=0.0]`) has `byte_hit_rate` nearly identical to that cluster's own `always_admit` row -- cluster49: 0.6522 vs. 0.6522; cluster50: 0.1568 vs. 0.1567; cluster53: 0.4447 vs. 0.4446. This script has always used `utility_threshold=0.0` uncalibrated (its own docstring flags this, Finding 26 Diagnostic 2) and this run didn't pass `--calibrate`, so the `bytes`-objective numbers here are consistent with a near-admit-everything threshold rather than a genuine ranking result -- not read as evidence either way about cluster49's byte-benefit learnability specifically.

**Decision: cluster49 is the recommended `--train-cluster` choice** for the single new single-cluster training run (time-boxed to one cluster, not three, given the report deadline) -- it has the strongest intrinsic size-byte relationship of any cluster available (making it the cleanest test of "does training where size genuinely drives byte-benefit avoid the leaked-sensitivity mechanism"), and theta_0's zero-shot failure there is dramatic enough to give a clear before/after contrast.

### Finding 55: `--train-cluster` added to `train_real.py` for the single-cluster retraining comparison

Added `--train-cluster` (choices: every cluster in the new `ALL_CLUSTER_LABELS` registry, default `cluster3`) so `train_real.py` can train on any of the 6 clusters now labeled, not only cluster3. Default behavior (bare `python scripts/train_real.py`) is byte-for-byte unchanged, including the checkpoint path (`models/mlp_real_multioutput_v1.pt`) -- several other scripts (`blend_weights_mlp.py`, `evaluate_real_policies.py`'s default `--checkpoint`) load that exact path as the frozen theta_0, so this was verified explicitly rather than assumed safe. A non-default `--train-cluster` always writes to a cluster-qualified checkpoint path (`models/mlp_real_multioutput_<cluster>_v1.pt`) so it can never collide with theta_0. Every cluster other than the one trained on becomes an automatic held-out check -- for the default cluster3 case this means the check set grew from {cluster10, cluster45} to {cluster10, cluster45, cluster49, cluster50, cluster53}, a side effect of the registry refactor, not a deliberate new comparison, but a useful one (extends Finding 42/45's generalization table for free on the next default run).

### Finding 56: training on cluster49 learns its own strong size-byte signal well in-distribution (RMSE), but hit-benefit transfer fails everywhere and byte-benefit transfer is split -- RMSE alone cannot settle whether this is decision-useful, by this project's own already-established lesson

`slurm/train_real_cluster49.sbatch` (job 1271251) completed in 61 seconds (well under the 30-minute walltime budgeted). `models/mlp_real_multioutput_cluster49_v1.pt` saved.

**In-distribution (cluster49 train/val), both targets beat the constant-mean baseline:** `net_hit_benefit` val RMSE 0.3531 vs. constant 0.4788 (~26% reduction); `net_byte_hit_benefit` val RMSE 9566.11 vs. constant 20668.06 (~54% reduction). The byte-benefit improvement is substantially larger than the hit-benefit one, consistent with Finding 54's correlation numbers -- cluster49 has a strong, directly learnable size-byte relationship (0.8746) to exploit, unlike cluster3 (0.0399).

**Held-out transfer FROM cluster49, net_hit_benefit: fails on every single one of the 5 check clusters** -- MLP RMSE is worse than (or at best statistically even with) the constant-mean baseline on cluster3 (1.2922 vs. 1.2848), cluster10 (1.0765 vs. 0.5549, ~94% worse), cluster45 (0.6361 vs. 0.6772, a marginal ~6% improvement, the best of the five and still weak), cluster50 (0.9988 vs. 0.9087, ~10% worse), and cluster53 (1.3267 vs. 1.2818, ~4% worse). A cluster49-trained hit-benefit predictor does not transfer anywhere -- a clean negative result, consistent with this project's repeated finding (Findings 16/29) that single-cluster hit-benefit relationships (frequency/recency-driven) are themselves cluster-specific and prone to sign flips.

**Held-out transfer FROM cluster49, net_byte_hit_benefit: split, not uniform.** Large RMSE reductions on cluster3 (1483.54 vs. 16034.40, ~91%), cluster45 (1467.05 vs. 16024.12, ~91%), and cluster10 (3138.03 vs. 16028.50, ~80%); a much weaker reduction on cluster53 (18100.47 vs. 20803.89, ~13%); and an outright **failure on cluster50** (35921.48 vs. 25503.61 -- MLP ~41% *worse* than the constant baseline). cluster50 is also the one new cluster with a near-bimodal size distribution (per `evaluate_real_policies.py`'s own size-percentile baselines: p25/p50 at 22-23 bytes, p75 jumping to 40,712 bytes) rather than cluster49's more consistently large objects -- a plausible, not yet confirmed, explanation for why this specific cluster is the outlier.

**Caution before reading any of this as a decision-quality result:** every number above is RMSE (a magnitude-accuracy metric on the regression targets), not AUC (ranking quality) or a live-replay hit/byte rate. This project has already demonstrated, repeatedly and concretely (Finding 24/45's AUC-vs-live-replay disconnect; Finding 53's tau-calibration confounds), that a predictor's regression accuracy and its usefulness as an admission *decision* signal are not the same thing and can point in different directions. **Do not write up the byte-benefit transfer numbers above as "cluster49 generalizes" without first running the AUC/live-replay pipeline on this checkpoint** -- that is the next and, given the report deadline, probably last step for this comparison:

```bash
PYTHONPATH=src python scripts/evaluate_real_policies.py \
    --checkpoint models/mlp_real_multioutput_cluster49_v1.pt \
    --out results/real_trace/real_policy_evaluation_cluster49.csv
```

This reuses the already-extended `CLUSTERS` list (Finding 54), giving a row-for-row-comparable table against the existing cluster3-trained `results/real_trace/real_policy_evaluation.csv` across all 6 clusters in one cheap (`window=15000`, no training, no sbatch needed) run.

### Finding 57: cluster49-trained live-replay results confirm the RMSE-vs-decision-quality warning directly -- the byte-objective improvement does not show up in `byte_hit_rate` on any cluster, and a second confound (write_mean_size always fit on cluster3) makes every `write_weight=1.0` row for cluster49/50/53 unreliable in both this run and the original

`results/real_trace/real_policy_evaluation_cluster49.csv` compared row-for-row against the existing cluster3-trained `real_policy_evaluation.csv`, this script's default `tau=0.0000` (uncalibrated) throughout.

**Byte-objective (`learned[bytes, ww=0.0]`) `byte_hit_rate` is at or below `always_admit`'s on every single cluster, including cluster49's own training cluster:** cluster3 0.5711 vs. 0.5685 (±0.5%, noise), cluster10 0.2223 vs. 0.5001 (worse), cluster45 0.4162 vs. 0.4535 (worse), cluster49 0.6522 vs. 0.6522 (identical), cluster50 0.1567 vs. 0.1567 (identical), cluster53 0.4447 vs. 0.4446 (±0.02%, noise). **This directly confirms the warning given before this run: Finding 56's RMSE improvements (80-91% reduction on 3 of 5 held-out clusters) do not show up here as any live byte-hit-rate improvement, anywhere, not even on cluster49's own training data.** Exactly the same near-admit-everything pattern this script's uncalibrated `tau=0.0` already produced for the cluster3-trained checkpoint (Finding 54's caveat) -- this evaluation methodology cannot currently distinguish "the byte-benefit predictor is decision-useless" from "tau=0.0 is the wrong threshold for the byte objective regardless of predictor quality," for either checkpoint. Resolving this needs `--calibrate` (Finding 26 Diagnostic 2's oracle-tau) or a `blend_weights_mlp.py`-style adaptive threshold -- not attempted here given the report deadline.

**New, additional observation: the hits-objective (`learned[hits, ww=0.0]`) row is EXACTLY equal to `always_admit` on all 6 clusters for the cluster49-trained model** (cluster3 0.6405=0.6405, cluster10 0.5001=0.5001, cluster45 0.4735=0.4735, cluster49 0.5792=0.5792, cluster50 0.2835=0.2835, cluster53 0.5401=0.5401) -- a flatness the cluster3-trained checkpoint does NOT show (its hits-objective row varies meaningfully from `always_admit` in both directions across clusters, e.g. cluster3 0.7107 vs 0.6405, cluster49 0.1065 vs 0.5792). This suggests the cluster49-trained hit-benefit head may have collapsed to predicting a uniformly non-negative value rather than a discriminating one -- consistent with, and a sharper version of, Finding 56's RMSE-based finding that hit-benefit transfer from cluster49 fails everywhere. Not yet confirmed via AUC; flagging as observed pattern, not a settled conclusion.

**Second confound, affects BOTH this run and the original cluster3-trained run equally, not new to cluster49:** `scales = fit_real_scales(args.labels)` defaults to `CLUSTER3_LABELS` regardless of `--checkpoint`, and neither run passed `--labels`. `write_mean_size` is therefore always cluster3's (129.77), but cluster49/50/53's objects run 100-400x larger (cluster49's `object_size` p75 alone is 43,168 bytes). Every `write_weight=1.0` row on these three clusters divides `request.size` by a `write_mean_size` far too small for that cluster's own scale, making the write-penalty term dominate the utility score regardless of predicted benefit -- this is the direct explanation for both runs' near-total admit-nothing collapse on cluster49's `learned[hits, ww=1.0]` (cluster3-trained: hit_rate=0.0311; cluster49-trained: hit_rate=0.0304 -- nearly identical despite being different models, confirming it's a scale artifact, not a model property). **Treat every `write_weight=1.0` row for cluster49/50/53, in both CSVs, as unreliable; `write_weight=0.0` rows are unaffected (no `write_mean_size` term) and remain the trustworthy comparison.** Not fixed here (would need a per-cluster `--labels` override); flagging for the report's limitations section rather than chasing a fix against the deadline.

**Bottom line for the report:** cluster49 training produces real in-distribution RMSE gains on both targets (Finding 56), consistent with its unusually strong intrinsic size-byte correlation (Finding 54) -- but this run's live-replay evaluation, under its current uncalibrated threshold, cannot confirm those gains translate into better admission decisions anywhere, including on cluster49 itself. That is a limitation of this evaluation methodology at tau=0.0, not necessarily evidence the predictor is useless -- the honest, defensible claim for the report is "RMSE improvement did not demonstrably translate to live decision quality under the evaluation methodology available within the project's time budget," not "cluster49 training failed" or "cluster49 training succeeded."

### Finding 58: professor-feedback audit against cluster49/50/53 -- one item well covered (eviction horizon), two genuinely unchecked until now (zero-label rate, churn characterization), two inherited-but-unexercised (byte proxy, threshold calibration), and one NEW instance of a feedback-adjacent risk (write-cost scale assumptions breaking on much larger objects)

Explicit audit, item by item, of the Checkpoint 1 tracker (top of this file) and Checkpoint 2's five items (Finding 20) against the three newly-extracted clusters.

**Well covered, arguably more rigorously than the original clusters got:** feedback item 7 (eviction horizon vs. real eviction age). This was Finding 48 -- the eviction-horizon check was run as a *screening step before extraction*, not after, and is why cluster35 was dropped from the pool and cluster50/49/53 were chosen in the first place.

**Checked just now, not previously run on these three:** feedback item 3 (zero-label rate). Computed directly from the label CSVs: cluster49 24.6%/22.0% (hit/byte), cluster50 46.9%/46.7%, cluster53 54.0%/52.2%. cluster49's rate is notably lower than cluster50/53's (and lower than cluster10's documented 50-61% range, Finding 8) -- consistent with cluster49 having a more concentrated reuse pattern, which (tentatively, not yet confirmed via a real churn metric) may also mean less churn than cluster50/53. Worth a line in the report's data section; not blocking, given the rates are all within the range already established as "substantial but not catastrophic" by Finding 8/16.

**Not checked, genuinely open:** feedback item 2's "make sure real-trace windows actually exercise churn" was answered for cluster3/10/45 with an explicit churn profile (Finding 3). No equivalent churn characterization (unique-object/request ratio, popularity concentration) has been run for cluster49/50/53 -- the zero-label rates above are a weak proxy, not a substitute. If there's time, this is cheap (no model, just counting unique object IDs per window) but it has not been done; flag as a limitation if not addressed before the report.

**Inherited machinery, not exercised on the new clusters:** Checkpoint 2 items 2 (decision-level AUC hygiene with a frequency-alone baseline and class balance, Finding 15/20's methodology) and 3 (the `ΔB̂ = ΔĤ × size` byte proxy, `--byte-proxy` flag) have not been run against cluster49/50/53 at all -- only `analyze_feature_correlations.py`'s raw Pearson numbers (Finding 54) and the uncalibrated live-replay run (Finding 57) exist for them. The byte proxy in particular is a natural, cheap thing to try given cluster49's outlier-strong size correlation (0.8746) -- untested, not because it was judged unimportant, but because it wasn't reached.

**Directly caused the Finding 57 collapse, same family as Checkpoint 2 item 4 (threshold calibration):** `evaluate_real_policies.py` still defaults to uncalibrated `tau=0.0` for every cluster, exactly the limitation Checkpoint 2 item 4 was about -- it was never actually fixed for the switch-collapse case either (Finding 20 item 4, "the switch-collapse fix does not fix the collapse"), and the same uncalibrated-threshold pattern is why Finding 57 can't distinguish a useless byte predictor from a wrong threshold on cluster49/50/53 specifically.

**New risk, not a feedback item itself but in the same spirit as item 5's "don't assume a cost model transfers":** the `write_mean_size` scale-mismatch confound (Finding 57) is a fresh instance of exactly the kind of unstated cross-cluster assumption Checkpoint 1 feedback was pushing on generally (don't assume one cluster's calibration/cost model carries over) -- it didn't surface as a problem for cluster10/45 because their object sizes aren't wildly different from cluster3's, but cluster49/50/53's much larger objects (up to 100-400x) exposed it. Worth naming explicitly as a limitation in the report, since it's a direct, concrete illustration of the general caution the feedback was already raising.

### Finding 59: closing the addressable parity gaps -- churn characterization, decision-level AUC hygiene, and byte proxy extended to cluster49/50/53

Per the user's explicit instruction to bring the three new clusters to parity with cluster3/10/45 wherever that is addressable without a new design decision (threshold calibration, Finding 58's other open item, is excluded -- it was never actually fixed for the original clusters either, Finding 20 item 4, so there is no existing treatment to extend).

**`scripts/profile_candidate_clusters.py` repurposed from a one-time cluster-selection tool into the churn-characterization check itself.** Its original job (picking which candidates to extract) is done; `CANDIDATES` trimmed to `["cluster49", "cluster50", "cluster53"]` (cluster45/13/35 already have documented numbers elsewhere and don't need re-running). Added a per-chunk new-object-rate printout in Finding 3's exact format (`100 * new_this_chunk / CHECKPOINT`) -- the script previously only printed cumulative unique-object counts, which isn't directly comparable to Finding 3's "6.4% decaying to ~1.3-2.4%" / "flat 50.0%" framing for cluster3/cluster10. Not yet run (needs the raw trace, Great Lakes only).

**`scripts/evaluate_decisions.py`'s `LABEL_CSVS` extended** the same way `analyze_feature_correlations.py` and `evaluate_real_policies.py` already were (Finding 54) -- now covers all 6 clusters. This is the exact script behind Checkpoint 2 item 2 (decision-level AUC hygiene: class balance, frequency-alone baseline, nonzero-only convention) and, with `--byte-proxy`, item 3. No capacity/path logic in this script (label-CSV-only, no live replay), so the extension was a pure dict addition, nothing else to touch.

**Commands to close the three gaps (all cheap -- inference/counting only, no training; worth trying directly on the login node first given its few-minute limit, but let me know if any times out and I'll wrap it in sbatch):**
```bash
# A: churn characterization (needs the raw trace)
PYTHONPATH=src python scripts/profile_candidate_clusters.py

# B: decision-level AUC hygiene + frequency baseline, 6 clusters, theta_0
PYTHONPATH=src python scripts/evaluate_decisions.py

# C: same, byte proxy (matches existing _byteproxy.csv naming so it overwrites with the 6-cluster superset)
PYTHONPATH=src python scripts/evaluate_decisions.py --byte-proxy \
    --out results/real_trace/real_decision_evaluation_byteproxy.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_byteproxy.csv

# D: live-replay policy eval, byte proxy, 6 clusters, theta_0 (the non-byte-proxy version was already rerun in Finding 54's command 2)
PYTHONPATH=src python scripts/evaluate_real_policies.py --byte-proxy \
    --out results/real_trace/real_policy_evaluation_byteproxy.csv
```
B/C/D overwrite their existing cluster3/10/45-only CSVs with a strict superset (same rows, plus cluster49/50/53) -- consistent with how Finding 55's default-run extension was already handled, not a loss of the original comparison.

### Finding 60: churn characterization run -- all three new clusters are decaying/cluster3-like, none add a cluster10-like sustained-churn data point; internally consistent with the zero-label ordering already in hand

`scripts/profile_candidate_clusters.py` (job output, Finding 59's command A). Per-chunk new-object rate, Finding 3's exact metric:

| cluster | first chunk | ...decaying to... | last chunk | unique/500k | mean size (B) | stddev (B) |
|---|---:|---|---:|---:|---:|---:|
| cluster3 (reference) | 6.4% | decaying | ~1.3-2.4% | 11,400 | 111.2 | 250.2 |
| cluster49 | 9.5% | 3.2%, 2.3%, 2.3%, 1.3%, 1.4%, 1.1%, 0.9%, 0.7% | 0.5% | 11,597 | 4,671.8 | 10,864.5 |
| cluster50 | 16.3% | 5.7%, 3.2%, 2.5%, 2.3%, 1.5%, 1.5%, 1.3%, 1.4% | 1.0% | 18,422 | 19,275.4 | 31,278.5 |
| cluster53 | 11.2% | 5.8%, 5.4%, 4.9%, 4.4%, 4.0%, 3.3%, 2.7%, 2.3% | 2.5% | 23,257 | 3,961.7 | 9,372.1 |
| cluster10 (reference) | 50.0% | flat, no decay | 50.0% | 250,015 | 22.0 | ~0 |

**All three new clusters decay to a low, cluster3-like settling rate (0.5-2.5%) -- none exhibit cluster10's flat, sustained 50% churn.** This is a real, reportable gap: the three new clusters substantially extend size-scale diversity (mean object sizes 36-173x cluster3's, all heavy-tailed, stddev > mean) and catalog-size diversity (11,597-23,257 unique objects vs. cluster3's 11,400), but not churn-REGIME diversity -- Finding 3's original motivation for including both a decaying-churn and a sustained-churn cluster is still represented by only cluster10 in the publication-track pool. Worth stating plainly in the report's data/limitations section rather than implying all six clusters are independent draws from the same diversity axes.

**Internally consistent with Finding 58's zero-label numbers, a useful cross-check:** ordering the three new clusters by how slowly their churn decays (cluster49 fastest-decaying/lowest-settling < cluster50 < cluster53 slowest-decaying/highest-settling) matches their zero-label-rate ordering exactly (cluster49 24.6%/22.0% < cluster50 46.9%/46.7% < cluster53 54.0%/52.2%). Churnier (more one-hit-wonder-like) traces produce more zero-net-benefit decision rows, which is exactly the mechanism Finding 8/16 already established -- the two independently-computed numbers agree, which is reassuring evidence neither is a fluke.

### Finding 61: byte-benefit ranking from theta_0 is actively backwards on all three new clusters (nonzero AUC 0.07-0.33); the byte proxy fixes this dramatically (0.65-0.93) in ranking terms, but that win is invisible in the live-replay sweep for two separate, already-identified reasons

`scripts/evaluate_decisions.py` (Finding 59 commands B and C), theta_0 (cluster3-trained), all 6 clusters.

**Without the byte proxy, `net_byte_hit_benefit`'s nonzero AUC is below 0.5 (actively anti-correlated ranking) on every one of the three new clusters:** cluster49 0.3293, cluster50 0.0731 (the worst), cluster53 0.2151. This is a clean, decisive explanation for Finding 57's observation that the byte objective's live `byte_hit_rate` never beat `always_admit` on any new cluster -- it isn't only the uncalibrated-tau artifact already flagged there; the underlying ranking is genuinely backwards on the subset of rows that matter.

**`net_hit_benefit`'s nonzero AUC, by contrast, transfers surprisingly well to all three new clusters:** cluster49 0.7141, cluster50 0.9376, cluster53 0.8448 -- comparable to or better than cluster45's own 0.8297. (The "all" AUC, which counts zero-labeled rows as negatives, tells a much less flattering story for the same clusters -- e.g. cluster49 hits "all"=0.2387 -- the same zero-handling-convention-changes-the-story pattern Finding 16 already established, reproduced here on new data; nonzero stays primary per this project's convention.)

**With `--byte-proxy` (`ΔB̂ = ΔĤ × size`), the byte nonzero AUC improves dramatically on all three new clusters:** cluster49 0.3293 -> 0.6534, cluster50 0.0731 -> **0.9344**, cluster53 0.2151 -> 0.8214. This is mechanistically explainable, not a coincidence: Finding 54 already showed these three clusters (cluster49 especially) have an unusually strong true `object_size`/`net_byte_hit_benefit` correlation, and this run shows hit-benefit ranks well on them too -- multiplying a good hit-benefit ranking by a feature (size) that genuinely drives the true byte-benefit target produces a good byte-benefit ranking. Contrast with cluster45, where the proxy only moved nonzero AUC modestly (0.4943 -> 0.5866) -- consistent with Finding 20 item 3's original "transfers unevenly" characterization and with cluster45's much weaker size-byte correlation (0.3447, Finding 54) relative to cluster49's outlier 0.8746.

**This ranking win is NOT visible in Finding 59 command D's live-replay sweep, for two separate reasons, neither a flaw in the proxy itself:**
1. **At `write_weight=0.0`, `learned[bytes]` with `--byte-proxy` is mathematically identical to `learned[hits]`** on every cluster in that run (e.g. cluster49: both report hit_rate=0.1065, byte_hit_rate=0.0035) -- `byte_proxy = hit_benefit * size`, and since `size > 0` always, multiplying by it never flips the sign of `hit_benefit`, so `utility > 0` is the literal same decision as the hits objective whenever byte_weight is the only active term. This isn't an independent test of the byte proxy at `write_weight=0.0`; it's a restatement of the hits-objective decision.
2. **At `write_weight=1.0`, the `write_mean_size` scale-mismatch already identified in Finding 57 dominates regardless of proxy** -- cluster49/50/53 still collapse to near-zero admit rates, the same artifact, unrelated to whether the byte term is proxied or not.

**Net: the byte proxy has a real, well-explained ranking advantage on these three clusters that the current live-replay evaluation setup cannot currently demonstrate** -- not because it doesn't work, but because `WRITE_WEIGHTS=(0.0, 1.0)` brackets exactly the two settings where the comparison is either degenerate-by-construction or swamped by the known scale confound. Seeing the proxy's AUC advantage show up live would need an intermediate `write_weight` (so byte_weight's sign-independent scaling actually matters) and a per-cluster `write_mean_size` (so `write_weight=1.0` isn't swamped) -- neither attempted here given the deadline; flag as a specific, actionable follow-up rather than a dead end.

### Finding 62: final weight-blend rerun, corrected reading -- a genuine, mechanistically-grounded objective trade-off under fine-tuning (clean, reportable), and a still-unresolved live-replay calibration problem even after the adaptive fix (report as inconclusive, not as a result)

`results/real_trace/weight_blend_cluster10.csv` pulled in (job completed, Finding 53's implemented fix). Read directly from the raw CSV with Python's `csv` module, not `column -t -s,` (see the correction note on Finding 53: that rendering silently closes up the two genuinely-empty `*_nonzero` columns and shifts every later value left by one column, which is what produced Finding 53's mis-attributed "auc_hits_nonzero" story).

**`auc_hits_nonzero` and `auc_bytes_nonzero` are empty (NaN) in every single row, confirmed as a structural fact about cluster10, not a bug in this run.** Checked directly against the raw label CSV (`cluster10_horizon500_budget.csv`, 499,487 rows): zero rows have a negative `net_hit_benefit` OR a negative `net_byte_hit_benefit` -- both targets are exactly zero or strictly positive on cluster10, never negative. `roc_auc` returns NaN whenever one class is empty; restricting to nonzero rows leaves only positives (n_neg=0) for both targets on this cluster, so the nonzero AUC is mathematically undefined here, every time, by any script. This is the same fact Finding 20 item 2 already documented for cluster10 ("label_neg = 0 exactly"), now confirmed to apply to both targets, and explains why Finding 24/45's own documented cluster10 hit-benefit AUC values (0.056, 0.9993, 0.977 in different contexts) were always effectively the `all` variant too, whether or not that was stated explicitly at the time -- there never was a usable nonzero number for cluster10's hit-benefit to begin with.

**Corrected reading: `auc_hits_all` and `auc_bytes_all` move in OPPOSITE directions as beta increases, and the result is more interesting than Finding 53's mis-attributed version.**

| beta | auc_hits_all | auc_bytes_all |
|---:|---:|---:|
| 0.0 (pure theta_0) | 0.0006 | 0.9994 |
| 0.1 | 0.0008 | 0.9995 |
| 0.2 | 0.6628 | 0.9995 |
| 0.3 | 0.9988 | 0.9994 |
| 0.4 | 0.9995 | 0.9981 |
| 0.5 | 0.9995 | 0.9959 |
| 0.6 | 0.9995 | 0.9878 |
| 0.7 | 0.9995 | 0.9778 |
| 0.8 | 0.9995 | 0.8893 |
| 0.9 | 0.9995 | 0.3524 |
| 1.0 (pure theta_1) | 0.9995 | 0.0058 |

**Hit-benefit ranking on cluster10 is catastrophically backwards at beta=0 (0.0006, consistent with Finding 24's documented 0.056 for a single-cluster-trained model) and is fixed almost completely by a small amount of blending -- saturating near-perfect (0.9995) by beta≈0.3 and staying there all the way to beta=1.0.** This is a clean, graded "a little retraining goes a long way" signal for the hits objective specifically -- actually answering part of the original RQ3 question this whole experiment was built to test.

**Byte-benefit ranking shows the mirror-image trade-off: it starts near-perfect under theta_0 alone (0.9994) and degrades progressively and smoothly as more cluster10-specific fine-tuning is blended in, collapsing to 0.0058 (strongly backwards) at beta=1.0.** Plausible mechanism, not directly confirmed here: the shared-hidden-layer leaked-size-sensitivity effect already documented in Finding 26/33 (theta_0's byte-benefit head partly rides on size-sensitivity learned for hit-benefit on cluster3, where size is informative) would be exactly what fine-tuning toward cluster10 (near-zero size variance, Finding 4) erodes first, since cluster10's own training signal has nothing to reinforce that borrowed sensitivity with.

**Together, this is a genuine, mechanistically-explicable OBJECTIVE TRADE-OFF under single-cluster fine-tuning -- directly relevant to RQ2, not just RQ3 -- and is the clean, reportable result from this entire experiment.** Report it as: fine-tuning toward a new cluster can repair one objective's ranking quickly while actively destroying another's, not as a a simple "more retraining is better" or "worse" story.

**The live-replay side of the experiment is still not usable, even after Finding 53's adaptive-recalibration fix.** `accepted_decision_rate` stays in the 0.73-1.0 range across the ENTIRE beta sweep and every preference/write_weight combination -- never close to `target_admit_rate`'s ~50.0% target, and `hit_rate`/`byte_hit_rate` stay clustered near cluster10's already-documented degenerate ~0.50 baseline (Finding 45) throughout, dipping only mildly (to ~0.42) around beta=0.6-0.7 before recovering. The adaptive mechanism (Finding 53) fixed the *admit-everything-at-one-specific-beta* collapse (Finding 52) but not a *persistent* over-admission across the whole sweep. Plausible mechanism, not confirmed: `LearnedAdmissionPolicy`'s rolling recalibration window (`_recent_utilities`, Finding 20.4/22.1's mechanism) is updated continuously across the ENTIRE replay including the ~400k-request warmup phase, using `FeatureTracker` state (e.g. `historical_frequency`) that accumulates monotonically and never resets over one long contiguous single-pass replay -- if the utility distribution has a sustained secular trend rather than being stationary, a window calibrated on the *recent past* will systematically lag a *still-rising* present, producing persistent over-admission rather than self-correcting. This would be a different, more fundamental failure mode than Finding 52's single-beta collapse, and is not fixed by recalibrating faster or recalibrating per-beta -- it would need either a non-cumulative feature set or a target that accounts for drift, neither attempted here.

**This is the final run of this experiment for the course report (user's own framing).** Recommended write-up: report the AUC-based objective trade-off (hits fixed quickly, bytes degraded progressively) as the experiment's headline, reportable result. Report the live-replay hit_rate/byte_hit_rate curve as inconclusive -- confounded by a calibration-drift problem that survived two separate fixes within the available time -- rather than reading anything into its shape as a retraining-amount signal. This is itself a legitimate negative methodological finding (adaptive recalibration, the standard fix for offline/live distribution mismatch elsewhere in this project, is not sufficient when the live distribution itself drifts over a single long replay), not a failure to report around.

## Open questions / next steps

- **Raised during presentation planning: how much retraining is
  needed to recover useful performance on a new cluster, and does a small
  amount (e.g. fine-tuning on a limited sample of the new workload) do
  meaningfully better than the zero-retraining numbers in Finding 42/45?**
  **Design finalized in Finding 50 (weight-space blending, `scripts/blend_weights_mlp.py`); not yet run.** Every RQ3 result to date is
  either zero-shot (single-cluster training) or pooled-before-deployment
  (pooled training), never "retrain a little after seeing some of the new
  cluster." Flagged explicitly as future work for the report; if time
  allows before the final presentation, worth a small feasibility
  experiment (e.g. fine-tune the frozen cluster3 model on a small labeled
  sample of cluster10 or cluster45 and compare against the zero-shot and
  pooled numbers already in hand) rather than asserting an answer without
  running it.
- ~~Switch-collapse (Finding 20.4)~~ -- **RESOLVED as a side effect of
  fixing the cluster10 validation leak (Finding 24)**; the retrained model
  no longer collapses even with the original fixed-threshold calibration,
  or with no calibration at all. The `--adaptive` mechanism (Finding 23)
  works but was not the operative fix; keep it as a tested fallback, not
  required reading for the main report claim.
- ~~Trace what the model is actually keying on to get cluster10's
  hit-benefit AUC right (Finding 16)~~ -- **RESOLVED (Finding 24):** the
  old 0.97 AUC was an artifact of the leak-induced undertrained model. The
  retrained model gets cluster10 hit-benefit AUC=0.056 (strongly
  anti-correlated), consistent with naively applying cluster3's weak
  positive frequency relationship to a cluster where it is strongly
  negative -- no special mechanism, just a bad model.
- **New (Finding 24): byte-proxy now hurts cluster10 instead of helping
  it**, since the model's own byte-benefit head improved past the proxy's
  quality there. Needs an explicit decision before the report: drop the
  proxy as a blanket default and instead pick proxy-vs-own-head per cluster
  by whichever has the better AUC, or disclose the reversal plainly. Not
  yet decided.
- **New, report-ready limitation (Finding 21.C): per-cluster horizon
  mismatch is not just a cluster10 quirk.** cluster45 has the same 0.0%
  within-horizon rate as cluster10; only cluster3 (the training cluster)
  is well-matched at `horizon=500`. State this plainly in the final
  report's limitations -- the real-data RQ1/RQ3 generalization numbers
  are measured on labels whose intended semantics only hold for the
  cluster the horizon was tuned against.
- cluster3's completeness-label off-by-one (Finding 14) is believed
  harmless but unconfirmed -- would need the raw trace's total record
  count (not stored in the label CSV) to fully verify. Low priority given
  the ~1-request scale.
- Run the label-sparsity diagnostic (feedback item 3) on real labels before
  trusting any RMSE/correlation numbers from them -- Finding 15's in-sample
  AUC result (~0.55 on cluster3) is itself evidence this still needs doing.
- The objective-switch experiment (Finding 15) used cluster3, the model's
  own training cluster -- repeating it on cluster10/cluster45 would test
  whether switching still works when the predictor is also generalizing,
  not just when it's in-sample. Not yet run.
- Trace what the model is actually keying on to get cluster10's
  hit-benefit AUC right (Finding 16) given frequency's sign flips between
  clusters -- e.g. per-feature ablation or weight inspection. Not started;
  flagged as an open mechanism, not a resolved one.
- Pool multiple training clusters for a genuine RQ1/RQ3 generalization
  claim (currently one training cluster only) -- explicitly deferred by
  the user to later in the week, lowest priority among open items.
- **Bound `extract_features()`'s history scan to a fixed recent window
  (Finding 10, quantified in Finding 19) -- not yet implemented, named as
  remaining work in today's report.** Concretely: `historical_frequency`,
  `decayed_frequency`, `mean_interarrival`, and the eviction-victim
  calculation (`eviction_victim_bytes`/`eviction_victim_frequency`) in
  `src/cache_research/core.py` currently scan the *entire* `history`
  argument every call; only `recent_frequency` is already bounded
  (`history[-recent_window:]`). Applying the same bounding (e.g. cap at
  the last 10,000 requests) to the other four would hold per-call cost
  flat at ~6.3ms regardless of cache age, per Finding 19's measured
  curve, instead of growing unboundedly (358ms at history=500,000).
  Needs a decision on window size and whether/how it changes label
  semantics before touching code (a bounded historical_frequency is a
  different quantity than an unbounded one, not just a faster version of
  the same one) -- flag this explicitly before implementing, don't
  silently redefine the feature.

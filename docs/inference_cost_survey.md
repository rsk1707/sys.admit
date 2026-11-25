# Inference Cost and Deployment Literature Survey

Compiled while preparing the "inference costs and realistic deployment/
live-training feasibility" section of the progress report, in response to
checkpoint feedback about deployability. Covers the papers cited in our
own proposal's related work plus 16 additional systems papers read in
class, filtered specifically for: how each system handles inference cost,
whether/how it retrains online or periodically, and how it justifies the
ML overhead for production deployment -- not their core algorithmic
contributions.

**Research method and confidence caveats, stated up front:** this survey
was compiled by four parallel research passes, each using web search
(and, where available, direct PDF fetch) rather than reading every paper
in full from a primary PDF. Several entries are flagged below as sourced
from secondary summaries, third-party papers citing the original, or
WebSearch snippets rather than the primary paper's own evaluation
section -- those flags are preserved here deliberately rather than
smoothed over, so a future, deeper pass knows exactly which numbers still
need direct verification against the primary source before being quoted
with full confidence in a final report or paper.

Kept deliberately detailed (full per-paper tables, not just the
synthesis) so this can be revisited after the immediate report deadline
and mined further -- see "Open questions for a deeper pass" at the end.

## Cluster 1: OS/kernel learned systems

Source: one research pass, WebSearch snippets/abstracts only (no direct
PDF fetch available in that pass) -- treat all entries here as
secondary-sourced unless noted otherwise.

| Paper | Model/mechanism size & where inference runs | Measured inference latency/overhead | Online/periodic retraining? | Deployment-cost justification | Transferable idea |
|---|---|---|---|---|---|
| **LLAMA** (ASPLOS'20, Maas et al., Google) | Small NN predicting per-allocation-site lifetime class from symbolized calling context; runs inline in the allocator, in production servers | Secondary source only: up to 12.5% app slowdown (image server) if invoked per-allocation unmitigated -- not confirmed from primary text | Model trained offline from sampled allocation data across prior runs/versions; no evidence of online/in-production retraining found | Predictions are **cached** (thread-local hashmap keyed on return address/stack height/object size) and only periodically re-evaluated -- inference is amortized across many allocations rather than paid per-allocation | **Cache the prediction, not just compute it** -- if feature extraction is the bottleneck (our `extract_features()` issue), memoize per-object/context and only recompute on a trigger, not every request |
| **Learning to Walk / LVM** (MICRO'25, Zhao et al., CMU) | Learned index replacing hash functions in a hashed page table; implemented in hardware (page-walk logic), "simple fixed-point arithmetic," small memory footprint | 44% average reduction in address-translation overhead vs. radix page tables; 1.5x less page-walk-cache area needed | Not reported in available abstract/snippets -- could not locate training/update-frequency details | Framed as a hardware-efficiency win (less cache area, lower overhead) rather than an ML-cost tradeoff -- justification is that the learned index is cheap enough to replace conventional hashing outright | Not directly transferable (hardware-level, fixed-point index) -- mainly useful as a "learned index can be near-free if kept simple enough" reference point |
| **ML Load Balancing in Linux kernel** (APSys'20, Chen/Banerjee/Kalbarczyk/Iyer) | Small MLP imitating CFS load balancer; inference runs in-kernel | Load-balancing procedure latency ~13% higher than stock kernel (16.4us vs. 14.5us); 5-min avg CPU load 1.773 vs. 1.758 stock | **Offline training in user space, online inference only in-kernel** -- training happens outside the kernel using eBPF/kprobes-collected data; no evidence of continuous/online retraining loop found | Justifies the ~13% per-decision latency overhead as acceptable because load-balancing decisions are infrequent relative to overall kernel work, and the model closely imitates existing behavior (low risk of regression) | **Train offline, deploy a frozen small model, collect data via lightweight tracing (eBPF-style)** -- matches our own frozen-decision-layer approach; also a concrete few-us-scale overhead number to cite as a "learned admission-style decision is cheap" precedent |
| **LAKE** (ASPLOS'23, Fingler et al.) | ML models (e.g., I/O latency predictor) run in-kernel with GPU acceleration exposed via API remoting | Inference time reduced "up to 96%" (one source) / "up to 95%" (another) via acceleration; load-balancing inference speedup up to 3.1x | Not reported -- could not locate retraining/drift-handling details in available sources | Justifies ML overhead by building infrastructure (GPU access from kernel space, contention management) specifically to make inference cheap enough to be kernel-viable, rather than arguing the unaccelerated cost is acceptable | **If inference cost is the blocker, invest in infrastructure (batching/acceleration) rather than shrinking the model** -- relevant if our bottleneck analysis ever shifts from feature-extraction cost to model inference cost itself |
| **Velosiraptor** (ASPLOS'25, Achermann et al.) | **Not an ML system** -- SMT/solver-based code synthesis (Z3) for OS memory-translation code, not a neural network | Synthesis time (not inference): ms to a few seconds per spec, described as negligible relative to kernel build time | N/A -- no model, no retraining concept applies | N/A | Not transferable to an inference-cost argument; out of scope for this section, kept here only so it isn't re-investigated later under the mistaken assumption it's an ML paper |
| **Wayfinder** (EuroSys'26, Jung et al.) | Neural-network-based **search algorithm** driving OS specialization (an offline configuration-search tool), optionally reusing a model pre-trained on one application to speed up specializing a related one | Not reported -- no inference-latency number found; results reported are end-application gains (up to 24% perf, 8.5% memory reduction), not NN inference cost | The NN is used to *search* during an offline specialization phase, not as an online/production inference path; "reuse a pre-trained model to accelerate specialization of related applications" is the closest thing to amortizing training cost across deployments | Justification is about search efficiency (reaching good configs faster than random/Bayesian search) during a one-time specialization step, not an ongoing inference-cost tradeoff | **Transfer a model across related workloads to amortize a one-time cost** -- loosely analogous to our own cross-cluster question, though their "transfer" is at specialization-time, not live-serving-time |

**Cluster synthesis:** none of these six describe a continuous/online
retraining loop during production serving. The consistent pattern is
*train (or search) offline, deploy a frozen or rarely-updated artifact,
make the inference path cheap* via one of two levers: (1) caching/
amortizing predictions so the model runs far less often than the decision
rate (LLAMA; the kernel load-balancer's infrequent-decision framing), or
(2) accelerating inference directly (LAKE's GPU remoting). Overhead is
justified with small, concrete numbers (single-digit-us or single-digit-
percent latency deltas), not abstract argument. Velosiraptor and Wayfinder
use "learned"/search components for offline code generation or
configuration search, not runtime inference -- don't cite them as
runtime-inference precedents.

## Cluster 2: Storage/caching learned systems

Source: one research pass, WebSearch snippets only (no direct PDF/network
fetch available in that pass) -- treat all entries here as
secondary-sourced unless noted otherwise. This cluster is the most
directly relevant to our own system.

| Paper | Model/mechanism size & where inference runs | Measured inference latency/overhead | Online or periodic retraining? | Deployment-cost justification | Transferable idea |
|---|---|---|---|---|---|
| **LinnOS** (OSDI'20) | 3-layer light NN, quantized weights, inline per-I/O, in-OS | 4-6 us/I/O (reducible to 4 us using one extra CPU core, +1.4% CPU); a larger variant for +1-2% accuracy cost ~1670 us and was rejected as too slow | Not reported in search results | Overhead framed as negligible next to SSD access latency (though a later survey warns this erodes as SSDs get faster) | Explicitly reject a more-accurate-but-slower model variant when overhead crosses a latency budget |
| **KML / "Improving Storage Systems Using ML"** (ACM ToS 2023) | In-kernel ML framework, <4KB dynamic kernel memory | <0.2% CPU overhead | Not reported | Overhead quantified in kernel-resource terms (memory + CPU%) directly, not just wall-clock | Report memory footprint and CPU% overhead, not just latency, for an in-OS deployment |
| **HALP** (NSDI'23) | Lightweight 2-layer MLP reward model + heuristic candidate-narrowing, in YouTube CDN eviction path | 1.8% CPU overhead (vs. ~19% for a prior learned approach needing 64 predictions/eviction) | **Online**: continuously trained via pairwise preference feedback collected during live eviction decisions; exact retraining cadence not found in available sources | Justified via a direct before/after comparison against a prior, costlier learned baseline (19%->1.8%), not an absolute threshold | Comparing CPU overhead against a prior learned baseline, not just an absolute number, to justify deployability |
| **LAH / S4-FIFO** (OSDI'26) | GBT, 20 trees/depth 9, control-path only (not per-request) | <2ms per call, invoked rarely/asynchronously | **Offline only** -- pretrained once on 4,140 traces as a zero-shot "foundation model"; no per-deployment retraining described | Overhead justified structurally: inference is off the request hot path entirely, so request latency is unaffected regardless of model cost | Move inference off the per-request hot path onto an async control path when possible |
| **Baleen** (FAST'24) | GBDT, 4 inferences per cache miss (admission + ML-Range start/end + ML-When) | ~30 us/inference | Training cost reported (~25s for an example run) but no online-retraining description found | Justified via direct comparison: disk I/O latency (10-70ms) dwarfs ML inference (30us) by ~1000x, so ML cost is "in the noise" | A relative-overhead argument: express inference cost as a fraction of the dominant systems cost it's trying to avoid |
| **CacheSack** (ATC'22) | Knapsack solver + per-category cache-benefit model, ~127 knapsack problems solved in production | Not reported (no per-request inference-latency figure found) | **Online, aggressive**: model reset and retrained every 5 minutes on that window's lookups | Staged rollout: ran as a shadow experiment for months before full production deployment; reports zero rollbacks since | 5-minute online retraining cadence as a concrete reference point for "how fast is fast enough" |

**Cluster synthesis:** the dominant pattern is justifying ML overhead
*relatively*, not absolutely -- Baleen (30us vs. 10-70ms disk I/O) and
HALP (1.8% vs. a prior approach's 19%) both frame their cost against a
concrete baseline rather than an arbitrary threshold. A second pattern:
move inference off the hot path when the decision doesn't need to be
per-request (LAH's async control-path GBT, <2ms, invoked rarely) --
directly applicable to our `extract_features()` bottleneck. Retraining
cadence varies by two orders of magnitude depending on how fast the
underlying workload drifts: LAH trains once offline as a transferable
foundation model; HALP trains continuously online; CacheSack retrains
every 5 minutes. None report model size in parameter counts the way our
770-parameter MLP does, making direct comparison hard, but all are
"light"/few-KB models, consistent with our own model-size finding.

## Cluster 3: Learned data structures / query optimization / streaming

Source: one research pass, WebSearch only (no direct PDF fetch available
in that pass) -- treat all entries here as secondary-sourced unless noted
otherwise.

| Paper | Model/mechanism size & where inference runs | Measured inference latency/overhead | Online or periodic retraining? | Deployment-cost justification | Transferable idea |
|---|---|---|---|---|---|
| **Learned Index Structures** (Kraska et al., SIGMOD 2018) | Recursive Model Index (RMI), small NN stages; inline, replaces B-Tree lookup, CPU (GPU/TPU suggested for larger models) | **Not confirmed from the primary paper** -- secondary sources disagree (some claim ~70% faster than B-Tree, one claims 3x; an independent SOSD benchmark reports nanoseconds/lookup for RMI generally) | Not online. One secondary source: handles inserts via a separate delta-index merged in batches with the main index periodically (background rebuild), not continuous retraining. **Not confirmed from the primary paper.** | Argues the model exploits learnable structure in real data distributions, trading a small amount of per-lookup compute for large memory savings (order-of-magnitude smaller than B-Tree) | A small model can beat a classical structure specifically when the data/workload has learnable regularity -- matches our own cluster-specific regularity story (Finding 16: object_size correlates with byte-benefit, just not uniformly across clusters) |
| **Bao** (Marcus et al., SIGMOD 2021) | Tree convolutional NN (TCNN) + Thompson sampling over a small set of coarse-grained plan "hints"; runs alongside the existing query optimizer, not replacing it | **Not confirmed from Bao's own paper.** One third-party VLDB paper (a different system, LIO) reports Bao's inference ~0.01s and training ~14s -- explicitly a secondary measurement, not Bao's own number | Not a fixed retraining schedule -- continuous/online: selects a hint, executes, observes a reward, refines over time (contextual-bandit-style). Paper reaches competitive performance in ~1 hour of training vs. days for prior deep learned optimizers. Can be configured to train only when system load is low | Explicitly built to be practical: narrows the action space (hints, not full plans) specifically to keep training/inference cheap enough for production, and defers training to low-load periods | "Narrow the decision space, keep the existing system as fallback, train opportunistically when idle" is directly transferable: our decision layer is already a thin wrapper on a frozen model -- Bao suggests retraining (if ever needed) could be scheduled for low-traffic windows rather than continuously |
| **Learning in situ / Fugu** (Yan et al., NSDI 2020) | Deep NN throughput predictor inside an MPC (model predictive control) loop; inline, per-chunk decision, deployed live on Puffer (real users) | Not found in search results -- not confirmed | **Periodic, not online-continuous**: retrained on a recurring cadence from live deployment data. Sources disagree on the exact window -- one preprint says daily retraining from the prior week's experience; a later paper says daily retraining using ~1M samples drawn from the past 2 weeks (~130k from the latest day, declining weight for older days). Flagging this discrepancy rather than picking one | Central finding of the paper itself is a caution, not a justification: despite simulator gains, the deployed learned scheme (Fugu) only modestly beat a classical MPC baseline and other learned baselines (e.g., Pensieve) in the wild -- used as evidence that in-situ (real deployment) retraining matters more than simulator-only training | Directly relevant caution for us: results measured in a controlled/offline replay (our counterfactual labels) may not hold up once deployed, and the fix is periodic retraining from live data, not a one-time offline fit -- supports recommending a periodic (e.g., daily/weekly) retrain cadence rather than claiming the frozen model is permanently sufficient |
| **Mutant** (Pappone et al., NSDI 2025) | Online RL agent for congestion control, learns from existing kernel CCAs (Cubic, Hybla, Vegas) | **Not found / could not confirm** -- no inference-latency, per-packet, or CPU-cost numbers surfaced in search results | **Online by design** -- continuously tracks and adapts toward whichever existing protocol performs best under current conditions (title itself says "online reinforcement learning"), not a periodic batch retrain | Not confirmed from search results what overhead argument they make; only that it improves on delay/throughput vs. prior learned schemes while preserving fairness | Weakest source of the four for our purposes given missing cost data -- useful mainly as an example of a "continuously-online" design point (contrast with Fugu's periodic retraining and Bao's load-gated training), illustrating a spectrum of retraining cadences worth naming explicitly rather than picking one without justification |

**Cluster synthesis:** none of the four papers' own evaluation sections
yielded clean, directly-quotable inference-latency numbers through search
alone (Bao's 0.01s/14s figure is third-party, not Bao's own). What is
solid: these systems span a real spectrum of retraining cadences --
Fugu retrains periodically (daily, from a rolling live-data window)
specifically because its own paper shows simulator-trained models don't
transfer well to live deployment; Bao trains continuously but gates it to
low-load periods to control cost; Mutant is continuously online by
design. The defensible move for our report is to present this spectrum
(continuous / load-gated / periodic) rather than claim one is "correct,"
and to use Fugu's finding -- real deployment can erode simulator/offline
gains -- as direct support for recommending periodic retraining over a
one-time frozen model, which also ties to our own `extract_features()`
cost bottleneck as the real constraint on how frequently retraining is
feasible.

## Cluster 4: Resource-control systems + our own proposal's cited papers

Source: one research pass with some direct PDF fetch attempted; PDF text
extraction failed for AdaptSize entirely, for RL-Cache's training section,
and for Darwin entirely (compressed/image-layer PDFs with no extractable
text layer, and ACM DL blocked the fetch) -- those cells are marked
accordingly rather than guessed.

| Paper | Model/mechanism size & where inference runs | Measured inference latency/overhead | Online/periodic retraining | Deployment-cost justification | Transferable idea |
|---|---|---|---|---|---|
| **Cilantro** (OSDI'23) | One performance-learner instance per app; tree-based binning estimator (multi-tenant), kernel ridge w/ Matern kernel (microservices), ARMA(1,1) for load. Param count/memory: not reported | get-alloc call: 2.88+/-0.32s and 2.12+/-0.02s (two settings), 0.0081+/-0.0016s (third). Per-update cost ~0.041+/-0.005 (units unconfirmed, summary-only) | Periodic polling of a data logger; allocation rounds every 2 min in experiments. Not stated whether per-sample or batched | Calls itself "fairly light-weight" vs. 5-15s pod-reallocation baseline; 2-min round justified as long enough for pods to reach steady state | Decoupling -- "learned once, applied to multiple allocation objectives" -- is the same core idea as our shared predictor + swappable decision layer |
| **Autothrottle** (NSDI'24) | "Tower": contextual bandit, Vowpal Wabbit + 3-hidden-unit NN. Context = recent RPS, picks 1 of 81 throttle-target pairs. Size beyond 3 units: not reported | Training+prediction "less than one second" per round (summary-only, unverified). No per-decision latency/CPU/memory reported | Online, fully continuous: retrains every minute on 10,000 resampled recent points | Bi-level split (slow learned layer, fast heuristic layer) avoids distributed-tracing overhead; contrasts baseline Sinan's 14+ hr train / ~6 hr data collection as the thing it avoids | The bi-level split itself: slow/cheap learned layer sets coarse targets infrequently, fast heuristic layer handles every request -- directly applicable to decoupling our predictor's cadence from the decision layer's |
| **AdaptSize** (NSDI'17, heuristic not ML) | Markov-chain model over a linearized (not exponential) state space; re-solves for one scalar threshold `c` | **Not located** (PDF had no extractable text layer). Per-request step is just a size-conditioned admission probability P(c,size) | Periodic re-solve (interval not located); per-request decision has no training involved at all | Per-request path is a single probability lookup, explicitly designed to be lock-free/cheap for a real Varnish-based Akamai deployment | The point of contrast: near-zero per-request cost is achievable by keeping the *expensive* part (the solve) off the hot path entirely and infrequent -- useful framing for arguing our decision layer (forward pass) vs. retraining split |
| **TinyLFU** (heuristic not ML) | Count-Min-Sketch-style structure; ~1.22 bits/item average (workload-dependent), 3 bits/counter at W/C=8 | Not reported numerically; per-request op is k hash reads + increments + a min-read, no CPU/latency benchmark found | Periodic "reset" every W insertions (halves all counters) -- paper calls it "an expensive infrequent operation" with "amortized constant" cost. No retraining (not learned) | Argued purely via memory savings (~89% less than a strawman) and Caffeine production integration, not latency numbers | Same amortized-reset pattern is a reasonable model for bounding our model's retrain cadence -- expensive occasionally, amortized cheap |
| **RL-Cache** (NetAI'19) | Not reported (model architecture/size not extracted) | **16us/request (CPU), 4us/request (GPU)**, batched at 4,096 requests -- the one hard, precise number found across all papers surveyed | Not located (training-section PDF unreadable); one companion abstract claims a model trained in one location can run on traces from the same or different traffic classes, implying no required online retraining | Implied via the batching + low per-request us figures; no explicit written justification found | Batch-then-infer (4,096 requests per batch) is directly usable for us -- our bottleneck is `extract_features()` per-request, and GPU/batched inference at this scale is a concrete data point for "inference itself is cheap at scale" |
| **Darwin** (SIGCOMM'23) | Three-stage: traffic-feature collection -> unsupervised clustering (workload classification) -> neural bandit (policy selection). All sizes: not located -- PDF unreadable across 3 mirrors, ACM DL blocked (403) | **Not located.** Authors' own claim (abstract/project-page level only): "negligible overhead," "high throughput" | Not located -- clustering/re-classification cadence unknown | Not located beyond the unverified "negligible overhead" claim | Conceptually: classify-the-workload-first, then-select-a-policy is a different flavor of our "separate consequence prediction from objective choice" -- worth a contrastive sentence, but no numbers to cite |

**Cluster synthesis:** pure heuristics (TinyLFU, AdaptSize) hit
near-zero per-request cost by keeping any model-like computation (sketch
resets, threshold re-solves) rare and off the hot path -- a useful
contrast for arguing ML overhead must be justified, not assumed. The
learned systems split cleanly into two patterns: (1) infrequent, cheap
online updates on a tiny model (Autothrottle: 3-unit NN retrained every
minute, sub-second), and (2) batched, amortized inference at production
scale (RL-Cache: 16us/4us per request at batch=4096 -- the only concrete
inference-latency figure found in this cluster). None of the six papers
gave a clean "training cost vs. accuracy" table comparable to what we
could build from our own 93-104s CPU retrain. Darwin's and AdaptSize's
specific numbers could not be extracted (PDF text layers were unreadable,
ACM DL blocked); those gaps are real, not just unlucky formatting, and
would need a manually-supplied PDF or pasted text to close.

## Cross-cutting patterns (all four clusters)

1. **Overhead is justified relatively, never in isolation.** Baleen
   (30us vs. 10-70ms disk I/O, ~1000x), HALP (1.8% vs. a prior approach's
   19%), Autothrottle (sub-second vs. Sinan's 14+ hours). No paper argues
   "our model is small" as a standalone claim.
2. **Decouple decision cadence from request cadence; keep the expensive
   part off the hot path.** LAH's async control-path GBT; Autothrottle's
   bi-level split; LLAMA's cached/amortized predictions; Bao's load-gated
   training.
3. **Retraining cadence spans minutes to never**, and is a deliberate
   design choice set by drift speed and retraining cost, not a universal
   constant: CacheSack (5 min), Autothrottle (1 min), HALP (continuous),
   Fugu (daily), LAH (once, ever, as a foundation model).
4. **The single most directly comparable number**: RL-Cache's
   16us/4us-per-request at batch=4096 -- the only other learned
   cache-admission system in this survey with a hard inference-latency
   figure.
5. **Staged/shadow rollout as a separate risk-mitigation practice**,
   independent of cost: CacheSack ran as a shadow experiment for months
   before full production deployment.

## How this should inform our project (not yet executed -- see
`scripts/measure_inference_cost.py` for the measurement side)

- Frame our own measured numbers (once `scripts/measure_inference_cost.py`
  is run) relationally against RL-Cache's 16us/4us and Baleen's 30us,
  not as standalone figures.
- State explicitly, as a genuine limitation rather than gloss over it:
  retraining the model itself is cheap once labels exist (~93-104s CPU),
  but **none of these papers have an equivalent of our counterfactual
  label-generation step** (replaying `horizon=500` future requests per
  candidate decision) -- that cost is specific to our methodology and
  isn't solved by anything surveyed here.
- Propose bounding `extract_features()`'s full-history scan to a recent
  window (LAH/LLAMA's "move cost off the hot path" pattern, applied to
  our own already-known Finding 10 bottleneck) as a concrete, literature-
  grounded fix direction, not executed yet.
- Name a staged/shadow-rollout plan (CacheSack's pattern) in "remaining
  work" rather than implying the model would go directly to production.

## Open questions for a deeper pass (after the report deadline)

- Every number flagged "secondary-sourced" or "could not locate" above
  should be re-verified against the primary PDF directly (several papers
  -- AdaptSize, Darwin, RL-Cache's training section -- had unreadable PDF
  text layers in this pass; a manually-supplied PDF or pasted excerpt
  would resolve this faster than further web search).
- Fugu's retraining-window discrepancy (daily-from-prior-week vs.
  ~1M-samples-from-past-2-weeks) should be resolved by reading the
  primary paper directly rather than left as a flagged disagreement.
- The Bao 0.01s/14s figure is third-party (from a different paper, LIO);
  if we want to cite Bao's own inference/training cost, we need its
  primary evaluation section, not the secondary citation used here.
- Darwin's architecture and overhead claims are almost entirely
  unverified in this pass (PDF blocked across all sources tried) --
  worth a dedicated attempt later given Darwin is our closest conceptual
  relative (per CLAUDE.md's related-work positioning).
- Worth asking, once `measure_inference_cost.py`'s results are in: does
  our `extract_features()` scaling curve resemble any of these systems'
  own "why we had to move this off the hot path" story closely enough to
  cite directly, or is our O(n) scan a distinct enough failure mode to
  need its own framing?

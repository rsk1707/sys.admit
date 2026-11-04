# Project Context: Learned Multi-Objective Cache Admission

## 1. Project in one paragraph

This project studies whether a learned cache-admission model can estimate the **multiple consequences of admitting an object**—for example, its expected contribution to future cache hits, bytes served from cache, and cache write volume—and keep those predictions separate from the decision about which objective the system should prioritize. The goal is to test whether one learned predictor can support different admission objectives through a configurable decision layer, without retraining the predictor for every objective. This is a research project, not simply an implementation exercise: we must measure when this decomposition helps, what trade-offs exist among the objectives, and whether the approach generalizes across workloads and cache sizes.

> **The supplied course proposal is the primary statement of scope.** Use this file as working context, and flag any conflict or ambiguity rather than silently changing the project.

## 2. Motivation and problem

A cache policy affects more than whether a request hits the cache. Depending on the system, admission decisions can affect:

- **Object hit ratio (OHR):** the fraction of requests served from cache.
- **Byte hit ratio (BHR)** or, equivalently under consistent definitions, **byte miss ratio (BMR):** the fraction of requested bytes served from cache or fetched from the backend.
- **Cache admission/write cost:** for the initial prototype, this may be approximated by the bytes admitted/written into the cache. This is an application-level write-volume proxy, not automatically a measurement of physical SSD writes, write amplification, or flash wear.

These objectives can conflict. For example, admitting a large object may be worthwhile if it prevents substantial future backend I/O, but wasteful if it is rarely reused. The best decision depends on whether the system values request hits, byte savings, limiting write volume, or a combination.

The project focuses on **admission**, not eviction. Eviction chooses which resident object to remove when space is needed; admission chooses whether a newly requested object should enter the cache at all. Admission can avoid consuming capacity and incurring insertion/write cost in the first place. The two decisions interact, but optimizing eviction alone does not necessarily optimize admission.

## 3. Research questions

**RQ1 — Reusable learned representation:** Can one learned model estimate the multi-dimensional value and cost of an admission decision, allowing the admission policy to support different objectives without retraining the underlying predictor?

**RQ2 — Relationship among objectives:** To what extent are OHR, byte efficiency, and cache write cost independently optimizable, and what trade-offs exist among them? The findings should guide the model and decision-layer design—not merely be a post-hoc correlation analysis.

**RQ3 — Generalization:** Does the learned representation remain useful on held-out workloads, different cache capacities, and objective-preference combinations not encountered during training?

### Working hypothesis

Admission decisions have multiple measurable consequences that need not align perfectly. Predicting those consequences separately may make it possible to change the objective-specific decision logic without retraining the underlying predictor. This is a hypothesis to test, not an assumed result; a simple heuristic or objective-specific model may perform better.

## 4. Proposed approach

The initial concept is to separate **consequence prediction** from **objective-specific decision-making**.

Given features for an incoming object and its recent history/cache context, a model predicts a vector such as

\[
\hat{\mathbf y}=f_\theta(\mathbf x)=
[\widehat{\Delta H},\widehat{\Delta B},\widehat{C}_{write}],
\]

where the entries estimate future hit benefit, byte benefit, and admission/write cost. A separate decision layer uses these predictions with the current objective or constraint to choose **admit** or **reject**. A weighted score is one possible starting point; a constrained decision rule may be more appropriate if the objectives exhibit hard limits or the experiments reveal that a weighted sum is inadequate.

Potential input features include object size, recent frequency/recency, inter-arrival information, and selected cache-state or recent-workload statistics. These are examples, not a finalized feature list.

**Do not assume this is an RL project.** The proposal does not commit to reinforcement learning, a neural architecture, or even a single final optimization formulation. Choose the simplest approach that can credibly answer the research questions. RQ2 should help determine whether a shared model, multi-output model, separate predictors, weighted objective, or constrained optimizer is justified.

### Important methodological question to resolve early

Define the prediction targets carefully. What is the time horizon for “future hits” or “future bytes”? How will the value of admitting versus rejecting an object be estimated from trace replay? Since admission changes cache state and can affect later decisions, explain how labels or estimates are obtained and what approximation they represent. Do not call a quantity a counterfactual improvement unless the evaluation procedure actually estimates the admit-versus-reject difference.

## 5. Data and simulation

### Initial workload source

The proposal names Twitter's anonymized production cache traces, which contain one-week traces from 54 in-memory cache clusters. The intended split is by cluster: train/develop on some clusters and evaluate on entirely held-out clusters. This reduces the risk of reporting generalization that is actually caused by overlap between training and test requests. Cache capacity should also vary during evaluation.

### Simulator

Use **libCacheSim** for trace replay and cache-policy simulation rather than building a cache simulator from scratch. First verify the available policies, supported trace format, simulator interfaces for admission decisions, and whether required per-request metrics can be collected. Run a small trace slice end to end before implementing the full pipeline.

### Data/metric caveat — do not gloss over this

The named Twitter traces are from **in-memory cache clusters**, while one motivation for write cost is flash wear. The traces may support measurement of *simulated bytes admitted/written* but do not automatically reveal SSD device writes or physical write amplification. For the initial study, explicitly define write cost as a measurable application-level proxy (for example, bytes newly admitted). If claims about actual flash endurance or physical SSD writes are central, investigate whether another trace/dataset or a calibrated cost model is needed. Clearly distinguish measured quantities from modeled proxies in reports and presentations.

Synthetic workloads may be used selectively to isolate relationships among objectives, but production traces should remain the main evaluation evidence.

## 6. Objectives and evaluation plan

### Primary metrics

1. OHR / object hit rate.
2. BHR or BMR, with the chosen convention defined consistently.
3. Admission/write volume or the explicitly defined write-cost proxy.
4. Policy overhead: inference latency, CPU time if measurable, memory footprint, and training cost.

### Comparisons

Build a strong, fair set of baselines, subject to what is available or implementable in libCacheSim:

- Simple standard admission behavior and established admission policies such as TinyLFU; consider AdaptSize if supported by the simulator/workload format.
- A cost-aware or constrained baseline, including a CacheSack-inspired approach where an appropriate implementation is feasible.
- Separate objective-specific learned models, trained for each objective, to test whether the proposed shared predictor can approach their performance.
- An ablation that uses the learned predictions but fixes the decision objective, compared with changing only the decision-layer objective.

Darwin is important related work and a conceptual comparison: it uses learning to select/configure caching policies for different objectives. Do not describe the project as the first to consider multiple cache objectives. The intended distinction is to study learning multi-dimensional consequences of an individual admission decision separately from the objective-specific decision.

### Core experiments

- Evaluate each objective separately and in combinations.
- Measure the performance gap between one shared predictor and separately trained objective-specific models.
- Vary the objective preferences/constraints after training and test whether the same predictor remains useful without retraining.
- Hold out entire workloads/clusters and vary cache capacity.
- Characterize objective trade-offs, including a Pareto frontier where meaningful.
- Measure inference and memory overhead; include ablations, failure cases, and cases where simple policies win.

Do not rely only on correlation coefficients between metrics. RQ2 should combine workload-level analysis with policy outcomes: determine whether improving one metric actually harms another under admission-policy changes, and whether these patterns change across workloads or capacities.

## 7. Related-work positioning and novelty

The following works establish nearby parts of the problem:

- **TinyLFU:** lightweight frequency-based heuristic admission.
- **AdaptSize:** adaptive, size-aware admission based on a cache model.
- **RL-Cache:** learned per-object admission using reinforcement learning.
- **CacheSack:** admission optimization that accounts for backend I/O and flash-related costs.
- **Darwin:** learning-based cache management/policy selection across objectives, including hit-rate and write-related goals.
- **Baleen:** flash-cache admission/prefetching that weighs backend benefit against flash write constraints/cost.

The proposal's intended research angle is **not** merely that cache systems have multiple objectives; prior work already establishes that. The proposed distinction is to test whether the *multi-dimensional consequences of an individual admission decision* can be predicted separately and reused by a configurable decision layer, and then measure the accuracy, generalization, overhead, and trade-offs of this decomposition. Treat this as a hypothesis and literature-grounded positioning—not a proven novelty claim. Check newer and closely related work before making strong priority claims.

## 8. Scope and decision principles

- Keep the initial objective set small: OHR, byte efficiency, and a clearly defined admission/write-cost proxy.
- Prefer a working end-to-end simulation and sound baselines over a complicated model.
- Do not implement a custom simulator unless libCacheSim proves insufficient for a required experiment.
- Do not assume a weighted sum is best; use RQ2 and measured outcomes to justify the decision layer.
- Keep the distinction clear between a predictor's per-object estimates and aggregate cache performance over a full trace.
- Treat runtime objective changes as a capability to test, not a result to assume.
- If trace semantics cannot support a metric or counterfactual target, document the limitation and propose alternatives before proceeding.

## 9. Suggested work sequence

1. **Read-in and feasibility:** inspect the proposal, paper references, trace schema, and libCacheSim interfaces; identify metric/target limitations.
2. **Reproducible baseline:** replay a small trace and compute OHR, BHR/BMR, admission bytes, and capacity-related behavior; validate metrics against hand-checkable examples.
3. **Objective analysis:** run strong baseline policies across clusters/capacities and characterize the observed metric relationships and trade-offs.
4. **Define learning targets:** specify how labels/targets for future hits, bytes, and write cost are generated, including horizon and state features.
5. **Prototype:** implement a minimal multi-output predictor plus a separate decision rule; keep a simple baseline available throughout.
6. **Evaluate:** compare against heuristic and objective-specific learned baselines; test held-out clusters, capacities, objective settings, and overhead.
7. **Analyze and report:** run ablations, document failure cases, produce reproducible results and revise the claims to match evidence.

## 10. Expected artifacts

- Reproducible trace preparation and simulation scripts/configurations.
- Baseline results and clearly defined metric calculations.
- Training/evaluation pipeline and saved configurations/checkpoints where applicable.
- Results tables/plots for objective trade-offs, generalization, and overhead.
- README with setup, commands, assumptions, data access instructions, and reproduction steps.
- A final report explaining the research question, design decisions, results, limitations, and negative findings.

## 11. How the coding agent should work with the researcher

Act as a **peer coder, code reviewer, experiment planner, and documentation parser**, not as an autonomous implementation agent by default.

- Help the researcher understand existing code, libCacheSim APIs, papers, trace formats, and experiment outputs.
- Break tasks into small, testable steps and explain the reasoning behind recommended changes.
- Review code the researcher writes; identify bugs, missing edge cases, metric mistakes, performance problems, and reproducibility gaps.
- Suggest designs, pseudocode, tests, and small illustrative snippets when useful, but do not write entire project modules or silently take over implementation unless explicitly asked.
- Before recommending an architecture, connect it to the RQs and available data. Prefer minimal experiments that resolve uncertainty early.
- Never fabricate API behavior, dataset fields, paper findings, or experimental outcomes. Inspect documentation/source or label assumptions explicitly.
- Do not quietly change metric definitions, project scope, targets, or baselines. Explain trade-offs and ask for an explicit decision when a change materially affects the research question.
- Keep a decision log of important assumptions, open questions, commands run, results obtained, and next steps.
- Make experiments reproducible: record trace identifiers/splits, cache capacities, policy settings, seeds when applicable, software versions, and exact metric definitions.
- Treat negative results as useful evidence. Do not tune only to make the proposed method look good; report cases where a simpler policy wins.

## 12. Open questions to resolve before committing to a model

1. What exactly counts as admission/write cost: object bytes admitted, number of insertions, or a modeled weighted cost?
2. What future horizon and replay method define the hit/byte benefit targets?
3. Can the chosen traces and libCacheSim interfaces support the required labels and metrics without excessive complexity?
4. Which baselines can be run directly, and which require implementation or approximation?
5. Does RQ2 suggest weighted objectives, constraints, or another decision formulation?
6. What is the simplest baseline model that can test the central hypothesis before increasing model complexity?

These questions should be answered with small feasibility experiments and documented evidence, not hidden behind premature architectural choices.

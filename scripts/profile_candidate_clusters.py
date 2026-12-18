#!/usr/bin/env python3
"""Profile candidate clusters' churn/size characteristics.

Originally used to find a third workload for the real-data RQ2 comparison
(job 1106127, decision_log.md Finding 48) -- that selection is done
(cluster50/49/53 picked, cluster13/35 excluded). Repurposed here (Finding
58) to close a gap that selection run left: its churn numbers for
cluster49/50/53 were used to screen candidates but never reproduced in
Finding 3's own format (per-chunk NEW-OBJECT RATE, not just cumulative
unique count), so there is no churn characterization for these three
clusters directly comparable to Finding 3's cluster3/cluster10 numbers.
CANDIDATES is trimmed to just those three; cluster45/13/35 already have
documented numbers elsewhere (Finding 2/5, Finding 48) and don't need
re-running.

Reference points already established (docs/decision_log.md, Finding 3):
  cluster3:  11,400 unique objects / 500k requests, decaying churn (starts
             6.4% new/chunk, settles to ~1.3-2.4% new/chunk)
  cluster10: 250,015 unique objects / 500k requests, flat 50.0% new/chunk
             in every single chunk, zero decay (mean object size 22.0
             bytes, near-uniform)

Checks, per candidate, in a single pass over the first WINDOW requests of
its sample100 file (already downloaded -- no new download needed):
  - churn: cumulative unique objects AND per-chunk new-object rate (%) at
    each CHECKPOINT -- the latter is Finding 3's exact metric, added here
    so these three clusters are directly comparable to it rather than
    only to each other.
  - object size: mean and stddev (uniform like cluster10, diverse like
    cluster3, or different again)

Run from the repository root:
    PYTHONPATH=src python scripts/profile_candidate_clusters.py
"""
import os
from pathlib import Path

from cache_research.real_trace import iter_oracle_records

TRACE_ROOT = Path(os.environ.get(
    "TWITTER_TRACE_ROOT",
    "/path/to/twitter_traces/sample100",
))
CANDIDATES = ["cluster49", "cluster50", "cluster53"]
WINDOW = 500_000
CHECKPOINT = 50_000


def profile(path: Path):
    seen = set()
    sizes = {}
    checkpoints = []
    n = 0
    for i, rec in enumerate(iter_oracle_records(path, max_records=WINDOW)):
        seen.add(rec.obj_id)
        sizes[rec.obj_id] = rec.obj_size
        n = i + 1
        if n % CHECKPOINT == 0:
            checkpoints.append((n, len(seen)))
    vals = list(sizes.values())
    mean_size = sum(vals) / len(vals) if vals else float("nan")
    variance = sum((v - mean_size) ** 2 for v in vals) / len(vals) if vals else float("nan")
    return {
        "requests_seen": n,
        "unique_objects": len(seen),
        "mean_size": mean_size,
        "stddev_size": variance ** 0.5,
        "min_size": min(vals) if vals else None,
        "max_size": max(vals) if vals else None,
        "checkpoints": checkpoints,
    }


def main():
    print(f"{'cluster':<12} {'reqs_seen':>10} {'unique_obj':>10} {'mean_size':>10} {'stddev_size':>12} {'min':>6} {'max':>8}")
    results = {}
    for name in CANDIDATES:
        path = TRACE_ROOT / f"{name}.oracleGeneral.sample100.zst"
        if not path.exists():
            print(f"{name}: NOT FOUND at {path}, skipping")
            continue
        info = profile(path)
        results[name] = info
        print(
            f"{name:<12} {info['requests_seen']:>10} {info['unique_objects']:>10} "
            f"{info['mean_size']:>10.1f} {info['stddev_size']:>12.1f} "
            f"{info['min_size']:>6} {info['max_size']:>8}",
            flush=True,
        )

    print("\nChurn trajectories (cumulative unique objects per 50k-request checkpoint):")
    for name, info in results.items():
        trajectory = ", ".join(f"{pos // 1000}k->{cum}" for pos, cum in info["checkpoints"])
        print(f"  {name}: {trajectory}")

    print("\nPer-chunk new-object rate (%), Finding 3's exact metric -- directly")
    print("comparable to cluster3 (6.4% -> ~1.3-2.4%, decaying) and cluster10")
    print("(flat 50.0% in every chunk, no decay):")
    for name, info in results.items():
        prev_cum = 0
        rates = []
        for pos, cum in info["checkpoints"]:
            new_this_chunk = cum - prev_cum
            rates.append(f"{100 * new_this_chunk / CHECKPOINT:.1f}%")
            prev_cum = cum
        print(f"  {name}: {', '.join(rates)}")

    print(
        "\nReference: cluster3 ends at 11,400 unique/500k (decaying churn, "
        "size mean=111.2 stddev=250.2). cluster10 ends at 250,015 unique/500k "
        "(flat 50% churn, size mean=22.0 stddev~0). Pick a candidate above that "
        "is either clearly intermediate on unique_objects, or has a visibly "
        "different churn shape / size profile from both."
    )


if __name__ == "__main__":
    main()

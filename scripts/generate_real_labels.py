#!/usr/bin/env python3
"""Generate real-trace counterfactual labels, with resume support.

Streams rows to disk incrementally (a walltime cutoff leaves usable partial
data, same as before) and, if the output CSV already exists from a prior
run, resumes from where it left off instead of restarting at position 0:
a fast plain replay (step() only, no counterfactual labeling) rebuilds
cache and policy state up to the resume point, then real labeling
continues and appends to the existing file.

If the prior run was killed mid-row (walltime enforcement, not a clean
exit), any trailing truncated/malformed row is dropped and the file
repaired before resuming, so appends stay on a clean CSV.

Run from the repository root:
    PYTHONPATH=src python scripts/generate_real_labels.py \
        --trace /path/to/clusterN.oracleGeneral.sample100.zst \
        --capacity 12673 \
        --horizon 500 \
        --max-records 500000 \
        --output results/real_trace/clusterN_horizon500.csv

Re-running the exact same command after a walltime cutoff continues
automatically -- that's the whole point of this script over the earlier
one-off per-cluster versions.
"""
import argparse
import csv
import time
from pathlib import Path

from cache_research.core import (
    Request,
    LRUCache,
    Metrics,
    FrequencyThreshold,
    FeatureTracker,
    counterfactual,
    step,
)
from cache_research.real_trace import iter_requests


def find_resume_position(output_path: Path) -> int:
    """Return the trace_position to resume from (0 if no prior output).

    Repairs the file in place if a prior run was killed mid-row, dropping
    any trailing truncated/malformed row so the next append stays clean.
    """
    if not output_path.exists():
        return 0

    with open(output_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            return 0  # empty file, nothing to resume from

        valid_rows = []
        dropped = 0
        for row in reader:
            try:
                int(row["trace_position"])
            except (KeyError, ValueError, TypeError):
                dropped += 1
                continue
            valid_rows.append(row)

    if dropped:
        print(
            f"Dropping {dropped} truncated/malformed row(s) from a prior "
            f"interrupted run before resuming",
            flush=True,
        )
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid_rows)

    if not valid_rows:
        return 0
    return int(valid_rows[-1]["trace_position"]) + 1


def rebuild_state(trace, upto_position, cache_capacity, policy):
    """Fast replay (no labeling) to rebuild cache/policy/feature state.

    This is cheap relative to labeling: no counterfactual replay, no
    cache/policy cloning, just the plain O(1)-per-step admission path.
    """
    cache = LRUCache(cache_capacity)
    metrics = Metrics()
    tracker = FeatureTracker()
    for request in trace[:upto_position]:
        step(cache, request, metrics, policy)
        tracker.observe(request)
    return cache, tracker


def generate(trace, cache_capacity, horizon, output_path, progress_every, resume_from):
    policy = FrequencyThreshold(3)

    if resume_from > 0:
        print(f"Resuming from trace position {resume_from}", flush=True)
        t0 = time.time()
        cache, tracker = rebuild_state(trace, resume_from, cache_capacity, policy)
        print(f"  state rebuilt in {time.time() - t0:.1f}s", flush=True)
        mode, write_header = "a", False
    else:
        cache = LRUCache(cache_capacity)
        tracker = FeatureTracker()
        mode, write_header = "w", True

    main_metrics = Metrics()
    n_rows = 0
    writer = None
    t_start = time.time()

    with open(output_path, mode, newline="") as file:
        for j in range(resume_from, len(trace)):
            request = trace[j]
            has_full_horizon = j + horizon < len(trace)
            if has_full_horizon and not cache.contains(request.key):
                future = trace[j + 1:j + 1 + horizon]
                cf = counterfactual(
                    cache, request, future,
                    continuation=policy, history=trace[:j],
                    tracker=tracker,
                )
                row = {
                    "trace_position": j,
                    "object_id": request.key,
                    **cf.features.as_dict(),
                    "net_hit_benefit": cf.net_hit_benefit,
                    "net_byte_hit_benefit": cf.net_byte_hit_benefit,
                }
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    if write_header:
                        writer.writeheader()
                writer.writerow(row)
                n_rows += 1
                if n_rows % progress_every == 0:
                    file.flush()
                    elapsed = time.time() - t_start
                    rate = elapsed / n_rows * 1000
                    print(
                        f"    {n_rows} examples this run, trace position "
                        f"{j}/{len(trace)}, {elapsed:.1f}s elapsed, "
                        f"{rate:.2f} ms/example",
                        flush=True,
                    )
            step(cache, request, main_metrics, policy)
            tracker.observe(request)
        file.flush()

    return n_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--max-records", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    resume_from = find_resume_position(output_path)

    t0 = time.time()
    trace = [
        Request(key=str(oid), size=size)
        for oid, size in iter_requests(args.trace, max_records=args.max_records)
    ]
    print(f"Loaded {len(trace)} requests in {time.time() - t0:.1f}s", flush=True)

    if resume_from >= len(trace):
        print(
            f"Already complete: resume position {resume_from} >= "
            f"trace length {len(trace)}. Nothing to do.",
            flush=True,
        )
        return

    t0 = time.time()
    n_rows = generate(
        trace, args.capacity, args.horizon, output_path,
        args.progress_every, resume_from,
    )
    elapsed = time.time() - t0
    final_position = len(trace) - 1
    print(
        f"Stopped (or finished) this run: {n_rows} new examples in "
        f"{elapsed:.1f}s -> {output_path}",
        flush=True,
    )
    print(
        f"Re-run this exact command to continue if this was a walltime "
        f"cutoff, not a completion.",
        flush=True,
    )


if __name__ == "__main__":
    main()

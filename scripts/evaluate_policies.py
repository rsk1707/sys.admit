
"""Replay synthetic workloads with a frozen multi-consequence admission MLP.

Run from repository root:
    PYTHONPATH=src python scripts/evaluate_policies.py --split val
    PYTHONPATH=src python scripts/evaluate_policies.py --split test \\
        --output-dir results/policies/test
"""

import argparse
import itertools
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.core import (
    FrequencyThreshold,
    LRUCache,
    Metrics,
    always_admit,
    extract_features,
    size_threshold,
    step,
)
from cache_research.synthetic import generate_zipf_trace


STEM = re.compile(
    r"^alpha(?P<alpha>[0-9.]+)_cap(?P<capacity>\d+)_"
    r"(?P<size_dist>uniform|lognormal)_seed(?P<seed>\d+)"
    r"(?:_churn(?P<churn_phases>\d+)_oh(?P<one_hit>[0-9.]+))?$"
)
EXPECTED_TRACES = {"train": 54, "val": 36, "test": 54}
FREQUENCY_KS = (1, 2, 3, 4, 5)

TARGETS = [
    "net_hit_benefit",
    "net_byte_hit_benefit",
]

PREFERENCES = {
    "hits": (1.0, 0.0),
    "bytes": (0.0, 1.0),
    "balanced": (0.5, 0.5),
}


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["target_names"] != TARGETS:
        raise ValueError(
            "Expected shared model with hit and byte-hit outputs"
        )

    model = nn.Sequential(
        nn.Linear(checkpoint["input_dim"], checkpoint["hidden_dim"]),
        nn.ReLU(),
        nn.Linear(checkpoint["hidden_dim"], checkpoint["output_dim"]),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


class LearnedAdmission:
    """Frozen MLP admission policy with configurable objective weights."""

    def __init__(
        self,
        model,
        checkpoint,
        scales,
        hit_weight,
        byte_weight,
        write_weight,
    ):
        self.model = model

        self.features = checkpoint["feature_names"]

        self.mean = np.asarray(
            checkpoint["mean"],
            dtype=np.float32,
        )
        self.std = np.asarray(
            checkpoint["std"],
            dtype=np.float32,
        )

        self.target_mean = np.asarray(
            checkpoint["target_mean"],
            dtype=np.float32,
        )
        self.target_std = np.asarray(
            checkpoint["target_std"],
            dtype=np.float32,
        )

        self.scales = scales

        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight

        self.history = []

        self.decisions = 0
        self.accepted = 0
        self.inference_seconds = 0.0

    def observe(self, request):
        # step() calls observe() on every request, including hits.
        self.history.append(request)

    def __call__(self, cache, request):
        self.decisions += 1

        # The current request was already passed to observe().
        # Exclude it from historical features.
        features = extract_features(
            cache,
            request,
            self.history[:-1],
        ).as_dict()

        x = np.array(
            [features[name] for name in self.features],
            dtype=np.float32,
        )

        x = torch.from_numpy(
            (x - self.mean) / self.std
        )

        begin = time.perf_counter()

        with torch.no_grad():
            normalized = self.model(x).numpy()

        self.inference_seconds += (
            time.perf_counter() - begin
        )

        # Recover original units before computing utility.
        predicted = (
            normalized * self.target_std
            + self.target_mean
        )

        hit_benefit, byte_benefit = predicted

        utility = (
            self.hit_weight
            * float(hit_benefit)
            / self.scales["hits_rms"]

            + self.byte_weight
            * float(byte_benefit)
            / self.scales["bytes_rms"]

            - self.write_weight
            * request.size
            / self.scales["write_mean_size"]
        )

        decision = bool(
            utility > 0
            and request.size <= cache.capacity
        )

        self.accepted += decision

        return decision


def parse_trace(path):
    match = STEM.fullmatch(path.stem)

    if match is None:
        raise ValueError(
            f"Unexpected dataset filename: {path.name}"
        )

    config = match.groupdict()

    config["alpha"] = float(config["alpha"])
    config["capacity"] = int(config["capacity"])
    config["seed"] = int(config["seed"])
    config["churn_phases"] = int(config["churn_phases"] or 1)
    config["one_hit_fraction"] = float(config["one_hit"] or 0.0)
    config.pop("one_hit", None)

    return config


def replay(trace, capacity, policy):
    cache = LRUCache(capacity)
    metrics = Metrics()

    for request in trace:
        step(cache, request, metrics, policy)

    decisions = getattr(policy, "decisions", None)
    accepted = getattr(policy, "accepted", None)

    return {
        "requests": metrics.requests,
        "hit_rate": metrics.hit_rate,
        "byte_hit_rate": metrics.byte_hit_rate,
        "hits": metrics.hits,
        "hit_bytes": metrics.hit_bytes,
        "requested_bytes": metrics.requested_bytes,
        "admitted_bytes": metrics.admitted_bytes,
        "evicted_bytes": metrics.evicted_bytes,
        "admitted_bytes_per_requested_byte": (
            metrics.admitted_bytes / metrics.requested_bytes
            if metrics.requested_bytes else 0.0
        ),
        "admission_decisions": decisions,
        "accepted_decisions": accepted,
        "accepted_decision_rate": (
            accepted / decisions if decisions else None
        ),
        "model_forward_seconds": getattr(
            policy,
            "inference_seconds",
            0.0,
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="val for development; test for held-out final numbers",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/mlp_multioutput_v1.pt"),
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("dataset/experiments"),
    )

    parser.add_argument(
        "--scales",
        type=Path,
        default=Path("results/objectives/train/scales.json"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to results/policies/{split}",
    )

    parser.add_argument(
        "--write-weights",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 1.0, 2.0],
    )

    parser.add_argument(
        "--preferences",
        choices=list(PREFERENCES),
        nargs="+",
        default=list(PREFERENCES),
    )

    parser.add_argument(
        "--max-traces",
        type=int,
        default=None,
        help="Optional quick run; omit for all 36 traces",
    )

    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path(f"results/policies/{args.split}")

    if args.max_traces is not None and args.max_traces < 1:
        parser.error("--max-traces must be positive")

    if any(weight < 0 for weight in args.write_weights):
        parser.error("Write weights must be nonnegative")

    if len(set(args.write_weights)) != len(args.write_weights):
        parser.error("Write weights must be unique")

    # -------------------------------------------------------
    # Load training-only objective normalization
    # -------------------------------------------------------

    with args.scales.open() as file:
        scales = json.load(file)["scales"]

    for key in (
        "hits_rms",
        "bytes_rms",
        "write_mean_size",
    ):
        if not np.isfinite(scales[key]) or scales[key] <= 0:
            raise ValueError(
                f"Invalid training-derived scale: {key}"
            )

    model, checkpoint = load_model(args.checkpoint)

    # -------------------------------------------------------
    # Discover traces for the requested split
    # -------------------------------------------------------

    paths = sorted(
        (args.data_root / args.split).glob("*.csv")
    )

    if not paths:
        raise FileNotFoundError(
            f"No CSVs under {args.data_root / args.split}"
        )

    expected = EXPECTED_TRACES[args.split]
    if args.max_traces is None and len(paths) != expected:
        raise ValueError(
            f"Expected {expected} {args.split} traces, got {len(paths)}"
        )

    if args.max_traces:
        paths = paths[:args.max_traces]

    records = []

    print(
        f"Split: {args.split}; traces: {len(paths)}; "
        f"learned policies per trace: "
        f"{len(args.preferences) * len(args.write_weights)}"
    )

    print(
        f"Checkpoint: {args.checkpoint}; "
        f"train-only scales: {scales}",
        flush=True,
    )

    # -------------------------------------------------------
    # Replay each independent trace
    # -------------------------------------------------------

    for index, path in enumerate(paths, start=1):
        cfg = parse_trace(path)

        metadata_path = path.with_suffix(".json")

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing metadata: {metadata_path}"
            )

        metadata = json.loads(
            metadata_path.read_text()
        )

        if (
            metadata.get("split") != args.split
            or metadata.get("alpha") != cfg["alpha"]
            or metadata.get("capacity") != cfg["capacity"]
            or metadata.get("size_dist") != cfg["size_dist"]
            or metadata.get("seed") != cfg["seed"]
        ):
            raise ValueError(
                f"Invalid metadata for {path.name}"
            )

        churn_phases = int(metadata.get("churn_phases", cfg["churn_phases"]))
        one_hit_fraction = float(
            metadata.get("one_hit_fraction", cfg["one_hit_fraction"])
        )

        # Recreate the complete original request stream.
        trace = generate_zipf_trace(
            n_requests=metadata["n_requests"],
            n_objects=metadata["n_objects"],
            zipf_alpha=cfg["alpha"],
            size_dist=cfg["size_dist"],
            seed=cfg["seed"],
            churn_phases=churn_phases,
            one_hit_fraction=one_hit_fraction,
        )

        common = {
            "trace": path.stem,
            **cfg,
            "churn_phases": churn_phases,
            "one_hit_fraction": one_hit_fraction,
        }

        # ---------------------------------------------------
        # Reference admission policies (tuned frequency/size)
        # ---------------------------------------------------

        baselines = [("always_admit", always_admit)]
        baselines += [
            (f"frequency_{k}", FrequencyThreshold(k)) for k in FREQUENCY_KS
        ]
        sizes = [request.size for request in trace]
        for pct in (25, 50, 75):
            threshold = int(sorted(sizes)[max(0, int(len(sizes) * pct / 100) - 1)])
            baselines.append((f"size_p{pct}_{threshold}", size_threshold(threshold)))

        for name, policy in baselines:
            outcome = replay(
                trace,
                cfg["capacity"],
                policy,
            )

            records.append({
                **common,
                "policy": name,
                "preference": "",
                "write_weight": None,
                **outcome,
            })

        # ---------------------------------------------------
        # Learned-policy objective sweep
        # ---------------------------------------------------

        combinations = itertools.product(
            args.preferences,
            args.write_weights,
        )

        for preference, write_weight in combinations:
            hit_weight, byte_weight = PREFERENCES[
                preference
            ]

            policy = LearnedAdmission(
                model=model,
                checkpoint=checkpoint,
                scales=scales,
                hit_weight=hit_weight,
                byte_weight=byte_weight,
                write_weight=write_weight,
            )

            outcome = replay(
                trace,
                cfg["capacity"],
                policy,
            )

            records.append({
                **common,
                "policy": "learned",
                "preference": preference,
                "write_weight": write_weight,
                **outcome,
            })

        print(
            f"[{index}/{len(paths)}] {path.stem}",
            flush=True,
        )

    # -------------------------------------------------------
    # Save per-trace evaluation results
    # -------------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.DataFrame.from_records(records)

    results.to_csv(
        args.output_dir / "per_trace.csv",
        index=False,
    )

    # -------------------------------------------------------
    # Aggregate across independent traces
    # -------------------------------------------------------

    summary = (
        results.groupby(
            ["policy", "preference", "write_weight"],
            dropna=False,
        )
        .agg(
            traces=("trace", "size"),
            hit_rate_mean=("hit_rate", "mean"),
            hit_rate_std=("hit_rate", "std"),
            byte_hit_rate_mean=("byte_hit_rate", "mean"),
            byte_hit_rate_std=("byte_hit_rate", "std"),
            admitted_bytes_mean=("admitted_bytes", "mean"),
            write_ratio_mean=(
                "admitted_bytes_per_requested_byte",
                "mean",
            ),
            admission_rate_mean=(
                "accepted_decision_rate",
                "mean",
            ),
            forward_seconds_mean=(
                "model_forward_seconds",
                "mean",
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        args.output_dir / "summary.csv",
        index=False,
    )

    experiment = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "scales_path": str(args.scales),
        "scales": scales,
        "preferences": args.preferences,
        "write_weights": args.write_weights,
        "traces": len(paths),
        "note": (
            "Held-out synthetic test replay"
            if args.split == "test"
            else "Validation replay for development comparisons"
        ),
    }

    (
        args.output_dir / "experiment.json"
    ).write_text(
        json.dumps(experiment, indent=2) + "\n"
    )

    print(
        f"\nSaved {len(results)} replay results to "
        f"{args.output_dir / 'per_trace.csv'}"
    )

    print(
        f"Saved aggregate summary to "
        f"{args.output_dir / 'summary.csv'}"
    )

    print(
        summary[
            [
                "policy",
                "preference",
                "write_weight",
                "hit_rate_mean",
                "byte_hit_rate_mean",
                "write_ratio_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

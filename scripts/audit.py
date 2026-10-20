#!/usr/bin/env python3
"""Validate all 144 experiment artifacts and summarize TRAIN/VAL labels (test sealed)."""
import argparse
import json
from pathlib import Path
import pandas as pd
from generate_experiments import tasks

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("dataset/experiments"))
    args = p.parse_args()
    configs = tasks()
    records = []
    for task_id, cfg in enumerate(configs):
        stem = (f"alpha{cfg['alpha']}_cap{cfg['capacity']}_"f"{cfg['size_dist']}_seed{cfg['seed']}")
        directory = args.root / cfg["split"]
        csv_path = directory / f"{stem}.csv"
        json_path = directory / f"{stem}.json"
        if not csv_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Missing task {task_id}: {csv_path} or {json_path}")
        meta = json.loads(json_path.read_text())
        if meta["task_id"] != task_id or any(meta[k] != v for k,v in cfg.items()):
            raise ValueError(f"Metadata mismatch: task {task_id}")
        df = pd.read_csv(csv_path)
        if len(df) != meta["examples"]:
            raise ValueError(f"Row count mismatch task {task_id}")
        required = ["trace_position", "object_id", "net_hit_benefit", "net_byte_hit_benefit"]
        if df[required].isna().any().any():
            raise ValueError(f"Missing values task {task_id}")
        if not (df.trace_position + meta["horizon"] < meta["n_requests"]).all():
            raise ValueError(f"Incomplete horizon task {task_id}")
        records.append(meta)
    s = pd.DataFrame(records)
    if len(s) != 144:
        raise ValueError(f"Expected 144 tasks; got {len(s)}")
    for split, count in [("train",54),("val",36),("test",54)]:
        n = (s.split == split).sum()
        if n != count:
            raise ValueError(f"Expected {count} {split} traces; got {n}")
    path = args.root / "audit_manifest.csv"
    s.to_csv(path, index=False)
    print("PASS: 144 complete, metadata-consistent traces; 54 train / 36 val / 54 test")
    print("Manifest:", path)
    print("\nTRAIN/VAL metadata-level summary (test metrics intentionally hidden):")
    print(s[s.split != "test"].groupby("split").agg(
        traces=("examples","count"), samples=("examples","sum"),
        corr_median=("hit_byte_correlation","median"),
        disagreement_pct_median=("sign_difference_when_consequential_pct","median"),
    ).round(3).to_string())

if __name__ == "__main__":
    main()

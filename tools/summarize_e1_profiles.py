"""Summarize E1 profile JSONL files with final-paper percentiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for profile in args.profiles:
        if profile.is_dir():
            rows.extend(_read_profile(path) for path in sorted(profile.glob("profile.rank*.jsonl")))
        else:
            rows.append(_read_profile(profile))
    records = [item for group in rows for item in group]
    payload = _summarize(records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _read_profile(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _summarize(records: list[dict[str, object]]) -> dict[str, object]:
    step_times = [float(row.get("observed_step_time_ms") or 0.0) for row in records]
    idle_times = [float(row.get("rank_idle_time_ms") or 0.0) for row in records]
    allreduce_wait = [float(row.get("all_reduce_wait_ms") or 0.0) for row in records]
    memory = [float(row.get("observed_peak_memory_mb") or 0.0) for row in records]
    buckets: dict[str, int] = {}
    for row in records:
        bucket = str(row.get("bucket_id") or "")
        buckets[bucket] = buckets.get(bucket, 0) + 1
    if not step_times:
        return {"records": 0}
    p50 = _percentile(step_times, 50.0)
    p99 = _percentile(step_times, 99.0)
    return {
        "records": len(records),
        "mean_step_time_ms": round(mean(step_times), 4),
        "p50_step_time_ms": round(p50, 4),
        "p95_step_time_ms": round(_percentile(step_times, 95.0), 4),
        "p99_step_time_ms": round(p99, 4),
        "p99_p50_ratio": round(p99 / p50, 4) if p50 else None,
        "mean_rank_idle_time_ms": round(mean(idle_times), 4),
        "p95_rank_idle_time_ms": round(_percentile(idle_times, 95.0), 4),
        "mean_allreduce_wait_ms": round(mean(allreduce_wait), 4),
        "p95_allreduce_wait_ms": round(_percentile(allreduce_wait, 95.0), 4),
        "peak_memory_mb": round(max(memory), 4),
        "bucket_counts": dict(sorted(buckets.items())),
    }


def _percentile(values: list[float], percentile: float) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * percentile / 100.0
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    weight = rank - low
    return values[low] * (1.0 - weight) + values[high] * weight


if __name__ == "__main__":
    raise SystemExit(main())

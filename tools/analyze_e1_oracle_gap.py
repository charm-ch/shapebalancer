"""Estimate E1 random-vs-near-Oracle gaps from completed profile records.

The script aggregates completed final-E1 rank profiles into per-bucket costs,
then replays the same bucket distribution with:

* random/no-schedule assignment
* ShapeAwareScheduler with configurable lookahead horizon, e.g. K=64

It is an offline analysis helper; it does not modify training artifacts.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shape_balancer.cost_model import OnlineCalibratedCostModel, Prediction
from shape_balancer.scheduler import Assignment, BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class BucketCost:
    bucket_id: str
    shape: ShapeSpec
    target_probability: float
    observed_step_time_ms: float
    observed_peak_memory_mb: float
    source_records: int


class FixedBucketCostModel(OnlineCalibratedCostModel):
    def __init__(self, costs: dict[str, BucketCost]) -> None:
        super().__init__()
        self._costs = costs

    def predict(self, features: Any) -> Prediction:
        bucket_id = str(getattr(features.shape, "name", ""))
        cost = self._costs.get(bucket_id)
        if cost is None:
            for item in self._costs.values():
                if item.shape == features.shape:
                    cost = item
                    break
        if cost is None:
            return super().predict(features)
        communication_time_ms = 0.0
        return Prediction(
            step_time_ms=cost.observed_step_time_ms,
            peak_memory_mb=cost.observed_peak_memory_mb,
            compute_time_ms=cost.observed_step_time_ms - communication_time_ms,
            communication_time_ms=communication_time_ms,
            all_reduce_wait_ms=communication_time_ms,
            compile_or_graph_cache_hit=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True, help="directory containing profile.rank*.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--scheduler-steps", type=int, default=None)
    parser.add_argument("--lookahead-beam-width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260611)
    args = parser.parse_args()

    costs = aggregate_bucket_costs(args.run_dir)
    random_steps = replay_random(costs, steps=args.steps, world_size=args.world_size, seed=args.seed)
    scheduler_steps = args.scheduler_steps if args.scheduler_steps is not None else args.steps
    oracle_steps = replay_scheduler(
        costs,
        steps=scheduler_steps,
        world_size=args.world_size,
        horizon=args.horizon,
        lookahead_beam_width=args.lookahead_beam_width,
    )
    sorted_oracle_steps = replay_sorted_oracle(costs, steps=args.steps, world_size=args.world_size)
    payload = {
        "run_dir": str(args.run_dir),
        "steps": args.steps,
        "scheduler_steps": scheduler_steps,
        "world_size": args.world_size,
        "horizon": args.horizon,
        "buckets": [
            {
                "bucket_id": item.bucket_id,
                "target_probability": round(item.target_probability, 8),
                "observed_step_time_ms": round(item.observed_step_time_ms, 6),
                "observed_peak_memory_mb": round(item.observed_peak_memory_mb, 6),
                "source_records": item.source_records,
                "shape": item.shape.compact_dict(),
            }
            for item in costs
        ],
        "random": summarize(random_steps),
        "near_oracle": summarize(oracle_steps),
        "sorted_offline_oracle": summarize(sorted_oracle_steps),
    }
    payload["gap"] = {
        "mean_reduction_pct": pct_reduction(payload["random"]["mean_ms"], payload["near_oracle"]["mean_ms"]),
        "p95_reduction_pct": pct_reduction(payload["random"]["p95_ms"], payload["near_oracle"]["p95_ms"]),
        "p99_reduction_pct": pct_reduction(payload["random"]["p99_ms"], payload["near_oracle"]["p99_ms"]),
    }
    payload["sorted_oracle_gap"] = {
        "mean_reduction_pct": pct_reduction(payload["random"]["mean_ms"], payload["sorted_offline_oracle"]["mean_ms"]),
        "p95_reduction_pct": pct_reduction(payload["random"]["p95_ms"], payload["sorted_offline_oracle"]["p95_ms"]),
        "p99_reduction_pct": pct_reduction(payload["random"]["p99_ms"], payload["sorted_offline_oracle"]["p99_ms"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def aggregate_bucket_costs(run_dir: Path) -> list[BucketCost]:
    rows_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(run_dir.glob("profile.rank*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                row = json.loads(line)
                rows_by_bucket[str(row["bucket_id"])].append(row)
    if not rows_by_bucket:
        raise SystemExit(f"no profile.rank*.jsonl rows found in {run_dir}")

    total = sum(len(rows) for rows in rows_by_bucket.values())
    costs = []
    for bucket_id, rows in sorted(rows_by_bucket.items()):
        shape_row = rows[0]["shape"]
        shape = ShapeSpec(
            str(shape_row["type"]),
            height=int(shape_row["height"]),
            width=int(shape_row["width"]),
            frames=int(shape_row.get("frames", 1)),
            name=bucket_id,
        )
        times = [float(row["observed_step_time_ms"]) for row in rows if float(row.get("observed_step_time_ms") or 0.0) > 0]
        mems = [float(row.get("observed_peak_memory_mb") or 0.0) for row in rows]
        costs.append(
            BucketCost(
                bucket_id=bucket_id,
                shape=shape,
                target_probability=len(rows) / total,
                observed_step_time_ms=statistics.median(times),
                observed_peak_memory_mb=max(mems) if mems else 0.0,
                source_records=len(rows),
            )
        )
    return costs


def replay_random(costs: list[BucketCost], *, steps: int, world_size: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    rows = []
    for _ in range(steps):
        wave = [weighted_choice(costs, rng) for _ in range(world_size)]
        rows.append(max(item.observed_step_time_ms for item in wave))
    return rows


def replay_scheduler(
    costs: list[BucketCost],
    *,
    steps: int,
    world_size: int,
    horizon: int,
    lookahead_beam_width: int,
) -> list[float]:
    cost_map = {item.bucket_id: item for item in costs}
    buckets = [
        BucketSpec(
            bucket_id=item.bucket_id,
            shape=item.shape,
            target_probability=item.target_probability,
            batch_size=1,
            min_batch_size=1,
            max_batch_size=1,
            parallel_mode="sp" if item.shape.shape_type == "video" else "dp",
            sp_shards=2 if item.shape.shape_type == "video" else 1,
        )
        for item in costs
    ]
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=FixedBucketCostModel(cost_map),
        config=SchedulerConfig(
            world_size=world_size,
            lookahead_horizon=horizon,
            lookahead_beam_width=lookahead_beam_width,
        ),
    )
    rows = []
    for _ in range(steps):
        assignments = scheduler.plan_step()
        rows.append(max(assignment.predicted_step_time_ms for assignment in assignments))
    return rows


def replay_sorted_oracle(costs: list[BucketCost], *, steps: int, world_size: int) -> list[float]:
    total_slots = steps * world_size
    quotas = []
    used = 0
    for item in costs:
        count = int(item.target_probability * total_slots)
        quotas.append([item, count])
        used += count
    remainder = total_slots - used
    fractional = sorted(
        costs,
        key=lambda item: (item.target_probability * total_slots) - int(item.target_probability * total_slots),
        reverse=True,
    )
    for item in fractional[:remainder]:
        for row in quotas:
            if row[0].bucket_id == item.bucket_id:
                row[1] += 1
                break

    slots = []
    for item, count in quotas:
        slots.extend([item.observed_step_time_ms] * count)
    slots.sort(reverse=True)
    return [max(slots[index : index + world_size]) for index in range(0, len(slots), world_size)]


def weighted_choice(costs: list[BucketCost], rng: random.Random) -> BucketCost:
    threshold = rng.random()
    cumulative = 0.0
    for item in costs:
        cumulative += item.target_probability
        if threshold <= cumulative:
            return item
    return costs[-1]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.mean(values), 6) if values else 0.0,
        "p50_ms": round(percentile(values, 50), 6),
        "p95_ms": round(percentile(values, 95), 6),
        "p99_ms": round(percentile(values, 99), 6),
        "p99_p50_ratio": round(percentile(values, 99) / percentile(values, 50), 6) if values and percentile(values, 50) else 0.0,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def pct_reduction(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((before - after) / before * 100.0, 6)


if __name__ == "__main__":
    raise SystemExit(main())

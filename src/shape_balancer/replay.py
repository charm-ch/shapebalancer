"""Replay real profile records to evaluate scheduling policies."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable

from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class ReplayBucket:
    bucket_id: str
    shape: ShapeSpec
    target_probability: float
    observed_step_time_ms: float
    observed_peak_memory_mb: float
    metadata: dict[str, object]


@dataclass(frozen=True)
class ReplayStep:
    step: int
    assignments: tuple[str, ...]
    step_time_ms: float
    idle_time_ms: float
    peak_memory_mb: float


@dataclass(frozen=True)
class ReplaySummary:
    policy: str
    steps: int
    mean_step_time_ms: float
    p95_step_time_ms: float
    p99_step_time_ms: float
    mean_idle_time_ms: float
    p95_idle_time_ms: float
    peak_memory_mb: float
    latent_tokens_per_second: float
    distribution_drift: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "steps": self.steps,
            "mean_step_time_ms": round(self.mean_step_time_ms, 4),
            "p95_step_time_ms": round(self.p95_step_time_ms, 4),
            "p99_step_time_ms": round(self.p99_step_time_ms, 4),
            "mean_idle_time_ms": round(self.mean_idle_time_ms, 4),
            "p95_idle_time_ms": round(self.p95_idle_time_ms, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 4),
            "latent_tokens_per_second": round(self.latent_tokens_per_second, 4),
            "distribution_drift": {key: round(value, 5) for key, value in self.distribution_drift.items()},
        }


@dataclass(frozen=True)
class ReplayRun:
    summary: ReplaySummary
    steps: tuple[ReplayStep, ...]


def load_replay_buckets(path: str | Path, *, probabilities: dict[str, float] | None = None) -> list[ReplayBucket]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    buckets = []
    for row in rows:
        shape_row = row["shape"]
        bucket_id = row["bucket_id"]
        shape = ShapeSpec(
            shape_row["type"],
            height=int(shape_row["height"]),
            width=int(shape_row["width"]),
            frames=int(shape_row.get("frames", 1)),
            name=str(shape_row.get("name") or bucket_id),
        )
        buckets.append(
            ReplayBucket(
                bucket_id=bucket_id,
                shape=shape,
                target_probability=(probabilities or {}).get(bucket_id, 1.0),
                observed_step_time_ms=float(row["observed_step_time_ms"]),
                observed_peak_memory_mb=float(row.get("observed_peak_memory_mb") or 0.0),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return _normalize_probabilities(buckets)


def run_replay_comparison(
    buckets: list[ReplayBucket],
    *,
    steps: int,
    world_size: int,
    seed: int = 7,
    noise: float = 0.0,
) -> dict[str, ReplayRun]:
    return {
        "random": run_replay_policy(buckets, "random", steps=steps, world_size=world_size, seed=seed, noise=noise),
        "round_robin": run_replay_policy(
            buckets,
            "round_robin",
            steps=steps,
            world_size=world_size,
            seed=seed,
            noise=noise,
        ),
        "token_greedy": run_replay_policy(
            buckets,
            "token_greedy",
            steps=steps,
            world_size=world_size,
            seed=seed,
            noise=noise,
        ),
        "shape_balancer": run_replay_policy(
            buckets,
            "shape_balancer",
            steps=steps,
            world_size=world_size,
            seed=seed,
            noise=noise,
        ),
    }


def run_replay_policy(
    buckets: list[ReplayBucket],
    policy: str,
    *,
    steps: int,
    world_size: int,
    seed: int = 7,
    noise: float = 0.0,
) -> ReplayRun:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    buckets = _normalize_probabilities(buckets)
    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    replay_steps = []
    rr_offset = 0
    ordered_by_tokens = sorted(buckets, key=lambda bucket: bucket.shape.latent_tokens)
    ordered_by_cost = sorted(buckets, key=lambda bucket: bucket.observed_step_time_ms)

    for step in range(steps):
        if policy == "random":
            chosen = [_weighted_choice(buckets, rng) for _ in range(world_size)]
        elif policy == "round_robin":
            chosen = [ordered_by_tokens[(rr_offset + slot) % len(ordered_by_tokens)] for slot in range(world_size)]
            rr_offset = (rr_offset + world_size) % len(ordered_by_tokens)
        elif policy == "token_greedy":
            chosen = _quota_match(ordered_by_tokens, counts, step, world_size, use_observed_cost=False)
        elif policy == "shape_balancer":
            chosen = _shape_balanced_wave(ordered_by_cost, counts, step, world_size)
        else:
            raise ValueError(f"unknown replay policy: {policy}")

        observed_times = []
        for bucket in chosen:
            counts[bucket.bucket_id] += 1
            jitter = 1.0 + rng.uniform(-noise, noise) if noise else 1.0
            observed_times.append(bucket.observed_step_time_ms * jitter)
        step_time = max(observed_times)
        replay_steps.append(
            ReplayStep(
                step=step,
                assignments=tuple(bucket.bucket_id for bucket in chosen),
                step_time_ms=step_time,
                idle_time_ms=sum(step_time - value for value in observed_times),
                peak_memory_mb=max(bucket.observed_peak_memory_mb for bucket in chosen),
            )
        )

    summary = _summarize(policy, buckets, counts, replay_steps, world_size)
    return ReplayRun(summary=summary, steps=tuple(replay_steps))


def _quota_match(
    ordered_buckets: list[ReplayBucket],
    counts: Counter[str],
    step: int,
    world_size: int,
    *,
    use_observed_cost: bool,
) -> list[ReplayBucket]:
    future_total = step * world_size
    candidates = []
    for bucket in ordered_buckets:
        expected = bucket.target_probability * (future_total + world_size)
        deficit = expected - counts[bucket.bucket_id]
        if deficit > 0:
            candidates.append((deficit, bucket))
    if not candidates:
        candidates = [(bucket.target_probability, bucket) for bucket in ordered_buckets]
    candidates.sort(key=lambda item: (-item[0], item[1].observed_step_time_ms))

    chosen = [bucket for _, bucket in candidates[:world_size]]
    if not chosen:
        chosen = ordered_buckets[:world_size]
    while len(chosen) < world_size:
        chosen.append(chosen[len(chosen) % len(chosen)])

    if not use_observed_cost:
        return chosen[:world_size]

    target = sum(bucket.observed_step_time_ms for bucket in chosen) / len(chosen)
    return sorted(chosen, key=lambda bucket: abs(bucket.observed_step_time_ms - target))[:world_size]


def _shape_balanced_wave(
    ordered_buckets: list[ReplayBucket],
    counts: Counter[str],
    step: int,
    world_size: int,
) -> list[ReplayBucket]:
    future_total = step * world_size + world_size
    best_bucket = ordered_buckets[0]
    best_score = float("-inf")
    for bucket in ordered_buckets:
        expected = bucket.target_probability * future_total
        deficit = expected - counts[bucket.bucket_id]
        normalized_deficit = deficit / max(world_size, expected, 1.0)
        cost_penalty = bucket.observed_step_time_ms / max(item.observed_step_time_ms for item in ordered_buckets)
        score = normalized_deficit - 0.04 * cost_penalty
        if counts[bucket.bucket_id] == 0:
            score += 0.1
        if score > best_score:
            best_score = score
            best_bucket = bucket
    return [best_bucket for _ in range(world_size)]


def _summarize(
    policy: str,
    buckets: list[ReplayBucket],
    counts: Counter[str],
    replay_steps: list[ReplayStep],
    world_size: int,
) -> ReplaySummary:
    step_times = [step.step_time_ms for step in replay_steps]
    idle_times = [step.idle_time_ms / world_size for step in replay_steps]
    memory_values = [step.peak_memory_mb for step in replay_steps]
    elapsed_seconds = sum(step_times) / 1000.0
    total_tokens = 0
    bucket_map = {bucket.bucket_id: bucket for bucket in buckets}
    for step in replay_steps:
        for bucket_id in step.assignments:
            total_tokens += bucket_map[bucket_id].shape.latent_tokens
    total_assignments = max(1, len(replay_steps) * world_size)
    drift = {
        bucket.bucket_id: counts[bucket.bucket_id] / total_assignments - bucket.target_probability
        for bucket in buckets
    }
    return ReplaySummary(
        policy=policy,
        steps=len(replay_steps),
        mean_step_time_ms=mean(step_times) if step_times else 0.0,
        p95_step_time_ms=_percentile(step_times, 95.0),
        p99_step_time_ms=_percentile(step_times, 99.0),
        mean_idle_time_ms=mean(idle_times) if idle_times else 0.0,
        p95_idle_time_ms=_percentile(idle_times, 95.0),
        peak_memory_mb=max(memory_values) if memory_values else 0.0,
        latent_tokens_per_second=total_tokens / elapsed_seconds if elapsed_seconds else 0.0,
        distribution_drift=drift,
    )


def _normalize_probabilities(buckets: Iterable[ReplayBucket]) -> list[ReplayBucket]:
    rows = list(buckets)
    total = sum(max(0.0, bucket.target_probability) for bucket in rows)
    if total <= 0:
        total = float(len(rows))
        return [
            ReplayBucket(
                bucket.bucket_id,
                bucket.shape,
                1.0 / total,
                bucket.observed_step_time_ms,
                bucket.observed_peak_memory_mb,
                bucket.metadata,
            )
            for bucket in rows
        ]
    return [
        ReplayBucket(
            bucket.bucket_id,
            bucket.shape,
            max(0.0, bucket.target_probability) / total,
            bucket.observed_step_time_ms,
            bucket.observed_peak_memory_mb,
            bucket.metadata,
        )
        for bucket in rows
    ]


def _weighted_choice(buckets: list[ReplayBucket], rng: random.Random) -> ReplayBucket:
    threshold = rng.random()
    cumulative = 0.0
    for bucket in buckets:
        cumulative += bucket.target_probability
        if threshold <= cumulative:
            return bucket
    return buckets[-1]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

"""Synthetic benchmark for evaluating dynamic-shape scheduling policies."""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean
from typing import Any

from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.cost_model import AnalyticalPrior, CostFeatures, OnlineCalibratedCostModel, ProfileRecord
from shape_balancer.scheduler import Assignment, BucketSpec, SchedulerConfig, ShapeAwareScheduler


@dataclass(frozen=True)
class BenchmarkSummary:
    scheduler_name: str
    steps: int
    mean_step_time_ms: float
    p95_step_time_ms: float
    p99_step_time_ms: float
    mean_idle_time_ms: float
    p95_idle_time_ms: float
    peak_memory_mb: float
    latent_tokens_per_second: float
    distribution_drift: dict[str, float]
    controller_updates: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "scheduler": self.scheduler_name,
            "steps": self.steps,
            "mean_step_time_ms": round(self.mean_step_time_ms, 4),
            "p95_step_time_ms": round(self.p95_step_time_ms, 4),
            "p99_step_time_ms": round(self.p99_step_time_ms, 4),
            "mean_idle_time_ms": round(self.mean_idle_time_ms, 4),
            "p95_idle_time_ms": round(self.p95_idle_time_ms, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 4),
            "latent_tokens_per_second": round(self.latent_tokens_per_second, 4),
            "distribution_drift": {key: round(value, 5) for key, value in self.distribution_drift.items()},
            "controller_updates": self.controller_updates,
        }


@dataclass(frozen=True)
class BenchmarkRun:
    summary: BenchmarkSummary
    records: tuple[ProfileRecord, ...]
    step_times_ms: tuple[float, ...]


def run_comparison(
    buckets: list[BucketSpec],
    *,
    steps: int,
    world_size: int,
    ranks_per_group: int = 1,
    device_memory_limit_mb: float = 24_000.0,
    seed: int = 7,
    controller_interval: int = 100,
    lookahead_horizon: int = 1,
) -> dict[str, BenchmarkRun]:
    return {
        "random": run_random_baseline(
            _clone_buckets(buckets),
            steps=steps,
            world_size=world_size,
            ranks_per_group=ranks_per_group,
            device_memory_limit_mb=device_memory_limit_mb,
            seed=seed,
        ),
        "shape_balancer": run_shape_balancer(
            _clone_buckets(buckets),
            steps=steps,
            world_size=world_size,
            ranks_per_group=ranks_per_group,
            device_memory_limit_mb=device_memory_limit_mb,
            seed=seed,
            controller_interval=controller_interval,
            lookahead_horizon=lookahead_horizon,
        ),
    }


def run_shape_balancer(
    buckets: list[BucketSpec],
    *,
    steps: int,
    world_size: int,
    ranks_per_group: int = 1,
    device_memory_limit_mb: float = 24_000.0,
    seed: int = 7,
    controller_interval: int = 100,
    lookahead_horizon: int = 1,
) -> BenchmarkRun:
    rng = random.Random(seed)
    truth_model = AnalyticalPrior()
    cost_model = OnlineCalibratedCostModel()
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=cost_model,
        config=SchedulerConfig(
            world_size=world_size,
            ranks_per_group=ranks_per_group,
            device_memory_limit_mb=device_memory_limit_mb,
            lookahead_horizon=lookahead_horizon,
        ),
    )
    controller = AdaptiveController(ControllerConfig(update_interval=controller_interval))
    records: list[ProfileRecord] = []
    step_times: list[float] = []
    controller_updates = 0

    for _ in range(steps):
        assignments = scheduler.plan_step()
        step_records, step_time = _simulate_step(assignments, scheduler.buckets, truth_model, rng)
        records.extend(step_records)
        step_times.append(step_time)

        for record in step_records:
            scheduler.observe(record)
            controller.observe(record)

        if controller.should_update(scheduler.step):
            decision = controller.update(
                step=scheduler.step,
                buckets=scheduler.buckets,
                device_memory_limit_mb=device_memory_limit_mb,
            )
            if decision.changed:
                controller.apply(scheduler, decision)
                controller_updates += 1
            controller.reset_window()

    summary = _summarize(
        "shape_balancer",
        steps,
        records,
        step_times,
        _distribution_drift_from_counts(scheduler.bucket_counts, scheduler.total_assignments, scheduler.buckets),
        controller_updates=controller_updates,
    )
    return BenchmarkRun(summary, tuple(records), tuple(step_times))


def run_random_baseline(
    buckets: list[BucketSpec],
    *,
    steps: int,
    world_size: int,
    ranks_per_group: int = 1,
    device_memory_limit_mb: float = 24_000.0,
    seed: int = 7,
) -> BenchmarkRun:
    rng = random.Random(seed)
    truth_model = AnalyticalPrior()
    scheduler_config = SchedulerConfig(
        world_size=world_size,
        ranks_per_group=ranks_per_group,
        device_memory_limit_mb=device_memory_limit_mb,
    )
    bucket_counts: dict[str, int] = {bucket.bucket_id: 0 for bucket in buckets}
    records: list[ProfileRecord] = []
    step_times: list[float] = []

    for step in range(steps):
        assignments = []
        for group_id in range(scheduler_config.group_count):
            bucket = _weighted_choice(buckets, rng)
            features, prediction = _fit_to_memory(bucket, truth_model, device_memory_limit_mb)
            bucket_counts[bucket.bucket_id] = bucket_counts.get(bucket.bucket_id, 0) + 1
            assignments.append(
                Assignment(
                    step=step,
                    group_id=group_id,
                    rank_ids=tuple(
                        range(
                            group_id * ranks_per_group,
                            (group_id + 1) * ranks_per_group,
                        )
                    ),
                    bucket_id=bucket.bucket_id,
                    shape=bucket.shape,
                    batch_size=features.batch_size,
                    gradient_accumulation=features.gradient_accumulation,
                    predicted_step_time_ms=prediction.step_time_ms,
                    predicted_peak_memory_mb=prediction.peak_memory_mb,
                    parallel_mode=features.parallel_mode,
                    sp_shards=features.sp_shards,
                    dsp_enabled=features.dsp_enabled,
                )
            )
        step_records, step_time = _simulate_step(assignments, buckets, truth_model, rng)
        records.extend(step_records)
        step_times.append(step_time)

    total_assignments = steps * scheduler_config.group_count
    summary = _summarize(
        "random",
        steps,
        records,
        step_times,
        _distribution_drift_from_counts(bucket_counts, total_assignments, buckets),
    )
    return BenchmarkRun(summary, tuple(records), tuple(step_times))


def _simulate_step(
    assignments: list[Assignment],
    buckets: list[BucketSpec],
    truth_model: AnalyticalPrior,
    rng: random.Random,
) -> tuple[list[ProfileRecord], float]:
    group_samples = []
    for assignment in assignments:
        bucket = _find_bucket(buckets, assignment.bucket_id)
        features = bucket.features(
            batch_size=assignment.batch_size,
            gradient_accumulation=assignment.gradient_accumulation,
        )
        prediction = truth_model.predict(features)
        scale = _stable_bucket_scale(bucket.bucket_id)
        noise = rng.uniform(0.96, 1.06)
        observed_time = prediction.step_time_ms * scale * noise
        observed_memory = prediction.peak_memory_mb * rng.uniform(0.98, 1.03)
        group_samples.append((assignment, features, prediction, observed_time, observed_memory))

    step_time = max(sample[3] for sample in group_samples)
    records = []
    for assignment, features, prediction, observed_time, observed_memory in group_samples:
        idle = max(0.0, step_time - observed_time)
        records.append(
            ProfileRecord(
                step=assignment.step,
                bucket_id=assignment.bucket_id,
                group_id=assignment.group_id,
                features=features,
                observed_step_time_ms=observed_time,
                observed_peak_memory_mb=observed_memory,
                observed_compute_time_ms=prediction.compute_time_ms,
                observed_communication_time_ms=prediction.communication_time_ms,
                rank_idle_time_ms=idle,
                all_reduce_wait_ms=prediction.all_reduce_wait_ms + idle,
            )
        )
    return records, step_time


def _summarize(
    scheduler_name: str,
    steps: int,
    records: list[ProfileRecord],
    step_times: list[float],
    distribution_drift: dict[str, float],
    *,
    controller_updates: int = 0,
) -> BenchmarkSummary:
    idle_times = [record.rank_idle_time_ms for record in records]
    memory_values = [
        record.observed_peak_memory_mb
        for record in records
        if record.observed_peak_memory_mb is not None
    ]
    total_tokens = sum(record.features.batch_size * record.features.shape.latent_tokens for record in records)
    total_seconds = sum(step_times) / 1000.0
    return BenchmarkSummary(
        scheduler_name=scheduler_name,
        steps=steps,
        mean_step_time_ms=mean(step_times) if step_times else 0.0,
        p95_step_time_ms=_percentile(step_times, 95.0),
        p99_step_time_ms=_percentile(step_times, 99.0),
        mean_idle_time_ms=mean(idle_times) if idle_times else 0.0,
        p95_idle_time_ms=_percentile(idle_times, 95.0),
        peak_memory_mb=max(memory_values) if memory_values else 0.0,
        latent_tokens_per_second=total_tokens / total_seconds if total_seconds else 0.0,
        distribution_drift=distribution_drift,
        controller_updates=controller_updates,
    )


def _fit_to_memory(
    bucket: BucketSpec,
    model: AnalyticalPrior,
    memory_limit_mb: float,
) -> tuple[CostFeatures, Any]:
    for batch_size in range(bucket.batch_size, bucket.min_batch_size - 1, -1):
        for grad_accum in range(bucket.gradient_accumulation, bucket.max_gradient_accumulation + 1):
            features = bucket.features(batch_size=batch_size, gradient_accumulation=grad_accum)
            prediction = model.predict(features)
            if prediction.peak_memory_mb <= memory_limit_mb:
                return features, prediction
    raise RuntimeError(f"bucket {bucket.bucket_id} cannot fit memory limit {memory_limit_mb} MB")


def _weighted_choice(buckets: list[BucketSpec], rng: random.Random) -> BucketSpec:
    total = sum(bucket.target_probability for bucket in buckets if bucket.enabled)
    point = rng.random() * total
    cumulative = 0.0
    for bucket in buckets:
        if not bucket.enabled:
            continue
        cumulative += bucket.target_probability
        if point <= cumulative:
            return bucket
    return buckets[-1]


def _stable_bucket_scale(bucket_id: str) -> float:
    raw = sum((index + 1) * ord(char) for index, char in enumerate(bucket_id))
    return 0.92 + (raw % 29) / 100.0


def _distribution_drift_from_counts(
    counts: Any,
    total_assignments: int,
    buckets: list[BucketSpec],
) -> dict[str, float]:
    if total_assignments <= 0:
        return {bucket.bucket_id: 0.0 for bucket in buckets}
    return {
        bucket.bucket_id: counts.get(bucket.bucket_id, 0) / total_assignments - bucket.target_probability
        for bucket in buckets
    }


def _clone_buckets(buckets: list[BucketSpec]) -> list[BucketSpec]:
    return [
        BucketSpec(
            bucket_id=bucket.bucket_id,
            shape=bucket.shape,
            target_probability=bucket.target_probability,
            batch_size=bucket.batch_size,
            min_batch_size=bucket.min_batch_size,
            max_batch_size=bucket.max_batch_size,
            gradient_accumulation=bucket.gradient_accumulation,
            max_gradient_accumulation=bucket.max_gradient_accumulation,
            parallel_mode=bucket.parallel_mode,
            sp_shards=bucket.sp_shards,
            dsp_enabled=bucket.dsp_enabled,
            enabled=bucket.enabled,
            metadata=dict(bucket.metadata),
        )
        for bucket in buckets
    ]


def _find_bucket(buckets: list[BucketSpec], bucket_id: str) -> BucketSpec:
    for bucket in buckets:
        if bucket.bucket_id == bucket_id:
            return bucket
    raise KeyError(bucket_id)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

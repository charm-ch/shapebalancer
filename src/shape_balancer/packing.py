"""Token-budget packing primitives for dynamic image/video batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from shape_balancer.cost_model import CostFeatures, OnlineCalibratedCostModel, Prediction
from shape_balancer.scheduler import BucketSpec
from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class PackedSample:
    sample_id: str
    bucket_id: str
    shape: ShapeSpec
    token_count: int
    predicted_step_time_ms: float
    predicted_peak_memory_mb: float


@dataclass(frozen=True)
class PackedBatch:
    samples: tuple[PackedSample, ...]
    token_offsets: tuple[int, ...]
    total_tokens: int
    token_budget: int
    predicted_step_time_ms: float
    predicted_peak_memory_mb: float

    @property
    def block_diagonal_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (offset, offset + sample.token_count)
            for offset, sample in zip(self.token_offsets, self.samples)
        )

    @property
    def utilization(self) -> float:
        if self.token_budget <= 0:
            return 0.0
        return self.total_tokens / self.token_budget

    def attention_block_id_vector(self) -> list[int]:
        """Return per-token block ids suitable for building block-diagonal masks."""

        ids: list[int] = []
        for block_id, sample in enumerate(self.samples):
            ids.extend([block_id] * sample.token_count)
        return ids

    def position_ids(self) -> list[tuple[int, int, int]]:
        """Return sample-local (t, h, w) positions with reset semantics."""

        positions: list[tuple[int, int, int]] = []
        for sample in self.samples:
            shape = sample.shape
            for frame in range(shape.latent_frames):
                for row in range(shape.latent_height):
                    for col in range(shape.latent_width):
                        positions.append((frame, row, col))
        return positions


def pack_to_budget(
    buckets: Iterable[BucketSpec],
    *,
    token_budget: int,
    cost_model: OnlineCalibratedCostModel | None = None,
    max_batches: int | None = None,
) -> list[PackedBatch]:
    """First-fit-decreasing token packing with cost-aware tie breaking."""

    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    model = cost_model or OnlineCalibratedCostModel()
    samples = _samples_from_buckets(buckets, model)
    samples.sort(key=lambda sample: (sample.token_count, sample.predicted_step_time_ms), reverse=True)

    batches: list[list[PackedSample]] = []
    for sample in samples:
        best_index = _best_existing_batch(sample, batches, token_budget)
        if best_index is None:
            if max_batches is None or len(batches) < max_batches:
                batches.append([sample])
            continue
        batches[best_index].append(sample)

    return [_materialize_batch(batch, token_budget) for batch in batches]


def _samples_from_buckets(
    buckets: Iterable[BucketSpec],
    cost_model: OnlineCalibratedCostModel,
) -> list[PackedSample]:
    samples: list[PackedSample] = []
    for bucket in buckets:
        if not bucket.enabled or bucket.target_probability <= 0:
            continue
        features = bucket.features(batch_size=1, gradient_accumulation=1)
        prediction = cost_model.predict(features)
        copies = max(1, bucket.batch_size)
        for index in range(copies):
            samples.append(_sample_from_prediction(bucket, index, features, prediction))
    return samples


def _sample_from_prediction(
    bucket: BucketSpec,
    index: int,
    features: CostFeatures,
    prediction: Prediction,
) -> PackedSample:
    del features
    return PackedSample(
        sample_id=f"{bucket.bucket_id}:{index}",
        bucket_id=bucket.bucket_id,
        shape=bucket.shape,
        token_count=bucket.shape.latent_tokens,
        predicted_step_time_ms=prediction.step_time_ms,
        predicted_peak_memory_mb=prediction.peak_memory_mb,
    )


def _best_existing_batch(
    sample: PackedSample,
    batches: list[list[PackedSample]],
    token_budget: int,
) -> int | None:
    best_index: int | None = None
    best_score = float("inf")
    for index, batch in enumerate(batches):
        used_tokens = sum(item.token_count for item in batch)
        if used_tokens + sample.token_count > token_budget:
            continue
        predicted_time = max([item.predicted_step_time_ms for item in batch] + [sample.predicted_step_time_ms])
        affinity = _shape_affinity_penalty(sample, batch)
        slack = token_budget - used_tokens - sample.token_count
        score = predicted_time + affinity + slack / token_budget
        if score < best_score:
            best_score = score
            best_index = index
    return best_index


def _shape_affinity_penalty(sample: PackedSample, batch: list[PackedSample]) -> float:
    if not batch:
        return 0.0
    mean_cost = sum(item.predicted_step_time_ms for item in batch) / len(batch)
    cost_gap = abs(sample.predicted_step_time_ms - mean_cost)
    video_mismatch = any(item.shape.is_video != sample.shape.is_video for item in batch)
    return cost_gap * 0.15 + (mean_cost * 0.05 if video_mismatch else 0.0)


def _materialize_batch(samples: list[PackedSample], token_budget: int) -> PackedBatch:
    offsets = []
    cursor = 0
    for sample in samples:
        offsets.append(cursor)
        cursor += sample.token_count
    return PackedBatch(
        samples=tuple(samples),
        token_offsets=tuple(offsets),
        total_tokens=cursor,
        token_budget=token_budget,
        predicted_step_time_ms=max((sample.predicted_step_time_ms for sample in samples), default=0.0),
        predicted_peak_memory_mb=sum(sample.predicted_peak_memory_mb for sample in samples),
    )

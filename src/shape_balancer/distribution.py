"""Distribution-preservation diagnostics for ShapeBalancer schedules."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log
from typing import Iterable, Protocol


class DistributionBucket(Protocol):
    bucket_id: str
    target_probability: float


@dataclass(frozen=True)
class DistributionGuarantee:
    total_assignments: int
    bucket_count: int
    kl_divergence: float
    finite_time_bound: float
    max_absolute_drift: float

    @property
    def within_bound(self) -> bool:
        return self.kl_divergence <= self.finite_time_bound

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "total_assignments": self.total_assignments,
            "bucket_count": self.bucket_count,
            "kl_divergence": round(self.kl_divergence, 8),
            "finite_time_bound": round(self.finite_time_bound, 8),
            "max_absolute_drift": round(self.max_absolute_drift, 8),
            "within_bound": self.within_bound,
        }


def distribution_kl(
    counts: Counter[str] | dict[str, int],
    total_assignments: int,
    buckets: Iterable[DistributionBucket],
    *,
    smoothing: float = 1e-12,
) -> float:
    """Compute KL(p_hat || p_target) for bucket assignment counts."""

    if total_assignments <= 0:
        return 0.0
    value = 0.0
    for bucket in buckets:
        target = max(smoothing, bucket.target_probability)
        observed = max(0.0, counts.get(bucket.bucket_id, 0) / total_assignments)
        if observed <= 0:
            continue
        value += observed * log(observed / target)
    return max(0.0, value)


def finite_time_kl_bound(
    total_assignments: int,
    bucket_count: int,
    *,
    constant: float = 4.0,
) -> float:
    """A practical O(B log T / T) envelope used for experiment diagnostics."""

    if total_assignments <= 0 or bucket_count <= 0:
        return 0.0
    return constant * bucket_count * log(total_assignments + 1.0) / total_assignments


def distribution_guarantee(
    counts: Counter[str] | dict[str, int],
    total_assignments: int,
    buckets: Iterable[DistributionBucket],
    *,
    constant: float = 4.0,
) -> DistributionGuarantee:
    rows = list(buckets)
    max_drift = 0.0
    if total_assignments > 0:
        max_drift = max(
            (
                abs(counts.get(bucket.bucket_id, 0) / total_assignments - bucket.target_probability)
                for bucket in rows
            ),
            default=0.0,
        )
    return DistributionGuarantee(
        total_assignments=total_assignments,
        bucket_count=len(rows),
        kl_divergence=distribution_kl(counts, total_assignments, rows),
        finite_time_bound=finite_time_kl_bound(total_assignments, len(rows), constant=constant),
        max_absolute_drift=max_drift,
    )

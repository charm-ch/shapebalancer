"""Deterministic pack planning for paired E3 packing experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class PackSample:
    sample_id: str
    token_count: int
    frames: int
    height: int
    width: int
    predicted_cost: float


@dataclass(frozen=True)
class PackPlan:
    samples: tuple[PackSample, ...]
    total_tokens: int
    token_budget: int
    mode: str

    @property
    def utilization(self) -> float:
        return self.total_tokens / self.token_budget


def plan_pack(
    samples: Iterable[PackSample],
    *,
    token_budget: int,
    window: int,
    mode: str,
) -> PackPlan:
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if window <= 0:
        raise ValueError("window must be positive")
    if mode not in {"naive", "cost_aware"}:
        raise ValueError("mode must be 'naive' or 'cost_aware'")

    candidates = list(samples)[:window]
    if not candidates:
        raise ValueError("samples must not be empty")
    for sample in candidates:
        if sample.token_count <= 0:
            raise ValueError("sample token_count must be positive")
        if min(sample.frames, sample.height, sample.width) <= 0:
            raise ValueError("sample geometry must contain positive frames, height, and width")
    if not any(sample.token_count <= token_budget for sample in candidates):
        raise ValueError("every candidate exceeds token_budget")
    selected = _plan_naive(candidates, token_budget) if mode == "naive" else _plan_cost_aware(candidates, token_budget)
    return PackPlan(
        samples=tuple(selected),
        total_tokens=sum(sample.token_count for sample in selected),
        token_budget=token_budget,
        mode=mode,
    )


def plan_signature(plan: PackPlan) -> str:
    return "|".join(sample.sample_id for sample in plan.samples)


def same_spatial_grid(samples: Iterable[PackSample]) -> list[PackSample]:
    """Keep candidates compatible with the anchor's spatial patch grid."""
    candidates = list(samples)
    if not candidates:
        raise ValueError("samples must not be empty")
    anchor = candidates[0]
    return [
        sample
        for sample in candidates
        if (sample.height, sample.width) == (anchor.height, anchor.width)
    ]


def _plan_naive(samples: list[PackSample], token_budget: int) -> list[PackSample]:
    ordered = sorted(samples, key=lambda sample: (-sample.token_count, sample.sample_id))
    return _take_within_budget(ordered, token_budget)


def _plan_cost_aware(samples: list[PackSample], token_budget: int) -> list[PackSample]:
    anchor = samples[0]
    if anchor.token_count > token_budget:
        feasible = [sample for sample in samples if sample.token_count <= token_budget]
        return [min(feasible, key=lambda sample: (sample.token_count, sample.sample_id))]

    selected = [anchor]
    used = anchor.token_count
    remaining = list(samples[1:])
    while remaining:
        feasible = [sample for sample in remaining if used + sample.token_count <= token_budget]
        if not feasible:
            break
        candidate = min(feasible, key=lambda sample: (_affinity_score(anchor, selected, sample, token_budget, used), sample.sample_id))
        selected.append(candidate)
        used += candidate.token_count
        remaining.remove(candidate)
    return selected


def _take_within_budget(samples: list[PackSample], token_budget: int) -> list[PackSample]:
    selected = []
    used = 0
    for sample in samples:
        if sample.token_count > token_budget:
            continue
        if used + sample.token_count <= token_budget:
            selected.append(sample)
            used += sample.token_count
    if selected:
        return selected
    raise ValueError("every candidate exceeds token_budget")


def _affinity_score(
    anchor: PackSample,
    selected: list[PackSample],
    candidate: PackSample,
    token_budget: int,
    used_tokens: int,
) -> float:
    costs = [sample.predicted_cost for sample in selected]
    mean_cost = sum(costs) / len(costs)
    cost_gap = abs(candidate.predicted_cost - mean_cost)
    aspect_anchor = anchor.width / max(1, anchor.height)
    aspect_candidate = candidate.width / max(1, candidate.height)
    aspect_gap = abs(aspect_candidate - aspect_anchor)
    frame_gap = abs(candidate.frames - anchor.frames)
    slack = token_budget - used_tokens - candidate.token_count
    return cost_gap + 0.1 * aspect_gap + 0.001 * frame_gap + slack / token_budget

"""Manifest-driven ragged batches for real mixed-shape E3 packing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from shape_balancer.e3_pack_plan import PackSample as PlannerSample
from shape_balancer.e3_pack_plan import plan_pack
from shape_balancer.e3_work_manifest import WorkManifest, WorkRecord, shard_logical_step


@dataclass(frozen=True)
class PackedSample:
    sample_id: str
    video: Any
    model_args: dict[str, Any]
    token_count: int


@dataclass(frozen=True)
class PackedNativeBatch:
    logical_step: int
    sample_ids: tuple[str, ...]
    videos: tuple[Any, ...]
    model_args: tuple[dict[str, Any], ...]
    token_counts: tuple[int, ...]
    pack_signature: str


def collate_packed_samples(
    samples: Sequence[PackedSample], *, logical_step: int
) -> PackedNativeBatch:
    if logical_step < 0:
        raise ValueError("logical_step must be non-negative")
    if not samples:
        raise ValueError("samples must not be empty")
    sample_ids = tuple(sample.sample_id for sample in samples)
    if any(not sample_id for sample_id in sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs must be non-empty and unique within a pack")
    if any(sample.token_count <= 0 for sample in samples):
        raise ValueError("token_count must be positive")
    return PackedNativeBatch(
        logical_step=logical_step,
        sample_ids=sample_ids,
        videos=tuple(sample.video for sample in samples),
        model_args=tuple(dict(sample.model_args) for sample in samples),
        token_counts=tuple(sample.token_count for sample in samples),
        pack_signature="|".join(sample_ids),
    )


class ManifestPackedBatchSampler:
    def __init__(
        self,
        manifest: WorkManifest,
        *,
        system: str,
        rank: int,
        world_size: int,
        token_budget: int,
        window: int,
    ) -> None:
        if system not in {"V6", "V7"}:
            raise ValueError("packed sampler system must be V6 or V7")
        if token_budget <= 0 or window <= 0:
            raise ValueError("token_budget and window must be positive")
        self.manifest = manifest
        self.system = system
        self.rank = rank
        self.world_size = world_size
        self.token_budget = token_budget
        self.window = window
        self.mode = "naive" if system == "V6" else "cost_aware"

    def plans_for_step(self, logical_step: int) -> tuple[tuple[WorkRecord, ...], ...]:
        rank_records = list(
            shard_logical_step(
                self.manifest.logical_step(logical_step), self.rank, self.world_size
            )
        )
        if len({record.sample_id for record in rank_records}) != len(rank_records):
            raise ValueError("logical rank work contains duplicate sample_id")
        expected = {record.sample_id for record in rank_records}
        plans: list[tuple[WorkRecord, ...]] = []
        while rank_records:
            candidates = rank_records[: self.window]
            planned = plan_pack(
                [
                    PlannerSample(
                        sample_id=record.sample_id,
                        token_count=record.token_count,
                        frames=record.frames,
                        height=record.height,
                        width=record.width,
                        predicted_cost=float(record.token_count),
                    )
                    for record in candidates
                ],
                token_budget=self.token_budget,
                window=len(candidates),
                mode=self.mode,
            )
            selected_ids = {sample.sample_id for sample in planned.samples}
            selected = tuple(record for record in candidates if record.sample_id in selected_ids)
            if not selected:
                raise RuntimeError("planner selected no records")
            plans.append(selected)
            rank_records = [record for record in rank_records if record.sample_id not in selected_ids]
        actual = {record.sample_id for plan in plans for record in plan}
        if actual != expected or sum(len(plan) for plan in plans) != len(expected):
            raise RuntimeError("packed plans do not exactly cover rank work")
        return tuple(plans)

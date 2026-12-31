"""Shared configuration and checkpoint helpers for real PixArt E6 image runs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class E6ImageSystem:
    system_id: str
    policy: str
    max_buckets: int
    max_image_size: int
    lookahead_horizon: int = 1
    strict_cost_matching: bool = False
    warmup_profile_steps_per_bucket: int = 0
    execution_max_image_size: int = 0
    optimizer: str = "sgd"
    learning_rate: float = 1e-4


SYSTEMS = {
    "B1": E6ImageSystem("B1", "matched_random", 1, 512, execution_max_image_size=1024),
    "B5": E6ImageSystem("B5", "matched_random", 12, 3072, execution_max_image_size=1024),
    "B10": E6ImageSystem(
        "B10",
        "shape_balancer",
        12,
        3072,
        lookahead_horizon=4,
        strict_cost_matching=True,
        warmup_profile_steps_per_bucket=1,
        execution_max_image_size=1024,
    ),
}


def stage_steps(total_steps: int) -> tuple[int, int, int, int, int]:
    if total_steps <= 0 or total_steps % 5:
        raise ValueError("total_steps must be positive and divisible by five")
    interval = total_steps // 5
    return tuple(interval * index for index in range(1, 6))  # type: ignore[return-value]


def checkpoint_payload(
    *,
    step: int,
    model: Mapping[str, Any],
    optimizer: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    bucket_counts: Mapping[str, int],
) -> dict[str, Any]:
    return {
        "global_step": step,
        "model": dict(model),
        "optimizer": dict(optimizer),
        "lr_scheduler": dict(scheduler),
        "bucket_counts": dict(bucket_counts),
    }


def feature_key(path: str, height: int, width: int) -> str:
    raw = f"{path}\0{height}x{width}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def planned_record_index(*, rank: int, offset: int, record_count: int, world_size: int = 4) -> int:
    if record_count <= 0:
        raise ValueError("record_count must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    return (offset * world_size + rank) % record_count


def shard_indices(total: int, shard_index: int, shard_count: int) -> range:
    if total < 0 or shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard configuration")
    return range(shard_index, total, shard_count)


def shard_complete(total: int, shard_index: int, shard_count: int, exists: Any) -> bool:
    return all(exists(index) for index in shard_indices(total, shard_index, shard_count))

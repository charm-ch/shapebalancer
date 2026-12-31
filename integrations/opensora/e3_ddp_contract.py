"""Pure validation helpers for fair-work E3 DDP execution."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence


def validate_distributed_contract(
    *, packing_enabled: bool, sp_size: int, world_size: int
) -> None:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if sp_size <= 0 or world_size % sp_size:
        raise ValueError("world_size must be divisible by sp_size")
    if packing_enabled and sp_size != 1:
        raise ValueError("packed V6/V7 execution requires sp_size=1")


def attention_backend_for(accelerator: str, *, packing_enabled: bool) -> str | None:
    if not packing_enabled:
        return None
    if accelerator == "cuda":
        return "cuda_xformers"
    if accelerator == "npu":
        return "npu_tnd"
    raise ValueError("packed execution requires CUDA/xFormers or NPU TND")


def validate_real_t5_model_args(
    model_args: dict[str, Any], *, text_conditioning: str
) -> None:
    if text_conditioning != "real_t5_cache":
        raise ValueError("formal E3 requires text_conditioning=real_t5_cache")
    if "y" not in model_args or "mask" not in model_args:
        raise ValueError("real T5 model_args require y and mask")
    y = model_args["y"]
    mask = model_args["mask"]
    if getattr(y, "numel", lambda: 0)() <= 0 or getattr(mask, "numel", lambda: 0)() <= 0:
        raise ValueError("real T5 tensors must not be empty")
    if bool((y == 0).all()):
        raise ValueError("real T5 embedding must not be all-zero")
    if int(mask.sum()) <= 0:
        raise ValueError("real T5 mask must contain active tokens")


def global_sample_weighted_loss(rank_mean_losses: Any, rank_sample_counts: Any) -> Any:
    if rank_mean_losses.shape != rank_sample_counts.shape:
        raise ValueError("rank losses and sample counts must have identical shape")
    if bool((rank_sample_counts <= 0).any()):
        raise ValueError("rank sample counts must be positive")
    return (rank_mean_losses * rank_sample_counts).sum() / rank_sample_counts.sum()


def audit_global_work(
    *,
    expected_sample_ids: Sequence[str],
    expected_tokens: int,
    rank_sample_ids: Sequence[Sequence[str]],
    rank_tokens: Sequence[int],
) -> dict[str, Any]:
    actual_ids = [sample_id for shard in rank_sample_ids for sample_id in shard]
    if Counter(actual_ids) != Counter(expected_sample_ids):
        raise ValueError("rank work coverage does not match logical step")
    if len(rank_tokens) != len(rank_sample_ids) or sum(rank_tokens) != expected_tokens:
        raise ValueError("rank token coverage does not match logical step")
    return {
        "passed": True,
        "samples": len(actual_ids),
        "tokens": expected_tokens,
        "ranks": len(rank_sample_ids),
    }

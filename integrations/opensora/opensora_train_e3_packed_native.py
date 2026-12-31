#!/usr/bin/env python3
"""Portable OpenSora training entrypoint using native PyTorch DDP."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import socket
import string
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from integrations.opensora.e3_ddp_contract import (
    attention_backend_for,
    validate_distributed_contract,
    validate_real_t5_model_args,
)
from integrations.opensora.e3_checkpoint_io import (
    load_resume_checkpoint,
    save_stage_checkpoint,
    update_ema,
)
from integrations.opensora.e3_manifest_data import ManifestSampleLoader
from integrations.opensora.e3_manifest_training import (
    encode_manifest_samples,
    train_manifest_logical_step,
)
from integrations.opensora.e3_packed_sampler import ManifestPackedBatchSampler
from shape_balancer.e3_work_manifest import WorkManifest
from shape_balancer.t5_feature_cache import T5FeatureCache
from shape_balancer.e3_artifact_contract import CheckpointIdentity, load_json, sha256_file
from v7_runtime.colossalai_compat import install_colossalai_stub
from v7_runtime.device import detect_accelerator, get_device_spec, synchronize_device
from v7_runtime.masking import PortableMaskGenerator


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--opensora-root", type=Path, required=True)
    parser.add_argument("--metrics-path", type=Path)
    parser.add_argument("--e3-system", choices=("V1", "V2", "V3", "V4", "V5", "V6", "V7"), default="V1")
    parser.add_argument("--stage-checkpoint-steps", type=int, nargs="*", default=[])
    parser.add_argument("--stage-checkpoint-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--work-manifest", type=Path)
    parser.add_argument("--t5-cache", type=Path)
    parser.add_argument("--code-bundle-sha256")
    parser.add_argument("--run-id")
    parser.add_argument("--policy-trace-path", type=Path)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="Overrides config seed for the formal seed matrix.")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--backend", choices=("auto", "cuda", "npu", "cpu"), default="auto")
    parser.add_argument(
        "--enable-packing",
        action="store_true",
        help="Pack every native V6/V7 batch through CUDA/xFormers or NPU TND attention.",
    )
    parser.add_argument("--local-rank", type=int, default=None)
    parser.add_argument(
        "--phase-barriers",
        action="store_true",
        help="Synchronize ranks after each profiled phase for debugging.",
    )
    return parser.parse_args()


def _sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _system_policy(args: argparse.Namespace, accelerator: str | None = None) -> dict[str, Any]:
    """Return the exact native-sampler contract written into every artifact."""
    system = args.e3_system
    packing_enabled = args.enable_packing and args.e3_system in {"V6", "V7"}
    common = {
        "enabled": system != "V1",
        "system": system,
        "trace_path": str(args.policy_trace_path) if args.policy_trace_path else None,
        "trace_rank0_only": True,
        "block_diagonal_attention": packing_enabled,
        "packed_execution_backend": (
            attention_backend_for(accelerator, packing_enabled=True)
            if packing_enabled and accelerator is not None
            else None
        ),
    }
    if system == "V1":
        return {**common, "implementation": "OpenSora native random bucket sampler"}
    if system == "V2":
        return {
            **common,
            "implementation": "manual cost-matched bucket schedule; native DDP has no DeepSpeed pipeline",
            "manual_bucket": True,
            "dsp_implementation": "native-ddp-cost-matched",
        }
    if system == "V3":
        return {**common, "implementation": "OpenSora sequence-parallel-only baseline", "sp_size": 2}
    if system == "V4":
        return {**common, "implementation": "greedy cost-matched ShapeBalancer bucket schedule", "lookahead_horizon": 1}
    if system == "V5":
        return {**common, "implementation": "lookahead ShapeBalancer bucket schedule", "lookahead_horizon": 4}
    if system == "V6":
        return {
            **common,
            "implementation": (
                "simple sampler reorder plus native-batch block-diagonal packed attention"
                if packing_enabled
                else "simple sampler reorder only; not block-diagonal packed attention"
            ),
            "packing_window": 16,
        }
    return {
        **common,
        "implementation": (
            "cost-aware simple sampler reorder plus native-batch block-diagonal packed attention"
            if packing_enabled
            else "cost-aware simple sampler reorder only; not block-diagonal packed attention"
        ),
        "packing_window": 16,
        "tail_strategy": "sp_large",
        "tail_min_frames": 129,
        "lookahead_horizon": 4,
    }


def _bucket_cost(sampler: Any, bucket_id: Any) -> int:
    """Use the real native bucket geometry as the scheduler cost signal."""
    t, h, w = sampler.bucket.get_thw(bucket_id)
    return max(1, int(t)) * max(1, (int(h) + 7) // 8) * max(1, (int(w) + 7) // 8)


def _manual_bucket_order(sampler: Any, order: list[Any]) -> list[Any]:
    """V2: deterministic manual cost matching across each native DP wave."""
    width = max(1, int(sampler.num_replicas))
    result: list[Any] = []
    for start in range(0, len(order), width):
        wave = sorted(order[start : start + width], key=lambda bucket: (_bucket_cost(sampler, bucket), str(bucket)))
        # Alternate ends so each DP wave receives a small and a large shape where possible.
        paired: list[Any] = []
        while wave:
            paired.append(wave.pop())
            if wave:
                paired.append(wave.pop(0))
        result.extend(paired)
    return result


def _greedy_shape_balancer_order(sampler: Any, order: list[Any], *, horizon: int) -> list[Any]:
    """V4/V5: greedily minimize native DP-wave cost spread, with a bounded lookahead."""
    width = max(1, int(sampler.num_replicas))
    counts: Counter[Any] = Counter()
    result: list[Any] = []
    pending = list(order)
    window_size = max(width, width * max(1, horizon))
    while pending:
        window = pending[:window_size]
        del pending[:window_size]
        while window:
            wave: list[Any] = []
            while window and len(wave) < width:
                target = (sum(_bucket_cost(sampler, bucket) for bucket in wave) / len(wave)) if wave else None
                def score(bucket: Any) -> tuple[float, int, str]:
                    cost = _bucket_cost(sampler, bucket)
                    balance = abs(cost - target) if target is not None else -float(cost)
                    return (balance, counts[bucket], str(bucket))
                chosen = min(window, key=score)
                window.remove(chosen)
                wave.append(chosen)
                counts[chosen] += 1
            result.extend(wave)
    return result


def _install_native_sampler_policy(sampler: Any, policy: dict[str, Any]) -> None:
    """Attach V2/V4/V5 to the actual OpenSora sampler, not a planning-only path."""
    system = str(policy.get("system", "")).upper()
    if system not in {"V2", "V4", "V5"}:
        return
    original = sampler._apply_shape_balancer_policy

    def shape_balancer_access_order(self: Any, order: list[Any]) -> list[Any]:
        base = list(original(order))
        if system == "V2":
            reordered = _manual_bucket_order(self, base)
        else:
            reordered = _greedy_shape_balancer_order(self, base, horizon=int(policy.get("lookahead_horizon", 1)))
        self._record_shape_balancer_trace(
            event="shape_balancer_access_order",
            system=system,
            epoch=int(getattr(self, "epoch", 0)),
            rank=int(getattr(self, "rank", 0)),
            lookahead_horizon=int(policy.get("lookahead_horizon", 1)),
            order=[self._shape_balancer_bucket_label(bucket) for bucket in reordered[: min(128, len(reordered))]],
        )
        return reordered

    sampler._apply_shape_balancer_policy = MethodType(shape_balancer_access_order, sampler)


def _bootstrap_pythonpath(opensora_root: Path) -> None:
    root = str(opensora_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _resolve_backend(torch_module, requested: str) -> str:
    if requested != "auto":
        return requested
    return detect_accelerator(torch_module)


def _set_local_device(torch_module, accelerator: str, local_rank: int) -> None:
    if accelerator == "cuda":
        torch_module.cuda.set_device(local_rank)
    elif accelerator == "npu":
        torch_module.npu.set_device(local_rank)


def _init_process_group(backend: str) -> None:
    if dist.is_initialized():
        return
    actual_backend = {"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}[backend]
    dist.init_process_group(backend=actual_backend)


def _create_parallel_groups(sp_size: int):
    """Build OpenSora's DP/SP meshes without requiring a CUDA-only booster."""
    from opensora.acceleration.parallel_states import set_data_parallel_group, set_sequence_parallel_group

    world_size = dist.get_world_size()
    if sp_size < 1 or world_size % sp_size:
        raise ValueError(f"world_size={world_size} must be divisible by sp_size={sp_size}")
    if sp_size == 1:
        set_data_parallel_group(dist.group.WORLD)
        return dist.group.WORLD, None
    dp_size = world_size // sp_size
    dp_group = None
    sp_group = None
    rank = dist.get_rank()
    for dp_rank in range(dp_size):
        ranks = list(range(dp_rank * sp_size, (dp_rank + 1) * sp_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            sp_group = group
    for sp_rank in range(sp_size):
        ranks = [dp_rank * sp_size + sp_rank for dp_rank in range(dp_size)]
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            dp_group = group
    assert dp_group is not None and sp_group is not None
    set_sequence_parallel_group(sp_group)
    set_data_parallel_group(dp_group)
    print(
        json.dumps(
            {
                "event": "sequence_parallel_groups",
                "rank": rank,
                "world_size": world_size,
                "sp_size": sp_size,
                "dp_size": dp_size,
                "sp_group_size": dist.get_world_size(sp_group),
                "dp_group_size": dist.get_world_size(dp_group),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return dp_group, sp_group


def _all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM)
    tensor.div_(dist.get_world_size())
    return tensor


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def _phase_barrier(enabled: bool) -> None:
    if enabled:
        _barrier()


def _save_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any,
    sampler: Any,
    completed_steps: int,
    args: argparse.Namespace,
    policy: dict[str, Any],
    manifest_hash: str | None,
) -> None:
    """Save a portable rank-zero state after profiling for exact native resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "global_step": completed_steps,
        "e3_system": args.e3_system,
        "seed": int(args.seed),
        "model": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": sampler.state_dict(completed_steps),
        "policy": policy,
        "manifest_sha256": manifest_hash,
    }
    temp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temp)
    temp.replace(path)


def _load_checkpoint(path: Path, *, model: Any, optimizer: Any, sampler: Any, args: argparse.Namespace) -> int:
    """Restore only complete, matching system checkpoints before consuming data."""
    checkpoint = torch.load(path, map_location="cpu")
    required = {"global_step", "e3_system", "seed", "model", "optimizer", "sampler", "policy", "manifest_sha256"}
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise ValueError(f"resume checkpoint misses fields: {', '.join(missing)}")
    if checkpoint["e3_system"] != args.e3_system:
        raise ValueError(f"checkpoint system {checkpoint['e3_system']} != requested {args.e3_system}")
    expected_manifest_hash = _sha256(args.work_manifest or args.manifest_path)
    if checkpoint["manifest_sha256"] != expected_manifest_hash:
        raise ValueError("checkpoint manifest hash does not match requested run")
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    sampler.load_state_dict(checkpoint["sampler"])
    return int(checkpoint["global_step"])


def _require_sha256(name: str, value: str | None) -> str:
    if value is None or len(value) != 64 or any(character not in string.hexdigits for character in value):
        raise ValueError(f"{name} must be a 64-character SHA-256 digest")
    return value.lower()


def _load_formal_checkpoint(
    path: Path,
    *,
    model: Any,
    ema_model: Any,
    optimizer: Any,
    loader: ManifestSampleLoader,
    args: argparse.Namespace,
    dataset_manifest_sha256: str,
    work_manifest_sha256: str,
    t5_manifest_sha256: str,
    code_bundle_sha256: str,
) -> int:
    identity = CheckpointIdentity.from_dict(load_json(path / "checkpoint.json"))
    expected = {
        "source_run_id": args.run_id,
        "e3_system": args.e3_system,
        "seed": int(args.seed),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "work_manifest_sha256": work_manifest_sha256,
        "t5_feature_manifest_sha256": t5_manifest_sha256,
        "code_bundle_sha256": code_bundle_sha256,
    }
    for name, value in expected.items():
        if getattr(identity, name) != value:
            raise ValueError(
                f"resume checkpoint {name}={getattr(identity, name)!r} does not match {value!r}"
            )
    resume = load_resume_checkpoint(
        path, model=model, ema_model=ema_model, optimizer=optimizer
    )
    loader.load_state_dict(resume.sampler_state)
    _restore_rng_state(resume.rng_state)
    return resume.logical_step


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _mean_skip0(step_metrics: list[dict[str, Any]]) -> dict[str, float]:
    if len(step_metrics) <= 1:
        source = step_metrics
    else:
        source = step_metrics[1:]
    keys = ("move_data_s", "encode_s", "mask_s", "diffusion_s", "backward_s", "total_s")
    return {key: round(mean(metric[key] for metric in source), 4) if source else 0.0 for key in keys}


def _throughput_skip0(step_metrics: list[dict[str, Any]]) -> dict[str, float]:
    source = step_metrics[1:] if len(step_metrics) > 1 else step_metrics
    wall_time_s = sum(float(metric["total_s"]) for metric in source)
    samples = sum(int(metric["sample_count"]) for metric in source)
    return {
        "samples": samples,
        "wall_time_s": round(wall_time_s, 4),
        "samples_per_hour": samples / wall_time_s * 3600.0 if wall_time_s > 0 else 0.0,
    }


def _repeat_dataloader(dataloader: Any, sampler: Any, *, start_step: int, max_steps: int):
    """Advance native sampler epochs until the explicit E3 step budget is met."""
    global_step = start_step
    epoch = 0
    while global_step < max_steps:
        sampler.set_epoch(epoch)
        for batch in dataloader:
            yield batch
            global_step += 1
            if global_step >= max_steps:
                return
        epoch += 1


class Timer:
    def __init__(self, accelerator: str):
        self.accelerator = accelerator
        self.start = 0.0
        self.end = 0.0

    def __enter__(self):
        synchronize_device(torch, self.accelerator)
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        synchronize_device(torch, self.accelerator)
        self.end = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return self.end - self.start


def _run_manifest_training(
    *,
    args: argparse.Namespace,
    cfg: Any,
    loader: ManifestSampleLoader,
    scheduler: Any,
    vae: Any,
    training_model: Any,
    model: Any,
    ema_model: Any,
    optimizer: Any,
    dp_group: Any,
    rank: int,
    world_size: int,
    device: torch.device,
    dtype: torch.dtype,
    packing_enabled: bool,
    packed_model: Any,
    accelerator: str,
    policy: dict[str, Any],
    manifest_hash: str,
    dataset_manifest_sha256: str,
    t5_manifest_sha256: str,
    code_bundle_sha256: str,
    global_step: int,
    logger: Any,
    tb_writer: Any,
    exp_dir: str,
) -> int:
    if cfg.get("mask_ratios", None) is not None:
        raise ValueError("manifest-driven formal E3 does not support random mask augmentation")
    if not hasattr(scheduler, "num_timesteps"):
        raise ValueError("manifest-driven formal E3 requires an RFlow scheduler")

    dp_size = dist.get_world_size(dp_group)
    dp_rank = dist.get_rank(dp_group)
    planner = None
    if packing_enabled:
        planner = ManifestPackedBatchSampler(
            loader.manifest,
            system=args.e3_system,
            rank=dp_rank,
            world_size=dp_size,
            token_budget=int(policy["token_budget"]),
            window=int(policy["packing_window"]),
        )

    step_metrics: list[dict[str, Any]] = []
    cumulative_samples = sum(
        len(loader.manifest.logical_step(step).records) for step in range(global_step)
    )
    cumulative_tokens = sum(
        loader.manifest.logical_step(step).total_tokens for step in range(global_step)
    )
    for logical_step in range(global_step, args.max_steps):
        with Timer(accelerator) as total_timer:
            with Timer(accelerator) as move_timer:
                loaded = loader.load_step(logical_step)
            _phase_barrier(args.phase_barriers)

            with Timer(accelerator) as encode_timer:
                encoded = encode_manifest_samples(loaded, vae=vae, device=device, dtype=dtype)
            _phase_barrier(args.phase_barriers)

            if planner is None:
                pack_sample_ids = None
            else:
                plans = planner.plans_for_step(logical_step)
                pack_sample_ids = tuple(
                    tuple(record.sample_id for record in plan) for plan in plans
                )

            result = train_manifest_logical_step(
                training_model,
                encoded,
                optimizer=optimizer,
                logical_step=logical_step,
                num_timesteps=int(scheduler.num_timesteps),
                pack_sample_ids=pack_sample_ids,
                process_group=dp_group,
                gradient_world_size=dp_size,
                synchronize=lambda: synchronize_device(torch, accelerator),
            )
            update_ema(ema_model, model, decay=float(cfg.get("ema_decay", 0.99)))
            _phase_barrier(args.phase_barriers)

        gathered: list[dict[str, Any] | None] = [None] * dp_size
        dist.all_gather_object(
            gathered,
            {"sample_ids": result.sample_ids, "tokens": result.token_count},
            group=dp_group,
        )
        expected = loader.manifest.logical_step(logical_step)
        cumulative_samples += len(expected.records)
        cumulative_tokens += expected.total_tokens
        actual_ids = [
            sample_id
            for payload in gathered
            if payload is not None
            for sample_id in payload["sample_ids"]
        ]
        if Counter(actual_ids) != Counter(expected.sample_ids):
            raise RuntimeError(f"logical step {logical_step} rank coverage mismatch")
        if sum(int(payload["tokens"]) for payload in gathered if payload is not None) != expected.total_tokens:
            raise RuntimeError(f"logical step {logical_step} token coverage mismatch")

        reduced_loss = torch.tensor(result.loss, device=device, dtype=torch.float32)
        dist.all_reduce(reduced_loss, group=dp_group)
        reduced_loss.div_(dp_size)
        metric = {
            "step": logical_step,
            "move_data_s": round(move_timer.elapsed, 4),
            "encode_s": round(encode_timer.elapsed, 4),
            "mask_s": 0.0,
            "diffusion_s": round(result.forward_s, 4),
            "backward_s": round(result.backward_s + result.optimizer_s, 4),
            "total_s": round(total_timer.elapsed, 4),
            "loss": round(float(reduced_loss.item()), 6),
            "sample_count": len(expected.records),
            "local_sample_count": len(result.sample_ids),
            "pack_size": max(result.pack_sizes),
            "pack_sizes": list(result.pack_sizes),
            "packed_execution": packing_enabled,
            "attention_backend": (
                attention_backend_for(accelerator, packing_enabled=True)
                if packing_enabled
                else "native_dense"
            ),
            "text_conditioning": "real_t5_cache",
            "work_coverage": "exact",
            "per_sample_total_s": round(total_timer.elapsed / len(expected.records), 6),
        }
        step_metrics.append(metric)

        completed_steps = logical_step + 1
        if rank == 0 and completed_steps % args.log_every == 0:
            logger.info(
                "Step %s | loss=%.6f | samples=%s | packs=%s | total=%.3fs",
                logical_step,
                reduced_loss.item(),
                len(expected.records),
                result.pack_sizes,
                total_timer.elapsed,
            )
            if tb_writer is not None:
                tb_writer.add_scalar("loss", reduced_loss.item(), logical_step)
                tb_writer.add_scalar("timing/total_s", total_timer.elapsed, logical_step)
        if completed_steps in args.stage_checkpoint_steps:
            if args.stage_checkpoint_dir is None:
                raise ValueError("--stage-checkpoint-dir is required when checkpoints are requested")
            if rank == 0:
                if accelerator == "cuda":
                    source_gpu = torch.cuda.get_device_name(device)
                else:
                    source_gpu = f"{accelerator}:{device}"
                identity = CheckpointIdentity(
                    schema_version=1,
                    source_run_id=str(args.run_id),
                    source_host=socket.gethostname(),
                    source_accelerator=accelerator,
                    source_gpu=source_gpu,
                    source_world_size=world_size,
                    e3_system=args.e3_system,
                    seed=int(args.seed),
                    logical_step=completed_steps,
                    cumulative_samples=cumulative_samples,
                    cumulative_tokens=cumulative_tokens,
                    dataset_manifest_sha256=dataset_manifest_sha256,
                    work_manifest_sha256=manifest_hash,
                    t5_feature_manifest_sha256=t5_manifest_sha256,
                    code_bundle_sha256=code_bundle_sha256,
                )
                checkpoint = save_stage_checkpoint(
                    root=args.stage_checkpoint_dir,
                    identity=identity,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    sampler_state=loader.state_dict(completed_steps),
                    rng_state=_capture_rng_state(),
                )
                logger.info("Saved E6 stage checkpoint %s", checkpoint.path)
            _barrier()

    summary = {
        "rc": 0,
        "world_size": world_size,
        "data_parallel_size": dp_size,
        "accelerator": accelerator,
        "phase_barriers": args.phase_barriers,
        "e3_system": f"{args.e3_system}_PACK" if packing_enabled else args.e3_system,
        "seed": int(args.seed),
        "policy": policy,
        "manifest_sha256": manifest_hash,
        "steps": len(step_metrics),
        "mean_skip0": _mean_skip0(step_metrics),
        "throughput_skip0": _throughput_skip0(step_metrics),
        "step_metrics": step_metrics,
        "text_conditioning": "real_t5_cache",
        "work_coverage": "exact",
    }
    metrics_path = args.metrics_path or (Path(exp_dir) / "portable_metrics.json")
    if rank == 0:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"wrote {metrics_path}")
    _barrier()
    dist.destroy_process_group()
    return 0


def main() -> int:
    args = _parse_args()
    _bootstrap_pythonpath(args.opensora_root)
    install_colossalai_stub(torch)

    from mmengine.config import Config

    from opensora.acceleration.checkpoint import set_grad_checkpoint
    from opensora.datasets.dataloader import prepare_dataloader
    from opensora.registry import DATASETS, MODELS, SCHEDULERS, build_module
    from opensora.utils.config_utils import define_experiment_workspace, save_training_config
    from opensora.utils.misc import create_logger, create_tensorboard_writer, requires_grad, to_torch_dtype

    accelerator = _resolve_backend(torch, args.backend)
    local_rank = args.local_rank
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    _set_local_device(torch, accelerator, local_rank)
    _init_process_group(accelerator)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(get_device_spec(torch, local_rank))

    cfg = Config.fromfile(str(args.config))
    if args.token_budget is None:
        args.token_budget = int(cfg.get("packing_token_budget", 205632))
    if args.token_budget <= 0:
        raise ValueError("--token-budget must be positive")
    if args.enable_packing and args.e3_system not in {"V6", "V7"}:
        raise ValueError("--enable-packing is supported only for V6 and V7")
    packing_enabled = args.enable_packing and args.e3_system in {"V6", "V7"}
    policy = _system_policy(args, accelerator)
    if packing_enabled:
        policy["token_budget"] = int(args.token_budget)
    # OpenVid's native dynamic bucket tokens include 234, which is divisible
    # by two but not by four. Keep V3 real SP while preserving every bucket.
    requested_sp_size = 2 if args.e3_system == "V3" else 1
    config_sp_size = int(cfg.get("sp_size", 1))
    if config_sp_size not in {1, requested_sp_size}:
        raise ValueError(f"config sp_size={config_sp_size} conflicts with {args.e3_system} sp_size={requested_sp_size}")
    cfg.sp_size = requested_sp_size
    validate_distributed_contract(
        packing_enabled=packing_enabled,
        sp_size=requested_sp_size,
        world_size=world_size,
    )
    cfg.model["enable_sequence_parallelism"] = requested_sp_size > 1
    dp_group, sp_group = _create_parallel_groups(requested_sp_size)
    cfg_dtype = cfg.get("dtype", "bf16")
    dtype = to_torch_dtype(cfg_dtype)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 1024))
    args.seed = seed
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    exp_name, exp_dir = define_experiment_workspace(cfg)
    _barrier()
    if rank == 0:
        os.makedirs(exp_dir, exist_ok=True)
        save_training_config(cfg.to_dict(), exp_dir)
    _barrier()

    logger = create_logger(exp_dir)
    logger.info("Portable DDP experiment directory created at %s", exp_dir)
    if rank == 0:
        tb_writer = create_tensorboard_writer(exp_dir)
    else:
        tb_writer = None

    formal_manifest_requested = args.work_manifest is not None or args.t5_cache is not None
    if (args.work_manifest is None) != (args.t5_cache is None):
        raise ValueError("--work-manifest and --t5-cache are required together")
    dataset = build_module(cfg.dataset, DATASETS)
    manifest_loader = None
    dataset_manifest_sha256 = None
    t5_manifest_sha256 = None
    code_bundle_sha256 = None
    if formal_manifest_requested:
        dataset_manifest_path = args.dataset_manifest or args.manifest_path
        if dataset_manifest_path is None or not dataset_manifest_path.is_file():
            raise ValueError("formal E3 requires --dataset-manifest")
        dataset_manifest_sha256 = sha256_file(dataset_manifest_path)
        t5_manifest_path = args.t5_cache / "T5_FEATURE_MANIFEST.json"
        if not t5_manifest_path.is_file():
            raise ValueError("formal E3 T5 cache misses T5_FEATURE_MANIFEST.json")
        t5_manifest_sha256 = sha256_file(t5_manifest_path)
        code_bundle_sha256 = _require_sha256("--code-bundle-sha256", args.code_bundle_sha256)
        if args.run_id is None:
            args.run_id = f"e3_{args.e3_system.lower()}_seed{seed}"
        work_manifest = WorkManifest.load(args.work_manifest)
        t5_cache = T5FeatureCache.open(args.t5_cache)
        manifest_loader = ManifestSampleLoader(
            dataset,
            work_manifest,
            t5_cache,
            rank=dist.get_rank(dp_group),
            world_size=dist.get_world_size(dp_group),
        )
        dataloader = None
        sampler = manifest_loader
    else:
        dataloader, sampler = prepare_dataloader(
            dataset=dataset,
            batch_size=cfg.get("batch_size", None),
            num_workers=cfg.get("num_workers", 0),
            seed=seed,
            shuffle=True,
            drop_last=True,
            pin_memory=False,
            process_group=dp_group,
            bucket_config=cfg.get("bucket_config", None),
            num_bucket_build_workers=cfg.get("num_bucket_build_workers", 1),
            shape_balancer_policy=policy,
        )
        _install_native_sampler_policy(sampler, policy)
    logger.info("Dataset contains %s samples across world_size=%s", len(dataset), world_size)

    text_encoder = build_module(cfg.get("text_encoder", None), MODELS, device=device, dtype=dtype)
    if text_encoder is not None:
        text_encoder_output_dim = text_encoder.output_dim
        text_encoder_model_max_length = text_encoder.model_max_length
    else:
        text_encoder_output_dim = cfg.get("text_encoder_output_dim", 4096)
        text_encoder_model_max_length = cfg.get("text_encoder_model_max_length", 300)

    vae = build_module(cfg.get("vae", None), MODELS)
    if vae is not None:
        vae = vae.to(device, dtype).eval()
        requires_grad(vae, False)
        input_size = (dataset.num_frames, *dataset.image_size)
        latent_size = vae.get_latent_size(input_size)
        vae_out_channels = vae.out_channels
    else:
        latent_size = (None, None, None)
        vae_out_channels = cfg.get("vae_out_channels", 4)

    model = (
        build_module(
            cfg.model,
            MODELS,
            input_size=latent_size,
            in_channels=vae_out_channels,
            caption_channels=text_encoder_output_dim,
            model_max_length=text_encoder_model_max_length,
            enable_sequence_parallelism=requested_sp_size > 1,
        )
        .to(device, dtype)
        .train()
    )
    if cfg.get("grad_checkpoint", False):
        set_grad_checkpoint(model)
    ema_model = None
    if formal_manifest_requested:
        ema_model = copy.deepcopy(model).eval()
        requires_grad(ema_model, False)

    packed_model = None
    if packing_enabled:
        from integrations.opensora.e3_packed_stdit import PackedSTDiT3Adapter
        from integrations.opensora.native_batch_packing import NativeBatchPackedModel
        from shape_balancer.e3_stdit_packing import PackedLayout

        def layout_factory(base_model: Any, samples: list[Any]) -> Any:
            grids = [tuple(int(value) for value in base_model.get_dynamic_size(sample)) for sample in samples]
            return PackedLayout.from_grids(grids)

        def adapter_factory(base_model: Any, *, attention_backend: str) -> Any:
            return PackedSTDiT3Adapter(
                base_model,
                attention_backend=attention_backend,
                gradient_checkpointing=bool(cfg.get("grad_checkpoint", False)),
            )

        packed_model = NativeBatchPackedModel(
            model,
            adapter_factory=adapter_factory,
            layout_factory=layout_factory,
            attention_backend=attention_backend_for(accelerator, packing_enabled=True),
        )
    training_model = packed_model if packing_enabled else model
    if world_size > 1:
        ddp_kwargs = dict(broadcast_buffers=False, find_unused_parameters=False)
        if accelerator in {"cuda", "npu"}:
            training_model = DDP(
                training_model,
                device_ids=[local_rank],
                process_group=dp_group,
                **ddp_kwargs,
            )
        else:
            training_model = DDP(training_model, process_group=dp_group, **ddp_kwargs)

    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.get("lr", 1e-4),
        weight_decay=cfg.get("weight_decay", 0.0),
        eps=cfg.get("adam_eps", 1e-8),
    )
    mask_generator = PortableMaskGenerator(cfg.mask_ratios) if cfg.get("mask_ratios", None) is not None else None

    step_metrics: list[dict[str, Any]] = []
    global_step = 0
    manifest_hash = _sha256(args.work_manifest or args.manifest_path)
    if args.resume_from is not None:
        if manifest_loader is not None:
            assert ema_model is not None
            assert dataset_manifest_sha256 is not None
            assert manifest_hash is not None
            assert t5_manifest_sha256 is not None
            assert code_bundle_sha256 is not None
            global_step = _load_formal_checkpoint(
                args.resume_from,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                loader=manifest_loader,
                args=args,
                dataset_manifest_sha256=dataset_manifest_sha256,
                work_manifest_sha256=manifest_hash,
                t5_manifest_sha256=t5_manifest_sha256,
                code_bundle_sha256=code_bundle_sha256,
            )
        else:
            global_step = _load_checkpoint(
                args.resume_from, model=model, optimizer=optimizer, sampler=sampler, args=args
            )
        logger.info("Resumed native E3 checkpoint %s at global_step=%s", args.resume_from, global_step)

    if manifest_loader is not None:
        if manifest_hash is None:
            raise RuntimeError("formal manifest hash is missing")
        assert ema_model is not None
        assert dataset_manifest_sha256 is not None
        assert t5_manifest_sha256 is not None
        assert code_bundle_sha256 is not None
        return _run_manifest_training(
            args=args,
            cfg=cfg,
            loader=manifest_loader,
            scheduler=scheduler,
            vae=vae,
            training_model=training_model,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            dp_group=dp_group,
            rank=rank,
            world_size=world_size,
            device=device,
            dtype=dtype,
            packing_enabled=packing_enabled,
            packed_model=packed_model,
            accelerator=accelerator,
            policy=policy,
            manifest_hash=manifest_hash,
            dataset_manifest_sha256=dataset_manifest_sha256,
            t5_manifest_sha256=t5_manifest_sha256,
            code_bundle_sha256=code_bundle_sha256,
            global_step=global_step,
            logger=logger,
            tb_writer=tb_writer,
            exp_dir=exp_dir,
        )

    for batch in _repeat_dataloader(dataloader, sampler, start_step=global_step, max_steps=args.max_steps):
        if global_step >= args.max_steps:
            break

        total_timer = Timer(accelerator)
        with total_timer:
            with Timer(accelerator) as move_timer:
                x = batch.pop("video").to(device, dtype)
                y = batch.pop("text")
            _phase_barrier(args.phase_barriers)

            with Timer(accelerator) as encode_timer:
                with torch.no_grad():
                    if cfg.get("load_video_features", False):
                        x = x.to(device, dtype)
                    else:
                        x = vae.encode(x)
                    if cfg.get("load_text_features", False):
                        model_args = {"y": y.to(device, dtype)}
                        mask = batch.pop("mask")
                        if isinstance(mask, torch.Tensor):
                            mask = mask.to(device)
                        model_args["mask"] = mask
                        if args.t5_cache is not None:
                            validate_real_t5_model_args(
                                model_args, text_conditioning="real_t5_cache"
                            )
                    else:
                        model_args = text_encoder.encode(y)
            _phase_barrier(args.phase_barriers)

            with Timer(accelerator) as mask_timer:
                x_mask = None
                if mask_generator is not None:
                    x_mask = mask_generator.get_masks(x)
                    model_args["x_mask"] = x_mask
            _phase_barrier(args.phase_barriers)

            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    model_args[key] = value.to(device, dtype)

            with Timer(accelerator) as diffusion_timer:
                loss_dict = scheduler.training_losses(training_model, x, model_args, mask=x_mask)
                loss = loss_dict["loss"].mean()
            _phase_barrier(args.phase_barriers)

            with Timer(accelerator) as backward_timer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            _phase_barrier(args.phase_barriers)

        reduced_loss = _all_reduce_mean(loss.detach().float()).item()
        metric = {
            "step": global_step,
            "move_data_s": round(move_timer.elapsed, 4),
            "encode_s": round(encode_timer.elapsed, 4),
            "mask_s": round(mask_timer.elapsed, 4),
            "diffusion_s": round(diffusion_timer.elapsed, 4),
            "backward_s": round(backward_timer.elapsed, 4),
            "total_s": round(total_timer.elapsed, 4),
            "loss": round(float(reduced_loss), 6),
            "sample_count": int(x.shape[0]) * world_size,
            "pack_size": int(packed_model.last_pack_size) if packed_model is not None else 1,
            "packed_execution": packing_enabled,
            "attention_backend": (
                attention_backend_for(accelerator, packing_enabled=True)
                if packing_enabled
                else "native_dense"
            ),
            "text_conditioning": "real_t5_cache" if args.t5_cache is not None else "config_default",
            "per_sample_total_s": round(total_timer.elapsed / (int(x.shape[0]) * world_size), 6),
        }
        step_metrics.append(metric)

        if rank == 0 and ((global_step + 1) % args.log_every == 0):
            logger.info(
                "Step %s | loss=%.6f | move=%.3fs encode=%.3fs diffusion=%.3fs backward=%.3fs total=%.3fs",
                global_step,
                reduced_loss,
                move_timer.elapsed,
                encode_timer.elapsed,
                diffusion_timer.elapsed,
                backward_timer.elapsed,
                total_timer.elapsed,
            )
            if tb_writer is not None:
                tb_writer.add_scalar("loss", reduced_loss, global_step)
                tb_writer.add_scalar("timing/move_data_s", move_timer.elapsed, global_step)
                tb_writer.add_scalar("timing/encode_s", encode_timer.elapsed, global_step)
                tb_writer.add_scalar("timing/diffusion_s", diffusion_timer.elapsed, global_step)
                tb_writer.add_scalar("timing/backward_s", backward_timer.elapsed, global_step)
                tb_writer.add_scalar("timing/total_s", total_timer.elapsed, global_step)
        global_step += 1
        if global_step in args.stage_checkpoint_steps:
            if args.stage_checkpoint_dir is None:
                raise ValueError("--stage-checkpoint-dir is required when --stage-checkpoint-steps are requested")
            if rank == 0:
                checkpoint_path = args.stage_checkpoint_dir / f"stage_step_{global_step:07d}.pt"
                _save_checkpoint(
                    checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    sampler=sampler,
                    completed_steps=global_step,
                    args=args,
                    policy=policy,
                    manifest_hash=manifest_hash,
                )
                logger.info("Saved E6 stage checkpoint %s", checkpoint_path)
            _barrier()

    summary = {
        "rc": 0,
        "world_size": world_size,
        "accelerator": accelerator,
        "phase_barriers": args.phase_barriers,
        "e3_system": f"{args.e3_system}_PACK" if packing_enabled else args.e3_system,
        "seed": seed,
        "policy": policy,
        "manifest_sha256": manifest_hash,
        "steps": len(step_metrics),
        "mean_skip0": _mean_skip0(step_metrics),
        "throughput_skip0": _throughput_skip0(step_metrics),
        "step_metrics": step_metrics,
    }
    metrics_path = args.metrics_path or (Path(exp_dir) / "portable_metrics.json")
    if rank == 0:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"wrote {metrics_path}")

    _barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

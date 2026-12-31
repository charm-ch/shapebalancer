"""Launch an isolated paired E3 packing smoke without proxy fallbacks.

The actual OpenSora training integration is deliberately loaded only after the
runner has validated its output root.  This keeps plan and artifact helpers
usable in local tests without importing PyTorch, torch_npu, or OpenSora.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Mapping, Sequence

from shape_balancer.e3_pack_plan import PackPlan, PackSample, plan_signature
from shape_balancer.e3_full_work import (
    build_work_items,
    flatten_work_ids,
    load_work_manifest,
    plan_complete_work,
    logical_batch_waves,
    load_logical_batch_schedule,
    partition_logical_batch,
    partition_logical_batch_packs,
    save_logical_batch_schedule,
    rotate_waves,
    save_work_manifest,
)

from integrations.opensora.audit_e3_packing_smoke import TND_BACKEND, validate_output_root
from integrations.opensora.e3_full_checkpoint import (
    checkpoint_thresholds,
    reached_checkpoint_thresholds,
    reached_checkpoint_steps,
    save_full_checkpoint,
)
from integrations.opensora.reproducibility import deterministic_python_rng, sample_seed


DEFAULT_TOKEN_BUDGET = 660480
DEFAULT_PACKING_WINDOW = 16
DEFAULT_SEED = 2027
DEFAULT_WARMUP_STEPS = 3
DEFAULT_MEASURED_STEPS = 20
DEFAULT_MODEL_TYPE = "STDiT3-XL/2"
DEFAULT_VAE_TYPE = "OpenSoraVAE_V1_2"
DEFAULT_SCHEDULER_TYPE = "rflow"
FORMAL_BUCKET_FRAMES = (1, 16, 51)
SINGLETON_TND_BACKEND = f"{TND_BACKEND}.singleton"
NATIVE_SP_BACKEND = "opensora.native_sequence_parallel"


@dataclass(frozen=True)
class VariantConfig:
    system: str
    planner_mode: str
    execution: str
    sp_size: int = 1


@dataclass(frozen=True)
class RuntimeAssets:
    opensora_root: Path
    manifest: Path
    model_checkpoint: Path
    vae_checkpoint: Path
    spatial_vae_checkpoint: Path


@dataclass
class OpenSoraRuntime:
    torch: Any
    dist: Any
    model: Any
    vae: Any
    scheduler: Any
    dataset: Any
    adapter_factory: Callable[..., Any]
    device: Any
    rank: int
    world_size: int
    data_parallel_group: Any = None
    sequence_parallel_group: Any = None
    data_parallel_size: int = 1
    data_parallel_rank: int = 0
    sp_size: int = 1


@dataclass
class RepairedOnlineState:
    schedule: list[list[PackSample]]
    planner: Any
    meta_model: Any
    meta_sources: list[Any]
    output_dir: Path


def parallel_group_ranks(
    *, world_size: int, sp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    if world_size <= 0 or sp_size <= 0 or world_size % sp_size:
        raise ValueError("world size must be positive and divisible by SP size")
    data_parallel_size = world_size // sp_size
    sp_groups = tuple(
        tuple(range(dp_rank * sp_size, (dp_rank + 1) * sp_size))
        for dp_rank in range(data_parallel_size)
    )
    dp_groups = tuple(
        tuple(dp_rank * sp_size + sp_rank for dp_rank in range(data_parallel_size))
        for sp_rank in range(sp_size)
    )
    return sp_groups, dp_groups


def representative_rank_indices(world_size: int, *, sp_size: int) -> tuple[int, ...]:
    sp_groups, _ = parallel_group_ranks(world_size=world_size, sp_size=sp_size)
    return tuple(group[0] for group in sp_groups)


def execution_backend(config: VariantConfig) -> str:
    if config.execution == "packed":
        return TND_BACKEND
    if config.execution == "sequence_parallel":
        return NATIVE_SP_BACKEND
    return SINGLETON_TND_BACKEND


VARIANTS = {
    "V1": VariantConfig("V1", "native", "sequential"),
    "V2": VariantConfig("V2", "manual", "sequential"),
    "V3": VariantConfig("V3", "sp_only", "sequence_parallel", sp_size=2),
    "V4": VariantConfig("V4", "greedy", "sequential"),
    "V5": VariantConfig("V5", "lookahead", "sequential"),
    "V6_PACK": VariantConfig("V6_PACK", "naive", "packed"),
    "V7_PACK": VariantConfig("V7_PACK", "cost_aware", "packed"),
    "V7_NO_PACK": VariantConfig("V7_NO_PACK", "cost_aware", "sequential"),
}

PHASE_TIME_FIELDS = (
    "data_load_time_ms",
    "vae_encode_time_ms",
    "batch_prepare_time_ms",
    "compute_time_ms",
    "hccl_time_ms",
    "optimizer_time_ms",
    "step_time_ms",
    "unattributed_time_ms",
)


def variant_config(system: str) -> VariantConfig:
    try:
        return VARIANTS[system]
    except KeyError as exc:
        raise ValueError(f"unknown packing smoke system: {system}") from exc


def validate_full_work_contract(
    rows: Iterable[Mapping[str, Any] | Any],
    *,
    expected_size: int,
    expected_work_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    rows = list(rows)
    work_ids = [
        str(row["work_id"] if isinstance(row, Mapping) else row.work_id)
        for row in rows
    ]
    unique_ids = set(work_ids)
    expected_label = f"{expected_size:,} unique work IDs"
    if len(rows) != expected_size or len(unique_ids) != expected_size:
        raise ValueError(
            f"full-work contract requires {expected_label}; "
            f"got {len(rows):,} rows and {len(unique_ids):,} unique IDs"
        )
    if expected_work_ids is not None and unique_ids != {str(value) for value in expected_work_ids}:
        raise ValueError("full-work manifest membership differs from the shared work IDs")
    return {
        "rows": len(rows),
        "unique_work_ids": len(unique_ids),
        "work_ids_sha256": hashlib.sha256(
            "\n".join(sorted(unique_ids)).encode("utf-8")
        ).hexdigest(),
    }


def validate_partial_work_contract(
    rows: Iterable[Mapping[str, Any] | Any],
    *,
    full_work_ids: Iterable[str],
) -> dict[str, Any]:
    rows = list(rows)
    work_ids = [
        str(row["work_id"] if isinstance(row, Mapping) else row.work_id)
        for row in rows
    ]
    unique_ids = set(work_ids)
    full_ids = {str(value) for value in full_work_ids}
    if not work_ids or len(work_ids) != len(unique_ids):
        raise ValueError("fixed-step work must contain unique work IDs")
    if not unique_ids.issubset(full_ids):
        raise ValueError("fixed-step work IDs are not a subset of the full manifest")
    return {
        "rows": len(work_ids),
        "unique_work_ids": len(unique_ids),
        "dataset_size": len(full_ids),
        "dataset_coverage_pct": len(unique_ids) / len(full_ids) * 100.0,
        "work_ids_sha256": hashlib.sha256(
            "\n".join(sorted(unique_ids)).encode("utf-8")
        ).hexdigest(),
    }


def summarize_phase_times(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot summarize empty phase timings")
    result: dict[str, dict[str, float | int]] = {}
    for field in PHASE_TIME_FIELDS:
        values = [float(row[field]) for row in rows]
        result[field] = _summarize_values(values)
        per_sample_field = field.replace("_time_ms", "_per_sample_time_ms")
        result[per_sample_field] = _summarize_values(
            [value / int(row["sample_count"]) for value, row in zip(values, rows)]
        )
    return result


def _summarize_values(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(float(value) for value in values)
    if not ordered or not all(math.isfinite(value) for value in ordered):
        raise ValueError("phase timings must be finite and non-empty")
    return {
        "count": len(ordered),
        "mean": mean(ordered),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def serialize_pack_plan(plan: PackPlan) -> dict[str, Any]:
    """Return a stable JSON payload that V7_NO_PACK can replay exactly."""
    return {
        "mode": plan.mode,
        "token_budget": plan.token_budget,
        "total_tokens": plan.total_tokens,
        "signature": plan_signature(plan),
        "samples": [asdict(sample) for sample in plan.samples],
    }


def replay_v7_no_pack(payload: Mapping[str, Any]) -> PackPlan:
    """Restore a saved V7 cost-aware plan without invoking a planner."""
    if payload.get("mode") != "cost_aware":
        raise ValueError("V7_NO_PACK replay requires a cost_aware V7 PackPlan")
    return deserialize_pack_plan(payload)


def deserialize_pack_plan(payload: Mapping[str, Any]) -> PackPlan:
    samples = tuple(PackSample(**sample) for sample in payload.get("samples", ()))
    if not samples:
        raise ValueError("serialized PackPlan must contain samples")
    mode = str(payload.get("mode"))
    if mode not in {"native", "manual", "sp_only", "greedy", "lookahead", "naive", "cost_aware"}:
        raise ValueError(f"unsupported serialized PackPlan mode: {mode}")
    plan = PackPlan(
        samples=samples,
        total_tokens=int(payload["total_tokens"]),
        token_budget=int(payload["token_budget"]),
        mode=mode,
    )
    if plan.total_tokens != sum(sample.token_count for sample in plan.samples):
        raise ValueError("serialized PackPlan total_tokens does not match samples")
    if plan.total_tokens > plan.token_budget:
        raise ValueError("serialized PackPlan exceeds token_budget")
    if payload.get("signature") != plan_signature(plan):
        raise ValueError("serialized PackPlan signature does not match samples")
    return plan


def build_summary(
    variant: VariantConfig,
    traces: Iterable[Mapping[str, Any]],
    *,
    wall_time_s: float,
    backend: str,
    manifest_sha256: str | None = None,
    fallback: bool = False,
    oom: bool = False,
) -> dict[str, Any]:
    """Build the exact summary schema consumed by audit_e3_packing_smoke."""
    rows = list(traces)
    if not rows:
        raise ValueError("cannot summarize an empty measured trace")
    if wall_time_s <= 0.0:
        raise ValueError("wall_time_s must be positive")
    losses = [float(row["loss"]) for row in rows]
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError("measured losses must be finite")
    samples = sum(int(row["sample_count"]) for row in rows)
    latent_tokens = sum(int(row["latent_tokens"]) for row in rows)
    summary = {
        "system": variant.system,
        "backend": backend,
        "planner_mode": variant.planner_mode,
        "execution": variant.execution,
        "mean_pack_size": mean(float(row["pack_size"]) for row in rows),
        "samples": samples,
        "latent_tokens": latent_tokens,
        "optimizer_updates": sum(int(row["optimizer_update"]) for row in rows),
        "losses": losses,
        "plan_signatures": [str(row["plan_signature"]) for row in rows],
        "wall_time_s": float(wall_time_s),
        "step_times_ms": [float(row["step_time_ms"]) for row in rows],
        "per_sample_times_ms": [float(row["per_sample_time_ms"]) for row in rows],
        "gradient_sketches": [row["gradient_sketch"] for row in rows if "gradient_sketch" in row],
        "oom": bool(oom),
        "fallback": bool(fallback),
        "samples_per_hour": samples / wall_time_s * 3600.0,
        "latent_tokens_per_second": latent_tokens / wall_time_s,
    }
    if manifest_sha256 is not None:
        summary["manifest_sha256"] = manifest_sha256
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmup-steps", type=_positive_int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--measured-steps", type=_positive_int, default=DEFAULT_MEASURED_STEPS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--opensora-root", type=Path, default=None)
    parser.add_argument("--vae-checkpoint", type=Path, default=None)
    parser.add_argument("--spatial-vae-checkpoint", type=Path, default=None)
    parser.add_argument("--replay-plans", type=Path, default=None)
    parser.add_argument("--token-budget", type=_positive_int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--packing-window", type=_positive_int, default=DEFAULT_PACKING_WINDOW)
    parser.add_argument("--full-work-manifest", type=Path, default=None)
    parser.add_argument("--full-dataset-size", type=_positive_int, default=None)
    parser.add_argument("--shared-schedule", type=Path, default=None)
    parser.add_argument("--checkpoint-samples", type=_sample_thresholds, default=None)
    parser.add_argument("--max-global-steps", type=_positive_int, default=None)
    parser.add_argument("--checkpoint-steps", type=_sample_thresholds, default=None)
    parser.add_argument("--repaired-stack", action="store_true")
    parser.add_argument("--lookahead-horizon", type=_positive_int, default=4)
    parser.add_argument("--meta-source", action="append", type=Path, default=[])
    parser.add_argument("--mpc-update-interval", type=_positive_int, default=100)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_full_mode_args(args)
    output_dir = validate_output_root(args.output_dir)
    config = variant_config(args.system)
    assets = _resolve_runtime_assets(args)
    runtime = _load_open_sora_runtime(assets, seed=args.seed, config=config)
    _prepare_output_dir(output_dir, runtime)
    if runtime.rank == 0:
        _write_json(output_dir / "command.json", _command_record(args, config))
        if args.repaired_stack:
            _write_json(
                output_dir / "planner_contract.json",
                repaired_planner_contract(args, config),
            )
    _write_json(output_dir / f"environment.rank{runtime.rank}.json", _environment_record(runtime))
    return _run_runtime(runtime, args, config, output_dir)


def repaired_planner_contract(
    args: argparse.Namespace, config: VariantConfig
) -> dict[str, Any]:
    if not args.repaired_stack:
        raise ValueError("repaired planner contract requires --repaired-stack")
    return {
        "schema_version": 1,
        "system": config.system,
        "repaired_stack": True,
        "planning_mode": (
            "native_fixed_schedule"
            if config.system == "V1"
            else "online_receding_horizon"
        ),
        "lookahead_horizon": args.lookahead_horizon,
        "token_budget": args.token_budget,
        "logical_batch_size": 16,
        "mpc_update_interval": args.mpc_update_interval,
        "meta_source_count": len(args.meta_source),
        "fixed_work_membership": True,
        "cross_step_movement": False,
    }


def _resolve_runtime_assets(args: argparse.Namespace) -> RuntimeAssets:
    values = {
        "opensora_root": args.opensora_root,
        "manifest": args.manifest,
        "model_checkpoint": args.checkpoint,
        "vae_checkpoint": args.vae_checkpoint,
        "spatial_vae_checkpoint": args.spatial_vae_checkpoint,
    }
    missing = [name.replace("_", "-") for name, value in values.items() if value is None]
    if missing:
        raise RuntimeError(
            "formal OpenSora assets are required; missing " + ", ".join(f"--{name}" for name in missing)
        )
    normalized = {name: Path(value).expanduser().resolve() for name, value in values.items()}
    missing_paths = [str(path) for path in normalized.values() if not path.exists()]
    if missing_paths:
        raise RuntimeError("formal OpenSora asset paths do not exist: " + ", ".join(missing_paths))
    return RuntimeAssets(**normalized)


def _load_open_sora_runtime(
    assets: RuntimeAssets | None = None,
    *,
    seed: int = DEFAULT_SEED,
    config: VariantConfig | None = None,
) -> OpenSoraRuntime:
    """Build the formal STDiT/VAE/RFlow runtime, with no proxy alternative."""
    try:
        import torch
        import torch.distributed as dist
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("OpenSora runtime dependencies require PyTorch and torch_npu") from exc
    if assets is None:
        raise RuntimeError("OpenSora runtime dependencies require explicit formal asset paths")
    if config is None:
        raise RuntimeError("OpenSora runtime requires an explicit E3 variant configuration")
    if str(assets.opensora_root) not in sys.path:
        sys.path.insert(0, str(assets.opensora_root))
    try:
        from v7_runtime.colossalai_compat import install_colossalai_stub

        install_colossalai_stub(torch)
        from opensora.datasets.datasets import VariableVideoTextDataset
        from opensora.registry import MODELS, SCHEDULERS, build_module
        from integrations.opensora.e3_packed_stdit import PackedSTDiT3Adapter
    except ImportError as exc:
        raise RuntimeError("OpenSora runtime dependencies could not import the formal STDiT/VAE/RFlow stack") from exc
    if not hasattr(PackedSTDiT3Adapter, "forward_packed") or not hasattr(PackedSTDiT3Adapter, "forward_sequential"):
        raise RuntimeError("PackedSTDiT3Adapter lacks the required paired execution hooks")
    _initialize_hccl(torch, dist)
    device = _npu_device(torch, dist)
    _seed_runtime(torch, seed, dist)
    data_parallel_group, sequence_parallel_group = _create_parallel_groups(
        dist, sp_size=config.sp_size
    )
    data_parallel_size = dist.get_world_size(data_parallel_group)
    data_parallel_rank = dist.get_rank(data_parallel_group)
    dtype = torch.bfloat16
    model = build_module(
        {
            "type": DEFAULT_MODEL_TYPE,
            "from_pretrained": str(assets.model_checkpoint),
            "qk_norm": True,
            "enable_flash_attn": False,
            "enable_layernorm_kernel": False,
            "freeze_y_embedder": True,
            "skip_y_embedder": True,
        },
        MODELS,
        input_size=(None, None, None),
        in_channels=4,
        caption_channels=4096,
        model_max_length=300,
        enable_sequence_parallelism=config.sp_size > 1,
    ).to(device, dtype).train()
    vae = build_module(
        {
            "type": DEFAULT_VAE_TYPE,
            "from_pretrained": str(assets.vae_checkpoint),
            "spatial_vae_path": str(assets.spatial_vae_checkpoint),
            "local_files_only": True,
            "micro_frame_size": 17,
            "micro_batch_size": 1,
        },
        MODELS,
    ).to(device, dtype).eval()
    scheduler = build_module(
        {"type": DEFAULT_SCHEDULER_TYPE, "use_timestep_transform": False, "sample_method": "uniform"},
        SCHEDULERS,
    )
    dataset = VariableVideoTextDataset(
        data_path=str(assets.manifest),
        transform_name="resize_crop",
        dummy_text_feature=True,
    )
    return OpenSoraRuntime(
        torch=torch,
        dist=dist,
        model=model,
        vae=vae,
        scheduler=scheduler,
        dataset=dataset,
        adapter_factory=PackedSTDiT3Adapter,
        device=device,
        rank=dist.get_rank() if dist.is_initialized() else 0,
        world_size=dist.get_world_size() if dist.is_initialized() else 1,
        data_parallel_group=data_parallel_group,
        sequence_parallel_group=sequence_parallel_group,
        data_parallel_size=data_parallel_size,
        data_parallel_rank=data_parallel_rank,
        sp_size=config.sp_size,
    )


def _run_runtime(
    runtime: OpenSoraRuntime, args: argparse.Namespace, config: VariantConfig, output_dir: Path
) -> int:
    plans_path = output_dir / "plans" / f"rank{runtime.rank}.jsonl"
    online_state = None
    if getattr(args, "repaired_stack", False):
        online_state = _prepare_repaired_online_state(
            runtime, args, config, output_dir
        )
        plans = None
    elif args.full_work_manifest is not None:
        plans = _prepare_full_runtime_plans(runtime, args, config, output_dir)
    elif config.system == "V7_NO_PACK" and args.replay_plans is not None:
        plans = load_replay_plans(
            _rank_replay_path(args.replay_plans, runtime.rank),
            expected_steps=None,
        )
        persist_pack_plans(plans_path, enumerate(plans))
    elif config.system == "V7_NO_PACK":
        if args.replay_plans is None:
            raise RuntimeError("V7_NO_PACK requires --replay-plans from the paired V7_PACK run")
        plans = load_replay_plans(
            _rank_replay_path(args.replay_plans, runtime.rank),
            expected_steps=args.warmup_steps + args.measured_steps,
        )
        persist_pack_plans(plans_path, enumerate(plans))
    else:
        plans = _plan_formal_dataset(runtime, args, config)
        if config.system in {"V1", "V6_PACK", "V7_PACK"}:
            persist_pack_plans(plans_path, enumerate(plans))
    cumulative_samples = None
    if getattr(args, "repaired_stack", False):
        max_steps = args.max_global_steps or len(online_state.schedule)
        cumulative_samples = [16 * (step + 1) for step in range(max_steps)]
    elif args.full_work_manifest is not None:
        cumulative_samples = _global_cumulative_samples(
            output_dir / "plans", runtime.world_size, sp_size=getattr(config, "sp_size", 1)
        )
        plans, cumulative_samples = _limit_full_execution(
            plans,
            cumulative_samples,
            max_global_steps=getattr(args, "max_global_steps", None),
        )
    _barrier(runtime.dist)
    run_start = time.perf_counter()
    traces = _execute_smoke(
        runtime,
        args,
        config,
        plans,
        cumulative_samples=cumulative_samples,
        checkpoint_root=output_dir / "checkpoints",
        online_state=online_state,
    )
    if not all(math.isfinite(float(row["loss"])) for row in traces):
        raise RuntimeError("full execution produced a non-finite loss")
    _barrier(runtime.dist)
    fixed_work_wall_time_s = time.perf_counter() - run_start
    measured = traces[args.warmup_steps :]
    rank_summary = build_summary(
        config,
        measured,
        wall_time_s=fixed_work_wall_time_s,
        backend=execution_backend(config),
        manifest_sha256=_sha256(args.manifest),
    )
    rank_summary["fixed_work_wall_time_s"] = fixed_work_wall_time_s
    rank_summary["measured_samples"] = sum(int(row["sample_count"]) for row in measured)
    rank_summary["phase_times"] = summarize_phase_times(measured)
    _write_jsonl(output_dir / "traces" / f"rank{runtime.rank}.jsonl", traces)
    _write_json(output_dir / "summaries" / f"rank{runtime.rank}.json", rank_summary)
    _barrier(runtime.dist)
    if runtime.rank == 0:
        summary = _aggregate_rank_traces(output_dir, config, args, runtime.world_size)
        if args.repaired_stack:
            summary["repaired_stack"] = True
            summary["lookahead_horizon"] = args.lookahead_horizon
            summary["mpc_update_interval"] = args.mpc_update_interval
            summary["meta_source_count"] = len(args.meta_source)
            summary["checkpoint_steps"] = list(args.checkpoint_steps or ())
            _write_repaired_plan_audit(output_dir, args, config)
        _write_json(output_dir / "summary.json", summary)
    _barrier(runtime.dist)
    return 0


def _write_repaired_plan_audit(
    output_dir: Path, args: argparse.Namespace, config: VariantConfig
) -> None:
    rows = [
        json.loads(line)
        for line in (output_dir / "planner_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_steps = args.max_global_steps or len(rows)
    if len(rows) != expected_steps:
        raise ValueError("repaired planner trace step count mismatch")
    pack_sizes = []
    heavy = [0] * args.world_size if hasattr(args, "world_size") else []
    if not heavy:
        heavy = [0] * len(rows[0]["rank_plans"])
    membership_mismatches = 0
    budget_violations = 0
    empty_rank_steps = 0
    for step, row in enumerate(rows):
        if int(row["step"]) != step:
            raise ValueError("repaired planner trace steps are not contiguous")
        planned = []
        for rank_index, rank in enumerate(row["rank_plans"]):
            if not rank:
                empty_rank_steps += 1
                continue
            for payload in rank:
                plan = deserialize_pack_plan(payload)
                planned.extend(sample.sample_id for sample in plan.samples)
                pack_sizes.append(len(plan.samples))
                budget_violations += int(plan.total_tokens > args.token_budget)
                heavy[rank_index] += int(
                    any(sample.frames == 51 for sample in plan.samples)
                )
        membership_mismatches += int(sorted(planned) != sorted(row["work_ids"]))
    mpc_rows = []
    mpc_path = output_dir / "mpc_trace.jsonl"
    if mpc_path.exists():
        mpc_rows = [json.loads(line) for line in mpc_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    _write_json(
        output_dir / "plan_audit.json",
        {
            "schema_version": 1,
            "system": config.system,
            "repaired_stack": True,
            "planning_mode": (
                "native_fixed_schedule"
                if config.system == "V1"
                else "online_receding_horizon"
            ),
            "lookahead_horizon": args.lookahead_horizon,
            "global_steps": len(rows),
            "logical_batch_size": 16,
            "membership_mismatches": membership_mismatches,
            "budget_violations": budget_violations,
            "empty_rank_steps": empty_rank_steps,
            "dynamic_pack_sizes": sorted(set(pack_sizes)),
            "mean_pack_size": sum(pack_sizes) / len(pack_sizes),
            "heavy_51_frame_counts_by_rank": heavy,
            "heavy_rank_count_spread": max(heavy) - min(heavy),
            "meta_source_count": len(args.meta_source),
            "warmup_adaptation_present": (output_dir / "warmup_adaptation.json").is_file(),
            "mpc_update_steps": [int(row["step"]) for row in mpc_rows],
            "forbidden_fallback": False,
        },
    )


def _prepare_repaired_online_state(
    runtime: OpenSoraRuntime,
    args: argparse.Namespace,
    config: VariantConfig,
    output_dir: Path,
) -> RepairedOnlineState:
    from shape_balancer.e3_online_planner import OnlineE3Planner

    schedule_path = Path(
        args.shared_schedule
        or (Path(args.full_work_manifest).parent / "logical_batch_schedule.jsonl")
    )
    schedule = load_logical_batch_schedule(schedule_path)
    if args.max_global_steps is not None and len(schedule) < args.max_global_steps:
        raise ValueError("shared schedule is shorter than --max-global-steps")
    planner = None
    meta_model = None
    meta_sources = []
    if runtime.rank == 0:
        predict_cost = None
        if config.system == "V7_PACK":
            from integrations.opensora.e3_meta_profiles import (
                export_meta_model,
                load_meta_sources,
                train_meta_model,
            )

            meta_sources = load_meta_sources(args.meta_source, target_seed=args.seed)
            meta_model = train_meta_model(meta_sources)
            _write_json(
                output_dir / "meta_source_manifest.json",
                {
                    "sources": [
                        {
                            "path": str(source.path),
                            "seed": source.seed,
                            "backend": source.backend,
                            "rows": source.rows,
                            "sha256": source.sha256,
                        }
                        for source in meta_sources
                    ]
                },
            )
            _write_json(
                output_dir / "meta_model.json",
                export_meta_model(meta_model, sources=meta_sources),
            )
            predict_cost = lambda sample: _predict_pack_sample(meta_model, sample)
        planner = OnlineE3Planner(
            system=config.system,
            world_size=runtime.world_size,
            token_budget=args.token_budget,
            lookahead_horizon=args.lookahead_horizon,
            predict_cost=predict_cost,
            mpc_update_interval=args.mpc_update_interval,
        )
    return RepairedOnlineState(
        schedule=schedule,
        planner=planner,
        meta_model=meta_model,
        meta_sources=meta_sources,
        output_dir=output_dir,
    )


def _predict_pack_sample(model: Any, sample: PackSample) -> float:
    from shape_balancer.cost_model import CostFeatures
    from shape_balancer.shapes import ShapeSpec

    shape = ShapeSpec(
        name=f"e3_{sample.frames}x{sample.height}x{sample.width}",
        shape_type="video",
        frames=sample.frames,
        height=sample.height,
        width=sample.width,
    )
    return float(model.predict(CostFeatures(shape=shape, batch_size=1)).step_time_ms)


def persist_pack_plans(path: Path, indexed_plans: Iterable[tuple[int, PackPlan]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for step, plan in indexed_plans:
            payload = {"step": int(step), "pack_plan": serialize_pack_plan(plan)}
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def persist_full_rank_waves(
    root: Path, waves: Iterable[Sequence[PackPlan | Sequence[PackPlan]]]
) -> None:
    waves = [list(wave) for wave in waves]
    if not waves:
        raise ValueError("full rank waves must not be empty")
    world_size = len(waves[0])
    if world_size <= 0 or any(len(wave) != world_size for wave in waves):
        raise ValueError("full rank waves must have a stable positive width")
    for rank in range(world_size):
        path = Path(root) / f"rank{rank}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for step, wave in enumerate(waves):
                value = wave[rank]
                plans = [value] if isinstance(value, PackPlan) else list(value)
                if not plans:
                    raise ValueError("every rank step must contain at least one PackPlan")
                payload = {
                    "step": step,
                    "pack_plans": [serialize_pack_plan(plan) for plan in plans],
                }
                handle.write(json.dumps(payload, sort_keys=True) + "\n")


def load_full_rank_plans(
    root: Path, rank: int, *, expected_steps: int | None = None
) -> list[list[PackPlan]]:
    path = Path(root) / f"rank{rank}.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("step", -1)) != len(rows):
                raise ValueError(f"full PackPlan step mismatch at line {line_number}")
            payloads = row.get("pack_plans")
            if payloads is None:
                payloads = [row["pack_plan"]]
            plans = [deserialize_pack_plan(payload) for payload in payloads]
            if not plans:
                raise ValueError(f"full rank step has no PackPlan at line {line_number}")
            rows.append(plans)
    if not rows:
        raise ValueError(f"full rank plan is empty: {path}")
    if expected_steps is not None and len(rows) != expected_steps:
        raise ValueError(f"full PackPlan count {len(rows)} does not match expected {expected_steps}")
    return rows


def load_full_rank_waves(
    root: Path,
    world_size: int,
    *,
    expected_steps: int | None = None,
) -> list[list[list[PackPlan]]]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    root = _full_replay_root(root)
    rank_plans = [
        load_full_rank_plans(root, rank, expected_steps=expected_steps)
        for rank in range(world_size)
    ]
    step_counts = {len(plans) for plans in rank_plans}
    if len(step_counts) != 1:
        raise ValueError("paired rank plans do not have equal global step counts")
    return [
        [rank_plans[rank][step] for rank in range(world_size)]
        for step in range(step_counts.pop())
    ]


def validate_paired_v7_waves(
    schedule: Sequence[Sequence[PackSample]],
    waves: Sequence[Sequence[Sequence[PackPlan]]],
    *,
    token_budget: int,
) -> dict[str, int]:
    if len(schedule) != len(waves):
        raise ValueError("paired V7 plan steps do not match the shared schedule")
    mixed_hw_packs = 0
    pack_count = 0
    for step, (samples, wave) in enumerate(zip(schedule, waves)):
        planned = [sample for rank_plans in wave for plan in rank_plans for sample in plan.samples]
        expected_ids = [sample.sample_id for sample in samples]
        actual_ids = [sample.sample_id for sample in planned]
        if sorted(actual_ids) != sorted(expected_ids) or len(actual_ids) != len(set(actual_ids)):
            raise ValueError(f"paired V7 plan membership differs at global step {step}")
        for rank_plans in wave:
            if not rank_plans:
                raise ValueError(f"paired V7 plan leaves an empty rank at global step {step}")
            for plan in rank_plans:
                if plan.mode != "cost_aware":
                    raise ValueError("paired V7 plans must use cost_aware mode")
                if plan.token_budget != token_budget or plan.total_tokens > token_budget:
                    raise ValueError("paired V7 plan violates the configured token budget")
                pack_count += 1
                mixed_hw_packs += int(
                    len({(sample.height, sample.width) for sample in plan.samples}) > 1
                )
    return {"pack_count": pack_count, "mixed_hw_pack_count": mixed_hw_packs}


def _global_cumulative_samples(
    root: Path, world_size: int, *, sp_size: int = 1
) -> list[int]:
    rank_plans = [load_full_rank_plans(root, rank) for rank in range(world_size)]
    step_counts = {len(plans) for plans in rank_plans}
    if len(step_counts) != 1:
        raise ValueError("full rank plans do not have equal global step counts")
    cumulative = []
    samples_seen = 0
    logical_ranks = representative_rank_indices(world_size, sp_size=sp_size)
    for step in range(step_counts.pop()):
        samples_seen += sum(
            len(plan.samples)
            for rank in logical_ranks
            for plan in rank_plans[rank][step]
        )
        cumulative.append(samples_seen)
    return cumulative


def _limit_full_execution(
    plans: Sequence[PackPlan],
    cumulative_samples: Sequence[int],
    *,
    max_global_steps: int | None,
) -> tuple[list[PackPlan], list[int]]:
    plans = list(plans)
    cumulative_samples = list(cumulative_samples)
    if len(plans) != len(cumulative_samples):
        raise ValueError("rank plans and cumulative sample schedule differ")
    if max_global_steps is None:
        return plans, cumulative_samples
    if len(plans) < max_global_steps:
        raise ValueError(
            f"full work schedule has {len(plans)} steps, fewer than requested {max_global_steps}"
        )
    return plans[:max_global_steps], cumulative_samples[:max_global_steps]


def load_replay_plans(path: Path, *, expected_steps: int | None = None) -> list[PackPlan]:
    if expected_steps is not None and expected_steps <= 0:
        raise ValueError("expected_steps must be positive")
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("step", -1)) != len(rows):
                raise ValueError(f"replay PackPlan step mismatch at line {line_no}")
            rows.append(replay_v7_no_pack(row["pack_plan"]))
    if expected_steps is not None and len(rows) != expected_steps:
        raise ValueError(f"replay PackPlan count {len(rows)} does not match expected {expected_steps}")
    if not rows:
        raise ValueError("replay PackPlan file is empty")
    return rows


def synchronize_gradients(model: Any, dist: Any, *, group: Any = None) -> None:
    """Average adapter-produced gradients because the adapter bypasses DDP.forward."""
    if not dist.is_available() or not dist.is_initialized():
        return
    world_size = dist.get_world_size() if group is None else dist.get_world_size(group)
    if world_size <= 1:
        return
    for parameter in model.parameters():
        if parameter.grad is not None:
            if group is None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            else:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=group)
            parameter.grad.div_(world_size)


def _plan_formal_dataset(
    runtime: OpenSoraRuntime, args: argparse.Namespace, config: VariantConfig
) -> list[PackPlan]:
    samples = _collect_pack_samples(runtime, args)
    plans = []
    cursor = runtime.rank % len(samples)
    for _ in range(args.warmup_steps + args.measured_steps):
        candidates = samples[cursor:] + samples[:cursor]
        plan = select_variant_plan(
            candidates,
            token_budget=args.token_budget,
            window=args.packing_window,
            config=config,
        )
        plans.append(plan)
        cursor = (cursor + len(plan.samples)) % len(samples)
    return plans


def _prepare_full_runtime_plans(
    runtime: OpenSoraRuntime,
    args: argparse.Namespace,
    config: VariantConfig,
    output_dir: Path,
) -> list[list[PackPlan]]:
    if config.system not in VARIANTS:
        raise ValueError(f"full-work mode does not support {config.system}")
    plans_root = output_dir / "plans"
    schedule_path = Path(args.shared_schedule or (Path(args.full_work_manifest).parent / "logical_batch_schedule.jsonl"))
    if runtime.rank == 0:
        rows = []
        for index in range(len(runtime.dataset)):
            source_frames, height, width = (
                int(value) for value in runtime.dataset.get_data_info(index)[:3]
            )
            rows.append(
                {
                    "source_id": str(index),
                    "num_frames": source_frames,
                    "height": height,
                    "width": width,
                }
            )
        items = build_work_items(
            rows,
            seed=args.seed,
            latent_size=lambda frames, height, width: runtime.vae.get_latent_size(
                [frames, height, width]
            ),
        )
        contract = validate_full_work_contract(items, expected_size=args.full_dataset_size)
        manifest_path = Path(args.full_work_manifest).expanduser().resolve()
        if manifest_path.exists():
            persisted = load_work_manifest(manifest_path)
            validate_full_work_contract(
                persisted,
                expected_size=args.full_dataset_size,
                expected_work_ids=(item.work_id for item in items),
            )
            if persisted != items:
                raise ValueError("persisted full-work manifest differs from the current seeded dataset")
            items = persisted
        else:
            save_work_manifest(manifest_path, items)

        if schedule_path.exists():
            schedule = load_logical_batch_schedule(schedule_path)
        else:
            schedule = logical_batch_waves(
                items,
                world_size=runtime.world_size,
                logical_batch_size=16,
                token_budget=args.token_budget,
            )
            save_logical_batch_schedule(schedule_path, schedule)
        planned_ids = [sample.sample_id.rsplit(":", 1)[0] for batch in schedule for sample in batch]
        validate_full_work_contract(
            ({"work_id": work_id} for work_id in planned_ids),
            expected_size=args.full_dataset_size,
            expected_work_ids=(item.work_id for item in items),
        )
        paired_audit = None
        if args.replay_plans is not None:
            waves = load_full_rank_waves(
                args.replay_plans,
                runtime.world_size,
                expected_steps=len(schedule),
            )
            paired_audit = validate_paired_v7_waves(
                schedule,
                waves,
                token_budget=args.token_budget,
            )
        else:
            waves = [
                partition_variant_batch(
                    batch,
                    world_size=runtime.world_size,
                    token_budget=args.token_budget,
                    config=config,
                )
                for batch in schedule
            ]
        logical_ranks = representative_rank_indices(
            runtime.world_size, sp_size=config.sp_size
        )
        for step, (batch, wave) in enumerate(zip(schedule, waves)):
            expected_ids = sorted(sample.sample_id for sample in batch)
            actual_ids = sorted(
                sample.sample_id
                for rank in logical_ranks
                for plan in wave[rank]
                for sample in plan.samples
            )
            if actual_ids != expected_ids or len(actual_ids) != len(set(actual_ids)):
                raise ValueError(
                    f"{config.system} plan membership differs at global step {step}"
                )
        persist_full_rank_waves(plans_root, waves)
        all_plans = [
            plan
            for wave in waves
            for rank in logical_ranks
            for plan in wave[rank]
        ]
        heavy_counts = [
            sum(
                any(max(sample.frames for sample in plan.samples) == 51 for plan in wave[rank])
                for wave in waves
            )
            for rank in range(runtime.world_size)
        ]
        _write_json(
            output_dir / "plan_audit.json",
            {
                **contract,
                "system": config.system,
                "source_manifest_sha256": _sha256(args.manifest),
                "full_work_manifest": str(manifest_path),
                "full_work_manifest_sha256": _sha256(manifest_path),
                "global_steps": len(waves),
                "logical_batch_size": 16,
                "dynamic_pack_sizes": sorted(
                    {len(plan.samples) for plan in all_plans}
                ),
                "packs_per_rank_step": sorted({len(rank) for wave in waves for rank in wave}),
                "mixed_hw_pack_count": sum(
                    len({(sample.height, sample.width) for sample in plan.samples}) > 1
                    for plan in all_plans
                ),
                "max_hw_grids_per_pack": max(
                    len({(sample.height, sample.width) for sample in plan.samples})
                    for plan in all_plans
                ),
                "paired_v7_plans": str(args.replay_plans) if args.replay_plans else None,
                "paired_v7_audit": paired_audit,
                "shared_schedule": str(schedule_path),
                "world_size": runtime.world_size,
                "data_parallel_size": runtime.world_size // config.sp_size,
                "sequence_parallel_size": config.sp_size,
                "heavy_51_frame_counts_by_rank": heavy_counts,
                "heavy_rank_count_spread": max(heavy_counts) - min(heavy_counts),
                "frame_counts": {
                    str(frames): sum(item.frames == frames for item in items)
                    for frames in FORMAL_BUCKET_FRAMES
                },
            },
        )
    _barrier(runtime.dist)
    return load_full_rank_plans(plans_root, runtime.rank)


def _plan_pack(samples: Sequence[PackSample], token_budget: int, window: int, mode: str) -> PackPlan:
    from shape_balancer.e3_pack_plan import plan_pack

    return plan_pack(samples, token_budget=token_budget, window=window, mode=mode)


def select_variant_plan(
    samples: Sequence[PackSample],
    *,
    token_budget: int,
    window: int,
    config: VariantConfig,
) -> PackPlan:
    if not samples:
        raise ValueError("variant planning requires at least one sample")
    if config.planner_mode == "native":
        sample = samples[0]
        if sample.token_count > token_budget:
            raise ValueError("native V1 sample exceeds token budget")
        return PackPlan(
            samples=(sample,),
            total_tokens=sample.token_count,
            token_budget=token_budget,
            mode="native",
        )
    return _plan_pack(samples, token_budget, window, config.planner_mode)


def partition_variant_batch(
    samples: Sequence[PackSample],
    *,
    world_size: int,
    token_budget: int,
    config: VariantConfig,
) -> list[list[PackPlan]]:
    """Map one fixed logical batch to physical ranks for an E3 variant."""
    if len(samples) != 16:
        raise ValueError("logical batch must contain 16 samples")
    if world_size <= 0 or world_size % config.sp_size:
        raise ValueError("world size must be divisible by the variant SP size")
    if config.system in {"V1", "V6_PACK", "V7_PACK", "V7_NO_PACK"}:
        return partition_logical_batch_packs(
            samples,
            world_size=world_size,
            token_budget=token_budget,
            mode=config.planner_mode,
        )

    data_parallel_size = world_size // config.sp_size
    if config.system == "V2":
        ordered = _manual_sample_order(samples, width=data_parallel_size)
    elif config.system == "V3":
        ordered = list(samples)
    elif config.system in {"V4", "V5"}:
        ordered = _greedy_sample_order(
            samples,
            width=data_parallel_size,
            horizon=1 if config.system == "V4" else 4,
        )
    else:
        raise ValueError(f"unsupported formal E3 system: {config.system}")

    lanes: list[list[PackPlan]] = [[] for _ in range(data_parallel_size)]
    for index, sample in enumerate(ordered):
        if sample.token_count > token_budget:
            raise ValueError(f"sample {sample.sample_id} exceeds the token budget")
        lanes[index % data_parallel_size].append(
            PackPlan(
                samples=(sample,),
                total_tokens=sample.token_count,
                token_budget=token_budget,
                mode=config.planner_mode,
            )
        )
    if any(not lane for lane in lanes):
        raise ValueError("variant partition left an empty data-parallel lane")
    if config.sp_size == 1:
        return lanes
    return [list(lanes[dp_rank]) for dp_rank in range(data_parallel_size) for _ in range(config.sp_size)]


def _manual_sample_order(samples: Sequence[PackSample], *, width: int) -> list[PackSample]:
    """V2 deterministic small/large matching, ported from the native sampler policy."""
    result: list[PackSample] = []
    for start in range(0, len(samples), width):
        wave = sorted(
            samples[start : start + width],
            key=lambda sample: (sample.predicted_cost, sample.sample_id),
        )
        while wave:
            result.append(wave.pop())
            if wave:
                result.append(wave.pop(0))
    return result


def _greedy_sample_order(
    samples: Sequence[PackSample], *, width: int, horizon: int
) -> list[PackSample]:
    """V4/V5 bounded-lookahead ordering, equivalent to the native bucket policy."""
    counts: Counter[tuple[int, int, int]] = Counter()
    result: list[PackSample] = []
    pending = list(samples)
    window_size = max(width, width * max(1, horizon))
    while pending:
        window = pending[:window_size]
        del pending[:window_size]
        while window:
            wave: list[PackSample] = []
            while window and len(wave) < width:
                target = (
                    sum(sample.predicted_cost for sample in wave) / len(wave)
                    if wave
                    else None
                )

                def score(sample: PackSample) -> tuple[float, int, str]:
                    balance = (
                        abs(sample.predicted_cost - target)
                        if target is not None
                        else -float(sample.predicted_cost)
                    )
                    bucket = (sample.frames, sample.height, sample.width)
                    return (balance, counts[bucket], sample.sample_id)

                chosen = min(window, key=score)
                window.remove(chosen)
                wave.append(chosen)
                counts[(chosen.frames, chosen.height, chosen.width)] += 1
            result.extend(wave)
    return result


def _same_spatial_grid(samples: Sequence[PackSample]) -> list[PackSample]:
    from shape_balancer.e3_pack_plan import same_spatial_grid

    return same_spatial_grid(samples)


def _collect_pack_samples(runtime: OpenSoraRuntime, args: argparse.Namespace) -> list[PackSample]:
    samples = []
    for index in range(len(runtime.dataset)):
        info = runtime.dataset.get_data_info(index)
        source_frames, height, width = (int(value) for value in info[:3])
        for frames in FORMAL_BUCKET_FRAMES:
            if frames > source_frames:
                continue
            latent_shape = runtime.vae.get_latent_size([frames, height, width])
            tokens = int(latent_shape[0] * latent_shape[1] * latent_shape[2])
            samples.append(PackSample(f"{index}:{frames}", tokens, frames, height, width, float(tokens)))
    if not samples:
        raise RuntimeError("formal OpenSora manifest produced no samples")
    return samples


def _execute_smoke(
    runtime: OpenSoraRuntime,
    args: argparse.Namespace,
    config: VariantConfig,
    plans: Sequence[PackPlan | Sequence[PackPlan]] | None,
    *,
    cumulative_samples: Sequence[int] | None = None,
    checkpoint_root: Path | None = None,
    online_state: RepairedOnlineState | None = None,
) -> list[dict[str, Any]]:
    torch = runtime.torch
    optimizer = torch.optim.AdamW(runtime.model.parameters(), lr=1e-4)
    adapter = (
        None
        if config.execution == "sequence_parallel"
        else runtime.adapter_factory(runtime.model, attention_backend="npu_tnd")
    )
    traces = []
    previous_samples = 0
    if online_state is not None:
        total_steps = len(cumulative_samples or ())
    else:
        if plans is None:
            raise ValueError("static execution requires plans")
        total_steps = len(plans)
    if cumulative_samples is not None and len(cumulative_samples) != total_steps:
        raise ValueError("global cumulative sample schedule differs from rank plan length")
    if cumulative_samples is not None and checkpoint_root is None:
        raise ValueError("full execution requires a checkpoint root")
    for step in range(total_steps):
        decision = None
        if online_state is not None:
            decision = _broadcast_online_decision(runtime, online_state, step)
            step_plans = list(decision["rank_plans"][runtime.rank])
        else:
            value = plans[step]
            step_plans = [value] if isinstance(value, PackPlan) else list(value)
        if not step_plans:
            raise ValueError("rank step must contain at least one PackPlan")
        local_samples = sum(len(plan.samples) for plan in step_plans)
        samples_seen = int(cumulative_samples[step]) if cumulative_samples is not None else None
        if samples_seen is None:
            global_samples = local_samples * runtime.data_parallel_size
        else:
            global_samples = samples_seen - previous_samples
        _, sequential_sample_scale = _full_gradient_scales(
            local_samples=local_samples,
            global_samples=global_samples,
            world_size=runtime.data_parallel_size,
        )
        _npu_synchronize(torch)
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        detached_losses = []
        data_load_time_ms = 0.0
        vae_encode_time_ms = 0.0
        batch_prepare_time_ms = 0.0
        compute_time_ms = 0.0
        for plan in step_plans:
            samples, model_args, targets, preparation_times = _load_plan_batch(
                runtime, args, plan, step
            )
            data_load_time_ms += preparation_times["data_load_time_ms"]
            vae_encode_time_ms += preparation_times["vae_encode_time_ms"]
            batch_prepare_time_ms += preparation_times["batch_prepare_time_ms"]

            _npu_synchronize(torch)
            layout_start = time.perf_counter()
            layout = _packed_layout(runtime.model, samples)
            _npu_synchronize(torch)
            batch_prepare_time_ms += (time.perf_counter() - layout_start) * 1000.0

            compute_start = time.perf_counter()
            if config.execution == "packed":
                assert adapter is not None
                outputs = adapter.forward_packed(samples, model_args, layout)
                pack_losses = [
                    _velocity_mse(torch, output, target)
                    for output, target in zip(outputs, targets)
                ]
                pack_loss = torch.stack(pack_losses).mean()
                packed_loss_scale = sequential_sample_scale * len(plan.samples)
                (pack_loss * packed_loss_scale).backward()
                detached_losses.extend(loss.detach() for loss in pack_losses)
            elif config.execution == "sequence_parallel":
                for sample, sample_args, target in zip(samples, model_args, targets):
                    output = runtime.model(sample, **sample_args)
                    sample_loss = _velocity_mse(torch, output, target)
                    (sample_loss * sequential_sample_scale).backward()
                    detached_losses.append(sample_loss.detach())
            else:
                assert adapter is not None
                for sample, sample_args, target in zip(samples, model_args, targets):
                    single_layout = _packed_layout(runtime.model, [sample])
                    output = adapter.forward_packed([sample], [sample_args], single_layout)[0]
                    sample_loss = _velocity_mse(torch, output, target)
                    (sample_loss * sequential_sample_scale).backward()
                    detached_losses.append(sample_loss.detach())
            _npu_synchronize(torch)
            compute_time_ms += (time.perf_counter() - compute_start) * 1000.0
        loss = torch.stack(detached_losses).mean()
        _npu_synchronize(torch)
        hccl_start = time.perf_counter()
        synchronize_gradients(
            runtime.model, runtime.dist, group=runtime.data_parallel_group
        )
        _npu_synchronize(torch)
        hccl_time_ms = (time.perf_counter() - hccl_start) * 1000.0
        optimizer_start = time.perf_counter()
        optimizer.step()
        _npu_synchronize(torch)
        optimizer_time_ms = (time.perf_counter() - optimizer_start) * 1000.0
        elapsed_ms = (time.perf_counter() - step_start) * 1000.0
        sketch = gradient_sketch(runtime.model) if args.full_work_manifest is None else None
        unattributed_time_ms = max(
            0.0,
            elapsed_ms
            - data_load_time_ms
            - vae_encode_time_ms
            - batch_prepare_time_ms
            - compute_time_ms
            - hccl_time_ms
            - optimizer_time_ms,
        )
        trace = {
                "step": step,
                "plan_signature": "+".join(plan_signature(plan) for plan in step_plans),
                "plan_signatures": [plan_signature(plan) for plan in step_plans],
                "sample_count": local_samples,
                "latent_tokens": sum(plan.total_tokens for plan in step_plans),
                "optimizer_update": 1,
                "loss": float(loss.detach().cpu()),
                "step_time_ms": elapsed_ms,
                "per_sample_time_ms": elapsed_ms / local_samples,
                "data_load_time_ms": data_load_time_ms,
                "vae_encode_time_ms": vae_encode_time_ms,
                "batch_prepare_time_ms": batch_prepare_time_ms,
                "compute_time_ms": compute_time_ms,
                "hccl_time_ms": hccl_time_ms,
                "optimizer_time_ms": optimizer_time_ms,
                "unattributed_time_ms": unattributed_time_ms,
                "pack_size": max(len(plan.samples) for plan in step_plans),
                "pack_count": len(step_plans),
                "pack_sizes": [len(plan.samples) for plan in step_plans],
                "backend": execution_backend(config),
                "work_ids": [
                    sample.sample_id.rsplit(":", 1)[0]
                    for plan in step_plans
                    for sample in plan.samples
                ],
            }
        if decision is not None:
            trace["planner_decision_sha256"] = decision["decision_sha256"]
            trace["lookahead_horizon"] = decision["lookahead_horizon"]
        if sketch is not None:
            trace["gradient_sketch"] = sketch
        checkpoint_time_ms = 0.0
        if cumulative_samples is not None:
            reached_samples = reached_checkpoint_thresholds(
                previous_samples,
                samples_seen,
                getattr(args, "checkpoint_samples", None) or (),
            )
            reached_steps = reached_checkpoint_steps(
                step + 1,
                getattr(args, "checkpoint_steps", None) or (),
            )
            reached = reached_samples or reached_steps
            if reached:
                checkpoint_start = time.perf_counter()
                _barrier(runtime.dist)
                if runtime.rank == 0:
                    if len(reached) != 1:
                        raise RuntimeError(
                            f"one global wave crossed multiple checkpoint thresholds: {reached}"
                        )
                    checkpoint_metadata = {
                        "system": config.system,
                        "source_manifest_sha256": _sha256(args.manifest),
                        "work_manifest_sha256": _sha256(args.full_work_manifest),
                        "model_checkpoint_source": str(args.checkpoint),
                        "seed": args.seed,
                        "world_size": runtime.world_size,
                        "backend": execution_backend(config),
                        "data_parallel_size": runtime.data_parallel_size,
                        "sequence_parallel_size": runtime.sp_size,
                    }
                    if reached_samples:
                        checkpoint_metadata["checkpoint_threshold"] = reached_samples[0]
                    if reached_steps:
                        checkpoint_metadata["checkpoint_step"] = reached_steps[0]
                    path = save_full_checkpoint(
                        root=checkpoint_root,
                        model=runtime.model,
                        optimizer=optimizer,
                        samples_seen=samples_seen,
                        optimizer_updates=step + 1,
                        metadata=checkpoint_metadata,
                    )
                    event = {
                        "samples_seen": samples_seen,
                        "optimizer_updates": step + 1,
                        "path": str(path),
                    }
                    if reached_samples:
                        event["checkpoint_threshold"] = reached_samples[0]
                    if reached_steps:
                        event["checkpoint_step"] = reached_steps[0]
                    _append_jsonl(
                        Path(checkpoint_root) / "events.jsonl",
                        event,
                    )
                _barrier(runtime.dist)
                checkpoint_time_ms = (time.perf_counter() - checkpoint_start) * 1000.0
            trace["samples_seen"] = samples_seen
            previous_samples = samples_seen
        trace["checkpoint_time_ms"] = checkpoint_time_ms
        traces.append(trace)
        if online_state is not None:
            _observe_online_step(runtime, online_state, step, trace)
    return traces


def _broadcast_online_decision(
    runtime: OpenSoraRuntime, state: RepairedOnlineState, step: int
) -> dict[str, Any]:
    payload: list[Any] = [None]
    if runtime.rank == 0:
        decision = state.planner.plan_step(state.schedule, step)
        row = {
            "step": step,
            "system": decision.system,
            "lookahead_horizon": decision.lookahead_horizon,
            "inspected_work_ids": [list(value) for value in decision.inspected_work_ids],
            "work_ids": list(decision.work_ids),
            "predicted_rank_loads_ms": list(decision.predicted_rank_loads_ms),
            "weights": asdict(decision.weights),
            "decision_sha256": decision.decision_sha256,
            "rank_plans": [
                [serialize_pack_plan(plan) for plan in rank]
                for rank in decision.rank_plans
            ],
        }
        _append_jsonl(state.output_dir / "planner_trace.jsonl", row)
        payload[0] = row
    runtime.dist.broadcast_object_list(payload, src=0)
    row = payload[0]
    if row is None:
        raise RuntimeError("rank 0 did not broadcast an online planner decision")
    row["rank_plans"] = [
        [deserialize_pack_plan(plan) for plan in rank] for rank in row["rank_plans"]
    ]
    expected = sorted(sample.sample_id for sample in state.schedule[step])
    actual = sorted(
        sample.sample_id
        for rank in row["rank_plans"]
        for plan in rank
        for sample in plan.samples
    )
    if actual != expected:
        raise ValueError(f"online plan membership differs at step {step}")
    return row


def _observe_online_step(
    runtime: OpenSoraRuntime,
    state: RepairedOnlineState,
    step: int,
    trace: Mapping[str, Any],
) -> None:
    gathered: list[Any] = [None] * runtime.world_size
    runtime.dist.all_gather_object(
        gathered,
        {
            "step": step,
            "rank": runtime.rank,
            "work_ids": list(trace["work_ids"]),
            "compute_time_ms": float(trace["compute_time_ms"]),
            "hccl_time_ms": float(trace["hccl_time_ms"]),
            "step_time_ms": float(trace["step_time_ms"]),
        },
    )
    if runtime.rank != 0:
        return
    from shape_balancer.e3_online_planner import PlannerObservation

    for row in gathered:
        state.planner.observe(
            PlannerObservation(
                step=int(row["step"]),
                rank=int(row["rank"]),
                work_ids=tuple(row["work_ids"]),
                compute_time_ms=float(row["compute_time_ms"]),
                hccl_time_ms=float(row["hccl_time_ms"]),
                step_time_ms=float(row["step_time_ms"]),
            )
        )
    if step == 4 and state.meta_model is not None:
        _adapt_online_meta(state, gathered)
    decision = state.planner.maybe_update_mpc(
        step + 1,
        future_batches=state.schedule[
            step + 1 : min(len(state.schedule), step + 5)
        ],
    )
    if decision is not None:
        _append_jsonl(
            state.output_dir / "mpc_trace.jsonl",
            {
                "step": decision.step,
                "action": decision.action.as_dict(),
                "changed": decision.changed,
                "previous_score": decision.previous_score,
                "selected_score": decision.selected_score,
                "candidate_count": decision.candidate_count,
            },
        )


def _adapt_online_meta(state: RepairedOnlineState, gathered: Sequence[Mapping[str, Any]]) -> None:
    from integrations.opensora.e3_meta_profiles import adapt_meta_model, export_meta_model
    from shape_balancer.cost_model import CostFeatures, ProfileRecord
    from shape_balancer.shapes import ShapeSpec

    # Attribute each rank's pure compute_time_ms (excluding video decode IO and HCCL barrier
    # wait) across the actual samples executed by that rank during warmup steps 0-4.
    records = []
    planner_rows = [
        json.loads(line)
        for line in (state.output_dir / "planner_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    planner_by_step = {int(row["step"]): row for row in planner_rows}
    observations = state.planner.observations
    prior = state.meta_model.prior
    for step in range(5):
        step_rows = [row for row in observations if row.step == step]
        if not step_rows:
            raise RuntimeError("warmup adaptation misses a planner observation")
        planner_row = planner_by_step.get(step)
        rank_plans_raw = planner_row.get("rank_plans", ()) if planner_row else ()
        for obs in step_rows:
            rank_samples: list[PackSample] = []
            if 0 <= obs.rank < len(rank_plans_raw):
                for payload in rank_plans_raw[obs.rank]:
                    plan = deserialize_pack_plan(payload)
                    rank_samples.extend(plan.samples)
            if not rank_samples:
                rank_samples = [state.schedule[step][0]]
            observed_ms = (
                float(obs.compute_time_ms)
                if math.isfinite(obs.compute_time_ms) and obs.compute_time_ms > 0
                else float(obs.step_time_ms)
            )
            shapes = [
                ShapeSpec(
                    name=f"warmup_{sample.frames}x{sample.height}x{sample.width}",
                    shape_type="video",
                    frames=sample.frames,
                    height=sample.height,
                    width=sample.width,
                )
                for sample in rank_samples
            ]
            prior_weights = [
                max(1e-6, float(prior.predict(CostFeatures(shape=shape, batch_size=1)).step_time_ms))
                for shape in shapes
            ]
            prior_total = sum(prior_weights)
            for shape, weight in zip(shapes, prior_weights):
                attributed_ms = observed_ms * (weight / prior_total)
                records.append(
                    ProfileRecord(
                        step=step,
                        bucket_id=shape.name,
                        group_id=obs.rank,
                        features=CostFeatures(shape=shape, batch_size=1),
                        observed_step_time_ms=attributed_ms,
                        observed_compute_time_ms=attributed_ms,
                        metadata={
                            "absolute_target_time": True,
                            "calibration_target": "compute_time_ms",
                            "rank_sample_count": len(rank_samples),
                        },
                    )
                )
    before = export_meta_model(state.meta_model, sources=state.meta_sources)
    adapt_meta_model(state.meta_model, records)
    after = export_meta_model(state.meta_model, sources=state.meta_sources)
    state.planner.set_predictor(lambda sample: _predict_pack_sample(state.meta_model, sample))
    _write_json(
        state.output_dir / "warmup_adaptation.json",
        {
            "steps": [0, 1, 2, 3, 4],
            "calibration_target": "compute_time_ms",
            "record_count": len(records),
            "planner_decision_sha256": [row["decision_sha256"] for row in planner_rows[:5]],
            "before": before,
            "after": after,
        },
    )


def _full_gradient_scales(
    *,
    local_samples: int,
    global_samples: int,
    world_size: int,
) -> tuple[float, float]:
    if min(local_samples, global_samples, world_size) <= 0:
        raise ValueError("gradient sample counts and world size must be positive")
    if local_samples > global_samples:
        raise ValueError("local sample count cannot exceed global sample count")
    return (
        world_size * local_samples / global_samples,
        world_size / global_samples,
    )


def _command_record(args: argparse.Namespace, config: VariantConfig) -> dict[str, Any]:
    return {
        "argv": sys.argv,
        "system": config.system,
        "seed": args.seed,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measured_steps,
        "token_budget": args.token_budget,
        "packing_window": args.packing_window,
        "manifest": str(args.manifest) if args.manifest else None,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "opensora_root": str(args.opensora_root) if args.opensora_root else None,
        "vae_checkpoint": str(args.vae_checkpoint) if args.vae_checkpoint else None,
        "spatial_vae_checkpoint": str(args.spatial_vae_checkpoint) if args.spatial_vae_checkpoint else None,
        "replay_plans": str(args.replay_plans) if args.replay_plans else None,
        "full_work_manifest": str(args.full_work_manifest) if args.full_work_manifest else None,
        "full_dataset_size": args.full_dataset_size,
        "checkpoint_samples": list(args.checkpoint_samples) if args.checkpoint_samples else None,
        "max_global_steps": args.max_global_steps,
        "checkpoint_steps": list(args.checkpoint_steps) if args.checkpoint_steps else None,
        "sequence_parallel_size": config.sp_size,
    }


def _environment_record(runtime: OpenSoraRuntime) -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "pid": os.getpid(),
        "recorded_at_unix_s": time.time(),
        "required_packed_backend": TND_BACKEND,
        "rank": runtime.rank,
        "world_size": runtime.world_size,
        "data_parallel_size": runtime.data_parallel_size,
        "data_parallel_rank": runtime.data_parallel_rank,
        "sequence_parallel_size": runtime.sp_size,
    }


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, sort_keys=True) + "\n")


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _sha256(path: Path | None) -> str:
    if path is None:
        raise RuntimeError("formal manifest is required")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_parallel_groups(dist: Any, *, sp_size: int) -> tuple[Any, Any]:
    from opensora.acceleration.parallel_states import (
        set_data_parallel_group,
        set_sequence_parallel_group,
    )

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    sp_rank_groups, dp_rank_groups = parallel_group_ranks(
        world_size=world_size, sp_size=sp_size
    )
    if sp_size == 1:
        set_data_parallel_group(dist.group.WORLD)
        return dist.group.WORLD, None

    sequence_parallel_group = None
    data_parallel_group = None
    for ranks in sp_rank_groups:
        group = dist.new_group(ranks=list(ranks))
        if rank in ranks:
            sequence_parallel_group = group
    for ranks in dp_rank_groups:
        group = dist.new_group(ranks=list(ranks))
        if rank in ranks:
            data_parallel_group = group
    if sequence_parallel_group is None or data_parallel_group is None:
        raise RuntimeError("failed to create OpenSora DP/SP process groups")
    set_sequence_parallel_group(sequence_parallel_group)
    set_data_parallel_group(data_parallel_group)
    return data_parallel_group, sequence_parallel_group


def _initialize_hccl(torch: Any, dist: Any) -> None:
    if dist.is_initialized():
        return
    if not {"RANK", "WORLD_SIZE"}.issubset(os.environ):
        return
    rank = int(os.environ["RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")


def _npu_device(torch: Any, dist: Any) -> Any:
    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.npu.set_device(rank)
    return torch.device(f"npu:{rank}")


def _npu_synchronize(torch: Any) -> None:
    torch.npu.synchronize()


def _seed_runtime(torch: Any, seed: int, dist: Any) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.manual_seed(seed + rank)
    torch.npu.manual_seed_all(seed + rank)


def _prepare_output_dir(path: Path, runtime: OpenSoraRuntime) -> None:
    if runtime.rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    _barrier(runtime.dist)


def _barrier(dist: Any) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _rank_replay_path(root: Path, rank: int) -> Path:
    root = Path(root)
    return root / "plans" / f"rank{rank}.jsonl" if root.is_dir() else root


def _full_replay_root(root: Path) -> Path:
    root = Path(root)
    nested = root / "plans"
    if (nested / "rank0.jsonl").is_file():
        return nested
    return root


def _aggregate_rank_traces(
    output_dir: Path, config: VariantConfig, args: argparse.Namespace, world_size: int
) -> dict[str, Any]:
    traces = []
    for rank in range(world_size):
        path = output_dir / "traces" / f"rank{rank}.jsonl"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    row["_rank"] = rank
                    traces.append(row)
    step_ranks: dict[int, set[int]] = {}
    for row in traces:
        step_ranks.setdefault(int(row["step"]), set()).add(int(row["_rank"]))
    expected_ranks = set(range(world_size))
    incomplete = sorted(step for step, ranks in step_ranks.items() if ranks != expected_ranks)
    if incomplete or not traces:
        raise ValueError(f"missing rank traces for global steps: {incomplete or ['all']}")
    measured = [row for row in traces if int(row["step"]) >= args.warmup_steps]
    if not measured:
        raise ValueError("no measured traces remain after warmup exclusion")
    steps = sorted({int(row["step"]) for row in traces})
    measured_steps = sorted({int(row["step"]) for row in measured})
    global_step_times_ms = [
        max(float(row["step_time_ms"]) for row in traces if int(row["step"]) == step)
        for step in steps
    ]
    measured_global_step_times_ms = [
        max(float(row["step_time_ms"]) for row in measured if int(row["step"]) == step)
        for step in measured_steps
    ]
    rank_summaries = [
        json.loads((output_dir / "summaries" / f"rank{rank}.json").read_text(encoding="utf-8"))
        for rank in range(world_size)
    ]
    wall_time_s = max(float(row["fixed_work_wall_time_s"]) for row in rank_summaries)
    summary = build_summary(
        config,
        measured,
        wall_time_s=wall_time_s,
        backend=execution_backend(config),
        manifest_sha256=_sha256(args.manifest),
    )
    summary["step_times_ms"] = measured_global_step_times_ms
    summary["per_sample_times_ms"] = [
        float(row["step_time_ms"]) / int(row["sample_count"]) for row in measured
    ]
    summary["phase_times"] = summarize_phase_times(measured)
    summary["measured_wall_time_s"] = sum(measured_global_step_times_ms) / 1000.0
    summary["fixed_work_global_step_times_ms"] = global_step_times_ms
    summary["warmup_excluded_global_steps"] = min(args.warmup_steps, len(steps))
    if args.full_work_manifest is not None:
        logical_ranks = set(
            representative_rank_indices(world_size, sp_size=config.sp_size)
        )
        logical_traces = [row for row in traces if int(row["_rank"]) in logical_ranks]
        logical_measured = [
            row for row in measured if int(row["_rank"]) in logical_ranks
        ]
        work_ids = [
            str(work_id)
            for row in logical_traces
            for work_id in row["work_ids"]
        ]
        full_work_ids = [item.work_id for item in load_work_manifest(args.full_work_manifest)]
        if args.max_global_steps is None:
            work_contract = validate_full_work_contract(
                ({"work_id": work_id} for work_id in work_ids),
                expected_size=args.full_dataset_size,
                expected_work_ids=full_work_ids,
            )
        else:
            work_contract = validate_partial_work_contract(
                ({"work_id": work_id} for work_id in work_ids),
                full_work_ids=full_work_ids,
            )
        summary.update(work_contract)
        summary["samples"] = len(work_ids)
        summary["measured_samples"] = sum(
            int(row["sample_count"]) for row in logical_measured
        )
        summary["latent_tokens"] = sum(
            int(row["latent_tokens"]) for row in logical_traces
        )
        summary["measured_latent_tokens"] = sum(
            int(row["latent_tokens"]) for row in logical_measured
        )
        summary["data_parallel_size"] = world_size // config.sp_size
        summary["sequence_parallel_size"] = config.sp_size
        summary["optimizer_updates"] = len(steps)
        summary["wall_time_s"] = wall_time_s
        summary["samples_per_hour"] = len(work_ids) / wall_time_s * 3600.0
        summary["latent_tokens_per_second"] = summary["latent_tokens"] / wall_time_s
    parity = [float(row["gradient_parity_relative_error"]) for row in measured if "gradient_parity_relative_error" in row]
    if parity:
        summary["gradient_parity_max_relative_error"] = max(parity)
    return summary


def gradient_sketch(model: Any) -> list[list[float]]:
    sketches = []
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        flat = parameter.grad.detach().float().reshape(-1)
        indices = sorted({0, int(flat.numel() // 2), int(flat.numel() - 1)})
        sketches.append([
            float(flat.norm().cpu()),
            float(flat.sum().cpu()),
            *(float(flat[index].cpu()) for index in indices),
        ])
    return sketches


def gradient_sketch_relative_error(
    actual: Sequence[Sequence[float]], expected: Sequence[Sequence[float]]
) -> float:
    if len(actual) != len(expected):
        raise RuntimeError("paired V7 gradient sketch parameter count differs")
    if not actual:
        raise RuntimeError("gradient sketch is empty")
    errors = []
    for actual_values, expected_values in zip(actual, expected):
        if len(actual_values) != len(expected_values):
            raise RuntimeError("paired V7 gradient sketch size differs")
        numerator = sum((float(a) - float(b)) ** 2 for a, b in zip(actual_values, expected_values)) ** 0.5
        denominator = max(sum(float(value) ** 2 for value in expected_values) ** 0.5, 1e-12)
        errors.append(numerator / denominator)
    return max(errors)


def _velocity_mse(torch: Any, output: Any, target: Any) -> Any:
    velocity = output.chunk(2, dim=1)[0]
    return torch.nn.functional.mse_loss(velocity.float(), target.float())


def _packed_layout(model: Any, samples: Sequence[Any]) -> Any:
    from shape_balancer.e3_stdit_packing import PackedLayout

    grids = [tuple(int(value) for value in model.get_dynamic_size(sample)) for sample in samples]
    return PackedLayout.from_grids(grids)


def _load_plan_batch(
    runtime: OpenSoraRuntime, args: argparse.Namespace, plan: PackPlan, step: int
) -> tuple[list[Any], list[dict[str, Any]], list[Any], dict[str, float]]:
    torch = runtime.torch
    samples = []
    model_args = []
    targets = []
    data_load_time_ms = 0.0
    vae_encode_time_ms = 0.0
    batch_prepare_time_ms = 0.0
    for descriptor in plan.samples:
        dataset_index = descriptor.sample_id.split(":", 1)[0]
        rng_seed = _sample_rng_seed(args, step=step, sample_id=descriptor.sample_id)
        data_load_start = time.perf_counter()
        with deterministic_python_rng(rng_seed):
            sample = runtime.dataset.getitem(
                f"{dataset_index}-{descriptor.frames}-{descriptor.height}-{descriptor.width}"
            )
        data_load_time_ms += (time.perf_counter() - data_load_start) * 1000.0

        _npu_synchronize(torch)
        batch_prepare_start = time.perf_counter()
        video = sample["video"].unsqueeze(0).to(runtime.device, torch.bfloat16)
        _npu_synchronize(torch)
        batch_prepare_time_ms += (time.perf_counter() - batch_prepare_start) * 1000.0

        vae_encode_start = time.perf_counter()
        with torch.no_grad():
            latent = runtime.vae.encode(video)
        _npu_synchronize(torch)
        vae_encode_time_ms += (time.perf_counter() - vae_encode_start) * 1000.0

        batch_prepare_start = time.perf_counter()
        text = sample["text"].unsqueeze(0).to(runtime.device, torch.bfloat16)
        mask = torch.tensor([int(sample["mask"])], device=runtime.device)
        generator = torch.Generator(device=runtime.device)
        generator.manual_seed(rng_seed)
        noise = torch.randn(latent.shape, dtype=latent.dtype, device=runtime.device, generator=generator)
        timestep = torch.rand((1,), dtype=torch.float32, device=runtime.device, generator=generator) * runtime.scheduler.num_timesteps
        timepoint = 1.0 - timestep.float() / float(runtime.scheduler.num_timesteps)
        while timepoint.ndim < latent.ndim:
            timepoint = timepoint.unsqueeze(-1)
        samples.append(timepoint * latent + (1.0 - timepoint) * noise)
        targets.append(latent - noise)
        model_args.append(
            {
                "timestep": timestep,
                "y": text.to(runtime.device, torch.bfloat16),
                "mask": mask.to(runtime.device),
                "fps": torch.tensor([float(sample["fps"])], device=runtime.device),
                "height": torch.tensor([float(sample["height"])], device=runtime.device),
                "width": torch.tensor([float(sample["width"])], device=runtime.device),
                "num_frames": torch.tensor([float(sample["num_frames"])], device=runtime.device),
            }
        )
        _npu_synchronize(torch)
        batch_prepare_time_ms += (time.perf_counter() - batch_prepare_start) * 1000.0
    return samples, model_args, targets, {
        "data_load_time_ms": data_load_time_ms,
        "vae_encode_time_ms": vae_encode_time_ms,
        "batch_prepare_time_ms": batch_prepare_time_ms,
    }


def _sample_rng_seed(args: argparse.Namespace, *, step: int, sample_id: str) -> int:
    randomness_step = 0 if args.full_work_manifest is not None else step
    return sample_seed(args.seed, randomness_step, sample_id)


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _sample_thresholds(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("checkpoint samples must be comma-separated integers") from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("checkpoint sample thresholds must be positive")
    if tuple(sorted(set(values))) != values:
        raise argparse.ArgumentTypeError("checkpoint sample thresholds must be unique and increasing")
    return values


def _validate_full_mode_args(args: argparse.Namespace) -> None:
    enabled = args.full_work_manifest is not None or args.full_dataset_size is not None
    if not enabled:
        return
    if args.full_work_manifest is None or args.full_dataset_size is None:
        raise ValueError("full-work mode requires --full-work-manifest and --full-dataset-size")
    if args.repaired_stack:
        if args.system not in {"V1", "V6_PACK", "V7_PACK"}:
            raise ValueError("--repaired-stack supports only V1, V6_PACK and V7_PACK")
        if args.lookahead_horizon != 4:
            raise ValueError("formal repaired stack requires --lookahead-horizon 4")
        if args.replay_plans is not None:
            raise ValueError("repaired stack forbids --replay-plans")
        if args.system == "V7_PACK" and len(args.meta_source) != 2:
            raise ValueError("repaired V7_PACK requires exactly two --meta-source")
        if args.system in {"V1", "V6_PACK"} and args.meta_source:
            raise ValueError(f"repaired {args.system} must not receive --meta-source")
    if args.replay_plans is not None and args.system not in {"V7_PACK", "V7_NO_PACK"}:
        raise ValueError("--replay-plans is only valid for V7_PACK or V7_NO_PACK")
    if args.max_global_steps is not None:
        if args.checkpoint_samples is not None:
            raise ValueError("fixed-step mode uses --checkpoint-steps, not --checkpoint-samples")
        if args.checkpoint_steps is None:
            args.checkpoint_steps = checkpoint_thresholds(args.max_global_steps)
        if args.checkpoint_steps[-1] != args.max_global_steps:
            raise ValueError("final checkpoint step must equal --max-global-steps")
    else:
        if args.checkpoint_steps is not None:
            raise ValueError("--checkpoint-steps requires --max-global-steps")
        if args.checkpoint_samples is None:
            args.checkpoint_samples = checkpoint_thresholds(args.full_dataset_size)
        if args.checkpoint_samples[-1] != args.full_dataset_size:
            raise ValueError("final checkpoint sample threshold must equal --full-dataset-size")


if __name__ == "__main__":
    raise SystemExit(main())

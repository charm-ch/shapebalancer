"""PyTorch training harness for metadata-driven actual-model validation."""

from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Any

from shape_balancer.cost_model import OnlineCalibratedCostModel, ProfileRecord
from shape_balancer.metadata import MediaRecord, load_metadata, records_to_buckets
from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.profiler import JSONLProfileWriter
from shape_balancer.scheduler import Assignment, BucketSpec, SchedulerConfig, ShapeAwareScheduler


@dataclass(frozen=True)
class ActualTrainConfig:
    metadata_path: str
    steps: int = 20
    world_size: int = 1
    ranks_per_group: int = 1
    device_memory_limit_mb: float = 24_000.0
    max_buckets: int = 12
    latent_channels: int = 4
    hidden_channels: int = 24
    learning_rate: float = 1e-3
    seed: int = 1234
    profile_out: str = "artifacts/actual_train/profile.jsonl"
    summary_out: str = "artifacts/actual_train/summary.json"
    distributed: bool = False
    compile_model: bool = False
    disable_cudnn: bool = True
    policy: str = "shape_balancer"
    controller_interval: int = 20
    warmup_profile_steps_per_bucket: int = 0


@dataclass(frozen=True)
class ActualTrainSummary:
    steps: int
    world_size: int
    rank: int
    device: str
    policy: str
    metadata_records: int
    bucket_count: int
    mean_step_time_ms: float
    p95_step_time_ms: float
    mean_rank_idle_time_ms: float
    p95_rank_idle_time_ms: float
    peak_memory_mb: float
    mean_loss: float
    controller_updates: int = 0
    warmup_profile_steps_per_bucket: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "world_size": self.world_size,
            "rank": self.rank,
            "device": self.device,
            "policy": self.policy,
            "metadata_records": self.metadata_records,
            "bucket_count": self.bucket_count,
            "mean_step_time_ms": round(self.mean_step_time_ms, 4),
            "p95_step_time_ms": round(self.p95_step_time_ms, 4),
            "mean_rank_idle_time_ms": round(self.mean_rank_idle_time_ms, 4),
            "p95_rank_idle_time_ms": round(self.p95_rank_idle_time_ms, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 4),
            "mean_loss": round(self.mean_loss, 6),
            "controller_updates": self.controller_updates,
            "warmup_profile_steps_per_bucket": self.warmup_profile_steps_per_bucket,
        }


class MetadataBatchProvider:
    """Creates real dataloader batches from metadata-selected buckets.

    The current validation path uses metadata-real, tensor-synthetic latent inputs. This keeps the
    training hook independent from image/video decoder dependencies while still exercising dynamic
    shape batching, optimizer, backward, DDP, memory accounting, and profiler output.
    """

    def __init__(
        self,
        grouped_records: dict[str, list[MediaRecord]],
        *,
        latent_channels: int,
        device: Any,
        seed: int,
    ) -> None:
        self.grouped_records = grouped_records
        self.latent_channels = latent_channels
        self.device = device
        self.offsets = defaultdict(int)
        self.seed = seed

    def batch_for_assignment(self, assignment: Assignment) -> tuple[Any, Any, list[MediaRecord]]:
        torch = _torch()
        records = self._next_records(assignment.bucket_id, assignment.batch_size)
        shape = assignment.shape
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + assignment.step * 1009 + assignment.group_id * 9173)
        x = torch.randn(
            assignment.batch_size,
            self.latent_channels,
            shape.latent_frames,
            shape.latent_height,
            shape.latent_width,
            device=self.device,
            generator=generator,
        )
        target = torch.tanh(x * 0.5)
        return x, target, records

    def _next_records(self, bucket_id: str, batch_size: int) -> list[MediaRecord]:
        records = self.grouped_records[bucket_id]
        start = self.offsets[bucket_id]
        chosen = [records[(start + index) % len(records)] for index in range(batch_size)]
        self.offsets[bucket_id] = start + batch_size
        return chosen


def run_actual_training(config: ActualTrainConfig) -> ActualTrainSummary:
    torch = _torch()
    if config.disable_cudnn and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    records = load_metadata(config.metadata_path)
    distributed = config.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    env_world_size = int(os.environ.get("WORLD_SIZE", str(config.world_size)))
    world_size = env_world_size if distributed else config.world_size

    if distributed:
        backend = os.environ.get("SHAPE_BALANCER_DDP_BACKEND")
        if not backend:
            backend = "gloo" if os.environ.get("SHAPE_BALANCER_FORCE_GLOO") == "1" else ("nccl" if torch.cuda.is_available() else "gloo")
        torch.distributed.init_process_group(backend=backend)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    _seed_everything(config.seed + rank)
    buckets, grouped_records = records_to_buckets(records, max_buckets=config.max_buckets)
    if not buckets:
        raise ValueError("metadata did not produce any schedulable buckets")

    cost_model = OnlineCalibratedCostModel(min_records=16, refit_interval=16, min_scale=0.02)
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=cost_model,
        config=SchedulerConfig(
            world_size=world_size,
            ranks_per_group=config.ranks_per_group,
            device_memory_limit_mb=config.device_memory_limit_mb,
        ),
    )
    controller = (
        AdaptiveController(ControllerConfig(update_interval=config.controller_interval, allow_batch_growth=False))
        if config.policy == "shape_balancer" and config.controller_interval > 0
        else None
    )
    provider = MetadataBatchProvider(
        grouped_records,
        latent_channels=config.latent_channels,
        device=device,
        seed=config.seed + rank * 31,
    )

    model, optimizer = _build_model_and_optimizer(
        torch=torch,
        config=config,
        device=device,
        distributed=distributed,
        local_rank=local_rank,
    )

    if config.policy == "shape_balancer" and config.warmup_profile_steps_per_bucket > 0:
        _run_warmup_profile(
            torch=torch,
            config=config,
            scheduler=scheduler,
            provider=provider,
            model=model,
            optimizer=optimizer,
            device=device,
            distributed=distributed,
            rank=rank,
        )
        if distributed:
            torch.distributed.barrier()
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        provider = MetadataBatchProvider(
            grouped_records,
            latent_channels=config.latent_channels,
            device=device,
            seed=config.seed + rank * 31,
        )
        model, optimizer = _build_model_and_optimizer(
            torch=torch,
            config=config,
            device=device,
            distributed=distributed,
            local_rank=local_rank,
        )

    profile_path = _rank_path(config.profile_out, rank, distributed)
    profile_writer = JSONLProfileWriter(profile_path)
    step_times: list[float] = []
    idle_times: list[float] = []
    losses: list[float] = []
    peak_memory_mb = 0.0
    controller_updates = 0
    assignment_rng = random.Random(config.seed)
    try:
        for step in range(config.steps):
            assignments = _plan_assignments(
                config.policy,
                step=step,
                scheduler=scheduler,
                rng=assignment_rng,
                distributed=distributed,
                rank=rank,
            )
            assignment = assignments[rank // config.ranks_per_group]
            x, target, batch_records = provider.batch_for_assignment(assignment)
            record, loss_value = _train_step(
                torch=torch,
                model=model,
                optimizer=optimizer,
                x=x,
                target=target,
                assignment=assignment,
                device=device,
                distributed=distributed,
            )
            profile_writer.write(_with_metadata(record, batch_records))
            step_times.append(record.observed_step_time_ms)
            idle_times.append(record.rank_idle_time_ms)
            losses.append(loss_value)
            if record.observed_peak_memory_mb:
                peak_memory_mb = max(peak_memory_mb, record.observed_peak_memory_mb)
            if rank == 0:
                scheduler.observe(record)
                if controller is not None:
                    controller.observe(record)
                    if controller.should_update(step + 1):
                        decision = controller.update(
                            step=step + 1,
                            buckets=scheduler.buckets,
                            device_memory_limit_mb=config.device_memory_limit_mb,
                        )
                        if decision.changed:
                            controller.apply(scheduler, decision)
                            controller_updates += 1
                        controller.reset_window()
    finally:
        profile_writer.close()

    summary = ActualTrainSummary(
        steps=config.steps,
        world_size=world_size,
        rank=rank,
        device=str(device),
        policy=config.policy,
        metadata_records=len(records),
        bucket_count=len(buckets),
        mean_step_time_ms=mean(step_times) if step_times else 0.0,
        p95_step_time_ms=_percentile(step_times, 95.0),
        mean_rank_idle_time_ms=mean(idle_times) if idle_times else 0.0,
        p95_rank_idle_time_ms=_percentile(idle_times, 95.0),
        peak_memory_mb=peak_memory_mb,
        mean_loss=mean(losses) if losses else 0.0,
        controller_updates=controller_updates,
        warmup_profile_steps_per_bucket=config.warmup_profile_steps_per_bucket,
    )

    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        _write_summary(
            config.summary_out,
            summary,
            profile_out=config.profile_out,
            distributed=distributed,
            world_size=world_size,
            policy=config.policy,
        )
    if distributed:
        torch.distributed.destroy_process_group()
    return summary


def _build_model_and_optimizer(
    *,
    torch: Any,
    config: ActualTrainConfig,
    device: Any,
    distributed: bool,
    local_rank: int,
) -> tuple[Any, Any]:
    model = TinyVisualDenoiser(config.latent_channels, config.hidden_channels).to(device)
    if config.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    return model, optimizer


def _run_warmup_profile(
    *,
    torch: Any,
    config: ActualTrainConfig,
    scheduler: ShapeAwareScheduler,
    provider: MetadataBatchProvider,
    model: Any,
    optimizer: Any,
    device: Any,
    distributed: bool,
    rank: int,
) -> None:
    """Run real train steps per bucket to calibrate the online cost model.

    Warmup records intentionally stay out of the user profile files. They only teach the
    scheduler's cost model before the measured training loop starts.
    """

    warmup_step = 0
    for bucket in scheduler.buckets:
        for _ in range(config.warmup_profile_steps_per_bucket):
            assignments = _plan_warmup_assignments(
                bucket_id=bucket.bucket_id,
                step=1_000_000 + warmup_step,
                scheduler=scheduler,
                distributed=distributed,
                rank=rank,
            )
            warmup_step += 1
            if not assignments:
                continue
            assignment = assignments[rank // scheduler.config.ranks_per_group]
            x, target, _ = provider.batch_for_assignment(assignment)
            record, _ = _train_step(
                torch=torch,
                model=model,
                optimizer=optimizer,
                x=x,
                target=target,
                assignment=assignment,
                device=device,
                distributed=distributed,
            )
            records = _collect_profile_records(torch, record, distributed=distributed, world_size=scheduler.config.world_size)
            if rank == 0:
                for item in records:
                    scheduler.observe(item)
    if rank == 0:
        scheduler.cost_model.fit()


def _train_step(
    *,
    torch: Any,
    model: Any,
    optimizer: Any,
    x: Any,
    target: Any,
    assignment: Assignment,
    device: Any,
    distributed: bool = False,
) -> tuple[ProfileRecord, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, target)
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    step_time_ms = elapsed_ms
    if distributed:
        step_time_ms = _global_max_float(torch, elapsed_ms, device)
    idle_ms = max(0.0, step_time_ms - elapsed_ms)
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    record = ProfileRecord(
        step=assignment.step,
        bucket_id=assignment.bucket_id,
        group_id=assignment.group_id,
        features=assignment_to_features(assignment),
        observed_step_time_ms=step_time_ms,
        observed_peak_memory_mb=peak_memory_mb,
        observed_compute_time_ms=elapsed_ms,
        observed_communication_time_ms=idle_ms,
        rank_idle_time_ms=idle_ms,
        all_reduce_wait_ms=idle_ms,
    )
    return record, float(loss.detach().cpu().item())


def assignment_to_features(assignment: Assignment) -> Any:
    from shape_balancer.cost_model import CostFeatures

    return CostFeatures(
        shape=assignment.shape,
        batch_size=assignment.batch_size,
        parallel_mode=assignment.parallel_mode,
        sp_shards=assignment.sp_shards,
        dsp_enabled=assignment.dsp_enabled,
        gradient_accumulation=assignment.gradient_accumulation,
    )


def _random_assignments(
    *,
    step: int,
    buckets: list[BucketSpec],
    cost_model: OnlineCalibratedCostModel,
    scheduler_config: SchedulerConfig,
    rng: random.Random,
) -> list[Assignment]:
    assignments = []
    for group_id in range(scheduler_config.group_count):
        bucket = _weighted_bucket(buckets, rng)
        features = bucket.features()
        prediction = cost_model.predict(features)
        while (
            prediction.peak_memory_mb > scheduler_config.device_memory_limit_mb
            and features.batch_size > bucket.min_batch_size
        ):
            features = bucket.features(batch_size=features.batch_size - 1)
            prediction = cost_model.predict(features)
        rank_start = group_id * scheduler_config.ranks_per_group
        assignments.append(
            Assignment(
                step=step,
                group_id=group_id,
                rank_ids=tuple(range(rank_start, rank_start + scheduler_config.ranks_per_group)),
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
    return assignments


def _weighted_bucket(buckets: list[BucketSpec], rng: random.Random) -> BucketSpec:
    threshold = rng.random()
    cumulative = 0.0
    for bucket in buckets:
        cumulative += bucket.target_probability
        if threshold <= cumulative:
            return bucket
    return buckets[-1]


def _global_max_float(torch: Any, value: float, device: Any) -> float:
    tensor = torch.tensor([value], device=device, dtype=torch.float32)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return float(tensor.item())


def _plan_assignments(
    policy: str,
    *,
    step: int,
    scheduler: ShapeAwareScheduler,
    rng: random.Random,
    distributed: bool,
    rank: int,
) -> list[Assignment]:
    if rank == 0:
        if policy == "shape_balancer":
            assignments = scheduler.plan_step()
        elif policy == "random":
            assignments = _random_assignments(
                step=step,
                buckets=scheduler.buckets,
                cost_model=scheduler.cost_model,
                scheduler_config=scheduler.config,
                rng=rng,
            )
        elif policy == "matched_random":
            assignments = scheduler.plan_step_random(rng)
        else:
            raise ValueError(f"unknown training policy: {policy}")
        payload = [assignment.as_dict() for assignment in assignments]
    else:
        payload = None
    if distributed:
        torch = _torch()
        values = [payload]
        torch.distributed.broadcast_object_list(values, src=0)
        payload = values[0]
    if not isinstance(payload, list):
        raise RuntimeError("failed to plan or receive assignments")
    return [_assignment_from_dict(item) for item in payload]


def _plan_warmup_assignments(
    *,
    bucket_id: str,
    step: int,
    scheduler: ShapeAwareScheduler,
    distributed: bool,
    rank: int,
) -> list[Assignment]:
    if rank == 0:
        bucket = next((item for item in scheduler.buckets if item.bucket_id == bucket_id), None)
        plan = scheduler._fit_bucket_to_memory(bucket) if bucket is not None else None
        if plan is None:
            payload = []
        else:
            assignments = []
            for group_id in range(scheduler.config.group_count):
                rank_start = group_id * scheduler.config.ranks_per_group
                assignments.append(
                    Assignment(
                        step=step,
                        group_id=group_id,
                        rank_ids=tuple(range(rank_start, rank_start + scheduler.config.ranks_per_group)),
                        bucket_id=plan.bucket.bucket_id,
                        shape=plan.bucket.shape,
                        batch_size=plan.features.batch_size,
                        gradient_accumulation=plan.features.gradient_accumulation,
                        predicted_step_time_ms=plan.prediction.step_time_ms,
                        predicted_peak_memory_mb=plan.prediction.peak_memory_mb,
                        parallel_mode=plan.bucket.parallel_mode,
                        sp_shards=plan.bucket.sp_shards,
                        dsp_enabled=plan.bucket.dsp_enabled,
                    )
                )
            payload = [assignment.as_dict() for assignment in assignments]
    else:
        payload = None
    if distributed:
        torch = _torch()
        values = [payload]
        torch.distributed.broadcast_object_list(values, src=0)
        payload = values[0]
    if not isinstance(payload, list):
        raise RuntimeError("failed to plan or receive warmup assignments")
    return [_assignment_from_dict(item) for item in payload]


def _collect_profile_records(
    torch: Any,
    record: ProfileRecord,
    *,
    distributed: bool,
    world_size: int,
) -> list[ProfileRecord]:
    if not distributed:
        return [record]
    payload = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(payload, record)
    return [item for item in payload if isinstance(item, ProfileRecord)]


def _assignment_from_dict(item: dict[str, Any]) -> Assignment:
    shape = item["shape"]
    return Assignment(
        step=int(item["step"]),
        group_id=int(item["group_id"]),
        rank_ids=tuple(int(rank) for rank in item["rank_ids"]),
        bucket_id=str(item["bucket_id"]),
        shape=_shape_from_dict(shape),
        batch_size=int(item["batch_size"]),
        gradient_accumulation=int(item["gradient_accumulation"]),
        predicted_step_time_ms=float(item["predicted_step_time_ms"]),
        predicted_peak_memory_mb=float(item["predicted_peak_memory_mb"]),
        parallel_mode=str(item["parallel_mode"]),
        sp_shards=int(item["sp_shards"]),
        dsp_enabled=bool(item["dsp_enabled"]),
    )


def _shape_from_dict(item: dict[str, Any]) -> Any:
    from shape_balancer.shapes import ShapeSpec

    return ShapeSpec(
        str(item["type"]),  # type: ignore[arg-type]
        height=int(item["height"]),
        width=int(item["width"]),
        frames=int(item.get("frames") or 1),
        name=str(item.get("name") or ""),
    )


class TinyVisualDenoiser:  # torch.nn.Module, imported lazily through __new__
    def __new__(cls, latent_channels: int, hidden_channels: int) -> Any:
        torch = _torch()

        class _TinyVisualDenoiser(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = torch.nn.Sequential(
                    torch.nn.Conv3d(latent_channels, hidden_channels, kernel_size=3, padding=1),
                    torch.nn.SiLU(),
                    torch.nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=1),
                    torch.nn.SiLU(),
                    torch.nn.Conv3d(hidden_channels, latent_channels, kernel_size=1),
                )

            def forward(self, x: Any) -> Any:
                return self.net(x)

        return _TinyVisualDenoiser()


def _with_metadata(record: ProfileRecord, batch_records: list[MediaRecord]) -> ProfileRecord:
    return replace(
        record,
        metadata={
            "sample_paths": [item.path for item in batch_records],
            "sample_count": len(batch_records),
            "media_types": sorted({item.media_type for item in batch_records}),
        },
    )


def _write_summary(
    path: str,
    local_summary: ActualTrainSummary,
    *,
    profile_out: str,
    distributed: bool,
    world_size: int,
    policy: str,
) -> None:
    summary_path = Path(path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = local_summary.as_dict()
    payload["distributed"] = distributed
    payload["policy"] = policy
    profile_files = [
        str(_rank_path(profile_out, rank, distributed))
        for rank in range(world_size)
    ] if distributed else [profile_out]
    payload["profile_files"] = profile_files
    aggregate = _aggregate_profile_files(profile_files)
    if aggregate:
        payload["aggregate_profile"] = aggregate
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _aggregate_profile_files(profile_files: list[str]) -> dict[str, Any]:
    step_times = []
    idle_times = []
    peak_memory = []
    bucket_counts: dict[str, int] = defaultdict(int)
    records = 0
    for profile_file in profile_files:
        path = Path(profile_file)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                records += 1
                step_times.append(float(item.get("observed_step_time_ms") or 0.0))
                idle_times.append(float(item.get("rank_idle_time_ms") or 0.0))
                peak_memory.append(float(item.get("observed_peak_memory_mb") or 0.0))
                bucket_counts[str(item.get("bucket_id") or "")] += 1
    if records == 0:
        return {}
    return {
        "records": records,
        "mean_step_time_ms": round(mean(step_times), 4),
        "p95_step_time_ms": round(_percentile(step_times, 95.0), 4),
        "p99_step_time_ms": round(_percentile(step_times, 99.0), 4),
        "mean_rank_idle_time_ms": round(mean(idle_times), 4),
        "p95_rank_idle_time_ms": round(_percentile(idle_times, 95.0), 4),
        "peak_memory_mb": round(max(peak_memory), 4),
        "bucket_counts": dict(sorted(bucket_counts.items())),
    }


def _rank_path(path: str, rank: int, distributed: bool) -> Path:
    base = Path(path)
    if not distributed:
        return base
    return base.with_name(f"{base.stem}.rank{rank}{base.suffix}")


def _seed_everything(seed: int) -> None:
    torch = _torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch() -> Any:
    import torch

    return torch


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

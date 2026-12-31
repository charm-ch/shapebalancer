"""Final-paper E1 training runner with DiT/STDiT-style transformer models."""

from __future__ import annotations

import contextlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from shape_balancer.cost_model import (
    CostFeatures,
    HardwareDescriptor,
    MetaCalibratedCostModel,
    OnlineCalibratedCostModel,
    ProfileRecord,
)
from shape_balancer.metadata import MediaRecord, load_metadata, records_to_buckets
from shape_balancer.profiler import JSONLProfileWriter
from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.scheduler import Assignment, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec
from shape_balancer.torch_training import (
    _aggregate_profile_files,
    _assignment_from_dict,
    _collect_profile_records,
    _percentile,
    _plan_warmup_assignments,
)


@dataclass(frozen=True)
class FinalE1Config:
    metadata_path: str
    model_family: str = "pixart"
    backend: str = "auto"
    steps: int = 20
    world_size: int = 1
    device_memory_limit_mb: float = 24_000.0
    max_buckets: int = 12
    max_image_size: int = 1024
    max_video_size: int = 768
    max_video_frames: int = 32
    seed: int = 2027
    profile_out: str = "artifacts/e1_final/profile.jsonl"
    summary_out: str = "artifacts/e1_final/summary.json"
    distributed: bool = False
    precision: str = "bf16"
    embed_dim: int = 384
    depth: int = 4
    num_heads: int = 6
    patch_size: int = 2
    temporal_patch_size: int = 1
    text_tokens: int = 77
    caption_channels: int = 128
    provider_caption_channels: int | None = None
    policy: str = "random"
    vendor_repo: str = ""
    official_model: bool = False
    pretrained_dir: str = ""
    pretrained_ckpt: str = ""
    batch_size_per_rank: int = 1
    lookahead_horizon: int = 1
    lookahead_beam_width: int = 16
    strict_cost_matching: bool = False
    controller_interval: int = 0
    use_mpc: bool = True
    use_meta_cost_model: bool = False
    bucket_batch_autotune: bool = False
    bucket_gradient_accumulation: int = 0
    global_sample_assignment: bool = False
    tail_window_steps: int = 0
    tail_heavy_bucket_count: int = 1
    execution_max_image_size: int = 0
    distribution_tolerance: float = 0.04
    distribution_window: int = 1
    wave_cost_cohesion: bool = True
    wave_deficit_trigger: float = 0.0
    exact_wave_guard: bool = False
    enable_cost_calibration: bool = True
    calibration_time_field: str = "step_time"
    clamp_calibration_scale: bool = False
    synthetic_input_mode: str = "scaled_real"
    check_finite_loss: bool = True
    split_comm_timing: bool = False
    rebuild_after_warmup: bool = False
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    grad_clip_norm: float = 1.0
    checkpoint_out: str = ""
    checkpoint_in: str = ""
    eval_only: bool = False
    warmup_profile_steps_per_bucket: int = 0


class FinalModelBatchProvider:
    def __init__(
        self,
        grouped_records: dict[str, list[MediaRecord]],
        *,
        device: Any,
        seed: int,
        channels: int = 4,
        caption_channels: int = 128,
        text_tokens: int | None = None,
        global_sample_assignment: bool = False,
        synthetic_input_mode: str = "scaled_real",
    ) -> None:
        self.grouped_records = grouped_records
        self.global_sample_assignment = global_sample_assignment
        self.device = device
        self.seed = seed
        self.channels = channels
        self.caption_channels = caption_channels
        self.text_tokens = text_tokens
        self.synthetic_input_mode = synthetic_input_mode
        self.offsets = defaultdict(int)
        self._global_sequence = []

    def batch_for_assignment(self, assignment: Assignment) -> tuple[Any, Any, Any, list[MediaRecord]]:
        torch = _torch()
        shape = assignment.shape
        records = self._records_for_assignment(assignment)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + assignment.step * 1009 + assignment.group_id * 37)
        if self.synthetic_input_mode == "legacy_tanh":
            x = torch.randn(
                assignment.batch_size,
                self.channels,
                shape.latent_frames,
                shape.latent_height,
                shape.latent_width,
                device=self.device,
                generator=generator,
            )
            target = torch.tanh(x * 0.5)
            text = torch.randn(
                assignment.batch_size,
                max(1, self.text_tokens or shape.text_tokens),
                self.caption_channels,
                device=self.device,
                generator=generator,
            )
            return x, text, target, records
        x = torch.randn(
            assignment.batch_size,
            self.channels,
            shape.latent_frames,
            shape.latent_height,
            shape.latent_width,
            device=self.device,
            generator=generator,
        ) * 0.18215
        target = torch.randn(
            assignment.batch_size,
            self.channels,
            shape.latent_frames,
            shape.latent_height,
            shape.latent_width,
            device=self.device,
            generator=generator,
        ) * 0.1
        text = torch.randn(
            assignment.batch_size,
            max(1, self.text_tokens or shape.text_tokens),
            self.caption_channels,
            device=self.device,
            generator=generator,
        ) * 0.02
        return x, text, target, records

    def _records_for_assignment(self, assignment: Assignment) -> list[MediaRecord]:
        if getattr(self, "global_sample_assignment", False):
            records = self.grouped_records[assignment.bucket_id]
            # The key depends only on global step and slot; local rank cursors
            # are not consulted. This gives every rank the same logical stream.
            start = (assignment.step * 8191 + assignment.group_id * 131) % len(records)
            return [records[(start + index) % len(records)] for index in range(assignment.batch_size)]
        return self._next_records(assignment.bucket_id, assignment.batch_size)

    def _next_records(self, bucket_id: str, batch_size: int) -> list[MediaRecord]:
        records = self.grouped_records[bucket_id]
        start = self.offsets[bucket_id]
        chosen = [records[(start + index) % len(records)] for index in range(batch_size)]
        self.offsets[bucket_id] = start + batch_size
        return chosen


class Patchify3D:
    def __new__(cls, in_channels: int, embed_dim: int, patch_size: int, temporal_patch_size: int) -> Any:
        torch = _torch()

        class _Patchify3D(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_size = patch_size
                self.temporal_patch_size = temporal_patch_size
                self.proj = torch.nn.Linear(in_channels * patch_size * patch_size * temporal_patch_size, embed_dim)

            def forward(self, x: Any) -> tuple[Any, tuple[int, int, int]]:
                bsz, channels, frames, height, width = x.shape
                pt, ph, pw = self.temporal_patch_size, self.patch_size, self.patch_size
                pad_t = (pt - frames % pt) % pt
                pad_h = (ph - height % ph) % ph
                pad_w = (pw - width % pw) % pw
                if pad_t or pad_h or pad_w:
                    x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h, 0, pad_t))
                _, _, frames_padded, height_padded, width_padded = x.shape
                grid = (frames_padded // pt, height_padded // ph, width_padded // pw)
                x = x.view(bsz, channels, grid[0], pt, grid[1], ph, grid[2], pw)
                x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
                x = x.view(bsz, grid[0] * grid[1] * grid[2], channels * pt * ph * pw)
                return self.proj(x), grid

        return _Patchify3D()


class PixArtSigmaLikeDiT:
    """DiT-style image transformer matching PixArt-Sigma's E1 model family."""

    def __new__(cls, config: FinalE1Config) -> Any:
        torch = _torch()

        class _PixArtSigmaLikeDiT(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch = Patchify3D(4, config.embed_dim, config.patch_size, 1)
                self.text_proj = torch.nn.Linear(128, config.embed_dim)
                layer = torch.nn.TransformerEncoderLayer(
                    d_model=config.embed_dim,
                    nhead=config.num_heads,
                    dim_feedforward=config.embed_dim * 4,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.blocks = torch.nn.TransformerEncoder(layer, num_layers=config.depth)
                self.norm = torch.nn.LayerNorm(config.embed_dim)
                self.head = torch.nn.Linear(config.embed_dim, 4)

            def forward(self, x: Any, text: Any) -> Any:
                tokens, _grid = self.patch(x)
                cond = self.text_proj(text).mean(dim=1, keepdim=True)
                hidden = self.blocks(tokens + cond)
                pred = self.head(self.norm(hidden)).mean(dim=1)
                return pred[:, :, None, None, None].expand_as(x)

        return _PixArtSigmaLikeDiT()


class OfficialPixArtSigma:
    """Wrapper around the official PixArt-Sigma PixArtMS class."""

    def __new__(cls, config: FinalE1Config) -> Any:
        if _has_diffusers_pixart_transformer(config):
            return DiffusersPixArtSigma(config)
        torch = _torch()
        from shape_balancer.official_compat import install_pixart_sigma_shims

        repo = config.vendor_repo or "EXTERNAL_RESOURCE"
        install_pixart_sigma_shims()
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from diffusion.model.nets.PixArtMS import PixArtMS

        class _OfficialPixArtSigma(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = PixArtMS(
                    input_size=128,
                    patch_size=2,
                    in_channels=4,
                    hidden_size=config.embed_dim,
                    depth=config.depth,
                    num_heads=config.num_heads,
                    caption_channels=config.caption_channels,
                    pred_sigma=False,
                    model_max_length=config.text_tokens,
                    kv_compress_config={"sampling": None, "scale_factor": 1, "kv_compress_layer": []},
                )
                _load_pretrained_into_module(self.model, config)

            def forward(self, x: Any, text: Any) -> Any:
                bsz = x.shape[0]
                timestep = torch.randint(0, 1000, (bsz,), device=x.device)
                y = text[:, None, :, :]
                # Official PixArt is 2D; E1 image metadata has latent_frames=1.
                out = self.model(x.squeeze(2), timestep, y)
                return out[:, :, None, :, :]

        return _OfficialPixArtSigma()


class DiffusersPixArtSigma:
    """Wrapper around diffusers PixArtTransformer2DModel checkpoints."""

    def __new__(cls, config: FinalE1Config) -> Any:
        torch = _torch()
        from diffusers import PixArtTransformer2DModel

        pretrained_dir = Path(config.pretrained_dir)

        class _DiffusersPixArtSigma(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = PixArtTransformer2DModel.from_pretrained(str(pretrained_dir), subfolder="transformer")

            def forward(self, x: Any, text: Any) -> Any:
                bsz = x.shape[0]
                timestep = torch.randint(0, 1000, (bsz,), device=x.device)
                out = self.model(x.squeeze(2), encoder_hidden_states=text, timestep=timestep).sample
                if out.shape[1] > x.shape[1]:
                    out = out[:, : x.shape[1]]
                return out[:, :, None, :, :]

        return _DiffusersPixArtSigma()


class OfficialOpenSoraSTDiT3:
    """Wrapper around the official Open-Sora v1.2 STDiT3 class."""

    def __new__(cls, config: FinalE1Config) -> Any:
        torch = _torch()
        from shape_balancer.official_compat import install_opensora_v12_shims

        repo = config.vendor_repo or "EXTERNAL_RESOURCE"
        install_opensora_v12_shims(repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from opensora.models.stdit.stdit3 import STDiT3, STDiT3Config

        class _OfficialOpenSoraSTDiT3(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = STDiT3(
                    STDiT3Config(
                        input_size=(None, None, None),
                        input_sq_size=256,
                        in_channels=4,
                        patch_size=(config.temporal_patch_size, config.patch_size, config.patch_size),
                        hidden_size=config.embed_dim,
                        depth=config.depth,
                        num_heads=config.num_heads,
                        class_dropout_prob=0.0,
                        caption_channels=config.caption_channels,
                        model_max_length=config.text_tokens,
                        pred_sigma=True,
                        qk_norm=True,
                        enable_flash_attn=False,
                        enable_layernorm_kernel=False,
                        enable_sequence_parallelism=False,
                    )
                )
                _load_pretrained_into_module(self.model, config)

            def forward(self, x: Any, text: Any) -> Any:
                bsz, _channels, _frames, height_latent, width_latent = x.shape
                timestep = torch.randint(0, 1000, (bsz,), device=x.device)
                y = text[:, None, :, :]
                fps = torch.full((bsz,), 8.0, device=x.device, dtype=x.dtype)
                height = torch.full((bsz,), float(height_latent * 8), device=x.device, dtype=x.dtype)
                width = torch.full((bsz,), float(width_latent * 8), device=x.device, dtype=x.dtype)
                out = self.model(x, timestep, y, fps=fps, height=height, width=width)
                if out.shape[1] > x.shape[1]:
                    out = out[:, : x.shape[1]]
                return out

        return _OfficialOpenSoraSTDiT3()


class OpenSoraSTDiTLike:
    """Space-time DiT-like video transformer matching OpenSora/STDiT E1 behavior."""

    def __new__(cls, config: FinalE1Config) -> Any:
        torch = _torch()

        class _OpenSoraSTDiTLike(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch = Patchify3D(4, config.embed_dim, config.patch_size, config.temporal_patch_size)
                self.text_proj = torch.nn.Linear(128, config.embed_dim)
                self.spatial_blocks = torch.nn.ModuleList(
                    [
                        torch.nn.TransformerEncoderLayer(
                            d_model=config.embed_dim,
                            nhead=config.num_heads,
                            dim_feedforward=config.embed_dim * 4,
                            dropout=0.0,
                            activation="gelu",
                            batch_first=True,
                            norm_first=True,
                        )
                        for _ in range(config.depth)
                    ]
                )
                self.temporal_blocks = torch.nn.ModuleList(
                    [
                        torch.nn.TransformerEncoderLayer(
                            d_model=config.embed_dim,
                            nhead=config.num_heads,
                            dim_feedforward=config.embed_dim * 2,
                            dropout=0.0,
                            activation="gelu",
                            batch_first=True,
                            norm_first=True,
                        )
                        for _ in range(max(1, config.depth // 2))
                    ]
                )
                self.norm = torch.nn.LayerNorm(config.embed_dim)
                self.head = torch.nn.Linear(config.embed_dim, 4)

            def forward(self, x: Any, text: Any) -> Any:
                tokens, grid = self.patch(x)
                frames, height, width = grid
                cond = self.text_proj(text).mean(dim=1, keepdim=True)
                tokens = tokens + cond
                bsz = tokens.shape[0]
                hidden = tokens.view(bsz, frames, height * width, -1)
                for block in self.spatial_blocks:
                    hidden = block(hidden.reshape(bsz * frames, height * width, -1)).view(bsz, frames, height * width, -1)
                hidden = hidden.permute(0, 2, 1, 3).contiguous()
                for block in self.temporal_blocks:
                    hidden = block(hidden.reshape(bsz * height * width, frames, -1)).view(bsz, height * width, frames, -1)
                hidden = hidden.permute(0, 2, 1, 3).reshape(bsz, frames * height * width, -1)
                pred = self.head(self.norm(hidden)).mean(dim=1)
                return pred[:, :, None, None, None].expand_as(x)

        return _OpenSoraSTDiTLike()


def run_final_e1_training(config: FinalE1Config) -> dict[str, Any]:
    torch = _torch()
    records = load_metadata(config.metadata_path)
    distributed = config.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", str(config.world_size))) if distributed else config.world_size

    device = _select_device(torch, config.backend, local_rank)
    if distributed:
        torch.distributed.init_process_group(backend=_distributed_backend(device.type))
    _seed_everything(config.seed + rank)

    buckets, grouped_records = records_to_buckets(
        records,
        max_buckets=config.max_buckets,
        max_image_size=config.max_image_size,
        max_video_size=config.max_video_size,
        max_video_frames=config.max_video_frames,
    )
    buckets = _with_final_e1_batch_size(
        buckets,
        config.batch_size_per_rank,
        allow_autotune=config.bucket_batch_autotune,
        gradient_accumulation=config.bucket_gradient_accumulation,
    )
    model = _build_final_model(config).to(device)
    if config.precision == "bf16" and _is_accelerator_device(device):
        model = model.to(dtype=torch.bfloat16)
    if config.checkpoint_in:
        state = torch.load(config.checkpoint_in, map_location=device)
        model.load_state_dict(state)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=_ddp_device_ids(device.type, local_rank))
    optimizer = None if config.eval_only else _build_optimizer(torch, model, config)
    hardware = _hardware_descriptor_for_device(device)
    cost_model = (
        MetaCalibratedCostModel(hardware=hardware)
        if config.use_meta_cost_model
        else OnlineCalibratedCostModel(
            min_records=16,
            refit_interval=16,
            min_scale=0.02,
            hardware=hardware,
            calibration_time_field=config.calibration_time_field,
            clamp_calibration_scale=config.clamp_calibration_scale,
        )
    )
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=cost_model,
        config=SchedulerConfig(
            world_size=world_size,
            device_memory_limit_mb=config.device_memory_limit_mb,
            distribution_tolerance=config.distribution_tolerance,
            distribution_window=config.distribution_window,
            strict_cost_matching=config.strict_cost_matching,
            lookahead_horizon=config.lookahead_horizon,
            lookahead_beam_width=config.lookahead_beam_width,
            tail_window_steps=config.tail_window_steps,
            tail_heavy_bucket_count=config.tail_heavy_bucket_count,
            execution_max_image_size=config.execution_max_image_size,
            wave_cost_cohesion=config.wave_cost_cohesion,
            wave_deficit_trigger=config.wave_deficit_trigger,
            exact_wave_guard=config.exact_wave_guard,
        ),
    )
    controller = (
        AdaptiveController(
            ControllerConfig(
                update_interval=config.controller_interval,
                use_mpc=config.use_mpc,
                allow_batch_growth=False,
            )
        )
        if config.policy == "shape_balancer" and config.controller_interval > 0
        else None
    )
    provider = FinalModelBatchProvider(
        grouped_records,
        device=device,
        seed=config.seed + rank * 31,
        caption_channels=config.provider_caption_channels or config.caption_channels,
        text_tokens=config.text_tokens,
        global_sample_assignment=config.global_sample_assignment,
        synthetic_input_mode=config.synthetic_input_mode,
    )
    if config.enable_cost_calibration and config.warmup_profile_steps_per_bucket > 0:
        _run_final_warmup_profile(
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
        if config.rebuild_after_warmup:
            if distributed:
                torch.distributed.barrier()
            del model, optimizer
            _empty_device_cache(torch, device)
            _seed_everything(config.seed + rank)
            model = _build_final_model(config).to(device)
            if config.precision == "bf16" and _is_accelerator_device(device):
                model = model.to(dtype=torch.bfloat16)
            if config.checkpoint_in:
                state = torch.load(config.checkpoint_in, map_location=device)
                model.load_state_dict(state)
            if distributed:
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=_ddp_device_ids(device.type, local_rank))
            optimizer = None if config.eval_only else _build_optimizer(torch, model, config)
        else:
            _empty_device_cache(torch, device)
        provider = FinalModelBatchProvider(
            grouped_records,
            device=device,
            seed=config.seed + rank * 31,
            caption_channels=config.provider_caption_channels or config.caption_channels,
            text_tokens=config.text_tokens,
            global_sample_assignment=config.global_sample_assignment,
            synthetic_input_mode=config.synthetic_input_mode,
        )
    rng = random.Random(config.seed)
    profile_path = _rank_path(config.profile_out, rank, distributed)
    writer = JSONLProfileWriter(profile_path)
    step_times: list[float] = []
    idle_times: list[float] = []
    peak_memory_mb = 0.0
    losses: list[float] = []
    controller_updates = 0
    try:
        for step in range(config.steps):
            assignments = _plan_assignments(config.policy, step, scheduler, rng, distributed, rank)
            wave_homogeneous = len({item.bucket_id for item in assignments}) == 1
            assignment = assignments[rank]
            execution_assignment = _execution_assignment(assignment, max_image_size=config.execution_max_image_size)
            x, text, target, batch_records = provider.batch_for_assignment(execution_assignment)
            if config.precision == "bf16" and _is_accelerator_device(device):
                x = x.to(dtype=torch.bfloat16)
                text = text.to(dtype=torch.bfloat16)
                target = target.to(dtype=torch.bfloat16)
            record, loss_value = _run_final_step(
                torch,
                model,
                optimizer,
                x,
                text,
                target,
                assignment,
                device,
                distributed,
                eval_only=config.eval_only,
                grad_clip_norm=config.grad_clip_norm,
                wave_homogeneous=wave_homogeneous,
                check_finite_loss=config.check_finite_loss,
                split_comm_timing=config.split_comm_timing,
            )
            sample_paths = [item.path for item in batch_records]
            record.metadata.update(
                {
                    "model_family": config.model_family,
                    "model_class": _model_label(config.model_family, config.official_model),
                    "backend": config.backend,
                    "device": str(device),
                    "vendor_repo": config.vendor_repo,
                    "pretrained_dir": config.pretrained_dir,
                    "pretrained_ckpt": config.pretrained_ckpt,
                    "sample_paths": sample_paths,
                    "sample_count": len(batch_records),
                    "warmup_filtered": config.enable_cost_calibration and config.warmup_profile_steps_per_bucket > 0,
                    "warmup_profile_steps_per_bucket": config.warmup_profile_steps_per_bucket,
                }
            )
            if sample_paths and all(path.startswith("dense://") for path in sample_paths):
                record.metadata["profile_source"] = "e1_dense_profile"
            record.metadata["loss"] = float(loss_value)
            writer.write(record)
            step_times.append(record.observed_step_time_ms)
            idle_times.append(record.rank_idle_time_ms)
            losses.append(loss_value)
            peak_memory_mb = max(peak_memory_mb, record.observed_peak_memory_mb or 0.0)
            if rank == 0:
                if config.enable_cost_calibration and not record.metadata.get("ddp_wait_contaminated", False):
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
        writer.close()

    if distributed:
        torch.distributed.barrier()
    if rank == 0 and config.checkpoint_out and not config.eval_only:
        checkpoint_model = model.module if hasattr(model, "module") else model
        checkpoint_path = Path(config.checkpoint_out)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_model.state_dict(), checkpoint_path)
    if rank == 0:
        summary = _write_final_summary(
            config,
            records,
            buckets,
            step_times,
            idle_times,
            losses,
            peak_memory_mb,
            distributed,
            world_size,
            device,
            controller_updates=controller_updates,
            mpc_enabled=controller is not None,
            cost_model_class=type(scheduler.cost_model).__name__,
        )
    else:
        summary = {}
    if distributed:
        torch.distributed.destroy_process_group()
    return summary


def _run_final_warmup_profile(
    *,
    torch: Any,
    config: FinalE1Config,
    scheduler: ShapeAwareScheduler,
    provider: FinalModelBatchProvider,
    model: Any,
    optimizer: Any | None,
    device: Any,
    distributed: bool,
    rank: int,
) -> None:
    warmup_step = 0
    for bucket in scheduler.buckets:
        # Discard one unrecorded compile-warmup step per bucket so first-time
        # NPU/GPU graph/kernel compilation latency never inverts cost calibration.
        total_passes = config.warmup_profile_steps_per_bucket + 1
        for pass_idx in range(total_passes):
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
            execution_assignment = _execution_assignment(assignment, max_image_size=config.execution_max_image_size)
            x, text, target, _ = provider.batch_for_assignment(execution_assignment)
            if config.precision == "bf16" and _is_accelerator_device(device):
                x = x.to(dtype=torch.bfloat16)
                text = text.to(dtype=torch.bfloat16)
                target = target.to(dtype=torch.bfloat16)
            record, _ = _run_final_step(
                torch,
                model,
                optimizer,
                x,
                text,
                target,
                assignment,
                device,
                distributed,
                eval_only=config.eval_only,
                grad_clip_norm=config.grad_clip_norm,
                wave_homogeneous=True,
                check_finite_loss=config.check_finite_loss,
                split_comm_timing=config.split_comm_timing,
            )
            if pass_idx == 0:
                continue
            records = _collect_profile_records(torch, record, distributed=distributed, world_size=scheduler.config.world_size)
            if rank == 0:
                for item in records:
                    scheduler.observe(item)
                if config.bucket_batch_autotune:
                    bucket = next(item for item in scheduler.buckets if item.bucket_id == assignment.bucket_id)
                    peak = max(float(item.observed_peak_memory_mb or 0.0) for item in records)
                    if peak > 0 and peak <= config.device_memory_limit_mb * 0.45 and bucket.shape.latent_tokens <= 24_576:
                        scheduler.update_bucket(bucket.bucket_id, batch_size=min(4, max(1, bucket.max_batch_size)))
    if rank == 0:
        if hasattr(scheduler.cost_model, "fit"):
            scheduler.cost_model.fit()
        if hasattr(scheduler.cost_model, "adapt"):
            scheduler.cost_model.adapt()
        calibrated = {
            bucket.bucket_id: round(scheduler.cost_model.predict(bucket.features()).step_time_ms, 2)
            for bucket in scheduler.buckets
        }
        print(json.dumps({"event": "warmup_calibrated_predictions_ms", "predictions": calibrated}, sort_keys=True), flush=True)


def _build_final_model(config: FinalE1Config) -> Any:
    family = config.model_family.lower()
    if config.official_model and family in {"pixart", "pixart-sigma", "image", "dit"}:
        return OfficialPixArtSigma(config)
    if config.official_model and family in {"opensora", "stdit", "video"}:
        return OfficialOpenSoraSTDiT3(config)
    if family in {"pixart", "pixart-sigma", "image", "dit"}:
        return PixArtSigmaLikeDiT(config)
    if family in {"opensora", "stdit", "video"}:
        return OpenSoraSTDiTLike(config)
    raise ValueError(f"unknown model_family: {config.model_family!r}")


def _has_diffusers_pixart_transformer(config: FinalE1Config) -> bool:
    if not config.pretrained_dir:
        return False
    root = Path(config.pretrained_dir)
    return (root / "transformer" / "config.json").exists() and (
        root / "transformer" / "diffusion_pytorch_model.safetensors"
    ).exists()


def _load_pretrained_into_module(module: Any, config: FinalE1Config) -> None:
    checkpoint = _resolve_pretrained_checkpoint(config)
    if checkpoint is None:
        return
    state = _load_pretrained_state_dict(checkpoint, map_location="cpu")
    result = module.load_state_dict(state, strict=False)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(
        json.dumps(
            {
                "event": "loaded_pretrained_checkpoint",
                "checkpoint": str(checkpoint),
                "loaded_keys": len(state),
                "missing_keys": missing[:20],
                "unexpected_keys": unexpected[:20],
                "missing_key_count": len(missing),
                "unexpected_key_count": len(unexpected),
            },
            sort_keys=True,
        )
    )


def _resolve_pretrained_checkpoint(config: FinalE1Config) -> Path | None:
    if config.pretrained_ckpt:
        return Path(config.pretrained_ckpt)
    if not config.pretrained_dir:
        return None
    root = Path(config.pretrained_dir)
    candidates = [
        root / "model.safetensors",
        root / "diffusion_pytorch_model.safetensors",
        root / "pytorch_model.bin",
        root / "pytorch_model.pt",
        root / "model.pt",
        root / "model.pth",
        root / "ckpt.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for pattern in ("*.safetensors", "*.pt", "*.pth", "*.bin"):
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"no pretrained checkpoint found under {root}")


def _load_pretrained_state_dict(path: str | Path, *, map_location: Any = "cpu") -> dict[str, Any]:
    torch = _torch()
    checkpoint = Path(path)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(checkpoint), device=str(map_location) if isinstance(map_location, str) else "cpu")
    else:
        raw = torch.load(checkpoint, map_location=map_location)
    state = _unwrap_state_dict(raw)
    return {_strip_checkpoint_prefix(key): value for key, value in state.items()}


def _unwrap_state_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"checkpoint must be a dict, got {type(raw).__name__}")
    for key in ("state_dict", "model", "module", "ema", "ema_state_dict"):
        value = raw.get(key)
        if isinstance(value, dict) and value and all(hasattr(item, "shape") for item in value.values()):
            return value
    if raw and all(hasattr(item, "shape") for item in raw.values()):
        return raw
    for key in ("state_dict", "model", "module", "ema", "ema_state_dict"):
        value = raw.get(key)
        if isinstance(value, dict):
            nested = _unwrap_state_dict(value)
            if nested:
                return nested
    raise ValueError("checkpoint does not contain a tensor state_dict")


def _strip_checkpoint_prefix(key: str) -> str:
    prefixes = ("module.model.", "model.", "module.", "ema.", "ema_model.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _build_optimizer(torch: Any, model: Any, config: FinalE1Config) -> Any:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    raise ValueError(f"unknown optimizer: {config.optimizer!r}")


def _run_microbatches(
    torch: Any,
    model: Any,
    optimizer: Any | None,
    x: Any,
    text: Any,
    target: Any,
    *,
    gradient_accumulation: int,
    grad_clip_norm: float,
    eval_only: bool,
) -> Any:
    """Run one logical batch with real gradient accumulation.

    ``x`` always describes the full logical batch. Each micro-batch is a
    contiguous slice; losses are normalized by micro-batch count so the result
    matches a single large-batch reduction. The optimizer steps exactly once.
    """

    if gradient_accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive")
    batch_size = int(x.shape[0])
    if batch_size < 1:
        raise ValueError("batch must contain at least one sample")
    accumulation = min(gradient_accumulation, batch_size)
    if eval_only:
        with torch.no_grad():
            out = model(x, text)
            return torch.nn.functional.mse_loss(out.float(), target.float())
    if optimizer is None:
        raise ValueError("optimizer is required for training")
    optimizer.zero_grad(set_to_none=True)
    loss_value = None
    chunks_x = _even_chunks(torch, x, accumulation)
    chunks_text = _even_chunks(torch, text, accumulation)
    chunks_target = _even_chunks(torch, target, accumulation)
    for x_chunk, text_chunk, target_chunk in zip(chunks_x, chunks_text, chunks_target):
        out = model(x_chunk, text_chunk)
        loss = torch.nn.functional.mse_loss(out.float(), target_chunk.float())
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError("non-finite training loss")
        scaled = loss / accumulation
        scaled.backward()
        loss_value = loss.detach()
    if grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    if loss_value is None:
        raise RuntimeError("empty micro-batch loop")
    return loss_value


def _even_chunks(torch: Any, tensor: Any, parts: int) -> list[Any]:
    if parts <= 1:
        return [tensor]
    size = int(tensor.shape[0])
    if size < parts:
        raise ValueError("gradient accumulation exceeds batch size")
    base = size // parts
    remainder = size % parts
    chunks = []
    offset = 0
    for index in range(parts):
        width = base + (1 if index < remainder else 0)
        chunks.append(tensor[offset : offset + width])
        offset += width
    return chunks


def _run_microbatches_timed(
    torch: Any,
    model: Any,
    optimizer: Any | None,
    x: Any,
    text: Any,
    target: Any,
    *,
    gradient_accumulation: int,
    grad_clip_norm: float,
    eval_only: bool,
    device: Any,
    check_finite_loss: bool = True,
) -> tuple[Any, float]:
    """Run micro-batches while separately timing communication-free forward compute."""

    if gradient_accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive")
    batch_size = int(x.shape[0])
    if batch_size < 1:
        raise ValueError("batch must contain at least one sample")
    accumulation = min(gradient_accumulation, batch_size)
    if eval_only:
        with torch.no_grad():
            fwd_start = time.perf_counter()
            out = model(x, text)
            loss = torch.nn.functional.mse_loss(out.float(), target.float())
            _synchronize_device(torch, device)
            return loss, (time.perf_counter() - fwd_start) * 1000.0
    if optimizer is None:
        raise ValueError("optimizer is required for training")
    optimizer.zero_grad(set_to_none=True)
    loss_value = None
    forward_ms = 0.0
    chunks_x = _even_chunks(torch, x, accumulation)
    chunks_text = _even_chunks(torch, text, accumulation)
    chunks_target = _even_chunks(torch, target, accumulation)
    for x_chunk, text_chunk, target_chunk in zip(chunks_x, chunks_text, chunks_target):
        fwd_start = time.perf_counter()
        out = model(x_chunk, text_chunk)
        loss = torch.nn.functional.mse_loss(out.float(), target_chunk.float())
        _synchronize_device(torch, device)
        forward_ms += (time.perf_counter() - fwd_start) * 1000.0
        if check_finite_loss and not bool(torch.isfinite(loss).all()):
            raise RuntimeError("non-finite training loss")
        scaled = loss / accumulation
        scaled.backward()
        loss_value = loss.detach()
    if grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    if loss_value is None:
        raise RuntimeError("empty micro-batch loop")
    return loss_value, forward_ms


def _run_final_step(
    torch: Any,
    model: Any,
    optimizer: Any | None,
    x: Any,
    text: Any,
    target: Any,
    assignment: Assignment,
    device: Any,
    distributed: bool,
    eval_only: bool = False,
    grad_clip_norm: float = 1.0,
    wave_homogeneous: bool = True,
    check_finite_loss: bool = True,
    split_comm_timing: bool = False,
) -> tuple[ProfileRecord, float]:
    _reset_peak_memory_stats(torch, device)
    _synchronize_device(torch, device)
    if split_comm_timing:
        use_ddp_no_sync = distributed and hasattr(model, "no_sync")
        sync_context = model.no_sync() if use_ddp_no_sync else contextlib.nullcontext()
        start = time.perf_counter()
        if eval_only:
            with torch.no_grad():
                out = model(x, text)
                loss = torch.nn.functional.mse_loss(out.float(), target.float())
            compute_ms = (time.perf_counter() - start) * 1000.0
            comm_ms = 0.0
            optimizer_ms = 0.0
        else:
            if optimizer is None:
                raise ValueError("optimizer is required for training")
            optimizer.zero_grad(set_to_none=True)
            with sync_context:
                out = model(x, text)
                loss = torch.nn.functional.mse_loss(out.float(), target.float())
                if check_finite_loss and not bool(torch.isfinite(loss).all()):
                    raise RuntimeError("non-finite training loss")
                loss.backward()
            _synchronize_device(torch, device)
            compute_ms = (time.perf_counter() - start) * 1000.0
            comm_start = time.perf_counter()
            if use_ddp_no_sync:
                world = torch.distributed.get_world_size()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                        parameter.grad.div_(world)
                _synchronize_device(torch, device)
            comm_ms = (time.perf_counter() - comm_start) * 1000.0
            opt_start = time.perf_counter()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            _synchronize_device(torch, device)
            optimizer_ms = (time.perf_counter() - opt_start) * 1000.0
        local_total_ms = compute_ms + comm_ms + optimizer_ms
        global_step_ms = _global_max_float(torch, local_total_ms, device) if distributed else local_total_ms
        idle_ms = max(0.0, global_step_ms - local_total_ms)
        peak_memory_mb = _max_memory_allocated_mb(torch, device)
        return (
            ProfileRecord(
                step=assignment.step,
                bucket_id=assignment.bucket_id,
                group_id=assignment.group_id,
                features=CostFeatures(
                    shape=assignment.shape,
                    batch_size=assignment.batch_size,
                    model_type="patch_attention",
                    precision="bf16",
                    parallel_mode=assignment.parallel_mode,
                    sp_shards=assignment.sp_shards,
                    dsp_enabled=assignment.dsp_enabled,
                    gradient_accumulation=assignment.gradient_accumulation,
                ),
                observed_step_time_ms=global_step_ms,
                observed_peak_memory_mb=peak_memory_mb,
                observed_compute_time_ms=compute_ms,
                observed_communication_time_ms=comm_ms,
                rank_idle_time_ms=idle_ms,
                all_reduce_wait_ms=comm_ms,
                metadata={"optimizer_ms": optimizer_ms},
            ),
            float(loss.detach().cpu().item()),
        )

    start = time.perf_counter()
    loss, forward_ms = _run_microbatches_timed(
        torch,
        model,
        optimizer,
        x,
        text,
        target,
        gradient_accumulation=assignment.gradient_accumulation,
        grad_clip_norm=grad_clip_norm,
        eval_only=eval_only,
        device=device,
        check_finite_loss=check_finite_loss,
    )
    _synchronize_device(torch, device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    global_step_ms = _global_max_float(torch, elapsed_ms, device) if distributed else elapsed_ms
    max_forward_ms = _global_max_float(torch, forward_ms, device) if distributed else forward_ms
    raw_idle_ms = max(0.0, global_step_ms - elapsed_ms)
    is_uncontended = (not distributed) or wave_homogeneous or (max_forward_ms <= 0.0) or (forward_ms >= 0.95 * max_forward_ms)
    if is_uncontended:
        est_compute_ms = elapsed_ms
        est_barrier_idle_ms = raw_idle_ms
    else:
        est_compute_ms = elapsed_ms * (forward_ms / max(max_forward_ms, 1e-6))
        est_barrier_idle_ms = max(raw_idle_ms, global_step_ms - est_compute_ms)
    peak_memory_mb = _max_memory_allocated_mb(torch, device)
    meta: dict[str, Any] = {
        "forward_time_ms": round(forward_ms, 4),
        "max_forward_time_ms": round(max_forward_ms, 4),
        "wave_homogeneous": bool(wave_homogeneous),
        "ddp_wait_contaminated": bool(not is_uncontended),
        "estimated_compute_time_ms": round(est_compute_ms, 4),
        "estimated_barrier_idle_ms": round(est_barrier_idle_ms, 4),
    }
    if is_uncontended:
        meta["uncontended_step_time_ms"] = round(elapsed_ms, 4)
    return (
        ProfileRecord(
            step=assignment.step,
            bucket_id=assignment.bucket_id,
            group_id=assignment.group_id,
            features=CostFeatures(
                shape=assignment.shape,
                batch_size=assignment.batch_size,
                model_type="patch_attention",
                precision="bf16",
                parallel_mode=assignment.parallel_mode,
                sp_shards=assignment.sp_shards,
                dsp_enabled=assignment.dsp_enabled,
                gradient_accumulation=assignment.gradient_accumulation,
            ),
            observed_step_time_ms=global_step_ms,
            observed_peak_memory_mb=peak_memory_mb,
            observed_compute_time_ms=est_compute_ms,
            observed_communication_time_ms=est_barrier_idle_ms,
            rank_idle_time_ms=est_barrier_idle_ms,
            all_reduce_wait_ms=est_barrier_idle_ms,
            metadata=meta,
        ),
        float(loss.detach().cpu().item()),
    )


def _plan_assignments(policy: str, step: int, scheduler: ShapeAwareScheduler, rng: random.Random, distributed: bool, rank: int) -> list[Assignment]:
    if rank == 0:
        if policy == "shape_balancer":
            assignments = scheduler.plan_step()
        elif policy == "random":
            assignments = _random_assignments(step, scheduler, rng)
        elif policy == "matched_random":
            assignments = scheduler.plan_step_random(rng)
        else:
            raise ValueError(f"unknown policy: {policy}")
        payload = [item.as_dict() for item in assignments]
    else:
        payload = None
    if distributed:
        torch = _torch()
        values = [payload]
        torch.distributed.broadcast_object_list(values, src=0)
        payload = values[0]
    return [_assignment_from_dict(item) for item in payload]


def _random_assignments(step: int, scheduler: ShapeAwareScheduler, rng: random.Random) -> list[Assignment]:
    assignments = []
    for group_id in range(scheduler.config.group_count):
        bucket = _weighted_bucket(scheduler.buckets, rng)
        features = bucket.features()
        prediction = scheduler.cost_model.predict(features)
        rank_start = group_id * scheduler.config.ranks_per_group
        assignments.append(
            Assignment(
                step=step,
                group_id=group_id,
                rank_ids=tuple(range(rank_start, rank_start + scheduler.config.ranks_per_group)),
                bucket_id=bucket.bucket_id,
                shape=bucket.shape,
                batch_size=max(1, min(features.batch_size, bucket.max_batch_size)),
                gradient_accumulation=features.gradient_accumulation,
                predicted_step_time_ms=prediction.step_time_ms,
                predicted_peak_memory_mb=prediction.peak_memory_mb,
                parallel_mode=features.parallel_mode,
                sp_shards=features.sp_shards,
                dsp_enabled=features.dsp_enabled,
            )
        )
    return assignments


def _execution_assignment(assignment: Assignment, *, max_image_size: int) -> Assignment:
    if max_image_size <= 0 or assignment.shape.is_video:
        return assignment
    height = min(assignment.shape.height, max_image_size)
    width = min(assignment.shape.width, max_image_size)
    if height == assignment.shape.height and width == assignment.shape.width:
        return assignment
    shape = ShapeSpec(
        assignment.shape.shape_type,
        height=height,
        width=width,
        frames=assignment.shape.frames,
        name=assignment.shape.name,
        fps_bucket=assignment.shape.fps_bucket,
        text_tokens=assignment.shape.text_tokens,
    )
    return Assignment(
        step=assignment.step,
        group_id=assignment.group_id,
        rank_ids=assignment.rank_ids,
        bucket_id=assignment.bucket_id,
        shape=shape,
        batch_size=assignment.batch_size,
        gradient_accumulation=assignment.gradient_accumulation,
        predicted_step_time_ms=assignment.predicted_step_time_ms,
        predicted_peak_memory_mb=assignment.predicted_peak_memory_mb,
        parallel_mode=assignment.parallel_mode,
        sp_shards=assignment.sp_shards,
        dsp_enabled=assignment.dsp_enabled,
    )


def _weighted_bucket(buckets: list[Any], rng: random.Random) -> Any:
    threshold = rng.random()
    cumulative = 0.0
    for bucket in buckets:
        cumulative += bucket.target_probability
        if threshold <= cumulative:
            return bucket
    return buckets[-1]


def _with_final_e1_batch_size(
    buckets: list[Any],
    batch_size_per_rank: int,
    *,
    allow_autotune: bool = False,
    gradient_accumulation: int = 0,
) -> list[Any]:
    if batch_size_per_rank <= 0:
        raise ValueError("batch_size_per_rank must be positive")
    if gradient_accumulation < 0:
        raise ValueError("gradient_accumulation must be non-negative")
    for bucket in buckets:
        bucket.min_batch_size = batch_size_per_rank
        bucket.batch_size = batch_size_per_rank
        if allow_autotune:
            token_budget = 32_768
            token_limit = max(1, token_budget // max(1, bucket.shape.latent_tokens))
            bucket.max_batch_size = max(batch_size_per_rank, min(8, token_limit))
        else:
            bucket.max_batch_size = batch_size_per_rank
        if gradient_accumulation > 0:
            bucket.gradient_accumulation = gradient_accumulation
            bucket.max_gradient_accumulation = gradient_accumulation
    return buckets


def _empty_device_cache(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "npu" and hasattr(torch, "npu"):
        try:
            torch.npu.empty_cache()
        except Exception:
            pass


def _write_final_summary(
    config: FinalE1Config,
    records: list[MediaRecord],
    buckets: list[Any],
    step_times: list[float],
    idle_times: list[float],
    losses: list[float],
    peak_memory_mb: float,
    distributed: bool,
    world_size: int,
    device: Any,
    *,
    controller_updates: int = 0,
    mpc_enabled: bool = False,
    cost_model_class: str = "",
) -> dict[str, Any]:
    profile_files = [str(_rank_path(config.profile_out, rank, distributed)) for rank in range(world_size)] if distributed else [config.profile_out]
    aggregate = _aggregate_profile_files(profile_files)
    summary = {
        "model_family": config.model_family,
        "model_class": _model_label(config.model_family, config.official_model),
        "backend": config.backend,
        "device": str(device),
        "vendor_repo": config.vendor_repo,
        "steps": config.steps,
        "world_size": world_size,
        "distributed": distributed,
        "policy": config.policy,
        "optimizer": config.optimizer,
        "mpc_enabled": bool(mpc_enabled),
        "controller_interval": config.controller_interval,
        "controller_updates": controller_updates,
        "use_meta_cost_model": bool(config.use_meta_cost_model),
        "cost_model_class": cost_model_class,
        "distribution_tolerance": config.distribution_tolerance,
        "distribution_window": config.distribution_window,
        "execution_max_image_size": config.execution_max_image_size,
        "warmup_profile_steps_per_bucket": config.warmup_profile_steps_per_bucket,
        "calibration_time_field": config.calibration_time_field,
        "synthetic_input_mode": config.synthetic_input_mode,
        "eval_only": config.eval_only,
        "checkpoint_in": config.checkpoint_in,
        "checkpoint_out": config.checkpoint_out,
        "batch_size_per_rank": config.batch_size_per_rank,
        "metadata_records": len(records),
        "bucket_count": len(buckets),
        "mean_step_time_ms_rank0": round(mean(step_times), 4) if step_times else 0.0,
        "p95_step_time_ms_rank0": round(_percentile(step_times, 95.0), 4),
        "mean_rank_idle_time_ms_rank0": round(mean(idle_times), 4) if idle_times else 0.0,
        "p95_rank_idle_time_ms_rank0": round(_percentile(idle_times, 95.0), 4),
        "peak_memory_mb_rank0": round(peak_memory_mb, 4),
        "mean_loss_rank0": round(mean(losses), 6) if losses else 0.0,
        "controller_updates": controller_updates,
        "profile_files": profile_files,
        "aggregate_profile": aggregate,
    }
    path = Path(config.summary_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _model_label(model_family: str, official_model: bool = False) -> str:
    if model_family.lower() in {"pixart", "pixart-sigma", "image", "dit"}:
        if official_model:
            return "Official PixArt-Sigma PixArtMS"
        return "PixArt-Sigma/DiT-style patch transformer"
    if official_model:
        return "Official Open-Sora v1.2 STDiT3"
    return "OpenSora/STDiT-like space-time patch transformer"


def _rank_path(path: str, rank: int, distributed: bool) -> Path:
    base = Path(path)
    if not distributed:
        return base
    return base.with_name(f"{base.stem}.rank{rank}{base.suffix}")


def _global_max_float(torch: Any, value: float, device: Any) -> float:
    tensor = torch.tensor([value], device=device, dtype=torch.float32)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return float(tensor.item())


def _hardware_descriptor_for_device(device: Any) -> HardwareDescriptor | None:
    device_type = getattr(device, "type", "")
    if device_type == "npu":
        return HardwareDescriptor.for_name("910b")
    if device_type == "cuda":
        return HardwareDescriptor.for_name("4090")
    return None


def _select_device(torch: Any, backend: str, local_rank: int) -> Any:
    choice = backend.lower()
    if choice == "auto":
        if torch.cuda.is_available():
            return _cuda_device(torch, local_rank)
        if _npu_is_available(torch):
            return _npu_device(torch, local_rank)
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--backend cuda requested, but CUDA is not available")
        return _cuda_device(torch, local_rank)
    if choice == "npu":
        _require_npu(torch)
        return _npu_device(torch, local_rank)
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown backend: {backend!r}")


def _cuda_device(torch: Any, local_rank: int) -> Any:
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def _npu_device(torch: Any, local_rank: int) -> Any:
    npu = _require_npu(torch)
    try:
        npu.set_device(local_rank)
    except TypeError:
        npu.set_device(f"npu:{local_rank}")
    return torch.device("npu", local_rank)


def _npu_is_available(torch: Any) -> bool:
    try:
        npu = _require_npu(torch)
    except RuntimeError:
        return False
    return bool(npu.is_available()) if hasattr(npu, "is_available") else True


def _require_npu(torch: Any) -> Any:
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional Ascend runtime
        raise RuntimeError("torch_npu is required for --backend npu") from exc
    npu = getattr(torch, "npu", None)
    if npu is None:
        raise RuntimeError("torch_npu did not register torch.npu")
    if hasattr(npu, "is_available") and not npu.is_available():
        raise RuntimeError("--backend npu requested, but no NPU is available")
    return npu


def _distributed_backend(device_type: str) -> str:
    override = os.environ.get("SHAPE_BALANCER_DDP_BACKEND")
    if override:
        return override
    if os.environ.get("SHAPE_BALANCER_FORCE_GLOO") == "1":
        return "gloo"
    if device_type == "cuda":
        return "nccl"
    if device_type == "npu":
        return "hccl"
    return "gloo"


def _ddp_device_ids(device_type: str, local_rank: int) -> list[int] | None:
    if device_type == "cuda":
        return [local_rank]
    return None


def _is_accelerator_device(device: Any) -> bool:
    return device.type in {"cuda", "npu"}


def _synchronize_device(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu":
        torch.npu.synchronize(device)


def _reset_peak_memory_stats(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "npu" and hasattr(torch.npu, "reset_peak_memory_stats"):
        torch.npu.reset_peak_memory_stats(device)


def _max_memory_allocated_mb(torch: Any, device: Any) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    if device.type == "npu" and hasattr(torch.npu, "max_memory_allocated"):
        return torch.npu.max_memory_allocated(device) / (1024 * 1024)
    return 0.0


def _seed_everything(seed: int) -> None:
    torch = _torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    npu = getattr(torch, "npu", None)
    if npu is not None and (not hasattr(npu, "is_available") or npu.is_available()):
        if hasattr(npu, "manual_seed_all"):
            npu.manual_seed_all(seed)
        elif hasattr(npu, "manual_seed"):
            npu.manual_seed(seed)


def _torch() -> Any:
    import torch

    return torch

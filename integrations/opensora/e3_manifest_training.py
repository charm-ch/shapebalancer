"""Deterministic logical-step primitives for manifest-driven E3 training."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import time
from typing import Any, Callable, Iterable

import torch

from integrations.opensora.e3_manifest_data import LoadedManifestSample
from integrations.opensora.e3_packed_sampler import PackedNativeBatch
from shape_balancer.e3_work_manifest import WorkRecord


@dataclass(frozen=True)
class EncodedManifestSample:
    record: WorkRecord
    latent: torch.Tensor
    model_args: dict[str, torch.Tensor]


@dataclass(frozen=True)
class RFlowExample:
    sample: EncodedManifestSample
    noise: torch.Tensor
    timestep: torch.Tensor
    noised_latent: torch.Tensor
    target: torch.Tensor


@dataclass(frozen=True)
class LogicalStepResult:
    loss: float
    sample_ids: tuple[str, ...]
    token_count: int
    pack_sizes: tuple[int, ...]
    forward_s: float
    backward_s: float
    optimizer_s: float


def encode_manifest_samples(
    samples: Iterable[LoadedManifestSample],
    *,
    vae: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[EncodedManifestSample, ...]:
    encoded: list[EncodedManifestSample] = []
    with torch.no_grad():
        for sample in samples:
            video = sample.video
            if video.ndim != 4:
                raise ValueError(f"manifest video must be CTHW, got shape={tuple(video.shape)}")
            latent = vae.encode(video.unsqueeze(0).to(device=device, dtype=dtype))
            if not isinstance(latent, torch.Tensor) or latent.ndim != 5 or latent.shape[0] != 1:
                raise ValueError("VAE must return one BCTHW latent per manifest sample")
            model_args = {
                key: _move_model_arg(value, device=device, dtype=dtype)
                for key, value in sample.model_args.items()
            }
            encoded.append(
                EncodedManifestSample(
                    record=sample.record,
                    latent=latent,
                    model_args=model_args,
                )
            )
    return tuple(encoded)


def build_rflow_example(
    sample: EncodedManifestSample, *, num_timesteps: int
) -> RFlowExample:
    if num_timesteps <= 0:
        raise ValueError("num_timesteps must be positive")
    latent = sample.latent
    noise_generator = torch.Generator(device=latent.device)
    noise_generator.manual_seed(sample.record.noise_seed)
    noise = torch.randn(latent.shape, generator=noise_generator, device=latent.device, dtype=latent.dtype)
    timestep_generator = torch.Generator(device=latent.device)
    timestep_generator.manual_seed(sample.record.timestep_seed)
    timestep = torch.rand(
        (latent.shape[0],), generator=timestep_generator, device=latent.device, dtype=torch.float32
    ) * num_timesteps
    timepoint = 1.0 - timestep / num_timesteps
    while timepoint.ndim < latent.ndim:
        timepoint = timepoint.unsqueeze(-1)
    noised_latent = timepoint.to(latent.dtype) * latent + (1.0 - timepoint.to(latent.dtype)) * noise
    return RFlowExample(
        sample=sample,
        noise=noise,
        timestep=timestep,
        noised_latent=noised_latent,
        target=latent - noise,
    )


def dense_rflow_loss(model: Any, sample: EncodedManifestSample, *, num_timesteps: int) -> torch.Tensor:
    example = build_rflow_example(sample, num_timesteps=num_timesteps)
    output = model(example.noised_latent, example.timestep, **sample.model_args)
    return _velocity_loss(output, example.target)


def packed_rflow_loss(
    model: Any,
    samples: Iterable[EncodedManifestSample],
    *,
    logical_step: int,
    num_timesteps: int,
) -> torch.Tensor:
    samples = tuple(samples)
    if len(samples) < 2:
        raise ValueError("formal packed execution requires at least two samples per pack")
    examples = tuple(build_rflow_example(sample, num_timesteps=num_timesteps) for sample in samples)
    model_args = []
    for example in examples:
        arguments = dict(example.sample.model_args)
        arguments["timestep"] = example.timestep
        model_args.append(arguments)
    batch = PackedNativeBatch(
        logical_step=logical_step,
        sample_ids=tuple(sample.record.sample_id for sample in samples),
        videos=tuple(example.noised_latent for example in examples),
        model_args=tuple(model_args),
        token_counts=tuple(sample.record.token_count for sample in samples),
        pack_signature="|".join(sample.record.sample_id for sample in samples),
    )
    outputs = model(batch)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != len(examples):
        raise RuntimeError("packed model must return one output tensor per sample")
    return torch.stack(
        tuple(_velocity_loss(output, example.target) for output, example in zip(outputs, examples))
    ).mean()


def train_manifest_logical_step(
    model: Any,
    samples: Iterable[EncodedManifestSample],
    *,
    optimizer: Any,
    logical_step: int,
    num_timesteps: int,
    pack_sample_ids: Iterable[Iterable[str]] | None,
    process_group: Any,
    gradient_world_size: int,
    allow_singleton_pack: bool = False,
    synchronize: Callable[[], None] | None = None,
) -> LogicalStepResult:
    samples = tuple(samples)
    if not samples:
        raise ValueError("logical step has no local samples")
    if gradient_world_size <= 0:
        raise ValueError("gradient_world_size must be positive")
    sample_by_id = {sample.record.sample_id: sample for sample in samples}
    if len(sample_by_id) != len(samples):
        raise ValueError("logical step contains duplicate sample IDs")

    if pack_sample_ids is None:
        groups = tuple((sample.record.sample_id,) for sample in samples)
    else:
        groups = tuple(tuple(group) for group in pack_sample_ids)
        actual = [sample_id for group in groups for sample_id in group]
        if Counter(actual) != Counter(sample_by_id.keys()):
            raise ValueError("pack coverage does not exactly match local logical-step work")
        if any(not group for group in groups):
            raise ValueError("pack groups must not be empty")
        if not allow_singleton_pack and any(len(group) < 2 for group in groups):
            raise ValueError("formal packed execution requires pack size greater than one")

    optimizer.zero_grad(set_to_none=True)
    sample_count = len(samples)
    loss_sum = 0.0
    forward_s = 0.0
    backward_s = 0.0
    sync = synchronize or (lambda: None)
    for group in groups:
        group_samples = tuple(sample_by_id[sample_id] for sample_id in group)
        context = model.no_sync() if gradient_world_size > 1 and hasattr(model, "no_sync") else nullcontext()
        with context:
            sync()
            started = time.perf_counter()
            if len(group_samples) == 1:
                loss = dense_rflow_loss(model, group_samples[0], num_timesteps=num_timesteps)
            else:
                loss = packed_rflow_loss(
                    model,
                    group_samples,
                    logical_step=logical_step,
                    num_timesteps=num_timesteps,
                )
            sync()
            forward_s += time.perf_counter() - started
            weight = len(group_samples) / sample_count
            started = time.perf_counter()
            (loss * weight).backward()
            sync()
            backward_s += time.perf_counter() - started
        loss_sum += float(loss.detach()) * len(group_samples)

    started = time.perf_counter()
    if gradient_world_size > 1:
        _average_gradients(model, process_group=process_group, world_size=gradient_world_size)
    optimizer.step()
    sync()
    optimizer_s = time.perf_counter() - started
    return LogicalStepResult(
        loss=loss_sum / sample_count,
        sample_ids=tuple(sample.record.sample_id for sample in samples),
        token_count=sum(sample.record.token_count for sample in samples),
        pack_sizes=tuple(len(group) for group in groups),
        forward_s=forward_s,
        backward_s=backward_s,
        optimizer_s=optimizer_s,
    )


def _velocity_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if not isinstance(output, torch.Tensor) or output.ndim != target.ndim:
        raise ValueError("RFlow model output must be a tensor matching the target rank")
    if output.shape[1] != target.shape[1] * 2:
        raise ValueError("RFlow model output channel count must be twice the latent channels")
    velocity = output.chunk(2, dim=1)[0]
    if velocity.shape != target.shape:
        raise ValueError("RFlow velocity prediction shape does not match target")
    return (velocity - target).float().pow(2).flatten(1).mean(1).mean()


def _move_model_arg(value: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError("manifest model arguments must be tensors")
    if value.is_floating_point():
        return value.to(device=device, dtype=dtype)
    return value.to(device=device)


def _average_gradients(model: Any, *, process_group: Any, world_size: int) -> None:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("distributed gradient averaging requires an initialized process group")
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        torch.distributed.all_reduce(parameter.grad, group=process_group)
        parameter.grad.div_(world_size)

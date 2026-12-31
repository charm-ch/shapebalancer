"""Portable stage checkpoints with a rotating training resume point."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file

from shape_balancer.e3_artifact_contract import (
    CheckpointIdentity,
    load_json,
    sha256_file,
    write_json_atomic,
)


class DiskBudgetError(RuntimeError):
    pass


@dataclass(frozen=True)
class StageCheckpoint:
    path: Path
    identity: CheckpointIdentity


@dataclass(frozen=True)
class ResumeState:
    logical_step: int
    sampler_state: dict[str, Any]
    rng_state: dict[str, Any]


@torch.no_grad()
def update_ema(ema_model: Any, model: Any, decay: float) -> None:
    if not 0.0 <= decay < 1.0:
        raise ValueError("EMA decay must be in [0, 1)")
    for ema_param, param in zip(
        ema_model.parameters(), model.parameters(), strict=True
    ):
        ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)


def validate_storage_budget(
    *, free_bytes: int, required_bytes: int, reserve_bytes: int, path: Path
) -> None:
    if min(free_bytes, required_bytes, reserve_bytes) < 0:
        raise ValueError("disk byte counts must be non-negative")
    if free_bytes - required_bytes < reserve_bytes:
        raise DiskBudgetError(
            f"disk budget rejected for {path}: free={free_bytes}, "
            f"required={required_bytes}, reserve={reserve_bytes}"
        )


def save_stage_checkpoint(
    *,
    root: Path,
    identity: CheckpointIdentity,
    model: Any,
    ema_model: Any,
    optimizer: Any,
    sampler_state: Mapping[str, Any],
    rng_state: Mapping[str, Any],
    reserve_bytes: int = 120 * 1024**3,
) -> StageCheckpoint:
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"stage_{identity.logical_step:04d}"
    partial = root / f"{final.name}.partial"
    if final.exists() or partial.exists():
        raise FileExistsError(f"checkpoint stage already exists: {final}")
    model_state = _cpu_state_dict(model)
    ema_state = _cpu_state_dict(ema_model)
    required = _state_bytes(model_state) + _state_bytes(ema_state)
    required += _nested_tensor_bytes(optimizer.state_dict()) + 512 * 1024**2
    validate_storage_budget(
        free_bytes=shutil.disk_usage(root).free,
        required_bytes=required,
        reserve_bytes=reserve_bytes,
        path=root,
    )

    try:
        inference = partial / "inference"
        resume = partial / "resume"
        inference.mkdir(parents=True)
        resume.mkdir(parents=True)
        save_file(model_state, str(inference / "model.safetensors"))
        save_file(ema_state, str(inference / "ema.safetensors"))
        torch.save(optimizer.state_dict(), resume / "optimizer.pt")
        torch.save(dict(sampler_state), resume / "sampler.pt")
        torch.save(dict(rng_state), resume / "rng.pt")
        write_json_atomic(partial / "checkpoint.json", identity.to_dict())
        _write_checksums(partial)
        os.replace(partial, final)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    _rotate_resume_latest(root, final)
    return StageCheckpoint(path=final, identity=identity)


def load_resume_checkpoint(
    stage_dir: Path, *, model: Any, optimizer: Any, ema_model: Any | None = None
) -> ResumeState:
    identity = CheckpointIdentity.from_dict(load_json(stage_dir / "checkpoint.json"))
    model_state = load_file(str(stage_dir / "inference" / "model.safetensors"), device="cpu")
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(model_state, strict=True)
    if ema_model is not None:
        ema_state = load_file(
            str(stage_dir / "inference" / "ema.safetensors"), device="cpu"
        )
        ema_target = ema_model.module if hasattr(ema_model, "module") else ema_model
        ema_target.load_state_dict(ema_state, strict=True)
    optimizer.load_state_dict(torch.load(stage_dir / "resume" / "optimizer.pt", map_location="cpu"))
    sampler_state = torch.load(stage_dir / "resume" / "sampler.pt", map_location="cpu")
    rng_state = torch.load(stage_dir / "resume" / "rng.pt", map_location="cpu")
    return ResumeState(
        logical_step=identity.logical_step,
        sampler_state=sampler_state,
        rng_state=rng_state,
    )


def export_inference_checkpoint(stage_dir: Path, output_dir: Path) -> StageCheckpoint:
    identity = CheckpointIdentity.from_dict(load_json(stage_dir / "checkpoint.json"))
    partial = output_dir.with_name(f"{output_dir.name}.partial")
    if output_dir.exists() or partial.exists():
        raise FileExistsError(f"inference export already exists: {output_dir}")
    try:
        partial.mkdir(parents=True)
        for name in ("model.safetensors", "ema.safetensors"):
            source = stage_dir / "inference" / name
            load_file(str(source), device="cpu")
            shutil.copy2(source, partial / name)
        write_json_atomic(partial / "checkpoint.json", identity.to_dict())
        _write_checksums(partial)
        os.replace(partial, output_dir)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return StageCheckpoint(path=output_dir, identity=identity)


def _cpu_state_dict(model: Any) -> dict[str, torch.Tensor]:
    target = model.module if hasattr(model, "module") else model
    return {
        key: value.detach().cpu().contiguous()
        for key, value in target.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def _state_bytes(state: Mapping[str, torch.Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in state.values())


def _nested_tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(_nested_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_nested_tensor_bytes(item) for item in value)
    return 0


def _write_checksums(root: Path) -> None:
    paths = sorted(
        path for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    )
    content = "".join(
        f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n" for path in paths
    )
    partial = root / "SHA256SUMS.partial"
    partial.write_text(content, encoding="utf-8", newline="\n")
    os.replace(partial, root / "SHA256SUMS")


def _rotate_resume_latest(root: Path, stage_dir: Path) -> None:
    pending = root / "resume_latest.pending"
    current = root / "resume_latest"
    previous = root / "resume_latest.previous"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    shutil.copy2(stage_dir / "checkpoint.json", pending / "checkpoint.json")
    shutil.copytree(stage_dir / "inference", pending / "inference")
    shutil.copytree(stage_dir / "resume", pending / "resume")
    if previous.exists():
        shutil.rmtree(previous)
    if current.exists():
        os.replace(current, previous)
    os.replace(pending, current)
    if previous.exists():
        shutil.rmtree(previous)

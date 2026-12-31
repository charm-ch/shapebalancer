"""Atomic sample-progress checkpoints for full-data E3 runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping


def checkpoint_thresholds(total_samples: int) -> tuple[int, ...]:
    if total_samples <= 0:
        raise ValueError("total_samples must be positive")
    return tuple(total_samples * index // 5 for index in range(1, 6))


def reached_checkpoint_thresholds(
    previous_samples: int,
    current_samples: int,
    thresholds: tuple[int, ...],
) -> tuple[int, ...]:
    if previous_samples < 0 or current_samples < previous_samples:
        raise ValueError("sample progress must be non-decreasing")
    return tuple(
        threshold
        for threshold in thresholds
        if previous_samples < threshold <= current_samples
    )


def reached_checkpoint_steps(
    current_step: int,
    checkpoint_steps: tuple[int, ...],
) -> tuple[int, ...]:
    if current_step <= 0:
        raise ValueError("current_step must be positive")
    return tuple(step for step in checkpoint_steps if step == current_step)


def save_full_checkpoint(
    *,
    root: Path,
    model: Any,
    optimizer: Any,
    samples_seen: int,
    optimizer_updates: int,
    metadata: Mapping[str, Any],
) -> Path:
    if samples_seen <= 0 or optimizer_updates <= 0:
        raise ValueError("checkpoint progress values must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"samples_{samples_seen:08d}"
    partial = target.with_name(target.name + ".partial")
    if target.exists() or partial.exists():
        raise FileExistsError(f"checkpoint path already exists: {target}")

    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict()
    estimated_bytes = _tensor_bytes(model_state) + _tensor_bytes(optimizer_state)
    free_bytes = shutil.disk_usage(root).free
    if free_bytes < max(estimated_bytes * 2, 1024 * 1024):
        raise OSError(
            f"insufficient free disk for checkpoint: need {estimated_bytes * 2}, have {free_bytes}"
        )

    partial.mkdir()
    model_path = partial / "model.safetensors"
    optimizer_path = partial / "optimizer.pt"
    from safetensors.torch import save_file
    import torch

    cpu_model_state = {
        name: tensor.detach().to(device="cpu", copy=True).contiguous()
        for name, tensor in model_state.items()
    }
    save_file(cpu_model_state, str(model_path))
    torch.save(_to_cpu(optimizer_state), optimizer_path)

    hashes = {
        model_path.name: _sha256(model_path),
        optimizer_path.name: _sha256(optimizer_path),
    }
    payload = {
        **dict(metadata),
        "schema_version": 1,
        "samples_seen": int(samples_seen),
        "optimizer_updates": int(optimizer_updates),
        "sha256": hashes,
    }
    metadata_path = partial / "checkpoint.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, target)
    return target


def _to_cpu(value: Any) -> Any:
    if hasattr(value, "detach") and hasattr(value, "to"):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _tensor_bytes(value: Any) -> int:
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

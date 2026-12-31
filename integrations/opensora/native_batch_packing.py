"""Adapt one existing homogeneous OpenSora batch to packed STDiT execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from integrations.opensora.e3_packed_sampler import PackedNativeBatch


class NativeBatchPackedModel(torch.nn.Module):
    """Preserve the native E3 batch and optimizer-step contract while packing its samples."""

    def __init__(
        self,
        model: Any,
        *,
        adapter_factory: Callable[..., Any],
        layout_factory: Callable[[Any, list[Any]], Any],
        attention_backend: str = "npu_tnd",
    ) -> None:
        super().__init__()
        self.model = model
        self.adapter = adapter_factory(model, attention_backend=attention_backend)
        self.layout_factory = layout_factory
        self.attention_backend = attention_backend
        self.last_pack_size = 0
        self.last_layout: Any | None = None

    def forward(self, x: Any, timestep: Any | None = None, **model_args: Any) -> Any:
        if isinstance(x, PackedNativeBatch):
            return self._call_ragged(x, timestep=timestep, model_args=model_args)
        if model_args.get("x_mask") is not None:
            raise ValueError("x_mask is not supported by native packed execution")
        batch_size = int(x.shape[0])
        if batch_size < 2:
            raise ValueError("native packed execution requires at least two samples per batch")

        samples = [x[index : index + 1] for index in range(batch_size)]
        arguments = _split_model_args({**model_args, "timestep": timestep}, batch_size)
        layout = self.layout_factory(self.model, samples)
        outputs = self.adapter.forward_packed(samples, arguments, layout)
        if len(outputs) != batch_size:
            raise RuntimeError("packed adapter returned a different number of samples")

        self.last_pack_size = batch_size
        self.last_layout = layout
        return _torch().cat(tuple(outputs), dim=0)

    def _call_ragged(
        self,
        batch: PackedNativeBatch,
        *,
        timestep: Any | None,
        model_args: Mapping[str, Any],
    ) -> tuple[Any, ...]:
        if model_args:
            raise ValueError("ragged batch model_args must be stored per sample")
        if len(batch.videos) < 2:
            raise ValueError("native packed execution requires at least two samples per batch")
        arguments = [dict(item) for item in batch.model_args]
        if timestep is not None:
            split_timestep = _split_model_args({"timestep": timestep}, len(arguments))
            for target, source in zip(arguments, split_timestep):
                target["timestep"] = source["timestep"]
        if any(arguments[index].get("x_mask") is not None for index in range(len(arguments))):
            raise ValueError("x_mask is not supported by native packed execution")
        if any("timestep" not in item for item in arguments):
            raise ValueError("every ragged sample requires timestep")
        samples = list(batch.videos)
        layout = self.layout_factory(self.model, samples)
        outputs = self.adapter.forward_packed(samples, arguments, layout)
        if len(outputs) != len(samples):
            raise RuntimeError("packed adapter returned a different number of samples")
        self.last_pack_size = len(samples)
        self.last_layout = layout
        return tuple(outputs)


def _split_model_args(model_args: Mapping[str, Any], batch_size: int) -> list[dict[str, Any]]:
    per_sample = [dict() for _ in range(batch_size)]
    for key, value in model_args.items():
        if _is_batch_tensor(value, batch_size):
            for index in range(batch_size):
                per_sample[index][key] = value[index : index + 1]
        elif isinstance(value, (list, tuple)) and len(value) == batch_size:
            for index in range(batch_size):
                per_sample[index][key] = value[index]
        else:
            for target in per_sample:
                target[key] = value
    return per_sample


def _is_batch_tensor(value: Any, batch_size: int) -> bool:
    shape = getattr(value, "shape", None)
    return shape is not None and len(shape) > 0 and int(shape[0]) == batch_size


def _torch() -> Any:
    import torch

    return torch

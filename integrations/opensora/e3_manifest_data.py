"""Manifest-driven OpenVid loading with immutable real-T5 conditioning."""

from __future__ import annotations

import random
import string
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch

from integrations.opensora.e3_ddp_contract import validate_real_t5_model_args
from shape_balancer.e3_work_manifest import WorkManifest, WorkRecord, shard_logical_step
from shape_balancer.t5_feature_cache import T5FeatureCache, T5FeatureKey


_IDENTITY_FIELDS = ("sample_id", "id", "video_id", "path", "video_path", "file_path")


@dataclass(frozen=True)
class LoadedManifestSample:
    record: WorkRecord
    video: torch.Tensor
    model_args: dict[str, torch.Tensor]


class ManifestSampleLoader:
    """Resolve rank work to exact dataset rows and cached T5 tensors."""

    def __init__(
        self,
        dataset: Any,
        manifest: WorkManifest,
        t5_cache: T5FeatureCache,
        *,
        rank: int,
        world_size: int,
    ) -> None:
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.dataset = dataset
        self.manifest = manifest
        self.t5_cache = t5_cache
        self.rank = rank
        self.world_size = world_size
        self._dataset_indices = _build_dataset_index(dataset)
        self.resume_step = 0

    def records_for_step(self, logical_step: int) -> tuple[WorkRecord, ...]:
        return shard_logical_step(
            self.manifest.logical_step(logical_step), self.rank, self.world_size
        )

    def load_step(self, logical_step: int) -> tuple[LoadedManifestSample, ...]:
        records = self.records_for_step(logical_step)
        if not records:
            raise ValueError(f"rank {self.rank} has no work at logical step {logical_step}")
        return tuple(self.load_record(record) for record in records)

    def load_record(self, record: WorkRecord) -> LoadedManifestSample:
        try:
            dataset_index = self._dataset_indices[record.sample_id]
        except KeyError as exc:
            raise KeyError(f"manifest sample is absent from dataset: {record.sample_id}") from exc

        sample_id, caption_sha256 = _parse_t5_feature_key(record.t5_feature_key)
        if sample_id != record.sample_id:
            raise ValueError(
                f"T5 feature sample_id mismatch: record={record.sample_id} key={sample_id}"
            )
        features = self.t5_cache.get(T5FeatureKey(sample_id, caption_sha256))
        model_args = {
            "y": features.embedding.unsqueeze(0).unsqueeze(0),
            "mask": features.mask.unsqueeze(0),
        }
        validate_real_t5_model_args(model_args, text_conditioning="real_t5_cache")

        encoded_index = f"{dataset_index}-{record.frames}-{record.height}-{record.width}"
        with _isolated_rng(record.crop_seed):
            item = self.dataset[encoded_index]
        if not isinstance(item, Mapping) or not isinstance(item.get("video"), torch.Tensor):
            raise TypeError(f"dataset row {record.sample_id} did not return a video tensor")

        for name, fallback in (
            ("fps", 24),
            ("height", record.height),
            ("width", record.width),
            ("num_frames", record.frames),
        ):
            value = item.get(name, fallback)
            model_args[name] = torch.as_tensor([value])
        return LoadedManifestSample(record=record, video=item["video"], model_args=model_args)

    def state_dict(self, completed_steps: int) -> dict[str, int]:
        return {"logical_step": int(completed_steps)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        logical_step = int(state.get("logical_step", -1))
        if logical_step < 0:
            raise ValueError("manifest sampler state requires a non-negative logical_step")
        self.resume_step = logical_step


def _build_dataset_index(dataset: Any) -> dict[str, int]:
    if not hasattr(dataset, "data"):
        raise TypeError("manifest-driven loading requires dataset.data metadata rows")
    result: dict[str, int] = {}
    for index in range(len(dataset)):
        row = dataset.data.iloc[index]
        if hasattr(row, "to_dict"):
            row = row.to_dict()
        if not isinstance(row, Mapping):
            raise TypeError(f"dataset metadata row {index} is not a mapping")
        aliases = []
        for name in _IDENTITY_FIELDS:
            if row.get(name) in (None, ""):
                continue
            value = str(row[name])
            aliases.append(value)
            if name in {"path", "video_path", "file_path"}:
                aliases.append(Path(value).name)
        if not aliases:
            raise ValueError(f"dataset metadata row {index} has no sample identity")
        for alias in aliases:
            previous = result.get(alias)
            if previous is not None and previous != index:
                raise ValueError(f"duplicate dataset sample identity: {alias}")
            result[alias] = index
    return result


def _parse_t5_feature_key(value: str) -> tuple[str, str]:
    try:
        sample_id, caption_sha256 = value.rsplit(":", 1)
    except ValueError as exc:
        raise ValueError("t5_feature_key must be '<sample_id>:<caption_sha256>'") from exc
    if not sample_id or len(caption_sha256) != 64 or any(
        character not in string.hexdigits for character in caption_sha256
    ):
        raise ValueError("t5_feature_key contains an invalid caption_sha256")
    return sample_id, caption_sha256.lower()


@contextmanager
def _isolated_rng(seed: int) -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)

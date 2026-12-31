"""Leak-free Meta cost profile ingestion for repaired formal E3 V7."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable, Sequence

from shape_balancer.cost_model import (
    AnalyticalPrior,
    CostFeatures,
    HardwareDescriptor,
    MetaCalibratedCostModel,
    ProfileRecord,
)
from shape_balancer.shapes import ShapeSpec


TARGET_BACKEND = "torch_npu.npu_fusion_attention.TND"


@dataclass(frozen=True)
class MetaProfileSource:
    path: Path
    seed: int
    backend: str
    rows: int
    sha256: str
    payloads: tuple[dict, ...]


def load_meta_sources(
    paths: Iterable[Path | str], *, target_seed: int | None = None
) -> list[MetaProfileSource]:
    sources = []
    seen_hashes: set[str] = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        payloads = tuple(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if not payloads:
            raise ValueError(f"Meta profile source is empty: {path}")
        seeds = {int(row.get("seed", -1)) for row in payloads}
        backends = {str(row.get("backend", "")) for row in payloads}
        if len(seeds) != 1 or len(backends) != 1:
            raise ValueError(f"Meta profile source mixes seeds or backends: {path}")
        seed = seeds.pop()
        backend = backends.pop()
        if target_seed is not None:
            if seed == target_seed:
                raise ValueError(
                    f"Meta profile source seed {seed} matches the target seed"
                )
        elif seed == 2027:
            raise ValueError("seed 2027 is forbidden for Meta pretraining")
        if not backend:
            raise ValueError(f"Meta profile source has no backend: {path}")
        for row in payloads:
            _validate_row(row, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"duplicate Meta profile source hash: {digest}")
        seen_hashes.add(digest)
        sources.append(
            MetaProfileSource(
                path=path,
                seed=seed,
                backend=backend,
                rows=len(payloads),
                sha256=digest,
                payloads=payloads,
            )
        )
    if not sources:
        raise ValueError("at least one Meta profile source is required")
    return sources


def convert_profile_rows(sources: Sequence[MetaProfileSource]) -> list[ProfileRecord]:
    prior = AnalyticalPrior()
    records: list[ProfileRecord] = []
    for source in sources:
        # Apportion packed row time across individual samples using prior cost weights
        # so multi-sample packs are not mislabeled as single-sample (batch_size=1) costs.
        sample_entries: list[tuple[dict, dict, ShapeSpec, float, float]] = []
        for row in source.payloads:
            samples = row.get("samples") or []
            if not samples:
                continue
            raw_compute = row.get("compute_time_ms")
            row_time_ms = (
                float(raw_compute)
                if raw_compute is not None and math.isfinite(float(raw_compute)) and float(raw_compute) > 0
                else float(row["step_time_ms"])
            )
            shapes = [_shape_spec(sample) for sample in samples]
            prior_times = [
                max(1e-6, float(prior.predict(CostFeatures(shape=shape, batch_size=1)).step_time_ms))
                for shape in shapes
            ]
            prior_sum = sum(prior_times)
            for sample, shape, prior_ms in zip(samples, shapes, prior_times):
                attributed_ms = row_time_ms * (prior_ms / prior_sum)
                sample_entries.append((row, sample, shape, attributed_ms, prior_ms))
        if not sample_entries:
            continue
        time_mean = max(mean(entry[3] for entry in sample_entries), 1e-9)
        prior_mean = max(mean(entry[4] for entry in sample_entries), 1e-9)
        grouped: dict[tuple, list[tuple[dict, dict, ShapeSpec, float, float]]] = {}
        for entry in sample_entries:
            _, sample, shape, _, _ = entry
            key = (
                shape.shape_type,
                shape.frames,
                shape.height,
                shape.width,
                str(sample.get("bucket_id") or shape.name),
            )
            grouped.setdefault(key, []).append(entry)
        for values in grouped.values():
            normalized_values = [attributed_ms / time_mean for _, _, _, attributed_ms, _ in values]
            absolute_values = [attributed_ms for _, _, _, attributed_ms, _ in values]
            memories = [
                float(row["peak_memory_mb"]) / max(1, len(row.get("samples") or ()))
                for row, _, _, _, _ in values
            ]
            first_row, first_sample, shape, _, _ = values[0]
            # For cross-backend sources, scale relative timing into the prior's millisecond
            # domain so Reptile transfers relative shape ratios instead of collapsing theta
            # toward log(1.0 / prior_ms).
            observed = (
                mean(absolute_values)
                if source.backend == TARGET_BACKEND
                else mean(normalized_values) * prior_mean
            )
            records.append(
                ProfileRecord(
                    step=int(first_row["step"]),
                    bucket_id=str(first_sample.get("bucket_id") or shape.name),
                    group_id=int(first_row.get("rank", 0)),
                    features=CostFeatures(shape=shape, batch_size=1),
                    observed_step_time_ms=observed,
                    observed_peak_memory_mb=mean(memories),
                    metadata={
                        "source_seed": source.seed,
                        "source_backend": source.backend,
                        "relative_time_label": mean(normalized_values),
                        "prior_scale_ms": prior_mean,
                        "absolute_target_time": source.backend == TARGET_BACKEND,
                        "source_sha256": source.sha256,
                        "aggregated_samples": len(values),
                    },
                )
            )
    if not records:
        raise ValueError("Meta sources produced no convertible profile records")
    return records


def train_meta_model(
    sources: Sequence[MetaProfileSource],
) -> MetaCalibratedCostModel:
    records = convert_profile_rows(sources)
    episodes: dict[tuple[int, str], list[ProfileRecord]] = {}
    for record in records:
        key = (int(record.metadata["source_seed"]), str(record.metadata["source_backend"]))
        episodes.setdefault(key, []).append(record)
    model = MetaCalibratedCostModel(
        hardware=HardwareDescriptor.for_name("910b")
    )
    model.meta_pretrain(episodes.values(), inner_steps=5, meta_step=0.10)
    return model


def adapt_meta_model(
    model: MetaCalibratedCostModel, records: Sequence[ProfileRecord]
) -> None:
    if not records:
        raise ValueError("warmup adaptation requires steps 0-4")
    steps = {int(record.step) for record in records}
    if not steps.issubset(set(range(5))) or steps != set(range(5)):
        raise ValueError("warmup adaptation accepts only complete steps 0-4")
    if not all(record.metadata.get("absolute_target_time") is True for record in records):
        raise ValueError("warmup adaptation requires absolute target-backend records")
    model.adapt(records, steps=100)


def export_meta_model(
    model: MetaCalibratedCostModel,
    *,
    sources: Sequence[MetaProfileSource],
) -> dict:
    return {
        "schema_version": 1,
        "hardware": "910b",
        "hardware_descriptor": model.hardware.__dict__,
        "source_seeds": sorted({source.seed for source in sources}),
        "source_backends": sorted({source.backend for source in sources}),
        "source_sha256": sorted(source.sha256 for source in sources),
        "source_rows": sum(source.rows for source in sources),
        "time_theta": list(model._time_theta or []),
        "memory_theta": list(model._memory_theta or []),
        "conversion_version": "relative-cross-backend-v1",
    }


def import_meta_model(payload: dict) -> MetaCalibratedCostModel:
    if payload.get("hardware") != "910b":
        raise ValueError("formal E3 V7 Meta model must target 910b")
    model = MetaCalibratedCostModel(
        hardware=HardwareDescriptor.for_name("910b")
    )
    model._time_theta = [float(value) for value in payload.get("time_theta", ())]
    model._memory_theta = [float(value) for value in payload.get("memory_theta", ())]
    return model


def _validate_row(row: dict, path: Path) -> None:
    required = ("seed", "backend", "step", "step_time_ms", "peak_memory_mb", "samples")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"Meta profile row in {path} misses {missing}")
    for key in ("step_time_ms", "peak_memory_mb"):
        value = float(row[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Meta profile {key} must be finite and positive")
    if not isinstance(row["samples"], list) or not row["samples"]:
        raise ValueError("Meta profile row requires sample metadata")


def _shape_spec(sample: dict) -> ShapeSpec:
    shape = sample.get("shape") or {}
    shape_type = str(shape.get("type") or "video")
    return ShapeSpec(
        name=str(shape.get("name") or sample.get("bucket_id") or sample.get("sample_id")),
        shape_type=shape_type,
        frames=int(shape.get("frames", 1)),
        height=int(shape.get("height")),
        width=int(shape.get("width")),
        fps_bucket=shape.get("fps_bucket"),
    )

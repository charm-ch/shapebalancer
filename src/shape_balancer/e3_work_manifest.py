from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .e3_artifact_contract import E3_SYSTEMS, sha256_file


@dataclass(frozen=True)
class WorkRecord:
    logical_step: int
    ordinal: int
    sample_id: str
    bucket_id: str
    frames: int
    height: int
    width: int
    token_count: int
    crop_seed: int
    timestep_seed: int
    noise_seed: int
    t5_feature_key: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "WorkRecord":
        try:
            record = cls(**dict(payload))
        except TypeError as exc:
            raise ValueError(f"invalid work record: {exc}") from exc
        record.validate()
        return record

    def validate(self) -> None:
        if self.logical_step < 0 or self.ordinal < 0:
            raise ValueError("logical_step and ordinal must be non-negative")
        if not self.sample_id or not self.bucket_id or not self.t5_feature_key:
            raise ValueError("sample_id, bucket_id, and t5_feature_key are required")
        if min(self.frames, self.height, self.width, self.token_count) <= 0:
            raise ValueError("geometry and token_count must be positive")


@dataclass(frozen=True)
class LogicalStepWork:
    logical_step: int
    records: tuple[WorkRecord, ...]

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(record.sample_id for record in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(record.token_count for record in self.records)


@dataclass(frozen=True)
class WorkManifestSummary:
    path: str
    sha256: str
    seed: int
    logical_steps: int
    records: int
    samples_per_step: int
    tokens_per_step: tuple[int, ...]


class WorkManifest:
    def __init__(self, path: Path, records: Sequence[WorkRecord]) -> None:
        self.path = path
        grouped: dict[int, list[WorkRecord]] = {}
        for record in records:
            grouped.setdefault(record.logical_step, []).append(record)
        self._steps = {
            step: LogicalStepWork(step, tuple(sorted(rows, key=lambda row: row.ordinal)))
            for step, rows in grouped.items()
        }

    @classmethod
    def load(cls, path: Path) -> "WorkManifest":
        records = [
            WorkRecord.from_dict(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            raise ValueError("work manifest must not be empty")
        return cls(path, records)

    def logical_step(self, step: int) -> LogicalStepWork:
        try:
            return self._steps[step]
        except KeyError as exc:
            raise KeyError(f"logical step {step} is not present") from exc

    def for_system(self, system: str) -> "WorkManifest":
        if system not in E3_SYSTEMS:
            raise ValueError(f"unknown E3 system: {system}")
        return self


def build_work_manifest(
    source_records: Iterable[Mapping[str, object]],
    *,
    output: Path,
    seed: int,
    logical_steps: int,
    samples_per_step: int,
) -> WorkManifestSummary:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if logical_steps <= 0 or samples_per_step <= 0:
        raise ValueError("logical_steps and samples_per_step must be positive")
    sources = [_validate_source(row) for row in source_records]
    if not sources:
        raise ValueError("source_records must not be empty")
    sample_ids = [str(row["sample_id"]) for row in sources]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample_id in source_records")

    sources.sort(key=lambda row: str(row["sample_id"]))
    required = logical_steps * samples_per_step
    schedule: list[dict[str, object]] = []
    epoch = 0
    while len(schedule) < required:
        epoch_rows = list(sources)
        random.Random(_stable_seed(seed, "epoch", epoch)).shuffle(epoch_rows)
        schedule.extend(epoch_rows)
        epoch += 1

    records: list[WorkRecord] = []
    for absolute_ordinal, source in enumerate(schedule[:required]):
        logical_step, ordinal = divmod(absolute_ordinal, samples_per_step)
        sample_id = str(source["sample_id"])
        records.append(
            WorkRecord(
                logical_step=logical_step,
                ordinal=ordinal,
                sample_id=sample_id,
                bucket_id=str(source["bucket_id"]),
                frames=int(source["frames"]),
                height=int(source["height"]),
                width=int(source["width"]),
                token_count=int(source["token_count"]),
                crop_seed=_stable_seed(seed, logical_step, ordinal, sample_id, "crop"),
                timestep_seed=_stable_seed(seed, logical_step, ordinal, sample_id, "timestep"),
                noise_seed=_stable_seed(seed, logical_step, ordinal, sample_id, "noise"),
                t5_feature_key=str(source["t5_feature_key"]),
            )
        )

    _write_jsonl_atomic(output, records)
    manifest = WorkManifest(output, records)
    return WorkManifestSummary(
        path=str(output),
        sha256=sha256_file(output),
        seed=seed,
        logical_steps=logical_steps,
        records=len(records),
        samples_per_step=samples_per_step,
        tokens_per_step=tuple(manifest.logical_step(step).total_tokens for step in range(logical_steps)),
    )


def shard_logical_step(
    step: LogicalStepWork, rank: int, world_size: int
) -> tuple[WorkRecord, ...]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size})")
    return step.records[rank::world_size]


def _validate_source(payload: Mapping[str, object]) -> dict[str, object]:
    required = {
        "sample_id",
        "bucket_id",
        "frames",
        "height",
        "width",
        "token_count",
        "t5_feature_key",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"source record missing fields: {', '.join(missing)}")
    row = dict(payload)
    probe = WorkRecord(
        logical_step=0,
        ordinal=0,
        sample_id=str(row["sample_id"]),
        bucket_id=str(row["bucket_id"]),
        frames=int(row["frames"]),
        height=int(row["height"]),
        width=int(row["width"]),
        token_count=int(row["token_count"]),
        crop_seed=0,
        timestep_seed=0,
        noise_seed=0,
        t5_feature_key=str(row["t5_feature_key"]),
    )
    probe.validate()
    return row


def _stable_seed(*parts: object) -> int:
    encoded = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**31)


def _write_jsonl_atomic(path: Path, records: Sequence[WorkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), sort_keys=True, separators=(",", ":")))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()

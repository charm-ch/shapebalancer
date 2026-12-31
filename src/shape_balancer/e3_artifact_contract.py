from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, TypeVar


SCHEMA_VERSION = 1
E3_SYSTEMS = frozenset({"V1", "V2", "V3", "V4", "V5", "V6", "V7"})
_T = TypeVar("_T")


def _require_nonempty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_sha256(name: str, value: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc


def _from_dict(cls: type[_T], payload: Mapping[str, Any]) -> _T:
    expected = {item.name for item in fields(cls)}
    missing = sorted(expected - payload.keys())
    extra = sorted(payload.keys() - expected)
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")
    if extra:
        raise ValueError(f"unknown fields: {', '.join(extra)}")
    try:
        return cls(**dict(payload))
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


@dataclass(frozen=True)
class HostEnvironment:
    schema_version: int
    host: str
    accelerator: str
    device_model: str
    device_count: int
    driver_version: str
    runtime_version: str
    torch_version: str
    attention_backend_version: str
    storage_root: str
    code_bundle_sha256: str

    def __post_init__(self) -> None:
        _validate_schema(self.schema_version)
        for name in (
            "host",
            "accelerator",
            "device_model",
            "driver_version",
            "runtime_version",
            "torch_version",
            "storage_root",
        ):
            _require_nonempty(name, getattr(self, name))
        if self.device_count <= 0:
            raise ValueError("device_count must be positive")
        _require_sha256("code_bundle_sha256", self.code_bundle_sha256)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HostEnvironment":
        return _from_dict(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InputIdentity:
    schema_version: int
    dataset_manifest_sha256: str
    metadata_sha256: str
    csv_sha256: str
    clips_manifest_sha256: str
    t5_feature_manifest_sha256: str
    work_manifest_sha256: str

    def __post_init__(self) -> None:
        _validate_schema(self.schema_version)
        for name in (
            "dataset_manifest_sha256",
            "metadata_sha256",
            "csv_sha256",
            "clips_manifest_sha256",
            "t5_feature_manifest_sha256",
            "work_manifest_sha256",
        ):
            _require_sha256(name, getattr(self, name))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "InputIdentity":
        return _from_dict(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointIdentity:
    schema_version: int
    source_run_id: str
    source_host: str
    source_accelerator: str
    source_gpu: str
    source_world_size: int
    e3_system: str
    seed: int
    logical_step: int
    cumulative_samples: int
    cumulative_tokens: int
    dataset_manifest_sha256: str
    work_manifest_sha256: str
    t5_feature_manifest_sha256: str
    code_bundle_sha256: str

    def __post_init__(self) -> None:
        _validate_schema(self.schema_version)
        for name in ("source_run_id", "source_host", "source_accelerator", "source_gpu"):
            _require_nonempty(name, getattr(self, name))
        if self.source_world_size <= 0:
            raise ValueError("source_world_size must be positive")
        if self.e3_system not in E3_SYSTEMS:
            raise ValueError(f"e3_system must be one of {sorted(E3_SYSTEMS)}")
        for name in ("seed", "logical_step", "cumulative_samples", "cumulative_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "dataset_manifest_sha256",
            "work_manifest_sha256",
            "t5_feature_manifest_sha256",
            "code_bundle_sha256",
        ):
            _require_sha256(name, getattr(self, name))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CheckpointIdentity":
        return _from_dict(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TransferReceipt:
    schema_version: int
    source_run_id: str
    source_host: str
    destination_host: str
    e3_system: str
    seed: int
    logical_step: int
    destination_path: str
    file_sha256: dict[str, str]
    cpu_loadable: bool
    accelerator_loadable: bool
    received_at_utc: str

    def __post_init__(self) -> None:
        _validate_schema(self.schema_version)
        for name in (
            "source_run_id",
            "source_host",
            "destination_host",
            "destination_path",
            "received_at_utc",
        ):
            _require_nonempty(name, getattr(self, name))
        if self.e3_system not in E3_SYSTEMS:
            raise ValueError(f"e3_system must be one of {sorted(E3_SYSTEMS)}")
        if self.seed < 0 or self.logical_step < 0:
            raise ValueError("seed and logical_step must be non-negative")
        if not self.file_sha256:
            raise ValueError("file_sha256 must not be empty")
        for path, digest in self.file_sha256.items():
            _require_nonempty("file_sha256 path", path)
            _require_sha256(f"file_sha256[{path}]", digest)
        if not self.cpu_loadable:
            raise ValueError("cpu_loadable must be true")
        if not self.accelerator_loadable:
            raise ValueError("accelerator_loadable must be true")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TransferReceipt":
        return _from_dict(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_schema(schema_version: int) -> None:
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {schema_version}")


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    encoded = (json.dumps(dict(payload), sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        with partial.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

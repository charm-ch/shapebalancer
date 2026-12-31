from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .e3_artifact_contract import load_json, sha256_file, write_json_atomic


@dataclass(frozen=True)
class T5FeatureKey:
    sample_id: str
    caption_sha256: str


@dataclass(frozen=True)
class T5Features:
    embedding: torch.Tensor
    mask: torch.Tensor


class T5FeatureCache:
    def __init__(self, root: Path, rows: dict[str, dict]) -> None:
        self.root = root
        self.rows = rows

    @classmethod
    def open(cls, root: Path) -> "T5FeatureCache":
        manifest = load_json(root / "T5_FEATURE_MANIFEST.json")
        if manifest.get("schema_version") != 1:
            raise ValueError("unsupported T5 feature schema_version")
        for shard in manifest.get("shards", []):
            path = root / shard["path"]
            if not path.is_file() or sha256_file(path) != shard["sha256"]:
                raise ValueError(f"shard SHA-256 mismatch: {path}")
        index_path = root / "index.jsonl"
        if sha256_file(index_path) != manifest.get("index_sha256"):
            raise ValueError("index SHA-256 mismatch")
        rows = {}
        for line in index_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sample_id = row["sample_id"]
            if sample_id in rows:
                raise ValueError(f"duplicate sample_id in index: {sample_id}")
            rows[sample_id] = row
        if len(rows) != manifest.get("sample_count"):
            raise ValueError("T5 feature sample count mismatch")
        return cls(root, rows)

    def get(self, key: T5FeatureKey) -> T5Features:
        row = self.rows.get(key.sample_id)
        if row is None:
            raise KeyError(key.sample_id)
        if row["caption_sha256"] != key.caption_sha256:
            raise ValueError(f"caption_sha256 mismatch for {key.sample_id}")
        with safe_open(
            str(self.root / row["shard"]), framework="pt", device="cpu"
        ) as tensors:
            embedding = tensors.get_tensor(row["embedding_key"])
            mask = tensors.get_tensor(row["mask_key"]).bool()
        if _tensor_sha256(embedding) != row["embedding_sha256"]:
            raise ValueError(f"embedding SHA-256 mismatch for {key.sample_id}")
        if _tensor_sha256(mask) != row["mask_sha256"]:
            raise ValueError(f"mask SHA-256 mismatch for {key.sample_id}")
        return T5Features(embedding=embedding, mask=mask)


def estimate_cache_bytes(
    *, samples: int, max_length: int, hidden_size: int, bytes_per_element: int = 2
) -> int:
    if min(samples, max_length, hidden_size, bytes_per_element) <= 0:
        raise ValueError("cache estimate inputs must be positive")
    embedding_bytes = samples * max_length * hidden_size * bytes_per_element
    return embedding_bytes + samples * 1000


def materialize_feature_cache(
    rows: Iterable[tuple[T5FeatureKey, T5Features]],
    *,
    root: Path,
    model_id: str,
    model_revision: str,
    model_sha256: str,
    tokenizer_revision: str,
    max_shard_bytes: int = 2_000_000_000,
) -> dict:
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    if len(model_sha256) != 64:
        raise ValueError("model_sha256 must be 64 characters")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "T5_FEATURE_MANIFEST.json"
    if manifest_path.exists():
        raise FileExistsError(f"immutable cache already exists: {manifest_path}")

    seen: set[str] = set()
    index_rows: list[dict] = []
    shard_records: list[dict] = []
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_index = 0

    def flush() -> None:
        nonlocal shard_tensors, shard_bytes, shard_index
        if not shard_tensors:
            return
        name = f"shard-{shard_index:05d}.safetensors"
        partial = root / f"{name}.partial"
        final = root / name
        save_file(shard_tensors, str(partial))
        os.replace(partial, final)
        shard_records.append({"path": name, "bytes": final.stat().st_size, "sha256": sha256_file(final)})
        shard_index += 1
        shard_tensors = {}
        shard_bytes = 0

    for key, features in rows:
        _validate_key(key)
        embedding, mask = _validate_features(features)
        if key.sample_id in seen:
            raise ValueError(f"duplicate sample_id: {key.sample_id}")
        seen.add(key.sample_id)
        row_bytes = embedding.numel() * embedding.element_size() + mask.numel() * mask.element_size()
        if shard_tensors and shard_bytes + row_bytes > max_shard_bytes:
            flush()
        ordinal = len(index_rows)
        embedding_key = f"embedding/{ordinal:08d}"
        mask_key = f"mask/{ordinal:08d}"
        shard_name = f"shard-{shard_index:05d}.safetensors"
        shard_tensors[embedding_key] = embedding
        shard_tensors[mask_key] = mask
        shard_bytes += row_bytes
        index_rows.append(
            {
                "sample_id": key.sample_id,
                "caption_sha256": key.caption_sha256,
                "shard": shard_name,
                "embedding_key": embedding_key,
                "mask_key": mask_key,
                "embedding_sha256": _tensor_sha256(embedding),
                "mask_sha256": _tensor_sha256(mask),
            }
        )
    flush()
    if not index_rows:
        raise ValueError("feature rows must not be empty")

    index_path = root / "index.jsonl"
    _write_index_atomic(index_path, index_rows)
    manifest = {
        "schema_version": 1,
        "model_id": model_id,
        "model_revision": model_revision,
        "model_sha256": model_sha256,
        "tokenizer_revision": tokenizer_revision,
        "dtype": "bfloat16",
        "sample_count": len(index_rows),
        "index_sha256": sha256_file(index_path),
        "shards": shard_records,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _validate_key(key: T5FeatureKey) -> None:
    if not key.sample_id:
        raise ValueError("sample_id must not be empty")
    if len(key.caption_sha256) != 64:
        raise ValueError("caption_sha256 must be 64 characters")
    try:
        int(key.caption_sha256, 16)
    except ValueError as exc:
        raise ValueError("caption_sha256 must be hexadecimal") from exc


def _validate_features(features: T5Features) -> tuple[torch.Tensor, torch.Tensor]:
    embedding = features.embedding.detach().cpu().contiguous()
    mask = features.mask.detach().cpu().bool().contiguous()
    if embedding.dtype != torch.bfloat16:
        raise ValueError("T5 embedding must use bfloat16")
    if embedding.ndim != 2 or mask.ndim != 1 or embedding.shape[0] != mask.shape[0]:
        raise ValueError("embedding and mask shapes are incompatible")
    return embedding, mask


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _write_index_atomic(path: Path, rows: list[dict]) -> None:
    partial = path.with_name(f"{path.name}.partial")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()

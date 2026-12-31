import json
from pathlib import Path

import pytest

from shape_balancer.e3_work_manifest import (
    WorkManifest,
    build_work_manifest,
    shard_logical_step,
)


def _source_records() -> list[dict]:
    return [
        {
            "sample_id": f"sample-{index:02d}",
            "bucket_id": f"{frames}x{height}x{width}",
            "frames": frames,
            "height": height,
            "width": width,
            "token_count": frames * (height // 16) * (width // 16),
            "t5_feature_key": f"sample-{index:02d}:{index:064x}",
        }
        for index, (frames, height, width) in enumerate(
            [
                (1, 256, 256),
                (16, 192, 336),
                (51, 256, 256),
                (16, 256, 256),
                (1, 192, 336),
                (51, 192, 336),
                (16, 320, 192),
                (1, 320, 192),
            ]
        )
    ]


def test_same_seed_produces_byte_identical_manifest(tmp_path: Path):
    first = build_work_manifest(
        _source_records(),
        output=tmp_path / "a.jsonl",
        seed=2027,
        logical_steps=3,
        samples_per_step=4,
    )
    second = build_work_manifest(
        _source_records(),
        output=tmp_path / "b.jsonl",
        seed=2027,
        logical_steps=3,
        samples_per_step=4,
    )

    assert first.sha256 == second.sha256
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_every_system_consumes_same_logical_step_work(tmp_path: Path):
    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=2, samples_per_step=4
    )
    manifest = WorkManifest.load(path)
    expected = manifest.logical_step(1).sample_ids

    for system in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
        assert manifest.for_system(system).logical_step(1).sample_ids == expected


def test_rank_shards_cover_logical_step_exactly_once(tmp_path: Path):
    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=1, samples_per_step=8
    )
    step = WorkManifest.load(path).logical_step(0)

    shards = [shard_logical_step(step, rank=rank, world_size=4) for rank in range(4)]

    assert sorted(row.sample_id for shard in shards for row in shard) == sorted(step.sample_ids)
    assert all(len(shard) == 2 for shard in shards)


def test_manifest_records_have_stable_independent_rng_seeds(tmp_path: Path):
    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=2, samples_per_step=4
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert len({(row["crop_seed"], row["timestep_seed"], row["noise_seed"]) for row in rows}) == len(rows)
    assert all(row["logical_step"] in {0, 1} for row in rows)


def test_manifest_rejects_duplicate_sample_ids_and_invalid_shard(tmp_path: Path):
    duplicate = _source_records()
    duplicate[1]["sample_id"] = duplicate[0]["sample_id"]

    with pytest.raises(ValueError, match="duplicate sample_id"):
        build_work_manifest(
            duplicate, output=tmp_path / "bad.jsonl", seed=2027, logical_steps=1, samples_per_step=4
        )

    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=1, samples_per_step=4
    )
    with pytest.raises(ValueError, match="rank"):
        shard_logical_step(WorkManifest.load(path).logical_step(0), rank=4, world_size=4)

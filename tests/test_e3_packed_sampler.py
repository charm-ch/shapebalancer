from pathlib import Path

import torch

from integrations.opensora.e3_packed_sampler import (
    ManifestPackedBatchSampler,
    PackedSample,
    collate_packed_samples,
)
from shape_balancer.e3_work_manifest import WorkManifest, build_work_manifest


def _sample(sample_id: str, *, frames: int, height: int, width: int, tokens: int) -> PackedSample:
    return PackedSample(
        sample_id=sample_id,
        video=torch.zeros(1, 1, frames, height, width),
        model_args={"y": torch.ones(1, 3, 8), "mask": torch.tensor([[1, 1, 0]])},
        token_count=tokens,
    )


def _source_records() -> list[dict]:
    geometry = [(1, 8, 8, 32), (4, 8, 8, 48), (2, 8, 8, 24), (3, 8, 8, 40)]
    return [
        {
            "sample_id": f"s{index}",
            "bucket_id": f"{frames}x{height}x{width}",
            "frames": frames,
            "height": height,
            "width": width,
            "token_count": tokens,
            "t5_feature_key": f"s{index}:{index:064x}",
        }
        for index, (frames, height, width, tokens) in enumerate(geometry)
    ]


def test_collate_preserves_mixed_shapes_and_text_features():
    batch = collate_packed_samples(
        [
            _sample("a", frames=1, height=8, width=12, tokens=20),
            _sample("b", frames=4, height=16, width=8, tokens=40),
        ],
        logical_step=7,
    )

    assert batch.logical_step == 7
    assert batch.sample_ids == ("a", "b")
    assert [tuple(x.shape[-3:]) for x in batch.videos] == [(1, 8, 12), (4, 16, 8)]
    assert len(batch.model_args) == 2
    assert batch.pack_signature == "a|b"


def test_manifest_sampler_preserves_rank_work_membership(tmp_path: Path):
    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=1, samples_per_step=4
    )
    manifest = WorkManifest.load(path)
    expected = {record.sample_id for record in manifest.logical_step(0).records}

    sampler = ManifestPackedBatchSampler(
        manifest,
        system="V7",
        rank=0,
        world_size=1,
        token_budget=80,
        window=4,
    )
    plans = sampler.plans_for_step(0)

    assert {record.sample_id for plan in plans for record in plan} == expected
    assert sum(len(plan) for plan in plans) == len(expected)
    assert all(sum(record.token_count for record in plan) <= 80 for plan in plans)


def test_v6_and_v7_use_declared_planners(tmp_path: Path):
    path = tmp_path / "work.jsonl"
    build_work_manifest(
        _source_records(), output=path, seed=2027, logical_steps=1, samples_per_step=4
    )
    manifest = WorkManifest.load(path)

    v6 = ManifestPackedBatchSampler(manifest, system="V6", rank=0, world_size=1, token_budget=80, window=4)
    v7 = ManifestPackedBatchSampler(manifest, system="V7", rank=0, world_size=1, token_budget=80, window=4)

    assert v6.mode == "naive"
    assert v7.mode == "cost_aware"

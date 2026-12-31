from pathlib import Path

import pytest
import torch

from integrations.opensora.e3_ddp_contract import (
    attention_backend_for,
    audit_global_work,
    global_sample_weighted_loss,
    validate_distributed_contract,
    validate_real_t5_model_args,
)


def test_packed_ddp_accepts_world_size_four():
    validate_distributed_contract(packing_enabled=True, sp_size=1, world_size=4)


def test_packed_ddp_rejects_sequence_parallel_mix():
    with pytest.raises(ValueError, match="sp_size=1"):
        validate_distributed_contract(packing_enabled=True, sp_size=2, world_size=4)


def test_cuda_packing_requires_xformers_backend():
    assert attention_backend_for("cuda", packing_enabled=True) == "cuda_xformers"
    assert attention_backend_for("npu", packing_enabled=True) == "npu_tnd"
    assert attention_backend_for("cuda", packing_enabled=False) is None


def test_real_t5_contract_rejects_dummy_and_zero_features():
    with pytest.raises(ValueError, match="real_t5_cache"):
        validate_real_t5_model_args(
            {"y": torch.zeros(1, 3, 8), "mask": torch.ones(1, 3)},
            text_conditioning="native_e3_dummy_zero_feature",
        )
    with pytest.raises(ValueError, match="all-zero"):
        validate_real_t5_model_args(
            {"y": torch.zeros(1, 3, 8), "mask": torch.ones(1, 3)},
            text_conditioning="real_t5_cache",
        )


def test_global_sample_weighted_loss_handles_uneven_rank_samples():
    losses = torch.tensor([2.0, 4.0])
    counts = torch.tensor([1.0, 3.0])

    assert float(global_sample_weighted_loss(losses, counts)) == pytest.approx(3.5)


def test_global_work_audit_requires_exact_coverage():
    result = audit_global_work(
        expected_sample_ids=("a", "b", "c", "d"),
        expected_tokens=100,
        rank_sample_ids=(("a", "c"), ("b", "d")),
        rank_tokens=(40, 60),
    )
    assert result["passed"]

    with pytest.raises(ValueError, match="coverage"):
        audit_global_work(
            expected_sample_ids=("a", "b", "c", "d"),
            expected_tokens=100,
            rank_sample_ids=(("a", "c"), ("b", "c")),
            rank_tokens=(40, 60),
        )


def test_trainer_source_has_no_single_gpu_packing_guard():
    source = (
        Path(__file__).parents[1] / "integrations" / "opensora" / "opensora_train_e3_packed_native.py"
    ).read_text(encoding="utf-8")
    assert "packing_enabled and world_size != 1" not in source
    assert 'attention_backend=attention_backend_for(accelerator, packing_enabled=True)' in source


def test_trainer_formal_path_consumes_manifest_dataset_and_t5_cache():
    source = (
        Path(__file__).parents[1] / "integrations" / "opensora" / "opensora_train_e3_packed_native.py"
    ).read_text(encoding="utf-8")

    assert "WorkManifest.load(args.work_manifest)" in source
    assert "T5FeatureCache.open(args.t5_cache)" in source
    assert "ManifestSampleLoader(" in source
    assert "train_manifest_logical_step(" in source
    assert "ManifestPackedBatchSampler(" in source
    assert "args.work_manifest or args.manifest_path" in source
    assert "save_stage_checkpoint(" in source
    assert "update_ema(" in source
    assert "_load_formal_checkpoint(" in source
    assert '"work_coverage": "exact"' in source

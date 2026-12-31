# Environment

The supplied unit and contract tests require Python 3.10 or later and run on CPU in under one minute. Full hardware reproduction requires the accelerator-specific stacks below; no pretrained weights, raw datasets, or checkpoints are bundled.

| Workload | Recorded Execution Environment | Required External Components |
|---|---|---|
| E1/E6-image characterization & SFT | 4× Ascend 910B (64 GB HBM); Python 3.10; Linux aarch64 | PyTorch with `torch_npu`, PixArt-Sigma XL/2 weights, JourneyDB 200k metadata / MS-COCO val2014 |
| E2/E5 image main, DropCompute & ablations | 8× Ascend 910B (64 GB HBM); Python 3.10; Linux aarch64 | PyTorch with `torch_npu`, official PixArt-Sigma XL/2 weights, JourneyDB 200k metadata |
| E5 $\epsilon$-sensitivity sweep (Supp. Tab. XIII) | 8× Ascend 910B3 (64 GB HBM); Python 3.10; Linux aarch64 | PyTorch with `torch_npu`, official PixArt-Sigma XL/2 weights, JourneyDB 200k metadata |
| E3 video packed training (Main Tab. IV) | 8× Ascend 910B (64 GB HBM); Python 3.10.20; Linux aarch64 | `torch_npu.npu_fusion_attention` (`TND`), OpenSora-STDiT-v3 & OpenSora-VAE-v1.2 weights, OpenVid20k subset |
| E4 bidirectional cost transfer (Main Tab. V) | 8× Ascend 910B + 1× NVIDIA A800 (80 GB HBM); Python 3.10 | PyTorch (`torch_npu` on 910B, CUDA on A800), PixArt-Sigma XL/2 weights, `scikit-learn` (for offline P3/P4 baselines) |
| E6-video evaluation (Main Tab. VII) | 8× Ascend 910B / matching evaluator host | OpenSora-VAE-v1.2, generated clips, reference OpenVid20k clips, FVD & VBench evaluators |

Install the base Python dependencies from `pyproject.toml`, then install the relevant third-party dependencies listed in `THIRD_PARTY_DEPENDENCIES.md`. Do not substitute a different attention backend for the E3 packed run: the recorded E3 contract requires `torch_npu.npu_fusion_attention.TND`.

The supplied package contains no credentials, host-specific paths, or PII. Configure dataset, weight, checkpoint, and output paths locally via CLI flags or environment variables.

# ShapeBalancer

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

English | [简体中文](README_zh.md)

Official implementation and reproducibility artifacts for:

> **ShapeBalancer: Cross-Group Cost-Aware Scheduling with Distribution Preservation for Dynamic-Shape Generative Training**

ShapeBalancer is a drop-in runtime scheduling and video token-packing framework for synchronous distributed training of dynamic-shape image and video generative models (e.g., PixArt-Sigma, Open-Sora). It minimizes cross-group barrier synchronization skew without modifying model architectures, loss functions, or long-run bucket sampling distributions.

## Key Components

- **Calibrated Shape-Cost Model** (`src/shape_balancer/cost_model.py`): Analytical cold-start prior coupled with online ridge-regularized log-space residual calibration and optional few-shot cross-hardware transfer.
- **Distribution-Preserving Receding-Horizon Scheduler** (`src/shape_balancer/scheduler.py`, `src/shape_balancer/distribution.py`): Sample-weighted distribution guard ($\pm\epsilon$ band), predictive memory feasibility filter, wave cost cohesion, and bounded $K$-wave beam search.
- **Profile-Guided Discrete MPC Controller** (`src/shape_balancer/controller.py`): Slow-loop periodic adaptation over bounded discrete $(n_b, u_b)$ controls with predictive memory fallback.
- **Cost-Aware Video Token Packing** (`src/shape_balancer/packing.py`, `src/shape_balancer/e3_online_planner.py`, `integrations/opensora/`): Sample-isolated block-diagonal packing and cross-rank makespan balancing for heterogeneous video lengths and resolutions.

## Quick Verification (CPU-Only, < 1 Minute)

No GPU/NPU, pretrained weights, or raw media datasets are required to verify the core scheduling, cost-modeling, controller, and packing logic:

```bash
# 1. Run the unit & contract test suite
PYTHONPATH=src:. pytest -q tests

# 2. Run a synthetic long-tail dynamic-shape scheduling benchmark
PYTHONPATH=src python -m shape_balancer.cli synthetic \
  --workload long-tail --steps 200 --world-size 8

# 3. Inspect step-by-step planned waves
PYTHONPATH=src python -m shape_balancer.cli plan \
  --workload long-tail --steps 5 --world-size 8

# 4. Reproduce CPU exact two-sided guard, bounded-stream reordering, and 16-ID video worked-example audits
PYTHONPATH=src:. python tools/audit_p0_full.py
```

## Repository Structure

```text
.
├── src/shape_balancer/       # Core scheduler, cost model, MPC controller, packer, CLI
├── integrations/opensora/    # Open-Sora STDiT-v3 packed-training integration
├── configs/experiments/      # Standardized experiment configs (E2, E3, E5)
├── tools/                    # Experiment runners, data preparation, evaluation & plotting tools
├── tests/                    # Automated CPU unit & contract tests
├── results/                  # Sanitized aggregated experiment records supporting paper tables/figures
├── ENVIRONMENT.md            # Hardware/software stack requirements (CUDA & Ascend 910B)
├── REPRODUCIBILITY.md        # Mapping from paper tables/figures to code, configs, and results
├── THIRD_PARTY_DEPENDENCIES.md
├── LICENSES.md               # Asset licensing & data governance summary
├── LICENSE                   # Apache License 2.0
└── .gitignore
```

## Reproducing Paper Experiments

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the complete mapping between every table/figure in the manuscript and supplementary material, the corresponding scripts and configs, and the sanitized aggregated results in `results/`.

Pretrained weights (PixArt-Sigma XL/2, OpenSora-STDiT-v3, OpenSora-VAE-v1.2, CLIP) and datasets (JourneyDB, MS-COCO, OpenVid-1M) are not redistributed in this repository; see [THIRD_PARTY_DEPENDENCIES.md](THIRD_PARTY_DEPENDENCIES.md) for independent acquisition instructions.

## License

This project is released under the [Apache License 2.0](LICENSE). See [LICENSES.md](LICENSES.md) for third-party dataset and pretrained-weight license details.

## Citation

If you find ShapeBalancer useful in your research, please cite:

```bibtex
@article{shapebalancer2026,
  title   = {ShapeBalancer: Cross-Group Cost-Aware Scheduling with Distribution Preservation for Dynamic-Shape Generative Training},
  author  = {The ShapeBalancer Authors},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  note    = {Under review}
}
```

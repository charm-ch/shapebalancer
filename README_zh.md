# ShapeBalancer

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[English](README.md) | 简体中文

以下论文的官方实现与可复现产物：

> **ShapeBalancer: Cross-Group Cost-Aware Scheduling with Distribution Preservation for Dynamic-Shape Generative Training**

ShapeBalancer 是一个即插即用的运行时调度与视频 token 打包（token-packing）框架，面向动态形状（dynamic-shape）图像与视频生成模型（如 PixArt-Sigma、Open-Sora）的同步分布式训练。它在不修改模型架构、损失函数或长期分桶采样分布的前提下，最小化跨组屏障同步偏斜（cross-group barrier synchronization skew）。

## 核心组件

- **校准的形状-代价模型（Calibrated Shape-Cost Model）** (`src/shape_balancer/cost_model.py`)：解析冷启动先验（analytical cold-start prior），结合在线岭回归正则化的对数空间残差校准，以及可选的少样本跨硬件迁移。
- **分布保持的滚动时域调度器（Distribution-Preserving Receding-Horizon Scheduler）** (`src/shape_balancer/scheduler.py`, `src/shape_balancer/distribution.py`)：样本加权分布约束（$\pm\epsilon$ 带宽）、预测性显存可行性过滤、波次代价凝聚（wave cost cohesion）以及有界 $K$-波次束搜索（bounded $K$-wave beam search）。
- **画像引导的离散 MPC 控制器（Profile-Guided Discrete MPC Controller）** (`src/shape_balancer/controller.py`)：在有界离散控制量 $(n_b, u_b)$ 上进行慢循环周期性自适应，并配备预测性显存回退机制。
- **代价感知的视频 Token 打包（Cost-Aware Video Token Packing）** (`src/shape_balancer/packing.py`, `src/shape_balancer/e3_online_planner.py`, `integrations/opensora/`)：面向异构视频长度与分辨率的样本隔离块对角打包（sample-isolated block-diagonal packing）与跨 rank 完工时间均衡（cross-rank makespan balancing）。

## 快速验证（仅需 CPU，< 1 分钟）

无需 GPU/NPU、预训练权重或原始媒体数据集，即可验证核心调度、代价建模、控制器与打包逻辑：

```bash
# 1. 运行单元测试与契约测试套件
PYTHONPATH=src:. pytest -q tests

# 2. 运行合成长尾动态形状调度基准测试
PYTHONPATH=src python -m shape_balancer.cli synthetic \
  --workload long-tail --steps 200 --world-size 8

# 3. 查看逐步规划的波次（planned waves）
PYTHONPATH=src python -m shape_balancer.cli plan \
  --workload long-tail --steps 5 --world-size 8

# 4. 复现 CPU 精确双边约束、有界流重排及 16-ID 视频示例审计
PYTHONPATH=src:. python tools/audit_p0_full.py
```

## 仓库结构

```text
.
├── src/shape_balancer/       # 核心调度器、代价模型、MPC 控制器、打包器与 CLI
├── integrations/opensora/    # Open-Sora STDiT-v3 打包训练集成
├── configs/experiments/      # 标准化实验配置（E2、E3、E5）
├── tools/                    # 实验运行脚本、数据准备、评测与绘图工具
├── tests/                    # 自动化 CPU 单元测试与契约测试
├── results/                  # 支撑论文图表与表格的脱敏聚合实验记录
├── ENVIRONMENT.md            # 软硬件环境要求（CUDA 与 Ascend 910B）
├── REPRODUCIBILITY.md        # 论文图表到代码、配置与结果的完整映射
├── THIRD_PARTY_DEPENDENCIES.md
├── LICENSES.md               # 资产许可与数据治理说明
├── LICENSE                   # Apache License 2.0
└── .gitignore
```

## 复现论文实验

论文正文及补充材料中每张图表与对应脚本、配置及 `results/` 中脱敏聚合结果的完整映射，请参阅 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

本仓库不重新分发预训练权重（PixArt-Sigma XL/2、OpenSora-STDiT-v3、OpenSora-VAE-v1.2、CLIP）及数据集（JourneyDB、MS-COCO、OpenVid-1M），独立获取方式请参阅 [THIRD_PARTY_DEPENDENCIES.md](THIRD_PARTY_DEPENDENCIES.md)。

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 协议发布。第三方数据集与预训练权重的许可详情请参阅 [LICENSES.md](LICENSES.md)。

## 引用

如果 ShapeBalancer 对你的研究有所帮助，请引用：

```bibtex
@article{shapebalancer2026,
  title   = {ShapeBalancer: Cross-Group Cost-Aware Scheduling with Distribution Preservation for Dynamic-Shape Generative Training},
  author  = {The ShapeBalancer Authors},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  note    = {Under review}
}
```

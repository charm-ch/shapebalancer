# Reproducibility Guide

This guide maps every table, figure, and verification audit in the manuscript and supplementary material to its code entry point, configuration, sanitized aggregated records in `results/`, and runnable verification commands.

---

## 1. Experiment-to-Artifact Mapping

| Paper Experiment | Main / Supp. Reference | Core Code / Runner | Config / Sanitized Results | Execution Scope |
| :--- | :--- | :--- | :--- | :--- |
| **E1: Workload Characterization** | Main Sec. V-B, Fig. 1, Supp. Sec. II-C | `src/shape_balancer/profiler.py`, `tools/analyze_e1_oracle_gap.py` | Metadata builders in `tools/build_e1_*.py` | CPU (metadata) |
| **E2: Image Main Table (8x910B)** | Main Table III, Fig. 3, Supp. Table XIV | `src/shape_balancer/final_models.py`, `tools/run_e2_image_main.py` | `configs/experiments/e2_image_910b.json`, `results/e2_e5_image_910b_summary.json` | 8xAscend 910B (train); CPU (summary audit) |
| **E2: Strong Reordering & Bounded Stream** | Main Table III, Sec. V-B, Supp. Sec. IV, Supp. Table XV | `src/shape_balancer/baselines.py`, `src/shape_balancer/scheduler.py`, `tools/run_p0_strong_reordering_910b.py`, `tools/run_q1_q2_q4_910b3.py`, `tools/audit_p0_full.py` | `results/p0_strong_reordering_910b_summary.json`, `results/q1_q2_q4_910b3_summary.json`, `results/p0_reordering_and_counterexample_audit.json`, `results/p0_guard_feasibility_audit.json` | 8xAscend 910B (21 runs) + 8x910B3 (27 runs); CPU (exact guard & replay audit) |
| **E2: DropCompute ($m=1, u=4, B=32$)** | Supp. Sec. IV, Supp. Table XIV | `tools/run_e2_dropcompute.py` | `results/e2_dropcompute_b4_summary.json` | 8xAscend 910B |
| **E3: Video Packed Training & $2\times 2$ Factor Study** | Main Table IV, Fig. 4, Supp. Sec. II-D, Supp. Table XI | `src/shape_balancer/e3_online_planner.py`, `integrations/opensora/opensora_train_e3_packed_native.py`, `tools/run_q7_video_2x2_vae1000_910b3.py` | `configs/experiments/e3_video_910b.json`, `results/e3_video_openvid20k_3seed_summary.json`, `results/q7_video_2x2_vae1000_910b3_summary.json`, `results/video_16id_worked_example.json` | 8xAscend 910B2 (9 runs) + 8x910B3 (12 runs); CPU (16-ID trace & grad parity) |
| **E4: Bidirectional Cost Transfer (910B $\leftrightarrow$ A800)** | Main Table V, Fig. 5(b), Supp. Sec. II-A | `src/shape_balancer/cost_model.py`, `tools/run_e4_cost_model.py` | `results/e4_910b_to_a800_meta_ridge.json`, `results/e4_a800_to_910b_sgd.json`, `results/e4_910b_to_a800_sgd.json`, `results/e4_a800_to_910b_meta_ridge.json` | 910B / A800 profiles + CPU fitting |
| **E5: Component Ablations & $\epsilon$-Sweep** | Main Table VI, Fig. 5(a), Supp. Tables XIII--XIV | `src/shape_balancer/scheduler.py`, `src/shape_balancer/controller.py` | `configs/experiments/e5_ablation_2x2x2.json`, `results/e2_e5_image_910b_summary.json`, `results/e5_eps_sensitivity_910b.json`, `results/audit_q5_calibration_ranking.json` | 8xAscend 910B (train); CPU (calibration Top-1 ranking audit) |
| **E5: MPC Stress Simulation & Memory Fallback** | Supp. Sec. III, Supp. Table VIII | `src/shape_balancer/controller.py`, `tools/run_e5_targeted_ablation.py`, `tools/audit_q5_q10_cpu.py` | `results/audit_q10_mpc_stress_trace.json` | **100% CPU runnable** |
| **E6: Image & Video Quality (FID/CLIP-T/FVD/VBench)** | Main Table VII, Sec. V-E, Supp. Fig. 6 | `src/shape_balancer/e6_image_real.py`, `tools/run_e6_image_metrics.py` | `results/e6_image_910b_quality.json`, `results/e6_video_fvd_sweep.csv` | 8xAscend 910B / GPU eval |
| **Contract & Parity Audits (Guard, C3, P99, Video Grad)** | Main Sec. IV-B/D, Supp. Secs. I-B, II-B/D, IV, VII | `tests/test_video_gradient_parity.py`, `tests/test_p0_reproducibility_contracts.py`, `tests/test_q2_q3_q5_contracts.py` | `results/audit_guard_tail_grad_parity.json`, `results/video_16id_worked_example.json` | **100% CPU runnable** |

---

## 2. One-Page CPU-Only Verification Runbook (No GPU/NPU Required)

All commands below execute deterministically on a standard CPU environment (Python 3.10+, PyTorch CPU, NumPy, pytest; see `ENVIRONMENT.md`). On Windows PowerShell, set `$env:PYTHONPATH="src;."` before each command; on Linux/macOS, prefix `PYTHONPATH=src:.`.

### 2.1 Full Automated Unit & Reproducibility Contract Suite (80 Tests)
Verifies cold-start cost formulas, two-sided exact wave guard (`exact_wave_guard`), strict-batch divisibility (`u | n` rejecting `n=4, u=3`), video 16-ID deterministic assignment/packing, and empty-rank vs. non-empty-rank video gradient synchronization parity (`FP64` error `0.0`, `FP32` `< 1e-6`, `BF16` `< 1e-2`):

```bash
PYTHONPATH=src:. python -m pytest -q tests
```

### 2.2 Reconstruct Main Table III & Supp. Table XV (Image Target-Pool & Bounded Stream)
Reads `results/p0_strong_reordering_910b_summary.json` (21 hardware runs, seeds `2027/2028/2029`, 1,200 steps = 200 warmup + 1,000 measured, `W=128`, $\epsilon=0.04$) and recomputes mean/std throughput, latency, idle time, and paired differences (tolerance: $\le 0.1$ img/h rounding):

```bash
PYTHONPATH=src:. python -c "import json; d=json.load(open('results/p0_strong_reordering_910b_summary.json')); print({k: (round(v['throughput_img_per_h']['mean'],1), round(v['throughput_img_per_h']['std'],1), round(v['mean_ms']['mean'],2), round(v['drift_after_22']['max'],4)) for k,v in d['summary_by_policy'].items()})"
```

To regenerate the CPU exact feasibility audit (`p0_guard_feasibility_audit.json`), strong-reordering/1.1a counterexample audit (`p0_reordering_and_counterexample_audit.json`), and 16-ID video worked example (`video_16id_worked_example.json`):

```bash
PYTHONPATH=src:. python tools/audit_p0_full.py
```

### 2.3 Reconstruct Main Table IV & Supp. Table XI (Video 3-Seed Full & Post-Warmup Windows)
Reads `results/e3_video_openvid20k_3seed_summary.json` (seeds `2027/2028/2029`, 16,000 full clips / 15,920 post-warmup clips) and recomputes per-seed throughput, paired differences, and 95% confidence intervals (tolerance: $\le 0.01\%$ rounding):

```bash
PYTHONPATH=src:. python -c "import json; d=json.load(open('results/e3_video_openvid20k_3seed_summary.json')); print(json.dumps(d.get('summary', d), indent=2)[:1500])"
```

### 2.4 Reconstruct Supp. Table XIII ($\epsilon$-Sweep & Step-100 Quantization Audit)
Reads `results/e5_eps_sensitivity_910b.json` (seed `2027`, 600 steps = 100 warmup + 500 measured) and checks exact endpoint feasibility via `results/p0_guard_feasibility_audit.json` (generated by `tools/audit_p0_full.py`):

```bash
PYTHONPATH=src:. python -c "import json; d=json.load(open('results/e5_eps_sensitivity_910b.json')); print(json.dumps(d, indent=2)[:1200])"
```

### 2.5 Offline Calibration Top-1 Ranking Replay & 5-Bucket MPC Stress / Memory Fallback
Executes two pure-CPU audits with fixed seeds (`2027/2028/2029` for bounded-stream calibration replay; `1/2/3` for 500-step 5-bucket MPC stress & 18,000 MB memory-fallback simulations), writing `results/audit_q5_calibration_ranking.json` and `results/audit_q10_mpc_stress_trace.json`:

```bash
PYTHONPATH=src:. python tools/audit_q5_q10_cpu.py
```

- **Calibration ranking output**: per-bucket MAPE and Kendall's $\tau$ before/after online calibration, plus wave-by-wave Top-1 selected-wave change rate in both Target-pool (1,200 waves) and Bounded arrival stream (`W=128`, 3 seeds).
- **MPC stress output**: exact 5-bucket initial state (`long_tail_workload`), matched-stress MPC vs. heuristic summary (reproducing Supp. Table VIII across `long-tail`, `drift`, `burst`), memory-fallback OOM-rate comparison (`18,000 MB` limit), and a concrete single-step MPC controller decision trace.

---

## 3. Full Hardware Reproduction Requirements

- **Image runs (E2 / E4 / E5 / E6-image / Bounded-stream hardware benchmark)**: 8xAscend 910B (PyTorch + `torch_npu`) or CUDA GPUs (A800 for E4 transfer), official PixArt-Sigma XL/2 weights, JourneyDB 200k natural-aspect-ratio bucket metadata, and MS-COCO val2014 (for FID/CLIP-T).
  - Example 8x910B runner: `torchrun --nproc_per_node=8 tools/run_p0_strong_reordering_910b.py --metadata <path> --pretrained-dir <path> --output-dir <out>`
- **Video runs (E3 / E6-video)**: 8xAscend 910B with `torch_npu.npu_fusion_attention.TND`, OpenSora-STDiT-v3 & OpenSora-VAE-v1.2 weights, and the balanced OpenVid20k subset.
- **Unrecorded / unmeasured items**: Video FVD evaluation wall-clock time and cluster energy consumption were not instrumented during the original runs (explicitly noted in Supp. Table X).
- See `ENVIRONMENT.md`, `THIRD_PARTY_DEPENDENCIES.md`, and `LICENSES.md` for full software stack and asset licensing details.

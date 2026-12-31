"""Generate complete CPU-verifiable audit artifacts for P0-1, P0-2, and 3.1a/b/c.

Outputs written under `results/`:
1. `p0_guard_feasibility_audit.json` (P0-2 exact integer feasibility audit of waves 1..22,
   endpoints 200/1200, eps-sweep endpoints 100/600, and exact two-sided wave guard verification).
2. `p0_reordering_and_counterexample_audit.json` (P0-1 same-constraint reordering comparisons in
   target-pool and fixed-arrival-stream regimes using measured 910B bucket times, plus 1.1a
   unequal-batch accounting counterexample).
3. `video_16id_worked_example.json` (3.1a deterministic 16-ID video logical-step trace for
   V7_PACK, V6_PACK, and V1 with per-sample costs, rank updates, pack layouts, and SHA-256).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.opensora.e3_meta_profiles import import_meta_model
from shape_balancer.baselines import (
    evaluate_wave_sequence,
    generate_fixed_arrival_stream,
    plan_whole_wave_max_deficit_pool,
    run_fixed_stream_policy,
    run_unequal_batch_counterexample,
)
from shape_balancer.cost_model import AnalyticalPrior, CostFeatures, OnlineCalibratedCostModel
from shape_balancer.e3_online_planner import OnlineE3Planner, PlanningWeights
from shape_balancer.e3_pack_plan import PackSample
from shape_balancer.metadata import load_metadata, records_to_buckets
from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec


# Exact unrounded top-12 JourneyDB 200k target shares (from journeydb_200k_metadata.jsonl).
EXACT_JOURNEYDB_12_BUCKETS: list[tuple[str, int, int, float, float]] = [
    # (bucket_id, H, W, exact_p_b, measured_910b_median_step_ms)
    ("image_h1024_w1024", 1024, 1024, 0.660451883352, 285.27),
    ("image_h1024_w1536", 1024, 1536, 0.154133688464, 543.22),
    ("image_h1536_w1024", 1536, 1024, 0.112431079970, 543.21),
    ("image_h896_w1600", 896, 1600, 0.035275957566, 505.94),
    ("image_h1536_w1536", 1536, 1536, 0.008933751015, 878.11),
    ("image_h1024_w1792", 1024, 1792, 0.006880652956, 638.78),
    ("image_h1280_w1024", 1280, 1024, 0.006315672654, 504.41),
    ("image_h1664_w960", 1664, 960, 0.005942382098, 566.97),
    ("image_h896_w1728", 896, 1728, 0.002774456837, 548.44),
    ("image_h1792_w1024", 1792, 1024, 0.002754278969, 638.97),
    ("image_h1344_w1024", 1344, 1024, 0.002179209734, 504.46),
    ("image_h1728_w896", 1728, 896, 0.001926986385, 547.99),
]


def _default_buckets(metadata_path: Path | None = None) -> tuple[list[BucketSpec], dict[str, float]]:
    emp_t = {bid: ms for bid, _, _, _, ms in EXACT_JOURNEYDB_12_BUCKETS}
    if metadata_path is not None and metadata_path.exists():
        records = [r for r in load_metadata(metadata_path) if r.media_type == "image"]
        buckets, _ = records_to_buckets(records, max_buckets=12, max_image_size=3072)
        return buckets, emp_t
    buckets = [
        BucketSpec(
            bucket_id=bid,
            shape=ShapeSpec("image", h, w, name=f"{h}x{w}"),
            target_probability=p,
            batch_size=1,
            min_batch_size=1,
            max_batch_size=8,
        )
        for bid, h, w, p, _ in EXACT_JOURNEYDB_12_BUCKETS
    ]
    return buckets, emp_t


class _EmpiricalCostModel(OnlineCalibratedCostModel):
    """Deterministic cost model returning measured 910B per-bucket step times for CPU replay."""

    def __init__(self, emp_t: dict[str, float]) -> None:
        super().__init__()
        self._emp_t = emp_t

    def predict(self, features: CostFeatures):
        base = self.prior.predict(features)
        bid = f"image_h{features.shape.height}_w{features.shape.width}"
        if bid in self._emp_t:
            scale = self._emp_t[bid] / max(1e-6, base.step_time_ms)
            return base.scaled(time_scale=scale, memory_scale=1.0)
        return base


def _paired_ci_95(diffs: list[float]) -> dict[str, float]:
    n = len(diffs)
    m = mean(diffs)
    if n < 2:
        return {"mean_diff": round(m, 4), "ci95_low": round(m, 4), "ci95_high": round(m, 4), "p_two_sided": 1.0}
    sd = stdev(diffs)
    se = sd / math.sqrt(n)
    # t_{0.975, df=2} = 4.302652729911275
    t_crit = 4.302652729911275 if n == 3 else 1.96
    t_stat = m / se if se > 0 else float("inf")
    # Exact two-sided p for df=2: 1 - |t| / sqrt(t^2 + 2)
    p_val = (1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)) if n == 3 and math.isfinite(t_stat) else 0.0
    return {
        "mean_diff": round(m, 4),
        "std_diff": round(sd, 4),
        "ci95_low": round(m - t_crit * se, 4),
        "ci95_high": round(m + t_crit * se, 4),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else 999999.0,
        "p_two_sided": round(p_val, 6),
    }


def build_p0_2_guard_audit(
    buckets: list[BucketSpec],
    emp_t: dict[str, float],
    raw_e2_dir: Path | None,
) -> dict[str, Any]:
    bucket_ids = [b.bucket_id for b in buckets]
    p_exact = {b.bucket_id: b.target_probability for b in buckets}
    sched_ref = ShapeAwareScheduler(
        [BucketSpec(**b.__dict__) for b in buckets],
        config=SchedulerConfig(world_size=8, distribution_tolerance=0.04),
    )

    real_log_audit: dict[str, Any] = {}
    if raw_e2_dir is not None and raw_e2_dir.exists():
        for seed in (2027, 2028, 2029):
            waves: dict[int, list[str]] = defaultdict(list)
            for rank in range(8):
                fp = raw_e2_dir / f"seed_{seed}" / f"profile.rank{rank}.jsonl"
                with fp.open(encoding="utf-8") as handle:
                    for line in handle:
                        row = json.loads(line)
                        waves[int(row["step"])].append(row["bucket_id"])
            cum: Counter[str] = Counter()
            meas: Counter[str] = Counter()
            first22: list[dict[str, Any]] = []
            violations: list[dict[str, Any]] = []
            counts_at_200: dict[str, int] = {}
            counts_at_1200: dict[str, int] = {}
            for wave_idx, step_key in enumerate(sorted(waves.keys()), start=1):
                w_buckets = waves[step_key]
                feas = sched_ref.audit_wave_feasibility(cum, 8 * (wave_idx - 1), wave_slots=8, tolerance=0.04)
                w_cnt = Counter(w_buckets)
                cum.update(w_cnt)
                if wave_idx > 200:
                    meas.update(w_cnt)
                tot = 8 * wave_idx
                errs = {bid: cum[bid] / tot - p_exact[bid] for bid in bucket_ids}
                worst_b = max(bucket_ids, key=lambda bid: abs(errs[bid]))
                worst_err = errs[worst_b]
                violated = abs(worst_err) > 0.04 + 1e-12
                classification = (
                    "IN_BAND"
                    if not violated
                    else ("GLOBAL_INFEASIBLE" if not feas["feasible"] else "FEASIBLE_BUT_MISSED_BY_LOCAL_GUARD")
                )
                entry = {
                    "wave": wave_idx,
                    "prefix_feasible": feas["feasible"],
                    "sum_lb": feas["sum_lb"],
                    "sum_ub": feas["sum_ub"],
                    "wave_counts": dict(sorted(w_cnt.items())),
                    "cum_counts": {bid: cum[bid] for bid in bucket_ids if cum[bid] > 0},
                    "worst_bucket": worst_b,
                    "worst_signed_err": round(worst_err, 6),
                    "classification": classification,
                }
                if wave_idx <= 22:
                    first22.append(entry)
                if violated:
                    violations.append(entry)
                if wave_idx == 200:
                    counts_at_200 = {bid: cum[bid] for bid in bucket_ids}
                if wave_idx == 1200:
                    counts_at_1200 = {bid: cum[bid] for bid in bucket_ids}

            meas_errs = {bid: meas[bid] / 8000.0 - p_exact[bid] for bid in bucket_ids}
            worst_meas_b = max(bucket_ids, key=lambda bid: abs(meas_errs[bid]))
            real_log_audit[f"seed_{seed}"] = {
                "total_waves": 1200,
                "total_violating_waves": len(violations),
                "global_infeasible_violations": sum(1 for v in violations if v["classification"] == "GLOBAL_INFEASIBLE"),
                "feasible_but_missed_violations": sum(
                    1 for v in violations if v["classification"] == "FEASIBLE_BUT_MISSED_BY_LOCAL_GUARD"
                ),
                "waves_23_to_1200_in_band_pct": 100.0 if all(v["wave"] <= 22 for v in violations) else 0.0,
                "violations": violations,
                "first_22_waves": first22,
                "counts_step_200_cumulative": counts_at_200,
                "counts_step_1200_cumulative": counts_at_1200,
                "counts_measured_window_201_to_1200": {bid: meas[bid] for bid in bucket_ids},
                "measured_window_worst_bucket": worst_meas_b,
                "measured_window_max_abs_drift": round(abs(meas_errs[worst_meas_b]), 9),
                "cumulative_step_1200_max_abs_drift": round(
                    max(abs(counts_at_1200[bid] / 9600.0 - p_exact[bid]) for bid in bucket_ids), 9
                ),
            }

    # Exact two-sided wave guard vs original local guard across eps values (600-wave eps-sweep & 1200-wave main)
    guard_comparison: list[dict[str, Any]] = []
    for horizon_waves, warmup_waves, eps_list in (
        (1200, 200, [0.04]),
        (600, 100, [0.0005, 0.001, 0.01, 0.04, 0.10]),
    ):
        for eps_val in eps_list:
            for exact_guard in (False, True):
                sched = ShapeAwareScheduler(
                    [BucketSpec(**b.__dict__) for b in buckets],
                    cost_model=_EmpiricalCostModel(emp_t),
                    config=SchedulerConfig(
                        world_size=8,
                        device_memory_limit_mb=64_000.0,
                        distribution_tolerance=eps_val,
                        strict_cost_matching=True,
                        lookahead_horizon=4,
                        lookahead_beam_width=16 if horizon_waves == 1200 else 8,
                        wave_cost_cohesion=True,
                        exact_wave_guard=exact_guard,
                    ),
                )
                waves_out: list[list[str]] = []
                cum: Counter[str] = Counter()
                infeas_viols = 0
                feas_missed = 0
                worst_wave = (0, 0.0)
                c_warmup: dict[str, int] = {}
                c_end: dict[str, int] = {}
                e_warmup = 0.0
                e_end = 0.0
                for w_idx in range(1, horizon_waves + 1):
                    feas = sched.audit_wave_feasibility(cum, 8 * (w_idx - 1), wave_slots=8, tolerance=eps_val)
                    asgns = sched.plan_step()
                    w_b = [a.bucket_id for a in asgns]
                    waves_out.append(w_b)
                    cum.update(w_b)
                    tot = 8 * w_idx
                    me = max(abs(cum[bid] / tot - p_exact[bid]) for bid in bucket_ids)
                    if me > eps_val + 1e-12:
                        if feas["feasible"]:
                            feas_missed += 1
                        else:
                            infeas_viols += 1
                        if me > worst_wave[1]:
                            worst_wave = (w_idx, me)
                    if w_idx == warmup_waves:
                        c_warmup = {bid: cum[bid] for bid in bucket_ids}
                        e_warmup = me
                    if w_idx == horizon_waves:
                        c_end = {bid: cum[bid] for bid in bucket_ids}
                        e_end = me

                ev = evaluate_wave_sequence(
                    waves_out,
                    buckets=buckets,
                    bucket_step_ms=emp_t,
                    policy=f"exact_guard={exact_guard}",
                    mode="target_pool_replay",
                    window_size=0,
                    seed=2027,
                    warmup_waves=warmup_waves,
                    tolerance=eps_val,
                )
                guard_comparison.append(
                    {
                        "total_waves": horizon_waves,
                        "warmup_waves": warmup_waves,
                        "eps": eps_val,
                        "exact_wave_guard": exact_guard,
                        "violating_waves_total": infeas_viols + feas_missed,
                        "global_infeasible_violations": infeas_viols,
                        "feasible_but_missed_violations": feas_missed,
                        "worst_violating_wave": worst_wave[0],
                        "worst_violation_abs_err": round(worst_wave[1], 6),
                        "endpoint_warmup_max_abs_err": round(e_warmup, 6),
                        "endpoint_final_max_abs_err": round(e_end, 6),
                        "measured_window_max_abs_drift": round(ev.measured_window_max_drift, 6),
                        "measured_window_kl": round(ev.measured_window_kl, 8),
                        "throughput_img_per_h": round(ev.throughput_img_per_h, 2),
                        "mean_idle_ms": round(ev.mean_idle_ms, 3),
                        "counts_at_warmup": c_warmup,
                        "counts_at_end": c_end,
                    }
                )
                print(
                    f"  [P0-2] waves={horizon_waves} eps={eps_val:<6} exact={str(exact_guard):5s} "
                    f"viol={infeas_viols+feas_missed:3d} (infeas={infeas_viols}, feas_missed={feas_missed}) "
                    f"e_wu={e_warmup:.6f} e_end={e_end:.6f} e_win={ev.measured_window_max_drift:.6f} thpt={ev.throughput_img_per_h:.1f}",
                    flush=True,
                )

    return {
        "exact_unrounded_target_shares": {bid: p_exact[bid] for bid in bucket_ids},
        "measured_910b_bucket_step_ms": emp_t,
        "real_910b_e2_main_audit": real_log_audit,
        "exact_guard_vs_local_guard_replay": guard_comparison,
    }


def build_p0_1_reordering_audit(
    buckets: list[BucketSpec],
    emp_t: dict[str, float],
    raw_e2_dir: Path | None,
) -> dict[str, Any]:
    # 1. Target-share pool regime (infinite per-bucket inventory, B=8, 1200 waves)
    pool_rows: list[dict[str, Any]] = []
    # ShapeBalancer (exact guard) & (original local guard)
    for label, exact_guard in (("ShapeBalancer_local_guard", False), ("ShapeBalancer_exact_guard", True)):
        sched = ShapeAwareScheduler(
            [BucketSpec(**b.__dict__) for b in buckets],
            cost_model=_EmpiricalCostModel(emp_t),
            config=SchedulerConfig(
                world_size=8,
                device_memory_limit_mb=64_000.0,
                distribution_tolerance=0.04,
                strict_cost_matching=True,
                lookahead_horizon=4,
                lookahead_beam_width=16,
                wave_cost_cohesion=True,
                exact_wave_guard=exact_guard,
            ),
        )
        waves = [[a.bucket_id for a in sched.plan_step()] for _ in range(1200)]
        ev = evaluate_wave_sequence(
            waves, buckets=buckets, bucket_step_ms=emp_t, policy=label, mode="target_pool", window_size=0, seed=2027
        )
        pool_rows.append(asdict(ev))

    # Whole-wave max-deficit (Audit-6)
    ww_waves = plan_whole_wave_max_deficit_pool(buckets, num_waves=1200, group_count=8, tolerance=0.04, cap_at_wave_size=True)
    pool_rows.append(
        asdict(
            evaluate_wave_sequence(
                ww_waves,
                buckets=buckets,
                bucket_step_ms=emp_t,
                policy="WholeWave_MaxDeficit_Audit6",
                mode="target_pool",
                window_size=0,
                seed=2027,
            )
        )
    )

    # Real 910B B10_full seed 2027 log evaluated on emp_t for apples-to-apples calibration check
    if raw_e2_dir is not None and raw_e2_dir.exists():
        step_rows: dict[int, list[str]] = defaultdict(list)
        for rank in range(8):
            with (raw_e2_dir / "seed_2027" / f"profile.rank{rank}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    step_rows[int(row["step"])].append(row["bucket_id"])
        real_waves = [step_rows[st] for st in sorted(step_rows.keys())]
        pool_rows.append(
            asdict(
                evaluate_wave_sequence(
                    real_waves,
                    buckets=buckets,
                    bucket_step_ms=emp_t,
                    policy="ShapeBalancer_910B_real_trace_seed2027",
                    mode="target_pool",
                    window_size=0,
                    seed=2027,
                )
            )
        )

    # 2. Fixed-ID arrival stream regime (bounded window W in {32, 64, 128, 256}, 3 paired seeds)
    stream_summary: dict[str, Any] = {}
    policies = [
        "native_fifo",
        "chunked_token_sort",
        "chunked_cost_sort",
        "whole_wave_max_deficit",
        "shape_balancer_stream",
    ]
    for window_size in (32, 64, 128, 256):
        per_policy_runs: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
        for seed in (2027, 2028, 2029):
            stream = generate_fixed_arrival_stream(buckets, num_samples=9600, seed=seed)
            for pol in policies:
                ev = run_fixed_stream_policy(
                    pol,
                    stream,
                    buckets,
                    emp_t,
                    window_size=window_size,
                    group_count=8,
                    warmup_waves=200,
                    tolerance=0.04,
                    seed=seed,
                )
                per_policy_runs[pol].append(asdict(ev))

        agg: dict[str, Any] = {}
        for pol, runs in per_policy_runs.items():
            agg[pol] = {
                "throughput_mean": round(mean(r["throughput_img_per_h"] for r in runs), 2),
                "throughput_std": round(stdev(r["throughput_img_per_h"] for r in runs), 2),
                "p95_mean": round(mean(r["p95_makespan_ms"] for r in runs), 2),
                "idle_mean": round(mean(r["mean_idle_ms"] for r in runs), 2),
                "peak_mid_drift_after_w22_mean": round(mean(r["peak_mid_drift_after_w22"] for r in runs), 5),
                "measured_window_kl_mean": round(mean(r["measured_window_kl"] for r in runs), 7),
                "max_delay_waves_mean": round(mean(r["max_sample_delay_waves"] for r in runs), 2),
                "per_seed": runs,
            }
        # Paired contrasts: ShapeBalancer_stream vs each baseline
        sb_thpts = [r["throughput_img_per_h"] for r in per_policy_runs["shape_balancer_stream"]]
        contrasts = {}
        for base_pol in ("native_fifo", "chunked_token_sort", "chunked_cost_sort", "whole_wave_max_deficit"):
            base_thpts = [r["throughput_img_per_h"] for r in per_policy_runs[base_pol]]
            diffs = [a - b for a, b in zip(sb_thpts, base_thpts)]
            contrasts[f"shape_balancer_vs_{base_pol}"] = _paired_ci_95(diffs)
        stream_summary[f"W_{window_size}"] = {
            "window_size": window_size,
            "policies": agg,
            "paired_throughput_contrasts": contrasts,
        }

    # 3. 1.1a Unequal-local-batch counterexample
    unequal_ce = run_unequal_batch_counterexample(num_waves=500, tolerance=0.04)

    return {
        "target_pool_regime_B8_1200w": pool_rows,
        "fixed_arrival_stream_regime_N9600_3seed": stream_summary,
        "unequal_local_batch_counterexample_1_1a": unequal_ce,
    }


def build_video_16id_worked_example(
    schedule_path: Path | None,
    meta_model_path: Path | None,
) -> dict[str, Any]:
    """Export one complete deterministic 16-ID video logical step for 3.1a independent replay."""
    if schedule_path is not None and schedule_path.exists():
        window_batches: list[list[PackSample]] = []
        with schedule_path.open(encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if idx >= 4:
                    break
                row = json.loads(line)
                window_batches.append([PackSample(**s) for s in row["samples"]])
    else:
        # Fallback deterministic 16-sample window matching OpenVid20k 1f/16f/51f x (192x336, 256x448)
        sample_defs = [
            ("2182:1", 1, 256, 448, 1792),
            ("13901:51", 51, 256, 448, 26880),
            ("19192:16", 16, 192, 336, 4032),
            ("7970:51", 51, 192, 336, 15120),
            ("14036:1", 1, 192, 336, 1008),
            ("9995:16", 16, 256, 448, 7168),
            ("13848:51", 51, 192, 336, 15120),
            ("5157:51", 51, 256, 448, 26880),
            ("4239:16", 16, 192, 336, 4032),
            ("13493:1", 1, 256, 448, 1792),
            ("18096:16", 16, 256, 448, 7168),
            ("11447:16", 16, 256, 448, 7168),
            ("14915:51", 51, 256, 448, 26880),
            ("19941:51", 51, 192, 336, 15120),
            ("7596:16", 16, 192, 336, 4032),
            ("6400:16", 16, 256, 448, 7168),
        ]
        batch0 = [
            PackSample(sample_id=sid, token_count=tok, frames=f, height=h, width=w, predicted_cost=float(tok))
            for sid, f, h, w, tok in sample_defs
        ]
        window_batches = [batch0, batch0, batch0, batch0]

    prior = AnalyticalPrior()
    if meta_model_path is not None and meta_model_path.exists():
        meta_payload = json.loads(meta_model_path.read_text(encoding="utf-8"))
        meta_model = import_meta_model(meta_payload)
        predictor_source = "meta_model_seed2027_910b"

        def predict_cost(sample: PackSample) -> float:
            shape = ShapeSpec("video", sample.height, sample.width, frames=sample.frames)
            return float(meta_model.predict(CostFeatures(shape=shape, batch_size=1)).step_time_ms)
    else:
        predictor_source = "analytical_prior_fallback"

        def predict_cost(sample: PackSample) -> float:
            shape = ShapeSpec("video", sample.height, sample.width, frames=sample.frames)
            return float(prior.predict(CostFeatures(shape=shape, batch_size=1)).step_time_ms)

    # Compute explicit per-sample predicted cost and base_order details for step 0
    step0 = window_batches[0]
    future_batches = window_batches[1:]
    future_counts: dict[tuple[int, int, int], int] = Counter()
    future_costs: dict[tuple[int, int, int], float] = defaultdict(float)
    future_total = 0
    for b in future_batches:
        for s in b:
            k = (s.frames, s.height, s.width)
            future_counts[k] += 1
            future_costs[k] += predict_cost(s)
            future_total += 1

    input_table = []
    for idx, s in enumerate(step0):
        c = predict_cost(s)
        k = (s.frames, s.height, s.width)
        dens = future_counts[k] / future_total if future_total else 0.0
        mean_fut = future_costs[k] / future_counts[k] if future_counts[k] else 0.0
        bonus = 0.05 * dens * mean_fut
        input_table.append(
            {
                "arrival_idx": idx,
                "sample_id": s.sample_id,
                "frames": s.frames,
                "height": s.height,
                "width": s.width,
                "latent_tokens_vae": s.token_count,
                "predicted_cost_ms": round(c, 6),
                "future_k3_shape_density": round(dens, 6),
                "lookahead_bonus_ms": round(bonus, 6),
                "sort_primary_score_ms": round(c + bonus, 6),
            }
        )

    systems_out: dict[str, Any] = {}
    for sys_name in ("V1", "V6_PACK", "V7_PACK"):
        planner = OnlineE3Planner(
            system=sys_name,
            world_size=8,
            token_budget=30_240,
            lookahead_horizon=4,
            predict_cost=predict_cost if sys_name == "V7_PACK" else None,
            weights=PlanningWeights(),
            mpc_update_interval=100,
        )
        dec = planner.plan_step(window_batches, step=0)
        ranks_info = []
        for r_idx, r_plans in enumerate(dec.rank_plans):
            packs_info = []
            for p in r_plans:
                distinct_hw = len({(s.height, s.width) for s in p.samples})
                packs_info.append(
                    {
                        "sample_ids": [s.sample_id for s in p.samples],
                        "shapes": [f"{s.frames}x{s.height}x{s.width}" for s in p.samples],
                        "total_tokens": p.total_tokens,
                        "token_budget_slack": p.token_budget - p.total_tokens,
                        "distinct_hw": distinct_hw,
                        "per_sample_grad_weight": round((1.0 / len(p.samples)) * (8.0 * len(p.samples) / 16.0) * (1.0 / 8.0), 8),
                    }
                )
            ranks_info.append(
                {
                    "rank": r_idx,
                    "pack_count": len(r_plans),
                    "sample_count": sum(len(p.samples) for p in r_plans),
                    "predicted_load_ms": round(dec.predicted_rank_loads_ms[r_idx], 6),
                    "packs": packs_info,
                }
            )
        systems_out[sys_name] = {
            "ordered_work_ids": list(dec.work_ids),
            "decision_sha256": dec.decision_sha256,
            "empty_ranks": sum(1 for r in ranks_info if r["sample_count"] == 0),
            "total_samples_covered": sum(r["sample_count"] for r in ranks_info),
            "predicted_makespan_ms": round(max(dec.predicted_rank_loads_ms), 6),
            "ranks": ranks_info,
        }

    return {
        "step": 0,
        "world_size": 8,
        "logical_batch_size": 16,
        "token_budget_per_pack": 30_240,
        "lookahead_horizon": 4,
        "default_weights": asdict(PlanningWeights()),
        "predictor_source": predictor_source,
        "input_16_samples": input_table,
        "systems": systems_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--raw-e2-dir", type=Path, default=None)
    parser.add_argument("--e3-schedule", type=Path, default=None)
    parser.add_argument("--e3-meta-model", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    meta_path = args.metadata if args.metadata is not None and args.metadata.exists() else None
    raw_e2 = args.raw_e2_dir if args.raw_e2_dir is not None and args.raw_e2_dir.exists() else None
    e3_sched = args.e3_schedule if args.e3_schedule is not None and args.e3_schedule.exists() else None
    e3_meta = args.e3_meta_model if args.e3_meta_model is not None and args.e3_meta_model.exists() else None

    buckets, emp_t = _default_buckets(meta_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p0_2 = build_p0_2_guard_audit(buckets, emp_t, raw_e2)
    (args.out_dir / "p0_guard_feasibility_audit.json").write_text(json.dumps(p0_2, indent=2), encoding="utf-8")

    p0_1 = build_p0_1_reordering_audit(buckets, emp_t, raw_e2)
    (args.out_dir / "p0_reordering_and_counterexample_audit.json").write_text(json.dumps(p0_1, indent=2), encoding="utf-8")

    v16 = build_video_16id_worked_example(e3_sched, e3_meta)
    (args.out_dir / "video_16id_worked_example.json").write_text(json.dumps(v16, indent=2), encoding="utf-8")

    print("Wrote P0-2 audit, P0-1 audit, and 3.1a 16-ID video worked example to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU-only reproducibility audits for Q5 (calibration Top-1 ranking replay) and
Q10 (5-bucket MPC stress simulation, single decision trace, and memory fallback).

Outputs written under `results/`:
1. `audit_q5_calibration_ranking.json`:
   - Compares uncalibrated AnalyticalPrior vs. online-calibrated cost model against
     measured 8xAscend 910B2 per-bucket step times (from `p0_strong_reordering_910b_summary.json`).
   - Reports per-bucket MAPE, pairwise Kendall's tau ranking correlation, and wave-by-wave
     Top-1 candidate-wave change rate in both Target-pool (1,200 steps) and Bounded arrival
     stream (W=128, seeds 2027/2028/2029) modes under identical scheduler states.
2. `audit_q10_mpc_stress_trace.json`:
   - Exports the exact 5-bucket discrete-event simulation initial state.
   - Reproduces Supplementary Table VIII (MPC vs. heuristic across long-tail, drift, burst;
     3 seeds, 500 steps, world_size=8) and A7 memory-aware fallback (18,000 MB limit).
   - Records one concrete MPC controller decision trace and one memory-fallback recovery trace.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shape_balancer.baselines import StreamSample, generate_fixed_arrival_stream
from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.cost_model import (
    AnalyticalPrior,
    CostFeatures,
    OnlineCalibratedCostModel,
    ProfileRecord,
)
from shape_balancer.scheduler import Assignment, BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec
from shape_balancer.workloads import long_tail_workload
from tools.audit_p0_full import EXACT_JOURNEYDB_12_BUCKETS
from tools.run_e5_targeted_ablation import run_a4_mpc, run_a7_memory_fallback


def _load_measured_bucket_times(results_dir: Path) -> dict[str, float]:
    p0_path = results_dir / "p0_strong_reordering_910b_summary.json"
    if p0_path.exists():
        data = json.loads(p0_path.read_text(encoding="utf-8"))
        if "calibrated_bucket_step_ms" in data:
            return {str(k): float(v) for k, v in data["calibrated_bucket_step_ms"].items()}
    return {bid: ms for bid, _, _, _, ms in EXACT_JOURNEYDB_12_BUCKETS}


def _build_12_buckets() -> list[BucketSpec]:
    return [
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


def _kendall_tau(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            prod = dx * dy
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = concordant + discordant
    return round((concordant - discordant) / denom, 6) if denom > 0 else 1.0


def _wave_signature(assignments: list[Assignment]) -> tuple[str, ...]:
    return tuple(sorted(a.bucket_id for a in assignments))


def _realized_wave_ms(bids: tuple[str, ...], measured_ms: dict[str, float]) -> float:
    return max(measured_ms[b] for b in bids)


def _pick_stream_wave(
    *,
    bucket_ids: list[str],
    p_map: dict[str, float],
    avail_cnt: dict[str, int],
    cum: Counter[str],
    tot: int,
    group_count: int,
    tolerance: float,
    bucket_step_ms: dict[str, float],
) -> tuple[str, ...]:
    """Exact same bounded-stream ShapeBalancer scoring as `baselines.run_fixed_stream_policy`."""
    av = [bid for bid in bucket_ids if avail_cnt.get(bid, 0) > 0]
    t_target = sum(p_map[bid] * bucket_step_ms[bid] for bid in bucket_ids)
    inv_t = 1.0 / max(t_target, 1.0)
    best_score = float("inf")
    best_b_seq: list[str] = []
    for anc in av:
        rem_cnt = dict(avail_cnt)
        tmp_cum = dict(cum)
        w_bids = [anc]
        rem_cnt[anc] -= 1
        tmp_cum[anc] = tmp_cum.get(anc, 0) + 1
        cur_max = bucket_step_ms[anc]
        for _ in range(group_count - 1):
            av_s = [bid for bid, cnt in rem_cnt.items() if cnt > 0]
            ub_ok = [bid for bid in av_s if (tmp_cum.get(bid, 0) + 1) / tot <= p_map[bid] + tolerance]
            cands = ub_ok if ub_ok else av_s
            best_bi = cands[0]
            best_bi_sc = float("inf")
            for bid in cands:
                tb = bucket_step_ms[bid]
                inc = (tb - cur_max) * inv_t if tb > cur_max else 0.0
                waste = (cur_max - tb) * inv_t if cur_max > tb else 0.0
                deficit = p_map[bid] * tot - tmp_cum.get(bid, 0)
                dterm = -0.18 * (deficit if deficit < group_count else group_count) if deficit >= 0 else 0.22 * (-deficit)
                sc_i = 5.0 * inc + 2.5 * waste + dterm
                if sc_i < best_bi_sc:
                    best_bi_sc = sc_i
                    best_bi = bid
            w_bids.append(best_bi)
            rem_cnt[best_bi] -= 1
            tmp_cum[best_bi] = tmp_cum.get(best_bi, 0) + 1
            if bucket_step_ms[best_bi] > cur_max:
                cur_max = bucket_step_ms[best_bi]
        drift_p = 0.0
        debt = 0.0
        for bid in bucket_ids:
            obs_c = tmp_cum.get(bid, 0)
            ex = abs(obs_c / tot - p_map[bid]) - tolerance
            if ex > 0.0:
                drift_p += ex * ex
            debt += (p_map[bid] * tot - obs_c) * bucket_step_ms[bid] / group_count
        score = cur_max + debt + 100.0 * t_target * drift_p
        if score < best_score:
            best_score = score
            best_b_seq = w_bids
    return tuple(sorted(best_b_seq))


def run_q5_calibration_ranking_audit(results_dir: Path) -> dict[str, Any]:
    measured_ms = _load_measured_bucket_times(results_dir)
    buckets = _build_12_buckets()
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}

    prior_model = OnlineCalibratedCostModel(min_records=999_999)
    cal_model = OnlineCalibratedCostModel(min_records=4, refit_interval=1)
    for idx, b in enumerate(buckets, start=1):
        feat = CostFeatures(shape=b.shape, batch_size=1, gradient_accumulation=1, precision="bf16")
        cal_model.observe(
            ProfileRecord(
                step=idx,
                bucket_id=b.bucket_id,
                group_id=0,
                features=feat,
                observed_step_time_ms=measured_ms[b.bucket_id],
                observed_peak_memory_mb=16_830.0,
                rank_idle_time_ms=0.0,
            )
        )
    cal_model.fit()

    per_bucket: list[dict[str, Any]] = []
    meas_vec: list[float] = []
    prior_vec: list[float] = []
    cal_vec: list[float] = []
    prior_ms_map: dict[str, float] = {}
    cal_ms_map: dict[str, float] = {}
    for b in buckets:
        feat = CostFeatures(shape=b.shape, batch_size=1, gradient_accumulation=1, precision="bf16")
        m_ms = measured_ms[b.bucket_id]
        p_ms = prior_model.predict(feat).step_time_ms
        c_ms = cal_model.predict(feat).step_time_ms
        prior_ms_map[b.bucket_id] = p_ms
        cal_ms_map[b.bucket_id] = c_ms
        meas_vec.append(m_ms)
        prior_vec.append(p_ms)
        cal_vec.append(c_ms)
        per_bucket.append(
            {
                "bucket_id": b.bucket_id,
                "measured_910b_ms": round(m_ms, 4),
                "prior_ms": round(p_ms, 4),
                "calibrated_ms": round(c_ms, 4),
                "prior_ape_pct": round(abs(p_ms - m_ms) / m_ms * 100.0, 4),
                "calibrated_ape_pct": round(abs(c_ms - m_ms) / m_ms * 100.0, 4),
            }
        )

    prior_mape = round(mean(row["prior_ape_pct"] for row in per_bucket), 4)
    cal_mape = round(mean(row["calibrated_ape_pct"] for row in per_bucket), 4)
    prior_tau = _kendall_tau(prior_vec, meas_vec)
    cal_tau = _kendall_tau(cal_vec, meas_vec)

    cfg = SchedulerConfig(
        world_size=8,
        lookahead_horizon=3,
        lookahead_beam_width=16,
        distribution_tolerance=0.04,
        exact_wave_guard=True,
    )

    # 1) Target-pool mode (1,200 waves): identical state fed to both predictors at every step
    sched_cal = ShapeAwareScheduler(copy.deepcopy(buckets), cost_model=cal_model, config=cfg)
    sched_prior = ShapeAwareScheduler(copy.deepcopy(buckets), cost_model=prior_model, config=cfg)
    tp_changed = 0
    tp_deltas_ms: list[float] = []
    tp_sample_diffs: list[dict[str, Any]] = []
    for step in range(1, 1201):
        sched_prior.bucket_counts = Counter(sched_cal.bucket_counts)
        sched_prior.total_assignments = sched_cal.total_assignments
        sched_prior.step = sched_cal.step
        w_cal = sched_cal.plan_step()
        w_prior = sched_prior.plan_step()
        sig_cal = _wave_signature(w_cal)
        sig_prior = _wave_signature(w_prior)
        if sig_cal != sig_prior:
            tp_changed += 1
            t_cal = _realized_wave_ms(sig_cal, measured_ms)
            t_prior = _realized_wave_ms(sig_prior, measured_ms)
            delta = t_cal - t_prior
            tp_deltas_ms.append(delta)
            if len(tp_sample_diffs) < 10:
                tp_sample_diffs.append(
                    {
                        "step": step,
                        "cal_wave": list(sig_cal),
                        "prior_wave": list(sig_prior),
                        "cal_measured_ms": round(t_cal, 3),
                        "prior_measured_ms": round(t_prior, 3),
                        "delta_cal_minus_prior_ms": round(delta, 3),
                    }
                )

    # 2) Bounded arrival stream mode (W=128, 3 seeds x 1,200 waves)
    stream_seed_rows: list[dict[str, Any]] = []
    for seed in [2027, 2028, 2029]:
        stream = generate_fixed_arrival_stream(buckets, num_samples=9600, seed=seed)
        buf: list[StreamSample] = []
        ptr = 0
        cum: Counter[str] = Counter()
        changed = 0
        deltas: list[float] = []
        for step in range(1, 1201):
            while len(buf) < 128 and ptr < len(stream):
                buf.append(stream[ptr])
                ptr += 1
            by_bucket: dict[str, list[StreamSample]] = defaultdict(list)
            for item in buf:
                by_bucket[item.bucket_id].append(item)
            avail_cnt = {bid: len(items) for bid, items in by_bucket.items() if items}
            tot = 8 * step
            sig_cal = _pick_stream_wave(
                bucket_ids=bucket_ids,
                p_map=p_map,
                avail_cnt=avail_cnt,
                cum=cum,
                tot=tot,
                group_count=8,
                tolerance=0.04,
                bucket_step_ms=cal_ms_map,
            )
            sig_prior = _pick_stream_wave(
                bucket_ids=bucket_ids,
                p_map=p_map,
                avail_cnt=avail_cnt,
                cum=cum,
                tot=tot,
                group_count=8,
                tolerance=0.04,
                bucket_step_ms=prior_ms_map,
            )
            if sig_cal != sig_prior:
                changed += 1
                deltas.append(_realized_wave_ms(sig_cal, measured_ms) - _realized_wave_ms(sig_prior, measured_ms))
            chosen_ids: set[int] = set()
            for bid in sig_cal:
                chosen_ids.add(by_bucket[bid].pop(0).sample_id)
                cum[bid] += 1
            buf = [item for item in buf if item.sample_id not in chosen_ids]
        stream_seed_rows.append(
            {
                "seed": seed,
                "total_waves": 1200,
                "top1_changed_waves": changed,
                "top1_change_rate_pct": round(changed / 1200.0 * 100.0, 4),
                "mean_delta_cal_minus_prior_ms_on_changed": round(mean(deltas), 4) if deltas else 0.0,
                "net_saved_ms_total": round(-sum(deltas), 3),
            }
        )

    return {
        "audit": "Q5_offline_calibration_top1_ranking",
        "hardware_reference": "8xAscend 910B2 measured per-bucket median step times (PixArt-Sigma XL/2, JourneyDB 12-bucket)",
        "bucket_prediction_accuracy": {
            "prior_mape_pct": prior_mape,
            "calibrated_mape_pct": cal_mape,
            "prior_kendall_tau": prior_tau,
            "calibrated_kendall_tau": cal_tau,
            "per_bucket": per_bucket,
        },
        "target_pool_1200_waves": {
            "total_waves": 1200,
            "top1_changed_waves": tp_changed,
            "top1_change_rate_pct": round(tp_changed / 1200.0 * 100.0, 4),
            "mean_delta_cal_minus_prior_ms_on_changed": round(mean(tp_deltas_ms), 4) if tp_deltas_ms else 0.0,
            "net_saved_ms_total": round(-sum(tp_deltas_ms), 3),
            "sample_changed_waves": tp_sample_diffs,
        },
        "bounded_stream_w128_3seeds": {
            "per_seed": stream_seed_rows,
            "mean_top1_change_rate_pct": round(mean(r["top1_change_rate_pct"] for r in stream_seed_rows), 4),
            "mean_net_saved_ms_total": round(mean(r["net_saved_ms_total"] for r in stream_seed_rows), 3),
        },
    }


def _trace_single_mpc_decision() -> dict[str, Any]:
    buckets = long_tail_workload()
    cfg = ControllerConfig(update_interval=50, use_mpc=True, allow_batch_growth=True)
    controller = AdaptiveController(cfg)
    prior = AnalyticalPrior()
    step_idx = 0
    for b in buckets:
        feat = CostFeatures(
            shape=b.shape,
            batch_size=b.batch_size,
            gradient_accumulation=b.gradient_accumulation,
            parallel_mode=b.parallel_mode,
            sp_shards=b.sp_shards,
            dsp_enabled=b.dsp_enabled,
        )
        pred = prior.predict(feat)
        scale = 1.45 if b.bucket_id == "vid_32_512_wide" else 1.0
        idle = 35.0 if b.bucket_id == "img_512_square" else 5.0
        for _ in range(10):
            step_idx += 1
            controller.observe(
                ProfileRecord(
                    step=step_idx,
                    bucket_id=b.bucket_id,
                    group_id=0,
                    features=feat,
                    observed_step_time_ms=pred.step_time_ms * scale,
                    observed_peak_memory_mb=min(17_500.0, pred.peak_memory_mb),
                    rank_idle_time_ms=idle,
                )
            )
    decision = controller.update(step=50, buckets=buckets, device_memory_limit_mb=18_000.0)
    return {
        "step": decision.step,
        "device_memory_limit_mb": 18_000.0,
        "global_mean_step_time_ms": round(decision.global_mean_step_time_ms, 4),
        "global_p95_step_time_ms": round(decision.global_p95_step_time_ms, 4),
        "strict_cost_matching": decision.strict_cost_matching,
        "tunings": [asdict(t) for t in decision.tunings],
    }


def run_q10_mpc_stress_audit(*, steps: int = 500, seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds or [1, 2, 3]
    initial_buckets = [
        {
            "bucket_id": b.bucket_id,
            "shape_type": b.shape.shape_type,
            "height": b.shape.height,
            "width": b.shape.width,
            "frames": b.shape.frames,
            "target_probability": b.target_probability,
            "batch_size": b.batch_size,
            "min_batch_size": b.min_batch_size,
            "max_batch_size": b.max_batch_size,
            "gradient_accumulation": b.gradient_accumulation,
            "parallel_mode": b.parallel_mode,
            "sp_shards": b.sp_shards,
            "dsp_enabled": b.dsp_enabled,
        }
        for b in long_tail_workload()
    ]
    a4_rows = run_a4_mpc(steps=steps, seeds=seeds, world_size=8)
    a7_rows = run_a7_memory_fallback(steps=steps, seeds=seeds, world_size=8)
    mpc_trace = _trace_single_mpc_decision()
    return {
        "audit": "Q10_mpc_stress_and_memory_fallback",
        "config": {
            "steps": steps,
            "seeds": seeds,
            "world_size": 8,
            "device_memory_limit_mb": 18_000.0,
        },
        "five_bucket_initial_state": initial_buckets,
        "single_mpc_decision_trace": mpc_trace,
        "a4_mpc_vs_heuristic": a4_rows,
        "a7_memory_fallback": a7_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args(argv)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    q5 = run_q5_calibration_ranking_audit(args.results_dir)
    q10 = run_q10_mpc_stress_audit(steps=args.steps, seeds=args.seeds)

    q5_path = args.results_dir / "audit_q5_calibration_ranking.json"
    q10_path = args.results_dir / "audit_q10_mpc_stress_trace.json"
    q5_path.write_text(json.dumps(q5, indent=2), encoding="utf-8")
    q10_path.write_text(json.dumps(q10, indent=2), encoding="utf-8")

    print(
        f"[Q5] Prior MAPE={q5['bucket_prediction_accuracy']['prior_mape_pct']:.2f}% "
        f"(tau={q5['bucket_prediction_accuracy']['prior_kendall_tau']:.3f}) -> "
        f"Calibrated MAPE={q5['bucket_prediction_accuracy']['calibrated_mape_pct']:.2f}% "
        f"(tau={q5['bucket_prediction_accuracy']['calibrated_kendall_tau']:.3f})"
    )
    print(
        f"[Q5] Target-pool Top-1 changed: {q5['target_pool_1200_waves']['top1_changed_waves']}/1200 "
        f"({q5['target_pool_1200_waves']['top1_change_rate_pct']:.2f}%), "
        f"Bounded-stream mean Top-1 changed: {q5['bounded_stream_w128_3seeds']['mean_top1_change_rate_pct']:.2f}%"
    )
    print(f"[Q10] 5-bucket MPC rows={len(q10['a4_mpc_vs_heuristic'])}, A7 fallback rows={len(q10['a7_memory_fallback'])}")
    print(f"[Q10] Sample MPC decision tunings={len(q10['single_mpc_decision_trace']['tunings'])}")
    print(f"Wrote {q5_path}")
    print(f"Wrote {q10_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""8x Ascend 910B hardware benchmark runner for P0-1 strong reordering baselines & P0-2 exact guard.

Runs matched-hardware DDP steps with official PixArt-Sigma XL/2 weights on uncapped 12-bucket
JourneyDB 200k under the exact Table III protocol (200 warmup + 1,000 measured steps, 3 paired
seeds 2027/2028/2029, BF16, SGD lr=1e-5, grad_clip=1.0, B=8):
  Target-pool mode:
    - shape_balancer_exact     (ShapeBalancer with exact two-sided wave feasibility guard)
    - whole_wave_max_deficit   (Audit-6 whole-wave max-deficit baseline, no cost predictor)
  Fixed-ID arrival stream mode (shared 9,600-sample stream, bounded buffer W=128):
    - stream_shape_balancer     (ShapeBalancer under finite stream window W)
    - stream_whole_wave_deficit (Audit-6 under finite stream window W)
    - stream_chunked_cost_sort  (WLB-LLM [37] portable adaptation)
    - stream_chunked_token_sort (LongAlign [28] portable adaptation)
    - stream_native_fifo

Usage on 8x Ascend 910B:
  python -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29820 \\
      tools/run_p0_strong_reordering_910b.py \\
      --metadata <path/to/journeydb_200k_metadata.jsonl> \\
      --pretrained-dir <path/to/pixart_sigma_xl_2_1024> \\
      --output-dir <output_dir> --seeds 2027 2028 2029 --window-size 128
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from shape_balancer.baselines import (
    generate_fixed_arrival_stream,
    plan_whole_wave_max_deficit_pool,
    run_fixed_stream_policy,
)
from shape_balancer.cost_model import AnalyticalPrior, OnlineCalibratedCostModel, ProfileRecord
from shape_balancer.metadata import load_metadata, records_to_buckets
from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler

ALL_POLICIES = (
    "shape_balancer_exact",
    "whole_wave_max_deficit",
    "stream_shape_balancer",
    "stream_whole_wave_deficit",
    "stream_chunked_cost_sort",
    "stream_chunked_token_sort",
    "stream_native_fifo",
)

# Student-t 95% two-sided critical values for df = 1..10
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


def _pctl(xs: list[float], p: float) -> float:
    """Linear-interpolated percentile matching summarize_tmm_formal.py."""
    if not xs:
        return 0.0
    s = sorted(xs)
    r = (len(s) - 1) * p / 100.0
    lo = int(r)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1.0 - (r - lo)) + s[hi] * (r - lo)


def _mean_std_ci95(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_half": 0.0}
    m = mean(vals)
    if n == 1:
        return {"n": 1, "mean": round(m, 4), "std": 0.0, "ci95_half": 0.0}
    s = stdev(vals)
    t_val = _T95.get(n - 1, 1.96)
    half = t_val * s / math.sqrt(n)
    return {"n": n, "mean": round(m, 4), "std": round(s, 4), "ci95_half": round(half, 4)}


def _sync_device(torch_mod: Any, device: Any) -> None:
    if device.type == "npu":
        torch_mod.npu.synchronize()
    elif device.type == "cuda":
        torch_mod.cuda.synchronize()


def _reset_peak_memory(torch_mod: Any, device: Any) -> None:
    if device.type == "npu":
        torch_mod.npu.reset_peak_memory_stats(device)
    elif device.type == "cuda":
        torch_mod.cuda.reset_peak_memory_stats(device)


def _max_memory_mb(torch_mod: Any, device: Any) -> float:
    if device.type == "npu":
        return float(torch_mod.npu.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "cuda":
        return float(torch_mod.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _empty_cache(torch_mod: Any, device: Any) -> None:
    if device.type == "npu":
        try:
            torch_mod.npu.empty_cache()
        except Exception:
            pass
    elif device.type == "cuda":
        torch_mod.cuda.empty_cache()


def _clone_bucket(b: BucketSpec) -> BucketSpec:
    return BucketSpec(**b.__dict__)


def _make_scaled_real_batch(
    torch_mod: Any,
    *,
    h_lat: int,
    w_lat: int,
    text_tokens: int,
    caption_channels: int,
    device: Any,
    dtype: Any,
    seed: int,
) -> tuple[Any, Any, Any]:
    """Generate 5D latent & text tensors matching FinalModelBatchProvider (scaled_real)."""
    gen = torch_mod.Generator(device=device)
    gen.manual_seed(seed)
    x = torch_mod.randn((1, 4, 1, h_lat, w_lat), device=device, dtype=torch_mod.float32, generator=gen).to(dtype) * 0.18215
    target = torch_mod.randn((1, 4, 1, h_lat, w_lat), device=device, dtype=torch_mod.float32, generator=gen).to(dtype) * 0.1
    y = torch_mod.randn((1, text_tokens, caption_channels), device=device, dtype=torch_mod.float32, generator=gen).to(dtype) * 0.02
    return x, y, target


def _run_warmup_calibration(
    args: argparse.Namespace,
    buckets: list[BucketSpec],
    model: Any,
    initial_state: dict[str, Any],
    rank: int,
    world_size: int,
    device: Any,
    torch_mod: Any,
    dist_mod: Any,
) -> tuple[dict[str, float], list[ProfileRecord]]:
    """Run 1 discarded compile step + 1 measured homogeneous wave per bucket on real hardware."""
    dtype = torch_mod.bfloat16 if device.type in ("npu", "cuda") else torch_mod.float32
    optimizer = torch_mod.optim.SGD(model.parameters(), lr=args.learning_rate)
    calibrated_ms: dict[str, float] = {}
    calib_records: list[ProfileRecord] = []

    if rank == 0:
        print(f"[CALIB] Starting 12-bucket hardware warmup calibration (2 steps/bucket, world_size={world_size})...", flush=True)

    for b_idx, bucket in enumerate(buckets):
        h_lat, w_lat = bucket.shape.latent_height, bucket.shape.latent_width
        for pass_idx in range(2):
            x, y, target = _make_scaled_real_batch(
                torch_mod,
                h_lat=h_lat,
                w_lat=w_lat,
                text_tokens=args.text_tokens,
                caption_channels=args.caption_channels,
                device=device,
                dtype=dtype,
                seed=args.seeds[0] + 1_000_000 + b_idx * 100 + pass_idx * 37 + rank,
            )
            _reset_peak_memory(torch_mod, device)
            _sync_device(torch_mod, device)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            out = model(x, y)
            loss = torch_mod.nn.functional.mse_loss(out.float(), target.float())
            _sync_device(torch_mod, device)
            t_fwd = (time.perf_counter() - t0) * 1000.0
            if not bool(torch_mod.isfinite(loss).all()):
                raise RuntimeError(f"Non-finite loss during warmup calibration on bucket {bucket.bucket_id}")
            loss.backward()
            if args.grad_clip_norm > 0:
                torch_mod.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            _sync_device(torch_mod, device)
            t_step = (time.perf_counter() - t0) * 1000.0
            peak_mb = _max_memory_mb(torch_mod, device)

            triple = torch_mod.tensor([t_step, t_fwd, peak_mb], device=device, dtype=torch_mod.float64)
            gathered = [torch_mod.zeros_like(triple) for _ in range(world_size)]
            dist_mod.all_gather(gathered, triple)

            if pass_idx == 1 and rank == 0:
                step_vals = [float(g[0].item()) for g in gathered]
                peak_vals = [float(g[2].item()) for g in gathered]
                mean_b_ms = mean(step_vals)
                calibrated_ms[bucket.bucket_id] = round(mean_b_ms, 4)
                for gid in range(world_size):
                    calib_records.append(
                        ProfileRecord(
                            step=1_000_000 + b_idx,
                            bucket_id=bucket.bucket_id,
                            group_id=gid,
                            features=bucket.features(),
                            observed_step_time_ms=step_vals[gid],
                            observed_peak_memory_mb=peak_vals[gid],
                            observed_compute_time_ms=step_vals[gid],
                            observed_communication_time_ms=0.0,
                            rank_idle_time_ms=0.0,
                            all_reduce_wait_ms=0.0,
                            metadata={"wave_homogeneous": True, "ddp_wait_contaminated": False},
                        )
                    )
                print(
                    f"[CALIB] {b_idx + 1:2d}/{len(buckets)} {bucket.bucket_id:24s} "
                    f"mean_ms={mean_b_ms:7.2f} max_ms={max(step_vals):7.2f} peak_gb={max(peak_vals)/1024.0:5.2f}",
                    flush=True,
                )

    # Broadcast calibrated_ms to all ranks so fixed-stream schedules are identical across ranks
    payload = [calibrated_ms if rank == 0 else None]
    dist_mod.broadcast_object_list(payload, src=0)
    calibrated_ms = payload[0]

    # Reset model weights back to initial state after calibration
    dist_mod.barrier()
    model.module.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
    del optimizer
    _empty_cache(torch_mod, device)
    return calibrated_ms, calib_records


def _build_calibrated_cost_model(calib_records: list[ProfileRecord]) -> OnlineCalibratedCostModel:
    cm = OnlineCalibratedCostModel(min_records=16, refit_interval=16, min_scale=0.02)
    for rec in calib_records:
        cm.observe(rec)
    cm.fit()
    return cm


def _precompute_wave_schedule(
    policy: str,
    buckets: list[BucketSpec],
    *,
    steps: int,
    world_size: int,
    seed: int,
    window_size: int,
    tolerance: float,
    bucket_step_ms: dict[str, float],
    calib_records: list[ProfileRecord] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    """Build deterministic 8-rank wave bucket plans for each P0-1 / P0-2 policy."""
    if policy == "whole_wave_max_deficit":
        waves = plan_whole_wave_max_deficit_pool(
            buckets, num_waves=steps, group_count=world_size, tolerance=tolerance, cap_at_wave_size=True
        )
        return waves, {"mode": "target_pool", "window_size": 0}
    if policy == "shape_balancer_exact":
        cost_model = _build_calibrated_cost_model(calib_records) if calib_records else OnlineCalibratedCostModel()
        sched = ShapeAwareScheduler(
            [_clone_bucket(b) for b in buckets],
            cost_model=cost_model,
            config=SchedulerConfig(
                world_size=world_size,
                device_memory_limit_mb=64_000.0,
                distribution_tolerance=tolerance,
                strict_cost_matching=True,
                lookahead_horizon=4,
                lookahead_beam_width=8,
                wave_cost_cohesion=True,
                exact_wave_guard=True,
            ),
        )
        waves = [[a.bucket_id for a in sched.plan_step()] for _ in range(steps)]
        return waves, {"mode": "target_pool", "window_size": 0, "exact_wave_guard": True, "lookahead_beam_width": 8}

    stream_map = {
        "stream_native_fifo": "native_fifo",
        "stream_chunked_token_sort": "chunked_token_sort",
        "stream_chunked_cost_sort": "chunked_cost_sort",
        "stream_whole_wave_deficit": "whole_wave_max_deficit",
        "stream_shape_balancer": "shape_balancer_stream",
    }
    if policy not in stream_map:
        raise ValueError(f"unknown policy {policy!r}")
    stream = generate_fixed_arrival_stream(buckets, num_samples=steps * world_size, seed=seed)
    eval_summary = run_fixed_stream_policy(
        stream_map[policy],
        stream,
        buckets,
        bucket_step_ms,
        window_size=window_size,
        group_count=world_size,
        warmup_waves=min(200, max(1, steps // 4)),
        tolerance=tolerance,
        seed=seed,
    )
    waves = _extract_stream_waves(
        stream_map[policy],
        stream,
        buckets,
        bucket_step_ms,
        window_size=window_size,
        group_count=world_size,
        tolerance=tolerance,
    )
    return waves, {
        "mode": "fixed_stream",
        "window_size": window_size,
        "max_sample_delay_waves": eval_summary.max_sample_delay_waves,
        "completed_samples": eval_summary.completed_samples,
    }


def _extract_stream_waves(
    policy: str,
    stream: list[Any],
    buckets: list[BucketSpec],
    bucket_step_ms: dict[str, float],
    *,
    window_size: int,
    group_count: int,
    tolerance: float,
) -> list[list[str]]:
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}
    t_target = sum(p_map[bid] * bucket_step_ms[bid] for bid in bucket_ids)
    num_waves = len(stream) // group_count
    if policy == "native_fifo":
        return [[x.bucket_id for x in stream[s * group_count : (s + 1) * group_count]] for s in range(num_waves)]
    if policy in ("chunked_token_sort", "chunked_cost_sort"):
        waves: list[list[str]] = []
        for start in range(0, len(stream), window_size):
            chunk = list(stream[start : start + window_size])
            if policy == "chunked_token_sort":
                chunk.sort(key=lambda x: (-x.token_count, x.sample_id))
            else:
                chunk.sort(key=lambda x: (-bucket_step_ms[x.bucket_id], x.sample_id))
            for off in range(0, len(chunk), group_count):
                waves.append([x.bucket_id for x in chunk[off : off + group_count]])
        return waves

    buf: list[Any] = []
    ptr = 0
    cum: Counter[str] = Counter()
    waves = []
    for step in range(1, num_waves + 1):
        while len(buf) < window_size and ptr < len(stream):
            buf.append(stream[ptr])
            ptr += 1
        tot = group_count * step
        by_b: dict[str, list[Any]] = defaultdict(list)
        for item in buf:
            by_b[item.bucket_id].append(item)
        if policy == "whole_wave_max_deficit":
            avail_full = [bid for bid in bucket_ids if len(by_b[bid]) >= group_count]
            chosen = None
            if avail_full:
                b_star = max(avail_full, key=lambda bid: (tot * p_map[bid] - cum[bid], -bucket_ids.index(bid)))
                cand = Counter(cum)
                cand[b_star] += group_count
                if all(abs(cand[bid] - tot * p_map[bid]) <= min(tolerance * tot, float(group_count)) + 1e-12 for bid in bucket_ids):
                    chosen = by_b[b_star][:group_count]
            if chosen is None:
                chosen = []
                tmp_by_b = {bid: list(v) for bid, v in by_b.items()}
                tmp_cum = Counter(cum)
                for _ in range(group_count):
                    av = [bid for bid in bucket_ids if tmp_by_b.get(bid)]
                    bi = max(av, key=lambda bid: (tot * p_map[bid] - tmp_cum[bid], -bucket_ids.index(bid)))
                    chosen.append(tmp_by_b[bi].pop(0))
                    tmp_cum[bi] += 1
        else:
            av = [bid for bid in bucket_ids if by_b[bid]]
            best_score = float("inf")
            best_wave: list[Any] = []
            for anc in av:
                tmp_by_b = {bid: list(v) for bid, v in by_b.items()}
                tmp_cum = Counter(cum)
                w_items = [tmp_by_b[anc].pop(0)]
                tmp_cum[anc] += 1
                cur_max = bucket_step_ms[anc]
                for _ in range(group_count - 1):
                    av_s = [bid for bid in bucket_ids if tmp_by_b.get(bid)]
                    ub_ok = [bid for bid in av_s if (tmp_cum[bid] + 1) / tot <= p_map[bid] + tolerance]
                    cands = ub_ok if ub_ok else av_s

                    def _sc(bid: str) -> float:
                        inc = max(0.0, bucket_step_ms[bid] - cur_max) / max(t_target, 1.0)
                        waste = max(0.0, cur_max - bucket_step_ms[bid]) / max(t_target, 1.0)
                        deficit = p_map[bid] * tot - tmp_cum[bid]
                        dterm = -0.18 * min(deficit, float(group_count)) if deficit >= 0 else 0.22 * (-deficit)
                        return 5.0 * inc + 2.5 * waste + dterm

                    bi = min(cands, key=_sc)
                    w_items.append(tmp_by_b[bi].pop(0))
                    tmp_cum[bi] += 1
                    cur_max = max(cur_max, bucket_step_ms[bi])
                drift_p = sum(max(0.0, abs(tmp_cum[bid] / tot - p_map[bid]) - tolerance) ** 2 for bid in bucket_ids)
                debt = sum((p_map[bid] * tot - tmp_cum[bid]) * bucket_step_ms[bid] / group_count for bid in bucket_ids)
                sc = cur_max + debt + 100.0 * t_target * drift_p
                if sc < best_score:
                    best_score = sc
                    best_wave = w_items
            chosen = best_wave
        chosen_ids = {x.sample_id for x in chosen}
        buf = [x for x in buf if x.sample_id not in chosen_ids]
        for x in chosen:
            cum[x.bucket_id] += 1
        waves.append([x.bucket_id for x in chosen])
    return waves


def run_hardware_policy(
    args: argparse.Namespace,
    policy: str,
    seed: int,
    buckets: list[BucketSpec],
    bucket_step_ms: dict[str, float],
    calib_records: list[ProfileRecord],
    rank: int,
    world_size: int,
    device: Any,
    model: Any,
    torch_mod: Any,
    dist_mod: Any,
) -> dict[str, Any] | None:
    """Execute one full DDP hardware run on 8x910B for `policy` and `seed`."""
    t_run_start = time.perf_counter()
    bucket_by_id = {b.bucket_id: b for b in buckets}
    p_exact = {b.bucket_id: b.target_probability for b in buckets}

    # Precompute schedule on rank 0 and broadcast so all 8 ranks stay perfectly identical
    if rank == 0:
        waves, meta = _precompute_wave_schedule(
            policy,
            buckets,
            steps=args.steps,
            world_size=world_size,
            seed=seed,
            window_size=args.window_size,
            tolerance=args.tolerance,
            bucket_step_ms=bucket_step_ms,
            calib_records=calib_records,
        )
        sched_payload = (waves, meta)
    else:
        sched_payload = None
    bcast = [sched_payload]
    dist_mod.broadcast_object_list(bcast, src=0)
    waves, meta = bcast[0]

    optimizer = torch_mod.optim.SGD(model.parameters(), lr=args.learning_rate)
    dtype = torch_mod.bfloat16 if device.type in ("npu", "cuda") else torch_mod.float32

    step_times_ms: list[float] = []
    est_idles_ms: list[float] = []
    losses_meas: list[float] = []
    cum: Counter[str] = Counter()
    meas_cnt: Counter[str] = Counter()
    viol_waves = 0
    first_22_viol = 0
    post_22_viol = 0
    peak_mid_drift_after_w22 = 0.0
    peak_mem_mb = 0.0

    for step_idx, wave in enumerate(waves):
        bid = wave[rank]
        shape = bucket_by_id[bid].shape
        h_lat, w_lat = shape.latent_height, shape.latent_width
        x, y, target = _make_scaled_real_batch(
            torch_mod,
            h_lat=h_lat,
            w_lat=w_lat,
            text_tokens=args.text_tokens,
            caption_channels=args.caption_channels,
            device=device,
            dtype=dtype,
            seed=seed + step_idx * 1009 + rank * 37,
        )

        _reset_peak_memory(torch_mod, device)
        _sync_device(torch_mod, device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(x, y)
        loss = torch_mod.nn.functional.mse_loss(out.float(), target.float())
        _sync_device(torch_mod, device)
        t_fwd = (time.perf_counter() - t0) * 1000.0
        if not bool(torch_mod.isfinite(loss).all()):
            raise RuntimeError(f"Non-finite loss at policy={policy} seed={seed} step={step_idx} rank={rank} bucket={bid}")
        loss.backward()
        if args.grad_clip_norm > 0:
            torch_mod.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        optimizer.step()
        _sync_device(torch_mod, device)
        t_step = (time.perf_counter() - t0) * 1000.0
        step_peak_mb = _max_memory_mb(torch_mod, device)
        loss_val = float(loss.detach().cpu().item())

        quad = torch_mod.tensor([t_step, t_fwd, step_peak_mb, loss_val], device=device, dtype=torch_mod.float64)
        gathered = [torch_mod.zeros_like(quad) for _ in range(world_size)]
        dist_mod.all_gather(gathered, quad)

        if rank == 0:
            wave_steps = [float(g[0].item()) for g in gathered]
            wave_fwds = [float(g[1].item()) for g in gathered]
            wave_peaks = [float(g[2].item()) for g in gathered]
            wave_losses = [float(g[3].item()) for g in gathered]
            mk = max(wave_steps)
            max_fwd = max(wave_fwds)
            wave_homogeneous = len(set(wave)) == 1

            cum.update(wave)
            wave_num = step_idx + 1
            tot = wave_num * world_size
            cur_drift = max(abs(cum[k] / tot - p_exact[k]) for k in p_exact)
            if cur_drift > args.tolerance + 1e-12:
                viol_waves += 1
                if wave_num <= 22:
                    first_22_viol += 1
                else:
                    post_22_viol += 1
            if wave_num > 22:
                peak_mid_drift_after_w22 = max(peak_mid_drift_after_w22, cur_drift)

            if step_idx >= args.warmup_steps:
                step_times_ms.append(mk)
                peak_mem_mb = max(peak_mem_mb, max(wave_peaks))
                losses_meas.extend(l for l in wave_losses if math.isfinite(l))
                meas_cnt.update(wave)
                for r_step, r_fwd in zip(wave_steps, wave_fwds):
                    raw_idle = max(0.0, mk - r_step)
                    is_uncontended = wave_homogeneous or (max_fwd <= 0.0) or (r_fwd >= 0.95 * max_fwd)
                    if is_uncontended:
                        est_idle = raw_idle
                    else:
                        est_compute = r_step * (r_fwd / max(max_fwd, 1e-6))
                        est_idle = max(raw_idle, mk - est_compute)
                    est_idles_ms.append(est_idle)

            if (step_idx + 1) % 200 == 0 or (step_idx + 1) == len(waves):
                elapsed = time.perf_counter() - t_run_start
                print(
                    f"[STEP] {policy} seed={seed} step={step_idx + 1}/{len(waves)} "
                    f"elapsed={elapsed:.1f}s cur_mk={mk:.1f}ms viol={viol_waves}",
                    flush=True,
                )

    if rank != 0:
        return None

    n_meas = len(step_times_ms)
    mean_ms = mean(step_times_ms)
    p95 = _pctl(step_times_ms, 95.0)
    p99 = _pctl(step_times_ms, 99.0)
    est_idle_mean = mean(est_idles_ms) if est_idles_ms else 0.0
    thpt = world_size * 3_600_000.0 / mean_ms
    meas_tot = sum(meas_cnt.values())
    kl = sum(
        (meas_cnt[k] / meas_tot) * math.log((meas_cnt[k] / meas_tot) / p_exact[k])
        for k in p_exact
        if meas_cnt[k] > 0
    )
    max_drift = max(abs(meas_cnt[k] / meas_tot - p_exact[k]) for k in p_exact)
    wall_s = time.perf_counter() - t_run_start
    return {
        "policy": policy,
        "seed": seed,
        **meta,
        "total_waves": args.steps,
        "warmup_waves": args.warmup_steps,
        "measured_waves": n_meas,
        "throughput_img_per_h": round(thpt, 2),
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "est_idle_ms": round(est_idle_mean, 3),
        "peak_memory_gb": round(peak_mem_mb / 1024.0, 3),
        "violating_waves_from_step1": viol_waves,
        "first_22_waves_violations": first_22_viol,
        "post_22_waves_violations": post_22_viol,
        "peak_mid_drift_after_w22": round(peak_mid_drift_after_w22, 6),
        "measured_window_max_drift": round(max_drift, 6),
        "measured_window_kl": round(kl, 8),
        "mean_loss": round(mean(losses_meas), 6) if losses_meas else 0.0,
        "wall_seconds": round(wall_s, 2),
        "bucket_counts_measured": dict(sorted(meas_cnt.items())),
    }


def _build_aggregate_summary(
    policies: list[str],
    per_run: dict[str, list[dict[str, Any]]],
    calibrated_ms: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = (
        "throughput_img_per_h",
        "mean_ms",
        "p95_ms",
        "p99_ms",
        "est_idle_ms",
        "peak_memory_gb",
        "violating_waves_from_step1",
        "first_22_waves_violations",
        "post_22_waves_violations",
        "peak_mid_drift_after_w22",
        "measured_window_max_drift",
        "measured_window_kl",
        "mean_loss",
        "wall_seconds",
    )
    by_policy: dict[str, Any] = {}
    for pol in policies:
        rows = sorted(per_run.get(pol, []), key=lambda r: r["seed"])
        if not rows:
            continue
        agg = {m: _mean_std_ci95([float(r[m]) for r in rows]) for m in metrics}
        if "max_sample_delay_waves" in rows[0]:
            agg["max_sample_delay_waves"] = _mean_std_ci95([float(r["max_sample_delay_waves"]) for r in rows])
        by_policy[pol] = agg

    def _paired_diff(pol_a: str, pol_b: str, field: str) -> dict[str, float] | None:
        map_a = {r["seed"]: float(r[field]) for r in per_run.get(pol_a, [])}
        map_b = {r["seed"]: float(r[field]) for r in per_run.get(pol_b, [])}
        common = sorted(set(map_a) & set(map_b))
        if not common:
            return None
        diffs = [map_a[s] - map_b[s] for s in common]
        return _mean_std_ci95(diffs)

    paired: dict[str, Any] = {}
    for label, a, b in (
        ("target_pool_sb_minus_whole_wave_thpt", "shape_balancer_exact", "whole_wave_max_deficit"),
        ("fixed_stream_sb_minus_whole_wave_thpt", "stream_shape_balancer", "stream_whole_wave_deficit"),
        ("fixed_stream_sb_minus_cost_sort_thpt", "stream_shape_balancer", "stream_chunked_cost_sort"),
        ("fixed_stream_sb_minus_native_fifo_thpt", "stream_shape_balancer", "stream_native_fifo"),
    ):
        d = _paired_diff(a, b, "throughput_img_per_h")
        if d is not None:
            paired[label] = d

    return {
        "config": {
            "metadata": str(args.metadata),
            "pretrained_dir": str(args.pretrained_dir),
            "policies": list(policies),
            "seeds": list(args.seeds),
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "window_size": args.window_size,
            "tolerance": args.tolerance,
            "learning_rate": args.learning_rate,
            "grad_clip_norm": args.grad_clip_norm,
            "caption_channels": args.caption_channels,
            "text_tokens": args.text_tokens,
            "backend": args.backend,
        },
        "calibrated_bucket_step_ms": calibrated_ms,
        "summary_by_policy": by_policy,
        "paired_differences": paired,
        "per_run": per_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results_p0_910b"))
    parser.add_argument("--policies", nargs="+", default=list(ALL_POLICIES), choices=list(ALL_POLICIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--tolerance", type=float, default=0.04)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--caption-channels", type=int, default=4096)
    parser.add_argument("--text-tokens", type=int, default=120)
    parser.add_argument("--backend", choices=["npu", "cuda"], default="npu")
    parser.add_argument("--dry-run", action="store_true", help="Validate schedules on CPU without launching DDP")
    args = parser.parse_args()

    records = [r for r in load_metadata(args.metadata) if r.media_type == "image"]
    buckets, _ = records_to_buckets(records, max_buckets=12, max_image_size=3072)
    prior = AnalyticalPrior()
    prior_bucket_ms = {b.bucket_id: prior.predict(b.features()).step_time_ms for b in buckets}

    if args.dry_run:
        dry_steps = min(args.steps, 64)
        for pol in args.policies:
            waves, meta = _precompute_wave_schedule(
                pol,
                buckets,
                steps=dry_steps,
                world_size=8,
                seed=args.seeds[0],
                window_size=min(args.window_size, dry_steps * 8),
                tolerance=args.tolerance,
                bucket_step_ms=prior_bucket_ms,
            )
            print(f"[DRY-RUN OK] {pol:28s} waves={len(waves)} meta={meta}")
        return 0

    import torch
    import torch.distributed as dist

    if args.backend == "npu":
        import torch_npu  # noqa: F401

        dist.init_process_group(backend="hccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.npu.set_device(local_rank)
        device = torch.device(f"npu:{local_rank}")
    else:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    from shape_balancer.final_models import FinalE1Config, _build_final_model

    model_cfg = FinalE1Config(
        metadata_path=str(args.metadata),
        model_family="pixart",
        backend=args.backend,
        official_model=True,
        pretrained_dir=str(args.pretrained_dir),
        caption_channels=args.caption_channels,
        provider_caption_channels=args.caption_channels,
        text_tokens=args.text_tokens,
        embed_dim=1152,
        depth=28,
        num_heads=16,
        patch_size=2,
        precision="bf16",
    )
    if rank == 0:
        print(f"[INIT] Loading official PixArt-Sigma XL/2 from {args.pretrained_dir} onto {world_size}x {args.backend}...", flush=True)
    base_model = _build_final_model(model_cfg).to(device=device, dtype=torch.bfloat16)
    initial_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    ddp_model = torch.nn.parallel.DistributedDataParallel(base_model, device_ids=[local_rank])

    calibrated_ms, calib_records = _run_warmup_calibration(
        args, buckets, ddp_model, initial_state, rank, world_size, device, torch, dist
    )
    bucket_step_ms = calibrated_ms if calibrated_ms else prior_bucket_ms

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "p0_strong_reordering_910b_summary.json"
    if rank == 0:
        (args.output_dir / "calibrated_bucket_step_ms.json").write_text(
            json.dumps(bucket_step_ms, indent=2, sort_keys=True), encoding="utf-8"
        )

    per_run: dict[str, list[dict[str, Any]]] = {pol: [] for pol in args.policies}
    total_jobs = len(args.policies) * len(args.seeds)
    completed_jobs = 0
    executed_wall_s: list[float] = []
    expected_meas = args.steps - args.warmup_steps

    for pol in args.policies:
        for seed in args.seeds:
            run_file = args.output_dir / "runs" / pol / f"seed_{seed}.json"
            skip_flag = False
            if rank == 0 and run_file.exists():
                try:
                    cached = json.loads(run_file.read_text(encoding="utf-8"))
                    if int(cached.get("measured_waves", -1)) == expected_meas:
                        skip_flag = True
                        per_run[pol].append(cached)
                        completed_jobs += 1
                        print(f"[SKIP] [{completed_jobs}/{total_jobs}] {pol} seed={seed} (already done)", flush=True)
                except Exception:
                    skip_flag = False
            bcast_skip = [skip_flag if rank == 0 else False]
            dist.broadcast_object_list(bcast_skip, src=0)
            if bcast_skip[0]:
                continue

            ddp_model.module.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
            row = run_hardware_policy(
                args,
                pol,
                seed,
                buckets,
                bucket_step_ms,
                calib_records,
                rank,
                world_size,
                device,
                ddp_model,
                torch,
                dist,
            )
            if rank == 0 and row is not None:
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
                per_run[pol].append(row)
                completed_jobs += 1
                executed_wall_s.append(float(row["wall_seconds"]))
                avg_s = mean(executed_wall_s)
                eta_min = (total_jobs - completed_jobs) * avg_s / 60.0
                print(
                    f"[DONE] [{completed_jobs}/{total_jobs}] {pol} seed={seed} "
                    f"thpt={row['throughput_img_per_h']:.1f} img/h mean={row['mean_ms']:.2f}ms "
                    f"idle={row['est_idle_ms']:.2f}ms peak={row['peak_memory_gb']:.2f}GB "
                    f"viol={row['violating_waves_from_step1']} wall={row['wall_seconds']:.1f}s "
                    f"ETA={eta_min:.1f}min",
                    flush=True,
                )
                agg = _build_aggregate_summary(list(args.policies), per_run, bucket_step_ms, args)
                summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
                print(json.dumps(row), flush=True)

    if rank == 0:
        agg = _build_aggregate_summary(list(args.policies), per_run, bucket_step_ms, args)
        summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(f"[ALL DONE] Saved 910B P0 summary to {summary_path}", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""8x Ascend 910B3 bounded-stream controlled benchmark runner.

Evaluates same-constraint reordering baselines, K=1 vs K=4 lookahead, terminal debt R_t
on/off, exact two-sided remaining-slot guard with inventory truncation, and matched
delay-cap runs (max_delay_cap=16 waves) on shared 9,600-sample arrival streams (W=128).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from shape_balancer.cost_model import AnalyticalPrior, ProfileRecord
from shape_balancer.metadata import load_metadata, records_to_buckets
from shape_balancer.scheduler import BucketSpec

ALL_POLICIES = (
    "stream_sb_exact_k1_rt1",
    "stream_tokensort_guard",
    "stream_costsort_guard",
    "stream_sb_exact_k1_rt0",
    "stream_sb_exact_k4_rt1",
    "stream_sb_exact_k4_rt0",
    "stream_costsort_anchor_guard",
    "stream_sb_exact_k1_rt1_d16",
    "stream_costsort_anchor_guard_d16",
)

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


@dataclass(frozen=True)
class StreamSample:
    sample_id: int
    bucket_id: str
    token_count: int


def _pctl(xs: list[float], p: float) -> float:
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
    half = _T95.get(n - 1, 1.96) * s / math.sqrt(n)
    return {"n": n, "mean": round(m, 4), "std": round(s, 4), "ci95_half": round(half, 4)}


def generate_fixed_arrival_stream(
    buckets: Sequence[BucketSpec],
    *,
    num_samples: int,
    seed: int,
) -> list[StreamSample]:
    rng = random.Random(seed)
    cdf: list[tuple[float, str, int]] = []
    acc = 0.0
    for b in buckets:
        acc += b.target_probability
        cdf.append((acc, b.bucket_id, b.shape.latent_tokens))
    stream: list[StreamSample] = []
    for sid in range(num_samples):
        u = rng.random()
        chosen = cdf[-1]
        for th, bid, toks in cdf:
            if u <= th:
                chosen = (th, bid, toks)
                break
        stream.append(StreamSample(sample_id=sid, bucket_id=chosen[1], token_count=chosen[2]))
    return stream


def exact_wave_bounds(
    bucket_ids: list[str],
    p_map: Mapping[str, float],
    cum: Mapping[str, int],
    avail: Mapping[str, int],
    tot: int,
    tol: float,
) -> tuple[dict[str, int], dict[str, int], bool]:
    L: dict[str, int] = {}
    U: dict[str, int] = {}
    ok = True
    for bid in bucket_ids:
        c = cum.get(bid, 0)
        a = avail.get(bid, 0)
        p = p_map[bid]
        lo_total = math.ceil(tot * (p - tol) - 1e-12)
        hi_total = math.floor(tot * (p + tol) + 1e-12)
        lb = max(0, lo_total - c)
        ub = min(a, hi_total - c)
        L[bid] = lb
        U[bid] = ub
        if lb > ub:
            ok = False
    return L, U, ok


def exact_slot_candidates(
    bucket_ids: list[str],
    p_map: Mapping[str, float],
    cum: Mapping[str, int],
    avail: Mapping[str, int],
    tot: int,
    rem_slots: int,
    tol: float,
) -> tuple[list[str], bool]:
    av = [bid for bid in bucket_ids if avail.get(bid, 0) > 0]
    L, U, ok = exact_wave_bounds(bucket_ids, p_map, cum, avail, tot, tol)
    sum_L = sum(L.values())
    sum_U = sum(U.values())
    if ok and sum_L <= rem_slots <= sum_U:
        cands = []
        for bid in av:
            if U[bid] < 1:
                continue
            new_sum_L = sum_L - (1 if L[bid] >= 1 else 0)
            new_sum_U = sum_U - 1
            if new_sum_L <= rem_slots - 1 <= new_sum_U:
                cands.append(bid)
        if cands:
            return cands, True

    # Minimum-violation repair fallback
    must_need = [bid for bid in av if L[bid] > 0]
    if must_need:
        max_need = max(L[bid] for bid in must_need)
        return [bid for bid in must_need if L[bid] == max_need], False

    def excess_after(bid: str) -> float:
        return max(0.0, (cum.get(bid, 0) + 1) / tot - (p_map[bid] + tol))

    min_ex = min(excess_after(bid) for bid in av)
    return [bid for bid in av if abs(excess_after(bid) - min_ex) <= 1e-12], False


def complete_wave_cohesive(
    anc: str,
    forced_bids: list[str],
    bucket_ids: list[str],
    p_map: Mapping[str, float],
    step_ms: Mapping[str, float],
    t_target: float,
    cum_start: Mapping[str, int],
    avail_start: Mapping[str, int],
    tot: int,
    group_count: int,
    tol: float,
) -> tuple[list[str], dict[str, int], dict[str, int], float]:
    rem_cnt = dict(avail_start)
    tmp_cum = dict(cum_start)
    w_bids = list(forced_bids)
    cur_max = 0.0
    for fb in forced_bids:
        rem_cnt[fb] -= 1
        tmp_cum[fb] = tmp_cum.get(fb, 0) + 1
        if step_ms[fb] > cur_max:
            cur_max = step_ms[fb]
    if len(w_bids) < group_count:
        w_bids.append(anc)
        rem_cnt[anc] -= 1
        tmp_cum[anc] = tmp_cum.get(anc, 0) + 1
        if step_ms[anc] > cur_max:
            cur_max = step_ms[anc]

    inv_t = 1.0 / max(t_target, 1.0)
    for slot_idx in range(len(w_bids), group_count):
        rem_slots = group_count - slot_idx
        cands, _ = exact_slot_candidates(bucket_ids, p_map, tmp_cum, rem_cnt, tot, rem_slots, tol)
        best_bi = cands[0]
        best_bi_sc = float("inf")
        for bid in cands:
            tb = step_ms[bid]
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
        if step_ms[best_bi] > cur_max:
            cur_max = step_ms[best_bi]
    return w_bids, tmp_cum, rem_cnt, cur_max


def build_q1_stream_schedule(
    policy: str,
    buckets: Sequence[BucketSpec],
    step_ms: Mapping[str, float],
    *,
    steps: int,
    world_size: int,
    seed: int,
    window_size: int,
    tolerance: float,
) -> tuple[list[list[str]], dict[str, Any]]:
    stream = generate_fixed_arrival_stream(buckets, num_samples=steps * world_size, seed=seed)
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}
    tok_map = {b.bucket_id: b.shape.latent_tokens for b in buckets}
    t_target = sum(p_map[bid] * step_ms[bid] for bid in bucket_ids)
    inv_t = 1.0 / max(t_target, 1.0)

    max_delay_cap: int | None = None
    base_pol = policy
    if policy.endswith("_d16"):
        max_delay_cap = 16
        base_pol = policy[:-4]

    buf: list[StreamSample] = []
    ptr = 0
    cum: Counter[str] = Counter()
    waves: list[list[str]] = []
    seen_ids: list[int] = []
    delays: list[int] = []
    sched_times_ms: list[float] = []
    violation_details: list[dict[str, Any]] = []
    infeasible_reasons: Counter[str] = Counter()

    for step in range(1, steps + 1):
        t_s0 = time.perf_counter()
        while len(buf) < window_size and ptr < len(stream):
            buf.append(stream[ptr])
            ptr += 1
        tot = world_size * step
        by_bucket: dict[str, list[StreamSample]] = defaultdict(list)
        for item in buf:
            by_bucket[item.bucket_id].append(item)
        avail_cnt = {bid: len(by_bucket[bid]) for bid in bucket_ids if by_bucket[bid]}

        # Pre-wave feasibility audit (Q2)
        L_i, U_i, ok_i = exact_wave_bounds(bucket_ids, p_map, cum, avail_cnt, tot, tolerance)
        wave_feas_inv = ok_i and (sum(L_i.values()) <= world_size <= sum(U_i.values()))
        pre_reason = "feasible"
        if not wave_feas_inv:
            inf_av = {bid: world_size for bid in bucket_ids}
            L_n, U_n, ok_n = exact_wave_bounds(bucket_ids, p_map, cum, inf_av, tot, tolerance)
            if not (ok_n and sum(L_n.values()) <= world_size <= sum(U_n.values())):
                pre_reason = "wave1_integer_quantization" if step == 1 else "prefix_infeasible"
            else:
                pre_reason = "inventory_constrained"
            infeasible_reasons[pre_reason] += 1

        # Optional deadline-forced items for Q4 max_delay_cap
        forced_items: list[StreamSample] = []
        if max_delay_cap is not None:
            for item in buf:
                if (step - 1) - (item.sample_id // world_size) >= max_delay_cap:
                    forced_items.append(item)
            forced_items.sort(key=lambda x: x.sample_id)
            forced_items = forced_items[:world_size]
        forced_bids = [x.bucket_id for x in forced_items]

        if base_pol in ("stream_tokensort_guard", "stream_costsort_guard"):
            rem_cnt = dict(avail_cnt)
            tmp_cum = dict(cum)
            chosen_bids = list(forced_bids)
            for fb in forced_bids:
                rem_cnt[fb] -= 1
                tmp_cum[fb] = tmp_cum.get(fb, 0) + 1
            for slot_idx in range(len(chosen_bids), world_size):
                cands, _ = exact_slot_candidates(bucket_ids, p_map, tmp_cum, rem_cnt, tot, world_size - slot_idx, tolerance)
                if base_pol == "stream_tokensort_guard":
                    pick = max(cands, key=lambda bid: (tok_map[bid], -by_bucket[bid][0].sample_id))
                else:
                    pick = max(cands, key=lambda bid: (step_ms[bid], -by_bucket[bid][0].sample_id))
                chosen_bids.append(pick)
                rem_cnt[pick] -= 1
                tmp_cum[pick] = tmp_cum.get(pick, 0) + 1

        elif base_pol == "stream_costsort_anchor_guard":
            rem_cnt = dict(avail_cnt)
            tmp_cum = dict(cum)
            chosen_bids = list(forced_bids)
            for fb in forced_bids:
                rem_cnt[fb] -= 1
                tmp_cum[fb] = tmp_cum.get(fb, 0) + 1
            for slot_idx in range(len(chosen_bids), world_size):
                cands, _ = exact_slot_candidates(bucket_ids, p_map, tmp_cum, rem_cnt, tot, world_size - slot_idx, tolerance)
                if slot_idx == 0:
                    pick = max(cands, key=lambda bid: (p_map[bid] * tot - tmp_cum.get(bid, 0), -step_ms[bid]))
                else:
                    ab = chosen_bids[0]
                    pick = min(cands, key=lambda bid: (abs(step_ms[bid] - step_ms[ab]), step_ms[bid]))
                chosen_bids.append(pick)
                rem_cnt[pick] -= 1
                tmp_cum[pick] = tmp_cum.get(pick, 0) + 1

        elif base_pol.startswith("stream_sb_exact_"):
            parts = base_pol.split("_")
            K = int(parts[3][1:])
            use_rt = parts[4] == "rt1"
            if len(forced_bids) >= world_size:
                chosen_bids = list(forced_bids[:world_size])
            else:
                rem_after_f = dict(avail_cnt)
                cum_after_f = dict(cum)
                for fb in forced_bids:
                    rem_after_f[fb] -= 1
                    cum_after_f[fb] = cum_after_f.get(fb, 0) + 1
                cands0, _ = exact_slot_candidates(
                    bucket_ids, p_map, cum_after_f, rem_after_f, tot, world_size - len(forced_bids), tolerance
                )
                cands0.sort(key=lambda bid: -(p_map[bid] * tot - cum_after_f.get(bid, 0)) + 0.05 * step_ms[bid] * inv_t)
                beam = cands0[:8]
                best_score = float("inf")
                chosen_bids = []
                for anc in beam:
                    w1, sim_cum, sim_avail, mk1 = complete_wave_cohesive(
                        anc, forced_bids, bucket_ids, p_map, step_ms, t_target, cum, avail_cnt, tot, world_size, tolerance
                    )
                    total_mk = mk1
                    sim_tot = tot
                    for _ in range(1, K):
                        if sum(sim_avail.values()) < world_size:
                            break
                        sim_tot += world_size
                        fc0, _ = exact_slot_candidates(bucket_ids, p_map, sim_cum, sim_avail, sim_tot, world_size, tolerance)
                        fc0.sort(key=lambda bid: -(p_map[bid] * sim_tot - sim_cum.get(bid, 0)) + 0.05 * step_ms[bid] * inv_t)
                        _, sim_cum, sim_avail, mk_k = complete_wave_cohesive(
                            fc0[0], [], bucket_ids, p_map, step_ms, t_target, sim_cum, sim_avail, sim_tot, world_size, tolerance
                        )
                        total_mk += mk_k
                    drift_p = 0.0
                    debt = 0.0
                    for bid in bucket_ids:
                        obs_c = sim_cum.get(bid, 0)
                        ex = abs(obs_c / sim_tot - p_map[bid]) - tolerance
                        if ex > 0.0:
                            drift_p += ex * ex
                        if use_rt:
                            debt += (p_map[bid] * sim_tot - obs_c) * step_ms[bid] / world_size
                    sc = total_mk + debt + 100.0 * t_target * drift_p
                    if sc < best_score:
                        best_score = sc
                        chosen_bids = w1
        else:
            raise ValueError(f"Unknown policy {policy}")

        chosen: list[StreamSample] = []
        if forced_items:
            for item in forced_items:
                chosen.append(item)
                by_bucket[item.bucket_id].remove(item)
            for bid in chosen_bids[len(forced_items):]:
                chosen.append(by_bucket[bid].pop(0))
        else:
            for bid in chosen_bids:
                chosen.append(by_bucket[bid].pop(0))

        chosen_ids = {item.sample_id for item in chosen}
        buf = [item for item in buf if item.sample_id not in chosen_ids]
        for item in chosen:
            cum[item.bucket_id] += 1
            seen_ids.append(item.sample_id)
            delays.append(max(0, (step - 1) - (item.sample_id // world_size)))

        sched_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
        cur_drift = max(abs(cum[bid] / tot - p_map[bid]) for bid in bucket_ids)
        if cur_drift > tolerance + 1e-12:
            reason = pre_reason if not wave_feas_inv else ("delay_cap_forced" if forced_items else "policy_missed")
            violation_details.append({"wave": step, "max_drift": round(cur_drift, 6), "reason": reason})
        waves.append([x.bucket_id for x in chosen])

    if buf or len(seen_ids) != len(stream) or len(set(seen_ids)) != len(stream):
        raise AssertionError(f"Policy {policy} violated exact 1-to-1 coverage of {len(stream)} sample IDs")

    meta = {
        "mode": "fixed_stream",
        "window_size": window_size,
        "max_delay_cap_waves": max_delay_cap,
        "completed_samples": len(seen_ids),
        "exact_1to1_id_coverage": True,
        "sched_ms_per_wave_mean": round(mean(sched_times_ms), 4),
        "sched_ms_per_wave_p95": round(_pctl(sched_times_ms, 95.0), 4),
        "max_sample_delay_waves": int(max(delays)),
        "mean_sample_delay_waves": round(mean(delays), 3),
        "p95_sample_delay_waves": round(_pctl([float(d) for d in delays], 95.0), 3),
        "p99_sample_delay_waves": round(_pctl([float(d) for d in delays], 99.0), 3),
        "infeasible_reasons": dict(infeasible_reasons),
        "violation_details": violation_details[:20],
    }
    return waves, meta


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
) -> dict[str, float]:
    dtype = torch_mod.bfloat16 if device.type in ("npu", "cuda") else torch_mod.float32
    optimizer = torch_mod.optim.SGD(model.parameters(), lr=args.learning_rate)
    calibrated_ms: dict[str, float] = {}
    if rank == 0:
        print(f"[CALIB] Running 12-bucket warmup calibration (2 steps/bucket, world_size={world_size})...", flush=True)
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
            _sync_device(torch_mod, device)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            out = model(x, y)
            loss = torch_mod.nn.functional.mse_loss(out.float(), target.float())
            loss.backward()
            if args.grad_clip_norm > 0:
                torch_mod.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            _sync_device(torch_mod, device)
            t_step = (time.perf_counter() - t0) * 1000.0
            val = torch_mod.tensor([t_step], device=device, dtype=torch_mod.float64)
            gathered = [torch_mod.zeros_like(val) for _ in range(world_size)]
            dist_mod.all_gather(gathered, val)
            if pass_idx == 1 and rank == 0:
                mean_ms = mean(float(g[0].item()) for g in gathered)
                calibrated_ms[bucket.bucket_id] = round(mean_ms, 4)
                print(f"[CALIB] {b_idx + 1:2d}/{len(buckets)} {bucket.bucket_id:24s} mean_ms={mean_ms:7.2f}", flush=True)
    payload = [calibrated_ms if rank == 0 else None]
    dist_mod.broadcast_object_list(payload, src=0)
    calibrated_ms = payload[0]
    dist_mod.barrier()
    model.module.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
    del optimizer
    _empty_cache(torch_mod, device)
    return calibrated_ms


def run_hardware_policy(
    args: argparse.Namespace,
    policy: str,
    seed: int,
    buckets: list[BucketSpec],
    bucket_step_ms: dict[str, float],
    rank: int,
    world_size: int,
    device: Any,
    model: Any,
    torch_mod: Any,
    dist_mod: Any,
) -> dict[str, Any] | None:
    t_run_start = time.perf_counter()
    bucket_by_id = {b.bucket_id: b for b in buckets}
    p_exact = {b.bucket_id: b.target_probability for b in buckets}

    if rank == 0:
        waves, meta = build_q1_stream_schedule(
            policy,
            buckets,
            bucket_step_ms,
            steps=args.steps,
            world_size=world_size,
            seed=seed,
            window_size=args.window_size,
            tolerance=args.tolerance,
        )
        sched_payload = (waves, meta)
    else:
        sched_payload = None
    bcast = [sched_payload]
    dist_mod.broadcast_object_list(bcast, src=0)
    waves, meta = bcast[0]

    optimizer = torch_mod.optim.SGD(model.parameters(), lr=args.learning_rate)
    dtype = torch_mod.bfloat16 if device.type in ("npu", "cuda") else torch_mod.float32

    device_times_ms: list[float] = []
    batch_prep_ms_list: list[float] = []
    e2e_step_ms_list: list[float] = []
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
        t_iter0 = time.perf_counter()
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
        t_prep_ms = (time.perf_counter() - t_iter0) * 1000.0

        _reset_peak_memory(torch_mod, device)
        _sync_device(torch_mod, device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(x, y)
        loss = torch_mod.nn.functional.mse_loss(out.float(), target.float())
        _sync_device(torch_mod, device)
        t_fwd = (time.perf_counter() - t0) * 1000.0
        loss.backward()
        if args.grad_clip_norm > 0:
            torch_mod.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        optimizer.step()
        _sync_device(torch_mod, device)
        t_step = (time.perf_counter() - t0) * 1000.0
        t_e2e = (time.perf_counter() - t_iter0) * 1000.0
        step_peak_mb = _max_memory_mb(torch_mod, device)
        loss_val = float(loss.detach().cpu().item())

        vec = torch_mod.tensor([t_step, t_fwd, step_peak_mb, loss_val, t_prep_ms, t_e2e], device=device, dtype=torch_mod.float64)
        gathered = [torch_mod.zeros_like(vec) for _ in range(world_size)]
        dist_mod.all_gather(gathered, vec)

        if rank == 0:
            wave_steps = [float(g[0].item()) for g in gathered]
            wave_fwds = [float(g[1].item()) for g in gathered]
            wave_peaks = [float(g[2].item()) for g in gathered]
            wave_losses = [float(g[3].item()) for g in gathered]
            wave_preps = [float(g[4].item()) for g in gathered]
            wave_e2es = [float(g[5].item()) for g in gathered]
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
                device_times_ms.append(mk)
                batch_prep_ms_list.append(max(wave_preps))
                e2e_step_ms_list.append(max(wave_e2es))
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

            if (step_idx + 1) % 300 == 0 or (step_idx + 1) == len(waves):
                elapsed = time.perf_counter() - t_run_start
                print(
                    f"[STEP] {policy} seed={seed} step={step_idx + 1}/{len(waves)} "
                    f"elapsed={elapsed:.1f}s cur_mk={mk:.1f}ms viol={viol_waves}",
                    flush=True,
                )

    if rank != 0:
        return None

    mean_dev_ms = mean(device_times_ms)
    mean_e2e_no_sched_ms = mean(e2e_step_ms_list)
    # Conservative non-overlapped wall time adds single-thread host scheduling time
    mean_e2e_with_sched_ms = mean_e2e_no_sched_ms + float(meta["sched_ms_per_wave_mean"])
    thpt_dev = world_size * 3_600_000.0 / mean_dev_ms
    thpt_e2e_non_overlap = world_size * 3_600_000.0 / mean_e2e_with_sched_ms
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
        "measured_waves": len(device_times_ms),
        "throughput_img_per_h": round(thpt_dev, 2),
        "e2e_non_overlap_throughput_img_per_h": round(thpt_e2e_non_overlap, 2),
        "mean_ms": round(mean_dev_ms, 3),
        "batch_prep_ms_mean": round(mean(batch_prep_ms_list), 3),
        "e2e_no_sched_ms_mean": round(mean_e2e_no_sched_ms, 3),
        "e2e_with_sched_ms_mean": round(mean_e2e_with_sched_ms, 3),
        "p95_ms": round(_pctl(device_times_ms, 95.0), 3),
        "p99_ms": round(_pctl(device_times_ms, 99.0), 3),
        "est_idle_ms": round(mean(est_idles_ms), 3),
        "peak_memory_gb": round(peak_mem_mb / 1024.0, 3),
        "violating_waves_from_step1": viol_waves,
        "first_22_waves_violations": first_22_viol,
        "post_22_waves_violations": post_22_viol,
        "peak_mid_drift_after_w22": round(peak_mid_drift_after_w22, 6),
        "measured_window_max_drift": round(max_drift, 6),
        "measured_window_kl": round(kl, 8),
        "mean_loss": round(mean(losses_meas), 6) if losses_meas else 0.0,
        "wall_seconds": round(wall_s, 2),
    }


def _build_summary(policies: list[str], per_run: dict[str, list[dict[str, Any]]], calibrated_ms: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    metrics = (
        "throughput_img_per_h",
        "e2e_non_overlap_throughput_img_per_h",
        "mean_ms",
        "e2e_with_sched_ms_mean",
        "sched_ms_per_wave_mean",
        "p95_ms",
        "p99_ms",
        "est_idle_ms",
        "violating_waves_from_step1",
        "peak_mid_drift_after_w22",
        "measured_window_max_drift",
        "max_sample_delay_waves",
        "mean_sample_delay_waves",
        "wall_seconds",
    )
    by_policy = {}
    for pol in policies:
        rows = sorted(per_run.get(pol, []), key=lambda r: r["seed"])
        if rows:
            by_policy[pol] = {m: _mean_std_ci95([float(r[m]) for r in rows]) for m in metrics}

    def _pdiff(a: str, b: str, field: str):
        ma = {r["seed"]: float(r[field]) for r in per_run.get(a, [])}
        mb = {r["seed"]: float(r[field]) for r in per_run.get(b, [])}
        common = sorted(set(ma) & set(mb))
        if not common:
            return None
        return _mean_std_ci95([ma[s] - mb[s] for s in common])

    paired = {}
    pairs = [
        ("k1_rt1_minus_tokensort_guard", "stream_sb_exact_k1_rt1", "stream_tokensort_guard"),
        ("k1_rt1_minus_costsort_guard", "stream_sb_exact_k1_rt1", "stream_costsort_guard"),
        ("k1_rt1_minus_costsort_anchor_guard", "stream_sb_exact_k1_rt1", "stream_costsort_anchor_guard"),
        ("k1_rt1_minus_k1_rt0", "stream_sb_exact_k1_rt1", "stream_sb_exact_k1_rt0"),
        ("k4_rt1_minus_k1_rt1", "stream_sb_exact_k4_rt1", "stream_sb_exact_k1_rt1"),
        ("k4_rt1_minus_k4_rt0", "stream_sb_exact_k4_rt1", "stream_sb_exact_k4_rt0"),
        ("d16_k1_rt1_minus_anchor_guard", "stream_sb_exact_k1_rt1_d16", "stream_costsort_anchor_guard_d16"),
    ]
    for name, a, b in pairs:
        d_dev = _pdiff(a, b, "throughput_img_per_h")
        d_e2e = _pdiff(a, b, "e2e_non_overlap_throughput_img_per_h")
        if d_dev is not None:
            paired[name] = {"device_thpt": d_dev, "e2e_non_overlap_thpt": d_e2e}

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
    parser.add_argument("--vendor-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/bounded_stream_910b3"))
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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    records = [r for r in load_metadata(args.metadata) if r.media_type == "image"]
    buckets, _ = records_to_buckets(records, max_buckets=12, max_image_size=3072)
    prior = AnalyticalPrior()
    prior_bucket_ms = {b.bucket_id: prior.predict(b.features()).step_time_ms for b in buckets}

    if args.dry_run:
        dry_steps = min(args.steps, 64)
        for pol in args.policies:
            waves, meta = build_q1_stream_schedule(
                pol,
                buckets,
                prior_bucket_ms,
                steps=dry_steps,
                world_size=8,
                seed=args.seeds[0],
                window_size=min(args.window_size, dry_steps * 8),
                tolerance=args.tolerance,
            )
            print(
                f"[DRY-RUN OK] {pol:32s} waves={len(waves)} viol={len(meta['violation_details'])} "
                f"maxD={meta['max_sample_delay_waves']} sched={meta['sched_ms_per_wave_mean']:.3f}ms"
            )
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
        vendor_repo=str(args.vendor_repo),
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
        print(f"[INIT] Loading PixArt-Sigma XL/2 from {args.pretrained_dir} on {world_size}x {args.backend}...", flush=True)
    base_model = _build_final_model(model_cfg).to(device=device, dtype=torch.bfloat16)
    initial_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    ddp_model = torch.nn.parallel.DistributedDataParallel(base_model, device_ids=[local_rank])

    calibrated_ms = _run_warmup_calibration(args, buckets, ddp_model, initial_state, rank, world_size, device, torch, dist)
    bucket_step_ms = calibrated_ms if calibrated_ms else prior_bucket_ms

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "q1_q2_q4_910b3_summary.json"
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
                        print(f"[SKIP] [{completed_jobs}/{total_jobs}] {pol} seed={seed}", flush=True)
                except Exception:
                    skip_flag = False
            bcast_skip = [skip_flag if rank == 0 else False]
            dist.broadcast_object_list(bcast_skip, src=0)
            if bcast_skip[0]:
                continue

            ddp_model.module.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
            row = run_hardware_policy(args, pol, seed, buckets, bucket_step_ms, rank, world_size, device, ddp_model, torch, dist)
            if rank == 0 and row is not None:
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
                per_run[pol].append(row)
                completed_jobs += 1
                executed_wall_s.append(float(row["wall_seconds"]))
                eta_min = (total_jobs - completed_jobs) * mean(executed_wall_s) / 60.0
                print(
                    f"[DONE] [{completed_jobs}/{total_jobs}] {pol} seed={seed} "
                    f"dev_thpt={row['throughput_img_per_h']:.1f} e2e_thpt={row['e2e_non_overlap_throughput_img_per_h']:.1f} "
                    f"mean={row['mean_ms']:.2f}ms sched={row['sched_ms_per_wave_mean']:.3f}ms "
                    f"viol={row['violating_waves_from_step1']} maxD={row['max_sample_delay_waves']} "
                    f"wall={row['wall_seconds']:.1f}s ETA={eta_min:.1f}min",
                    flush=True,
                )
                agg = _build_summary(list(args.policies), per_run, bucket_step_ms, args)
                summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")

    if rank == 0:
        agg = _build_summary(list(args.policies), per_run, bucket_step_ms, args)
        summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(f"[ALL DONE] Saved Q1/Q2/Q4 summary to {summary_path}", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

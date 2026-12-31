"""Strong same-constraint reordering baselines and unequal-batch counterexample (P0-1 / 1.1a)."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Mapping, Sequence

from shape_balancer.scheduler import BucketSpec


@dataclass(frozen=True)
class StreamSample:
    """One arriving training sample in a fixed-ID dynamic-shape arrival stream."""

    sample_id: int
    bucket_id: str
    token_count: int


@dataclass(frozen=True)
class PolicyEvaluation:
    """Comparable summary over a fixed 1,200-wave schedule or arrival stream."""

    policy: str
    mode: str
    window_size: int
    seed: int
    total_waves: int
    measured_waves: int
    completed_samples: int
    unfinished_backlog: int
    throughput_img_per_h: float
    mean_makespan_ms: float
    p95_makespan_ms: float
    p99_makespan_ms: float
    mean_idle_ms: float
    mixed_waves_measured: int
    violating_waves_total: int
    peak_mid_drift_after_w22: float
    final_cum_max_drift: float
    measured_window_max_drift: float
    measured_window_kl: float
    max_sample_delay_waves: int


def generate_fixed_arrival_stream(
    buckets: Sequence[BucketSpec],
    *,
    num_samples: int,
    seed: int,
) -> list[StreamSample]:
    """Generate a deterministic i.i.d. arrival stream matching exact target bucket shares."""
    rng = random.Random(seed)
    cdf: list[tuple[float, str, int]] = []
    acc = 0.0
    for bucket in buckets:
        acc += bucket.target_probability
        cdf.append((acc, bucket.bucket_id, bucket.shape.latent_tokens))
    stream: list[StreamSample] = []
    for sample_id in range(num_samples):
        u = rng.random()
        chosen = cdf[-1]
        for threshold, bid, tokens in cdf:
            if u <= threshold:
                chosen = (threshold, bid, tokens)
                break
        stream.append(StreamSample(sample_id=sample_id, bucket_id=chosen[1], token_count=chosen[2]))
    return stream


def plan_whole_wave_max_deficit_pool(
    buckets: Sequence[BucketSpec],
    *,
    num_waves: int,
    group_count: int = 8,
    tolerance: float = 0.04,
    cap_at_wave_size: bool = True,
) -> list[list[str]]:
    """Target-pool whole-wave max-deficit policy (Audit-6 baseline, no cost predictor).

    At each wave t, attempts to assign all `group_count` slots to the bucket with the largest
    sample deficit `p_b * (group_count * t) - S_b(t-1)`. If any bucket would exceed the band
    `min(tolerance * N_t, group_count)` (or `tolerance * N_t` when `cap_at_wave_size=False`),
    the whole-wave attempt is rolled back and slots are filled one-by-one using the highest
    current deficit with fixed wave-end total `N_t`.
    """
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}
    cum: Counter[str] = Counter()
    waves: list[list[str]] = []
    for wave_idx in range(1, num_waves + 1):
        tot = group_count * wave_idx
        b_star = max(bucket_ids, key=lambda bid: (tot * p_map[bid] - cum[bid], -bucket_ids.index(bid)))
        cand = Counter(cum)
        cand[b_star] += group_count
        limit = min(tolerance * tot, float(group_count)) if cap_at_wave_size else tolerance * tot
        if all(abs(cand[bid] - tot * p_map[bid]) <= limit + 1e-12 for bid in bucket_ids):
            waves.append([b_star] * group_count)
            cum = cand
        else:
            wave: list[str] = []
            for _ in range(group_count):
                bi = max(bucket_ids, key=lambda bid: (tot * p_map[bid] - cum[bid], -bucket_ids.index(bid)))
                wave.append(bi)
                cum[bi] += 1
            waves.append(wave)
    return waves


def run_fixed_stream_policy(
    policy: str,
    stream: Sequence[StreamSample],
    buckets: Sequence[BucketSpec],
    bucket_step_ms: Mapping[str, float],
    *,
    window_size: int = 128,
    group_count: int = 8,
    warmup_waves: int = 200,
    tolerance: float = 0.04,
    seed: int = 2027,
) -> PolicyEvaluation:
    """Evaluate a scheduling policy on a shared fixed-ID arrival stream with bounded window `W`."""
    if len(stream) % group_count != 0:
        raise ValueError("stream length must be divisible by group_count")
    if window_size < group_count or window_size % group_count != 0:
        raise ValueError("window_size must be a positive multiple of group_count")
    num_waves = len(stream) // group_count
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}
    t_target = sum(p_map[bid] * bucket_step_ms[bid] for bid in bucket_ids)

    waves: list[list[StreamSample]] = []
    max_delay = 0

    if policy == "native_fifo":
        for w_idx in range(num_waves):
            waves.append(list(stream[w_idx * group_count : (w_idx + 1) * group_count]))
    elif policy in ("chunked_token_sort", "chunked_cost_sort"):
        # Faithful portable adaptations of LongAlign [28] (length/token sort) and WLB-LLM [37] (cost sort).
        for chunk_start in range(0, len(stream), window_size):
            chunk = list(stream[chunk_start : chunk_start + window_size])
            if policy == "chunked_token_sort":
                chunk.sort(key=lambda item: (-item.token_count, item.sample_id))
            else:
                chunk.sort(key=lambda item: (-bucket_step_ms[item.bucket_id], item.sample_id))
            for off in range(0, len(chunk), group_count):
                wave = chunk[off : off + group_count]
                step_idx = len(waves)
                for item in wave:
                    delay = max(0, step_idx - (item.sample_id // group_count))
                    if delay > max_delay:
                        max_delay = delay
                waves.append(wave)
    elif policy in ("whole_wave_max_deficit", "shape_balancer_stream"):
        buf: list[StreamSample] = []
        ptr = 0
        cum: Counter[str] = Counter()
        for step in range(1, num_waves + 1):
            while len(buf) < window_size and ptr < len(stream):
                buf.append(stream[ptr])
                ptr += 1
            tot = group_count * step
            by_bucket: dict[str, list[StreamSample]] = defaultdict(list)
            for item in buf:
                by_bucket[item.bucket_id].append(item)

            if policy == "whole_wave_max_deficit":
                avail_full = [bid for bid in bucket_ids if len(by_bucket[bid]) >= group_count]
                chosen: list[StreamSample] | None = None
                if avail_full:
                    b_star = max(avail_full, key=lambda bid: (tot * p_map[bid] - cum[bid], -bucket_ids.index(bid)))
                    cand = Counter(cum)
                    cand[b_star] += group_count
                    if all(abs(cand[bid] - tot * p_map[bid]) <= min(tolerance * tot, float(group_count)) + 1e-12 for bid in bucket_ids):
                        chosen = by_bucket[b_star][:group_count]
                if chosen is None:
                    chosen = []
                    tmp_by_b = {bid: list(items) for bid, items in by_bucket.items()}
                    tmp_cum = Counter(cum)
                    for _ in range(group_count):
                        av = [bid for bid in bucket_ids if tmp_by_b.get(bid)]
                        bi = max(av, key=lambda bid: (tot * p_map[bid] - tmp_cum[bid], -bucket_ids.index(bid)))
                        chosen.append(tmp_by_b[bi].pop(0))
                        tmp_cum[bi] += 1
            else:
                avail_cnt = {bid: len(by_bucket[bid]) for bid in bucket_ids if by_bucket[bid]}
                av = list(avail_cnt.keys())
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
                        inv_t = 1.0 / max(t_target, 1.0)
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
                chosen = []
                for bid in best_b_seq:
                    chosen.append(by_bucket[bid].pop(0))

            chosen_ids = {item.sample_id for item in chosen}
            buf = [item for item in buf if item.sample_id not in chosen_ids]
            for item in chosen:
                cum[item.bucket_id] += 1
                delay = max(0, (step - 1) - (item.sample_id // group_count))
                if delay > max_delay:
                    max_delay = delay
            waves.append(chosen)
        if buf:
            raise AssertionError("fixed arrival stream did not drain completely")
    else:
        raise ValueError(f"unsupported stream policy: {policy!r}")

    # Verify exact 1-to-1 sample ID coverage (zero drops, zero duplicates)
    seen_ids = [item.sample_id for wave in waves for item in wave]
    if len(seen_ids) != len(stream) or len(set(seen_ids)) != len(stream):
        raise AssertionError(f"policy {policy} violated exact fixed-ID coverage")

    return evaluate_wave_sequence(
        [[item.bucket_id for item in wave] for wave in waves],
        buckets=buckets,
        bucket_step_ms=bucket_step_ms,
        policy=policy,
        mode="fixed_stream",
        window_size=window_size,
        seed=seed,
        warmup_waves=warmup_waves,
        tolerance=tolerance,
        max_sample_delay_waves=max_delay,
    )


def evaluate_wave_sequence(
    waves: Sequence[Sequence[str]],
    *,
    buckets: Sequence[BucketSpec],
    bucket_step_ms: Mapping[str, float],
    policy: str,
    mode: str,
    window_size: int,
    seed: int,
    warmup_waves: int = 200,
    tolerance: float = 0.04,
    max_sample_delay_waves: int = 0,
) -> PolicyEvaluation:
    """Compute unified throughput, tail, idle, drift, and KL metrics for any wave sequence."""
    bucket_ids = [b.bucket_id for b in buckets]
    p_map = {b.bucket_id: b.target_probability for b in buckets}
    group_count = len(waves[0]) if waves else 8
    cum: Counter[str] = Counter()
    meas_cnt: Counter[str] = Counter()
    meas_mk: list[float] = []
    meas_idle: list[float] = []
    mixed_meas = 0
    viol_total = 0
    peak_mid_drift = 0.0

    for idx, wave in enumerate(waves, start=1):
        cum.update(wave)
        tot = idx * group_count
        cur_drift = max(abs(cum[bid] / tot - p_map[bid]) for bid in bucket_ids)
        if cur_drift > tolerance + 1e-12:
            viol_total += 1
        if idx >= 23 and cur_drift > peak_mid_drift:
            peak_mid_drift = cur_drift
        if idx > warmup_waves:
            meas_cnt.update(wave)
            ts = [bucket_step_ms[bid] for bid in wave]
            mk = max(ts)
            meas_mk.append(mk)
            meas_idle.append(mean(mk - t_i for t_i in ts))
            if len(set(wave)) > 1:
                mixed_meas += 1

    meas_total = sum(meas_cnt.values())
    meas_sorted = sorted(meas_mk)
    p95 = _linear_percentile(meas_sorted, 0.95)
    p99 = _linear_percentile(meas_sorted, 0.99)
    mean_mk = mean(meas_mk)
    thpt = group_count * 3_600_000.0 / mean_mk
    kl = sum(
        (meas_cnt[bid] / meas_total) * math.log((meas_cnt[bid] / meas_total) / p_map[bid])
        for bid in bucket_ids
        if meas_cnt[bid] > 0
    )
    md_win = max(abs(meas_cnt[bid] / meas_total - p_map[bid]) for bid in bucket_ids)
    total_samples = len(waves) * group_count
    md_cum = max(abs(cum[bid] / total_samples - p_map[bid]) for bid in bucket_ids)
    return PolicyEvaluation(
        policy=policy,
        mode=mode,
        window_size=window_size,
        seed=seed,
        total_waves=len(waves),
        measured_waves=len(meas_mk),
        completed_samples=total_samples,
        unfinished_backlog=0,
        throughput_img_per_h=thpt,
        mean_makespan_ms=mean_mk,
        p95_makespan_ms=p95,
        p99_makespan_ms=p99,
        mean_idle_ms=mean(meas_idle),
        mixed_waves_measured=mixed_meas,
        violating_waves_total=viol_total,
        peak_mid_drift_after_w22=peak_mid_drift,
        final_cum_max_drift=md_cum,
        measured_window_max_drift=md_win,
        measured_window_kl=kl,
        max_sample_delay_waves=max_sample_delay_waves,
    )


def run_unequal_batch_counterexample(
    *,
    num_waves: int = 500,
    tolerance: float = 0.04,
) -> dict[str, dict[str, float | int]]:
    """Constructive 1.1a counterexample isolating sample-count vs slot-count distribution guards.

    Two groups execute unequal local batches (n_0=1, n_1=3) with constant global batch B=4 and
    exact 1/4 per-sample gradient weight over two buckets A (light, p_A=0.50) and B (heavy,
    p_B=0.50). Only the guard's accounting unit changes between `slot_count` and `sample_count`.
    """
    t_cost = {("A", 1): 100.0, ("B", 1): 300.0, ("A", 3): 280.0, ("B", 3): 850.0}
    p_tgt = {"A": 0.5, "B": 0.5}
    results: dict[str, dict[str, float | int]] = {}

    for unit in ("slot_count", "sample_count"):
        cum_samples = {"A": 0, "B": 0}
        cum_slots = {"A": 0, "B": 0}
        total_ms = 0.0
        max_sample_drift_after_10 = 0.0
        starv_gap = {"A": 0, "B": 0}
        cur_gap = {"A": 0, "B": 0}

        for step in range(1, num_waves + 1):
            cands = []
            for b0 in ("A", "B"):
                for b1 in ("A", "B"):
                    mk = max(t_cost[(b0, 1)], t_cost[(b1, 3)])
                    if unit == "slot_count":
                        s_new = {k: cum_slots[k] + (1 if b0 == k else 0) + (1 if b1 == k else 0) for k in ("A", "B")}
                        tot_u = 2 * step
                    else:
                        s_new = {k: cum_samples[k] + (1 if b0 == k else 0) + (3 if b1 == k else 0) for k in ("A", "B")}
                        tot_u = 4 * step
                    drift_u = max(abs(s_new[k] / tot_u - p_tgt[k]) for k in ("A", "B"))
                    feas = drift_u <= tolerance + 1e-12
                    cands.append((0 if feas else 1, drift_u if not feas else 0.0, mk, b0, b1))
            _, _, mk, b0, b1 = min(cands)
            total_ms += mk
            cum_slots[b0] += 1
            cum_slots[b1] += 1
            cum_samples[b0] += 1
            cum_samples[b1] += 3
            for k in ("A", "B"):
                if b0 == k or b1 == k:
                    cur_gap[k] = 0
                else:
                    cur_gap[k] += 1
                    starv_gap[k] = max(starv_gap[k], cur_gap[k])
            if step >= 10:
                sd = max(abs(cum_samples[k] / (4 * step) - p_tgt[k]) for k in ("A", "B"))
                if sd > max_sample_drift_after_10:
                    max_sample_drift_after_10 = sd

        tot_samples = 4 * num_waves
        tot_slots = 2 * num_waves
        results[unit] = {
            "num_waves": num_waves,
            "effective_batch_B": 4,
            "group_local_batches": [1, 3],
            "final_sample_share_A": round(cum_samples["A"] / tot_samples, 6),
            "final_sample_share_B": round(cum_samples["B"] / tot_samples, 6),
            "final_slot_share_A": round(cum_slots["A"] / tot_slots, 6),
            "final_slot_share_B": round(cum_slots["B"] / tot_slots, 6),
            "max_sample_drift_after_w10": round(max_sample_drift_after_10, 6),
            "final_sample_drift": round(abs(cum_samples["B"] / tot_samples - 0.5), 6),
            "max_starvation_gap_B_waves": starv_gap["B"],
            "throughput_samples_per_s": round(tot_samples / (total_ms / 1000.0), 4),
        }
    return results


def _linear_percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    h = q * (len(sorted_vals) - 1)
    lo = int(h)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])

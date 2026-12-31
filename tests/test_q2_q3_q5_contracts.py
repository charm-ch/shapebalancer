"""Automated CPU contract tests for Q2 (exact two-sided guard with inventory),
Q3 (anchor slot/sample scale invariance), and Q5 (video per-pack budget rejection & 1/16 parity).
"""

from __future__ import annotations

import math
import random

import pytest

from shape_balancer.e3_online_planner import OnlineE3Planner, PlanningWeights
from shape_balancer.e3_pack_plan import PackSample


def _exact_wave_feasible(bucket_ids, p_map, cum, avail, tot, rem_slots, tol):
    L, U = {}, {}
    for b in bucket_ids:
        lo = math.ceil(tot * (p_map[b] - tol) - 1e-12)
        hi = math.floor(tot * (p_map[b] + tol) + 1e-12)
        L[b] = max(0, lo - cum[b])
        U[b] = min(avail[b], hi - cum[b])
        if L[b] > U[b]:
            return False, L, U
    return (sum(L.values()) <= rem_slots <= sum(U.values())), L, U


def _exhaustive_wave_feasible(bucket_ids, p_map, cum, avail, tot, rem_slots, tol):
    k = len(bucket_ids)

    def dfs(idx, left, cur):
        if idx == k:
            if left != 0:
                return False
            return all(abs((cum[b] + cur[b]) / tot - p_map[b]) <= tol + 1e-12 for b in bucket_ids)
        b = bucket_ids[idx]
        max_take = min(left, avail[b])
        for take in range(max_take + 1):
            cur[b] = take
            if dfs(idx + 1, left - take, cur):
                return True
        cur[b] = 0
        return False

    return dfs(0, rem_slots, {b: 0 for b in bucket_ids})


def test_exact_wave_guard_matches_exhaustive_search():
    """Verify Eq. (exact-guard) matches brute-force search across 500 random states with inventory."""
    rng = random.Random(2026)
    bucket_ids = ["b0", "b1", "b2", "b3"]
    p_map = {"b0": 0.55, "b1": 0.25, "b2": 0.15, "b3": 0.05}
    tol = 0.08
    mismatches = 0
    for _ in range(500):
        prev_tot = rng.choice([0, 4, 8, 12, 16, 24])
        rem_slots = rng.choice([1, 2, 3, 4, 5, 6])
        tot = prev_tot + rem_slots
        cum = {b: 0 for b in bucket_ids}
        for _ in range(prev_tot):
            cum[rng.choices(bucket_ids, weights=[p_map[b] for b in bucket_ids])[0]] += 1
        avail = {b: rng.randint(0, rem_slots) for b in bucket_ids}
        if sum(avail.values()) < rem_slots:
            avail["b0"] += rem_slots - sum(avail.values())
        f_exact, _, _ = _exact_wave_feasible(bucket_ids, p_map, cum, avail, tot, rem_slots, tol)
        f_brute = _exhaustive_wave_feasible(bucket_ids, p_map, cum, avail, tot, rem_slots, tol)
        if f_exact != f_brute:
            mismatches += 1
    assert mismatches == 0


def test_anchor_slot_vs_sample_multiply_by_n_invariance():
    """Verify multiplying alpha_anc by n in sample units preserves slot-unit anchor ordering."""
    alpha_slot = 0.05
    d_a, d_b = 0.52, 0.50
    r_a, r_b = 2.0, 1.0
    for n in (1, 2, 4, 8):
        s_a_slot = -d_a + alpha_slot * r_a
        s_b_slot = -d_b + alpha_slot * r_b
        s_a_samp = -(n * d_a) + (n * alpha_slot) * r_a
        s_b_samp = -(n * d_b) + (n * alpha_slot) * r_b
        assert math.isclose(s_a_samp, n * s_a_slot, abs_tol=1e-12)
        assert math.isclose(s_b_samp, n * s_b_slot, abs_tol=1e-12)
        assert (s_a_slot < s_b_slot) == (s_a_samp < s_b_samp)
        assert s_b_slot < s_a_slot


def test_video_multipack_and_empty_rank_exact_1_over_16_parity():
    """Verify 2 packs on one rank (40k group tokens > 30,240 per-pack cap) + empty rank yield exact 1/16 parity."""
    world_size = 8
    total_clips = 16
    per_pack_budget = 30240
    rank_packs = [
        [[(0, 10000), (1, 10000)], [(2, 10000), (3, 10000)]],  # 2 packs, 40k group total
        [[(4, 15000), (5, 15000)]],
        [[(6, 12000), (7, 12000)]],
        [[(8, 12000), (9, 12000)]],
        [[(10, 12000), (11, 12000)]],
        [[(12, 12000), (13, 12000)]],
        [[(14, 12000), (15, 12000)]],
        [],
    ]
    assert max(sum(tok for _, tok in p) for rp in rank_packs for p in rp) <= per_pack_budget
    assert max(sum(tok for p in rp for _, tok in p) for rp in rank_packs) == 40000 > per_pack_budget

    rank_grads = []
    for rp in rank_packs:
        g_acc = 0.0
        for pack in rp:
            k_p = len(pack)
            pack_mean = sum((cid + 1.0) for cid, _ in pack) / k_p
            g_acc += pack_mean * (world_size * k_p / total_clips)
        rank_grads.append(g_acc)
    reduced = sum(rank_grads) / world_size
    exact_ref = sum(i + 1.0 for i in range(total_clips)) / total_clips
    assert math.isclose(reduced, exact_ref, abs_tol=1e-12)


def test_video_oversized_single_clip_rejected():
    """Verify a single clip exceeding the per-pack token budget raises ValueError."""
    planner = OnlineE3Planner(
        system="V7_PACK",
        world_size=8,
        token_budget=30240,
        lookahead_horizon=4,
        predict_cost=lambda s: float(s.predicted_cost),
        weights=PlanningWeights(),
    )
    oversized = PackSample(
        sample_id="oversized_0",
        token_count=35000,
        frames=102,
        height=512,
        width=512,
        predicted_cost=1000.0,
    )
    with pytest.raises(ValueError, match="exceeds token budget"):
        planner._assign_and_pack_balanced([oversized], weights=planner.weights)

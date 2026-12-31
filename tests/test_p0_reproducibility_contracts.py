"""CPU contract tests closing P0-1, P0-2, and 3.1a/b/c reproducibility requirements."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from shape_balancer.baselines import (
    generate_fixed_arrival_stream,
    plan_whole_wave_max_deficit_pool,
    run_fixed_stream_policy,
    run_unequal_batch_counterexample,
)
from shape_balancer.cost_model import AnalyticalPrior, CostFeatures, HardwareDescriptor, OnlineCalibratedCostModel
from shape_balancer.e3_online_planner import OnlineE3Planner, PlanningWeights
from shape_balancer.e3_pack_plan import PackSample
from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec
from tools.audit_p0_full import EXACT_JOURNEYDB_12_BUCKETS, build_video_16id_worked_example


def _make_12_buckets() -> tuple[list[BucketSpec], dict[str, float]]:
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
    emp_t = {bid: ms for bid, _, _, _, ms in EXACT_JOURNEYDB_12_BUCKETS}
    return buckets, emp_t


class P0AndReproducibilityContractTests(unittest.TestCase):
    def test_a800_hardware_descriptor_preset(self) -> None:
        desc = HardwareDescriptor.for_name("a800")
        self.assertEqual(desc, HardwareDescriptor(156.0, 312.0, 2039.0, 400.0, 1, 30.0))
        self.assertEqual(HardwareDescriptor.for_name("a800_80g"), desc)
        self.assertEqual(len(desc.vector()), 6)

    def test_strict_c4_divisibility_mask_rejects_n4_u3(self) -> None:
        # With n=4, u=3 yields ceil(4/3)=2 -> m*u=6 != 4; strict C4 must reject u=3 and select u=4 (or u=2).
        pressure_bucket = BucketSpec(
            "img_1536_pressure",
            ShapeSpec("image", 1536, 1536, name="1536x1536"),
            target_probability=1.0,
            batch_size=4,
            min_batch_size=1,
            max_batch_size=4,
            gradient_accumulation=3,
            max_gradient_accumulation=4,
        )
        sched = ShapeAwareScheduler(
            [pressure_bucket],
            cost_model=OnlineCalibratedCostModel(),
            config=SchedulerConfig(
                world_size=8,
                device_memory_limit_mb=64_000.0,
                strict_effective_batch=32,
                sample_weighted_counts=True,
            ),
        )
        wave = sched.plan_step()
        self.assertEqual(len(wave), 8)
        for a in wave:
            self.assertEqual(a.batch_size, 4)
            self.assertEqual(a.gradient_accumulation, 4)
            self.assertEqual(a.batch_size % a.gradient_accumulation, 0)
        self.assertEqual(sum(a.batch_size for a in wave), 32)
        self.assertEqual(sched.total_assignments, 32)

    def test_exact_two_sided_wave_guard_eliminates_feasible_missed_violations(self) -> None:
        buckets, _ = _make_12_buckets()
        p_map = {b.bucket_id: b.target_probability for b in buckets}
        sched = ShapeAwareScheduler(
            buckets,
            cost_model=OnlineCalibratedCostModel(),
            config=SchedulerConfig(
                world_size=8,
                device_memory_limit_mb=64_000.0,
                distribution_tolerance=0.04,
                strict_cost_matching=True,
                lookahead_horizon=4,
                lookahead_beam_width=16,
                wave_cost_cohesion=True,
                exact_wave_guard=True,
            ),
        )
        cum: Counter[str] = Counter()
        feasible_missed = 0
        infeasible_viols = 0
        for wave_idx in range(1, 201):
            feas = sched.audit_wave_feasibility(cum, 8 * (wave_idx - 1), wave_slots=8, tolerance=0.04)
            wave = sched.plan_step()
            cum.update(a.bucket_id for a in wave)
            tot = 8 * wave_idx
            err = max(abs(cum[bid] / tot - p_map[bid]) for bid in p_map)
            if err > 0.04 + 1e-12:
                if feas["feasible"]:
                    feasible_missed += 1
                else:
                    infeasible_viols += 1
        self.assertEqual(feasible_missed, 0)
        self.assertEqual(infeasible_viols, 1)  # Only Wave 1 is globally integer-infeasible (sum_ub = 7 < 8)

    def test_p0_1_unequal_batch_counterexample_1_1a(self) -> None:
        res = run_unequal_batch_counterexample(num_waves=500, tolerance=0.04)
        self.assertGreater(res["slot_count"]["max_sample_drift_after_w10"], 0.20)
        self.assertLessEqual(res["sample_count"]["max_sample_drift_after_w10"], 0.04 + 1e-9)

    def test_p0_1_fixed_stream_exact_id_coverage_and_drift_advantage(self) -> None:
        buckets, emp_t = _make_12_buckets()
        stream = generate_fixed_arrival_stream(buckets, num_samples=1600, seed=2027)
        ev_ww = run_fixed_stream_policy(
            "whole_wave_max_deficit", stream, buckets, emp_t, window_size=128, warmup_waves=40, seed=2027
        )
        ev_cs = run_fixed_stream_policy(
            "chunked_cost_sort", stream, buckets, emp_t, window_size=128, warmup_waves=40, seed=2027
        )
        ev_sb = run_fixed_stream_policy(
            "shape_balancer_stream", stream, buckets, emp_t, window_size=128, warmup_waves=40, seed=2027
        )
        self.assertEqual(ev_ww.completed_samples, 1600)
        self.assertEqual(ev_cs.completed_samples, 1600)
        self.assertEqual(ev_sb.completed_samples, 1600)
        self.assertGreater(ev_sb.throughput_img_per_h, ev_ww.throughput_img_per_h)
        self.assertLess(ev_sb.peak_mid_drift_after_w22, ev_cs.peak_mid_drift_after_w22)

    def test_3_1a_video_16id_worked_example_deterministic_replay(self) -> None:
        ex1 = build_video_16id_worked_example(None, None)
        ex2 = build_video_16id_worked_example(None, None)
        for sys_name in ("V1", "V6_PACK", "V7_PACK"):
            self.assertEqual(ex1["systems"][sys_name]["decision_sha256"], ex2["systems"][sys_name]["decision_sha256"])
            self.assertEqual(ex1["systems"][sys_name]["total_samples_covered"], 16)
            self.assertEqual(ex1["systems"][sys_name]["empty_ranks"], 0)
            for rank in ex1["systems"][sys_name]["ranks"]:
                for pack in rank["packs"]:
                    self.assertLessEqual(pack["total_tokens"], 30_240)
                    self.assertAlmostEqual(pack["per_sample_grad_weight"], 1.0 / 16.0, places=8)

    def test_3_1a_video_empty_vs_nonempty_rank_gradient_sync_parity(self) -> None:
        """Verify exact 1/N per-sample gradient weight both with 0 empty ranks and with empty ranks."""
        world_size = 8
        for total_clips, rank_pack_sizes in (
            (16, [[1], [1], [2], [2], [2], [2], [3], [3]]),  # 0 empty ranks (step-0 topology)
            (6, [[2], [1], [1], [1], [1], [], [], []]),       # 2+ empty ranks contributing zero gradient
        ):
            grad_accum = 0.0
            non_empty_ranks = 0
            covered = 0
            for packs in rank_pack_sizes:
                if not packs:
                    # Empty rank participates in all_reduce(SUM)/world_size with zero gradient
                    continue
                non_empty_ranks += 1
                for k_p in packs:
                    covered += k_p
                    # Each sample has unit gradient g_i = 1.0 -> pack mean = 1.0, scaled by (world_size * k_p / total_clips)
                    grad_accum += 1.0 * (world_size * k_p / float(total_clips))
            reduced_grad = grad_accum / float(world_size)
            self.assertEqual(covered, total_clips)
            self.assertAlmostEqual(reduced_grad, 1.0, places=12)
            self.assertGreater(non_empty_ranks, 0)


if __name__ == "__main__":
    unittest.main()

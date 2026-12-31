import unittest

from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.cost_model import CostFeatures, OnlineCalibratedCostModel, ProfileRecord
from shape_balancer.distribution import distribution_guarantee
from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec
from shape_balancer.workloads import long_tail_workload


class SchedulerControllerTest(unittest.TestCase):
    def test_scheduler_returns_one_assignment_per_group_under_memory_limit(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            cost_model=OnlineCalibratedCostModel(),
            config=SchedulerConfig(world_size=4, device_memory_limit_mb=24_000),
        )

        for _ in range(20):
            assignments = scheduler.plan_step()
            self.assertEqual(len(assignments), 4)
            for assignment in assignments:
                self.assertLessEqual(assignment.predicted_peak_memory_mb, 24_000)

        drift = scheduler.distribution_drift()
        self.assertLess(max(abs(value) for value in drift.values()), 0.35)

    def test_sp_group_receives_identical_assignment(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            config=SchedulerConfig(world_size=8, ranks_per_group=2),
        )
        assignments = scheduler.plan_step()

        self.assertEqual(len(assignments), 4)
        self.assertEqual(assignments[0].rank_ids, (0, 1))
        self.assertEqual(assignments[-1].rank_ids, (6, 7))

    def test_scheduler_keeps_bucket_distribution_within_tolerance(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            config=SchedulerConfig(world_size=8, distribution_tolerance=0.04),
        )

        for _ in range(100):
            scheduler.plan_step()

        drift = scheduler.distribution_drift()
        self.assertLessEqual(max(abs(value) for value in drift.values()), 0.05)
        self.assertTrue(all(scheduler.bucket_counts[bucket.bucket_id] > 0 for bucket in scheduler.buckets))

    def test_lookahead_horizon_does_not_mutate_state_until_committed(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            config=SchedulerConfig(world_size=4, lookahead_horizon=3),
        )

        horizon = scheduler.plan_horizon(3)

        self.assertEqual(scheduler.step, 0)
        self.assertEqual(scheduler.total_assignments, 0)
        self.assertEqual(len(horizon), 3)
        self.assertTrue(all(len(row) == 4 for row in horizon))
        assignments = scheduler.plan_step()
        self.assertEqual(scheduler.step, 1)
        self.assertEqual(len(assignments), 4)

    def test_distribution_guarantee_reports_kl_bound(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            config=SchedulerConfig(world_size=8, distribution_tolerance=0.04),
        )
        for _ in range(200):
            scheduler.plan_step()

        guarantee = distribution_guarantee(
            scheduler.bucket_counts,
            scheduler.total_assignments,
            scheduler.buckets,
        )

        self.assertGreaterEqual(guarantee.finite_time_bound, guarantee.kl_divergence)
        self.assertLess(guarantee.max_absolute_drift, 0.05)

    def test_scheduler_prefers_lower_step_max_when_distribution_allows(self):
        scheduler = ShapeAwareScheduler(
            long_tail_workload(),
            config=SchedulerConfig(world_size=4, distribution_tolerance=1.0),
        )
        assignments = scheduler.plan_step()
        self.assertEqual(len(assignments), 4)
        self.assertLessEqual(max(assignment.predicted_step_time_ms for assignment in assignments), 40_000)

    def test_controller_reduces_batch_for_high_tail_bucket(self):
        bucket = BucketSpec(
            "heavy",
            ShapeSpec("image", 1024, 1024),
            target_probability=1.0,
            batch_size=3,
            max_batch_size=4,
        )
        controller = AdaptiveController(ControllerConfig(update_interval=4, use_mpc=False))
        features = CostFeatures(bucket.shape, batch_size=bucket.batch_size)
        light_features = CostFeatures(ShapeSpec("image", 512, 512), batch_size=8)

        for step in range(4):
            controller.observe(
                ProfileRecord(
                    step=step,
                    bucket_id=bucket.bucket_id,
                    group_id=0,
                    features=features,
                    observed_step_time_ms=260.0,
                    observed_peak_memory_mb=20_000.0,
                )
            )
            controller.observe(
                ProfileRecord(
                    step=step,
                    bucket_id="light",
                    group_id=1,
                    features=light_features,
                    observed_step_time_ms=100.0,
                    observed_peak_memory_mb=12_000.0,
                )
            )

        decision = controller.update(step=4, buckets=[bucket], device_memory_limit_mb=24_000)
        self.assertTrue(decision.tunings)
        self.assertEqual(decision.tunings[0].new_batch_size, 2)

    def test_mpc_controller_reduces_batch_for_memory_pressure(self):
        bucket = BucketSpec(
            "heavy",
            ShapeSpec("video", 512, 768, frames=32),
            target_probability=1.0,
            batch_size=2,
            min_batch_size=1,
            max_batch_size=3,
            parallel_mode="sp",
            sp_shards=2,
        )
        controller = AdaptiveController(ControllerConfig(update_interval=4, use_mpc=True))
        features = CostFeatures(bucket.shape, batch_size=bucket.batch_size, parallel_mode="sp", sp_shards=2)

        for step in range(4):
            controller.observe(
                ProfileRecord(
                    step=step,
                    bucket_id=bucket.bucket_id,
                    group_id=0,
                    features=features,
                    observed_step_time_ms=900.0,
                    observed_peak_memory_mb=30_000.0,
                )
            )

        decision = controller.update(step=4, buckets=[bucket], device_memory_limit_mb=20_000)

        self.assertTrue(decision.tunings)
        self.assertLessEqual(decision.tunings[0].new_batch_size, bucket.batch_size)

    def test_controller_can_disable_batch_growth(self):
        bucket = BucketSpec(
            "fast",
            ShapeSpec("image", 512, 512),
            target_probability=1.0,
            batch_size=2,
            max_batch_size=4,
        )
        controller = AdaptiveController(
            ControllerConfig(update_interval=4, allow_batch_growth=False, use_mpc=False)
        )
        features = CostFeatures(bucket.shape, batch_size=bucket.batch_size)

        for step in range(4):
            controller.observe(
                ProfileRecord(
                    step=step,
                    bucket_id=bucket.bucket_id,
                    group_id=0,
                    features=features,
                    observed_step_time_ms=40.0,
                    observed_peak_memory_mb=8_000.0,
                )
            )

        decision = controller.update(step=4, buckets=[bucket], device_memory_limit_mb=24_000)
        self.assertFalse(any(tuning.new_batch_size > tuning.old_batch_size for tuning in decision.tunings))


    def test_tail_window_preserves_distribution_and_clusters_heavy_bucket(self):
        from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
        from shape_balancer.shapes import ShapeSpec

        buckets = [
            BucketSpec("light", ShapeSpec("image", 512, 512), 0.8, 1),
            BucketSpec("heavy", ShapeSpec("image", 1536, 1536), 0.2, 1),
        ]
        scheduler = ShapeAwareScheduler(
            buckets,
            config=SchedulerConfig(world_size=4, tail_window_steps=25, tail_heavy_bucket_count=1),
        )

        waves = [scheduler.plan_step() for _ in range(25)]

        self.assertEqual(len(waves), 25)
        self.assertTrue(all(len(wave) == 4 for wave in waves))
        heavy_slots = sum(
            assignment.bucket_id == "heavy"
            for wave in waves
            for assignment in wave
        )
        self.assertEqual(heavy_slots, 20)
        first_wave_heavy = sum(assignment.bucket_id == "heavy" for assignment in waves[0])
        self.assertGreaterEqual(first_wave_heavy, 3)
        final_counts = dict(scheduler.bucket_counts)
        self.assertEqual(final_counts["light"], 80)
        self.assertEqual(final_counts["heavy"], 20)
        self.assertEqual(scheduler.total_assignments, 100)


    def test_controller_apply_preserves_execution_cap(self):
        from shape_balancer.controller import AdaptiveController, ControllerConfig, ControllerDecision
        from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
        from shape_balancer.shapes import ShapeSpec

        scheduler = ShapeAwareScheduler(
            [BucketSpec("image", ShapeSpec("image", 512, 512), 1.0, 1)],
            config=SchedulerConfig(world_size=1, execution_max_image_size=1536),
        )
        controller = AdaptiveController(ControllerConfig(update_interval=1))

        controller.apply(
            scheduler,
            ControllerDecision(
                step=1,
                global_mean_step_time_ms=10.0,
                global_p95_step_time_ms=10.0,
                strict_cost_matching=False,
                tunings=(),
            ),
        )

        self.assertEqual(scheduler.config.execution_max_image_size, 1536)


    def test_tail_window_defers_partial_heavy_wave_across_windows(self):
        import math
        from shape_balancer.scheduler import BucketSpec, SchedulerConfig, ShapeAwareScheduler
        from shape_balancer.shapes import ShapeSpec

        buckets = [
            BucketSpec("light", ShapeSpec("image", 512, 512), 0.95, 1),
            BucketSpec("heavy", ShapeSpec("image", 1536, 1536), 0.05, 1),
        ]
        scheduler = ShapeAwareScheduler(
            buckets,
            config=SchedulerConfig(
                world_size=8,
                tail_window_steps=10,
                tail_heavy_bucket_count=1,
            ),
        )

        waves = [scheduler.plan_step() for _ in range(20)]
        heavy_total = sum(
            assignment.bucket_id == "heavy"
            for wave in waves
            for assignment in wave
        )
        heavy_steps = sum(
            any(assignment.bucket_id == "heavy" for assignment in wave)
            for wave in waves
        )

        self.assertEqual(heavy_total, 8)
        self.assertEqual(heavy_steps, math.ceil(heavy_total / 8))
        self.assertEqual(scheduler.total_assignments, 160)


if __name__ == "__main__":
    unittest.main()

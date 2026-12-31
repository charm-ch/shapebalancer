import unittest

from shape_balancer.e3_pack_plan import PackSample, plan_pack, plan_signature, same_spatial_grid


SAMPLES = [
    PackSample("anchor", 50, 16, 24, 42, 10.0),
    PackSample("large", 70, 51, 24, 42, 40.0),
    PackSample("same", 50, 16, 24, 42, 10.5),
    PackSample("small", 30, 1, 24, 42, 3.0),
]


class E3PackPlanTest(unittest.TestCase):
    def test_cost_aware_plan_is_deterministic_and_budgeted(self):
        plan1 = plan_pack(SAMPLES, token_budget=100, window=4, mode="cost_aware")
        plan2 = plan_pack(SAMPLES, token_budget=100, window=4, mode="cost_aware")

        self.assertEqual(plan_signature(plan1), plan_signature(plan2))
        self.assertLessEqual(plan1.total_tokens, 100)
        self.assertGreater(len(plan1.samples), 1)

    def test_naive_and_cost_aware_can_choose_different_membership(self):
        naive = plan_pack(SAMPLES, token_budget=100, window=4, mode="naive")
        aware = plan_pack(SAMPLES, token_budget=100, window=4, mode="cost_aware")

        self.assertNotEqual(plan_signature(naive), plan_signature(aware))
        self.assertEqual(plan_signature(naive), "large|small")
        self.assertEqual(plan_signature(aware), "anchor|same")

    def test_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "token_budget"):
            plan_pack(SAMPLES, token_budget=0, window=4, mode="naive")
        with self.assertRaisesRegex(ValueError, "window"):
            plan_pack(SAMPLES, token_budget=100, window=0, mode="naive")
        with self.assertRaisesRegex(ValueError, "mode"):
            plan_pack(SAMPLES, token_budget=100, window=4, mode="unknown")

    def test_rejects_invalid_or_oversized_samples(self):
        with self.assertRaisesRegex(ValueError, "token_count"):
            plan_pack([PackSample("bad", 0, 1, 1, 1, 1.0)], token_budget=100, window=1, mode="naive")
        with self.assertRaisesRegex(ValueError, "geometry"):
            plan_pack([PackSample("bad", 1, 0, 1, 1, 1.0)], token_budget=100, window=1, mode="naive")
        with self.assertRaisesRegex(ValueError, "exceeds token_budget"):
            plan_pack([PackSample("large", 101, 1, 1, 1, 1.0)], token_budget=100, window=1, mode="naive")

    def test_same_spatial_grid_keeps_only_anchor_height_and_width(self):
        candidates = [
            PackSample("anchor", 50, 16, 256, 256, 10.0),
            PackSample("same", 60, 51, 256, 256, 12.0),
            PackSample("different", 40, 1, 192, 336, 8.0),
        ]

        filtered = same_spatial_grid(candidates)

        self.assertEqual([sample.sample_id for sample in filtered], ["anchor", "same"])


if __name__ == "__main__":
    unittest.main()

import unittest

from shape_balancer.packing import pack_to_budget
from shape_balancer.scheduler import BucketSpec
from shape_balancer.shapes import ShapeSpec


class PackingTest(unittest.TestCase):
    def test_pack_to_budget_materializes_offsets_and_positions(self):
        buckets = [
            BucketSpec(
                "small",
                ShapeSpec("image", 256, 256),
                target_probability=0.5,
                batch_size=2,
            ),
            BucketSpec(
                "video",
                ShapeSpec("video", 128, 128, frames=2),
                target_probability=0.5,
                batch_size=1,
            ),
        ]

        batches = pack_to_budget(buckets, token_budget=4096)

        self.assertTrue(batches)
        first = batches[0]
        self.assertLessEqual(first.total_tokens, first.token_budget)
        self.assertEqual(first.token_offsets[0], 0)
        self.assertEqual(len(first.attention_block_id_vector()), first.total_tokens)
        self.assertEqual(len(first.position_ids()), first.total_tokens)
        for start, end in first.block_diagonal_ranges:
            self.assertLess(start, end)


if __name__ == "__main__":
    unittest.main()

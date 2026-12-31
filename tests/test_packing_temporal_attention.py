import unittest

import torch

from integrations.opensora.e3_packed_stdit import grouped_temporal_attention


class RecordingAttention:
    def __init__(self):
        self.shapes = []

    def __call__(self, value):
        self.shapes.append(tuple(value.shape))
        return value + 100


class GroupedTemporalAttentionTest(unittest.TestCase):
    def test_groups_equal_frame_lengths_and_restores_sample_token_order(self):
        attention = RecordingAttention()
        token_blocks = [
            torch.tensor([[0.0], [1.0]]),
            torch.tensor([[10.0], [11.0], [12.0], [13.0]]),
            torch.tensor([[20.0], [21.0], [22.0], [23.0]]),
        ]
        grids = [(1, 2, 1), (2, 2, 1), (2, 2, 1)]

        outputs = grouped_temporal_attention(attention, token_blocks, grids)

        self.assertEqual(attention.shapes, [(2, 1, 1), (2, 2, 1), (2, 2, 1)])
        for actual, expected in zip(outputs, token_blocks):
            torch.testing.assert_close(actual, expected + 100, rtol=0, atol=0)

    def test_rejects_mismatched_blocks_and_grids(self):
        with self.assertRaises(ValueError):
            grouped_temporal_attention(RecordingAttention(), [torch.zeros(1, 1)], [])


if __name__ == "__main__":
    unittest.main()

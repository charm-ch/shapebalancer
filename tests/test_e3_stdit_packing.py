import unittest

from shape_balancer.e3_stdit_packing import PackedLayout


class PackedLayoutTest(unittest.TestCase):
    def test_layout_builds_spatial_and_temporal_boundaries(self):
        layout = PackedLayout.from_grids([(1, 2, 3), (4, 2, 3)])

        self.assertEqual(layout.spatial_seqlens, (6, 6, 6, 6, 6))
        self.assertEqual(layout.temporal_seqlens, (1,) * 6 + (4,) * 6)
        self.assertEqual(layout.total_tokens, 30)
        self.assertEqual(layout.sample_token_counts, (6, 24))

    def test_split_round_trip_preserves_sample_tokens(self):
        layout = PackedLayout.from_grids([(1, 2, 3), (4, 2, 3)])
        packed = list(range(30))

        chunks = layout.split_samples(packed)

        self.assertEqual([len(chunk) for chunk in chunks], [6, 24])
        self.assertEqual(layout.concat_samples(chunks), packed)

    def test_token_to_sample_tracks_each_sample(self):
        layout = PackedLayout.from_grids([(1, 1, 2), (2, 1, 2)])

        self.assertEqual(layout.token_to_sample, (0, 0, 1, 1, 1, 1))
        self.assertEqual(layout.sample_offsets, (0, 2))


if __name__ == "__main__":
    unittest.main()

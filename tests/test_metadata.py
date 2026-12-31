import json
import tempfile
import unittest
from pathlib import Path

from shape_balancer.metadata import (
    MediaRecord,
    image_dimensions,
    load_metadata,
    records_to_buckets,
    scan_media,
    write_metadata,
)


PNG_2X3 = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x02\x00\x00\x00\x03"
    b"\x08\x02\x00\x00\x00"
    b"\x00\x00\x00\x00"
)


class MetadataTest(unittest.TestCase):
    def test_png_dimensions_and_scan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image = Path(tmpdir) / "sample.png"
            image.write_bytes(PNG_2X3)

            self.assertEqual(image_dimensions(image), (2, 3))
            records = scan_media([tmpdir])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].width, 2)
            self.assertEqual(records[0].height, 3)

    def test_jsonl_roundtrip_and_bucket_building(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "metadata.jsonl"
            records = [
                MediaRecord("/tmp/a.png", "image", height=512, width=512),
                MediaRecord("/tmp/b.png", "image", height=520, width=520),
                MediaRecord("/tmp/c.mp4", "video", height=384, width=640, frames=16),
            ]
            write_metadata(records, path)
            loaded = load_metadata(path)
            buckets, grouped = records_to_buckets(loaded, max_buckets=4)

            self.assertEqual(len(loaded), 3)
            self.assertGreaterEqual(len(buckets), 2)
            self.assertTrue(all(bucket.bucket_id in grouped for bucket in buckets))
            self.assertAlmostEqual(sum(bucket.target_probability for bucket in buckets), 1.0)

    def test_video_bucket_overrides_allow_e1_large_frame_buckets(self):
        records = [MediaRecord("/tmp/clip.mp4", "video", height=480, width=854, frames=129)]

        buckets, _grouped = records_to_buckets(records, max_video_frames=129, max_video_size=1024)

        self.assertEqual(buckets[0].shape.frames, 129)
        self.assertEqual(buckets[0].shape.height, 512)
        self.assertEqual(buckets[0].shape.width, 896)


if __name__ == "__main__":
    unittest.main()

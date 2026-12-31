import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from shape_balancer.benchmark import run_comparison
from shape_balancer.replay import load_replay_buckets, run_replay_comparison
from shape_balancer.workloads import long_tail_workload


class BenchmarkTest(unittest.TestCase):
    def test_synthetic_benchmark_runs_both_policies(self):
        results = run_comparison(long_tail_workload(), steps=12, world_size=4, seed=3)

        self.assertIn("random", results)
        self.assertIn("shape_balancer", results)
        self.assertGreater(results["shape_balancer"].summary.mean_step_time_ms, 0)
        self.assertGreater(results["shape_balancer"].summary.latent_tokens_per_second, 0)
        self.assertEqual(len(results["shape_balancer"].records), 12 * 4)

    def test_profile_replay_shows_shape_balancer_reduces_idle(self):
        with TemporaryDirectory() as tmpdir:
            profile = Path(tmpdir) / "profile.jsonl"
            profile.write_text(
                "\n".join(
                    [
                        _profile_row("small", 512, 512, 10_000, 4_000),
                        _profile_row("large", 1024, 1024, 40_000, 6_000),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            buckets = load_replay_buckets(profile, probabilities={"small": 0.5, "large": 0.5})
            results = run_replay_comparison(buckets, steps=20, world_size=4, seed=1, noise=0.0)

        self.assertLess(
            results["shape_balancer"].summary.mean_idle_time_ms,
            results["random"].summary.mean_idle_time_ms,
        )
        self.assertLess(
            max(abs(value) for value in results["shape_balancer"].summary.distribution_drift.values()),
            0.08,
        )


if __name__ == "__main__":
    unittest.main()


def _profile_row(bucket_id: str, height: int, width: int, step_ms: float, memory_mb: float) -> str:
    return (
        "{"
        f'"bucket_id":"{bucket_id}",'
        f'"observed_step_time_ms":{step_ms},'
        f'"observed_peak_memory_mb":{memory_mb},'
        '"metadata":{},'
        f'"shape":{{"type":"image","height":{height},"width":{width},"frames":1,"name":"{bucket_id}"}}'
        "}"
    )

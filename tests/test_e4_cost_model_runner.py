import json
import tempfile
import unittest
from pathlib import Path

from shape_balancer.cost_model import AnalyticalPrior, CostFeatures
from shape_balancer.shapes import ShapeSpec
from tools.run_e4_cost_model import (
    E4Dataset,
    E4GroupDataset,
    E4MetaCostModel,
    E4MetaRidgeCostModel,
    _aggregate_global_steps,
    _source_episodes,
    _split_rows,
    _split_rows_video_stratified,
    evaluate_variants,
    load_profile_jsonl,
    write_report,
)


def _profile_row(step: int, hardware: str, shape: ShapeSpec, scale: float) -> dict:
    features = CostFeatures(shape, batch_size=1)
    prediction = AnalyticalPrior().predict(features)
    backend = "npu" if hardware == "910b" else "cuda"
    return {
        "step": step,
        "bucket_id": f"{shape.shape_type}_{shape.height}_{shape.width}_{shape.frames}",
        "group_id": 0,
        "batch_size": 1,
        "parallel_mode": "dp",
        "sp_shards": 1,
        "dsp_enabled": False,
        "gradient_accumulation": 1,
        "metadata": {"backend": backend, "model_family": "pixart" if not shape.is_video else "opensora"},
        "shape": shape.compact_dict(),
        "observed_step_time_ms": prediction.step_time_ms * scale,
        "observed_peak_memory_mb": prediction.peak_memory_mb * (1.0 + (scale - 1.0) * 0.25),
        "observed_compute_time_ms": prediction.compute_time_ms * scale,
        "observed_communication_time_ms": prediction.communication_time_ms,
        "rank_idle_time_ms": 0.0,
        "all_reduce_wait_ms": 0.0,
    }


class E4CostModelRunnerTest(unittest.TestCase):
    def test_load_profile_jsonl_converts_rows_to_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.rank0.jsonl"
            path.write_text(
                json.dumps(_profile_row(0, "4090", ShapeSpec("image", 512, 512), 1.3)) + "\n",
                encoding="utf-8",
            )

            records = load_profile_jsonl(path, hardware="4090", domain="image", workload="balanced")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].hardware, "4090")
        self.assertEqual(records[0].record.features.shape.height, 512)
        self.assertGreater(records[0].record.observed_compute_time_ms, 0)

    def test_evaluate_variants_returns_complete_metric_rows(self):
        rows = []
        shapes = [
            ShapeSpec("image", 256, 256),
            ShapeSpec("image", 512, 512),
            ShapeSpec("image", 768, 768),
            ShapeSpec("video", 256, 320, frames=24),
            ShapeSpec("video", 384, 640, frames=72),
            ShapeSpec("video", 512, 896, frames=129),
        ]
        for hardware, scale in [("4090", 1.2), ("910b", 0.55)]:
            for workload in ["balanced", "long_tail"]:
                for repeat in range(4):
                    for shape in shapes:
                        rows.append(
                            E4Dataset.from_json_row(
                                _profile_row(repeat, hardware, shape, scale + repeat * 0.01),
                                hardware=hardware,
                                domain=shape.shape_type,
                                workload=workload,
                                source_path=Path("synthetic.jsonl"),
                            )
                        )

        results = evaluate_variants(rows, target_hardware="910b", few_shot=4, seed=7)
        variants = {row["variant"] for row in results["systems"]}

        self.assertTrue({"C1", "C2", "C3", "C4", "C5", "C6"}.issubset(variants))
        for row in results["systems"]:
            self.assertGreater(row["test_records"], 0)
            self.assertGreaterEqual(row["step_time_mape_pct"], 0)
            self.assertGreaterEqual(row["peak_mem_mape_pct"], 0)
            self.assertGreaterEqual(row["predict_latency_us"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            report = write_report(results, Path(tmp))
            self.assertTrue(report.exists())
            self.assertIn("E4 Cost Model", report.read_text(encoding="utf-8"))

    def test_split_keeps_all_ranks_from_a_global_step_together(self):
        rows = []
        for hardware in ["4090", "910b"]:
            for workload in ["balanced", "long_tail"]:
                for step in range(8):
                    for rank, size in enumerate([256, 512, 768, 256]):
                        row = _profile_row(step, hardware, ShapeSpec("image", size, size), 1.0)
                        row["group_id"] = rank
                        rows.append(
                            E4Dataset.from_json_row(
                                row,
                                hardware=hardware,
                                domain="image",
                                workload=workload,
                                source_path=Path(f"profile.rank{rank}.jsonl"),
                            )
                        )

        _, adapt, test = _split_rows(rows, target_hardware="910b", few_shot=16, seed=11)
        adapt_steps = {(row.domain, row.workload, row.record.step) for row in adapt}
        test_steps = {(row.domain, row.workload, row.record.step) for row in test}

        self.assertFalse(adapt_steps & test_steps)
        self.assertEqual(len(adapt), 16)
        self.assertTrue(all(sum(key == (r.domain, r.workload, r.record.step) for r in adapt) == 4 for key in adapt_steps))

    def test_video_stratified_split_preserves_step_compositions(self):
        rows = []
        compositions = [
            [24, 24, 24, 24, 24, 24, 24, 72],
            [24, 24, 24, 24, 72, 72, 72, 72],
        ]
        for hardware in ["4090", "910b"]:
            for workload in ["balanced", "long_tail"]:
                for step in range(20):
                    frames_by_rank = compositions[step % len(compositions)]
                    for rank, frames in enumerate(frames_by_rank):
                        shape = ShapeSpec("video", 256, 320 if frames == 24 else 384, frames=frames)
                        row = _profile_row(step, hardware, shape, 1.0)
                        row["group_id"] = rank
                        rows.append(
                            E4Dataset.from_json_row(
                                row,
                                hardware=hardware,
                                domain="video",
                                workload=workload,
                                source_path=Path(f"profile.rank{rank}.jsonl"),
                            )
                        )

        source, adapt, test = _split_rows_video_stratified(
            rows,
            target_hardware="910b",
            adapt_fraction=0.20,
            seed=13,
        )

        self.assertEqual(len(source), 40 * 8)
        adapt_steps = {(row.workload, row.record.step) for row in adapt}
        test_steps = {(row.workload, row.record.step) for row in test}
        self.assertFalse(adapt_steps & test_steps)
        self.assertTrue(all(sum(key == (row.workload, row.record.step) for row in adapt) == 8 for key in adapt_steps))

        def strata(split_rows):
            grouped = {}
            for row in split_rows:
                grouped.setdefault((row.workload, row.record.step), []).append(row)
            return {
                (workload, tuple(sorted(item.record.bucket_id for item in step_rows)))
                for (workload, _), step_rows in grouped.items()
            }

        self.assertEqual(strata(adapt), strata(test))

    def test_meta_model_uses_full_contextual_source_episodes(self):
        source = []
        for workload, scale in [("balanced", 1.4), ("long_tail", 2.2)]:
            for step in range(250):
                source.append(
                    E4Dataset.from_json_row(
                        _profile_row(step, "4090", ShapeSpec("image", 512, 512), scale),
                        hardware="4090",
                        domain="image",
                        workload=workload,
                        source_path=Path("source.jsonl"),
                    )
                )

        episodes = _source_episodes(source)
        model = E4MetaCostModel(learning_rate=0.16)
        model.meta_pretrain(episodes, inner_steps=2, meta_step=0.18)

        self.assertEqual(sorted(len(episode) for episode in episodes), [250, 250])
        self.assertEqual(model.meta_pretrain_records, 500)
        balanced = source[0]
        long_tail = source[250]
        self.assertNotEqual(model.feature_vector(balanced), model.feature_vector(long_tail))

    def test_global_step_aggregation_preserves_group_shape_context(self):
        rows = []
        for step, sizes in [(0, [256, 256, 768, 768]), (1, [256, 512, 512, 768])]:
            for rank, size in enumerate(sizes):
                row = _profile_row(step, "910b", ShapeSpec("image", size, size), 1.5)
                row["group_id"] = rank
                row["observed_step_time_ms"] = 400.0 + step
                row["observed_peak_memory_mb"] = 8000.0 + rank
                rows.append(
                    E4Dataset.from_json_row(
                        row,
                        hardware="910b",
                        domain="image",
                        workload="balanced",
                        source_path=Path(f"profile.rank{rank}.jsonl"),
                    )
                )

        groups = _aggregate_global_steps(rows)

        self.assertEqual(len(groups), 2)
        self.assertTrue(all(isinstance(group, E4GroupDataset) for group in groups))
        self.assertEqual(groups[0].world_size, 4)
        self.assertEqual(groups[0].observed_step_time_ms, 400.0)
        self.assertEqual(groups[0].observed_peak_memory_mb, 8003.0)
        self.assertNotEqual(groups[0].feature_vector, groups[1].feature_vector)

    def test_meta_ridge_adaptation_is_order_invariant(self):
        source = []
        target = []
        for step in range(12):
            for rank, size in enumerate([256, 512, 768, 1024]):
                source_row = _profile_row(step, "4090", ShapeSpec("image", size, size), 1.8)
                source_row["group_id"] = rank
                target_row = _profile_row(step, "910b", ShapeSpec("image", size, size), 2.0)
                target_row["group_id"] = rank
                source.append(
                    E4Dataset.from_json_row(
                        source_row,
                        hardware="4090",
                        domain="image",
                        workload="balanced",
                        source_path=Path(f"source.rank{rank}.jsonl"),
                    )
                )
                target.append(
                    E4Dataset.from_json_row(
                        target_row,
                        hardware="910b",
                        domain="image",
                        workload="balanced",
                        source_path=Path(f"target.rank{rank}.jsonl"),
                    )
                )

        source_groups = _aggregate_global_steps(source)
        target_groups = _aggregate_global_steps(target)
        model_a = E4MetaRidgeCostModel(alpha=1.0)
        model_a.meta_pretrain([source_groups])
        model_a.adapt(target_groups[:4])
        model_b = E4MetaRidgeCostModel(alpha=1.0)
        model_b.meta_pretrain([source_groups])
        model_b.adapt(list(reversed(target_groups[:4])))

        predictions_a = [model_a.predict(row).step_time_ms for row in target_groups[4:]]
        predictions_b = [model_b.predict(row).step_time_ms for row in target_groups[4:]]
        self.assertEqual(predictions_a, predictions_b)

    def test_evaluate_variants_supports_grouped_meta_ridge_mode(self):
        rows = []
        for hardware, scale in [("4090", 1.5), ("910b", 1.9)]:
            for workload in ["balanced", "long_tail"]:
                for step in range(12):
                    for rank, size in enumerate([256, 512, 768, 1024]):
                        row = _profile_row(step, hardware, ShapeSpec("image", size, size), scale)
                        row["group_id"] = rank
                        rows.append(
                            E4Dataset.from_json_row(
                                row,
                                hardware=hardware,
                                domain="image",
                                workload=workload,
                                source_path=Path(f"profile.rank{rank}.jsonl"),
                            )
                        )

        results = evaluate_variants(
            rows,
            target_hardware="910b",
            few_shot=16,
            seed=7,
            aggregate_steps=True,
            c6_adaptation="meta_ridge",
            c6_alpha=0.01,
        )

        self.assertEqual(results["sample_unit"], "global_step")
        self.assertEqual(results["c6_adaptation"], "meta_ridge")
        self.assertEqual(results["c6_alpha"], 0.01)
        self.assertLess(results["train_records"], len(rows))
        self.assertEqual({row["variant"] for row in results["systems"]}, {"C1", "C2", "C3", "C4", "C5", "C6"})
        c6 = next(row for row in results["systems"] if row["variant"] == "C6")
        self.assertEqual(c6["name"], "Meta-initialized ridge few-shot")

    def test_evaluate_variants_supports_row_level_meta_ridge_ablation(self):
        rows = []
        for hardware, scale in [("4090", 1.5), ("910b", 1.9)]:
            for workload in ["balanced", "long_tail"]:
                for step in range(12):
                    for rank, size in enumerate([256, 512, 768, 1024]):
                        row = _profile_row(step, hardware, ShapeSpec("image", size, size), scale)
                        row["group_id"] = rank
                        rows.append(
                            E4Dataset.from_json_row(
                                row,
                                hardware=hardware,
                                domain="image",
                                workload=workload,
                                source_path=Path(f"profile.rank{rank}.jsonl"),
                            )
                        )

        results = evaluate_variants(
            rows,
            target_hardware="910b",
            few_shot=16,
            seed=7,
            aggregate_steps=False,
            c6_adaptation="meta_ridge",
        )

        self.assertEqual(results["sample_unit"], "rank_record")
        self.assertEqual(results["c6_adaptation"], "meta_ridge")


if __name__ == "__main__":
    unittest.main()

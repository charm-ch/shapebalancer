import unittest

from shape_balancer.cost_model import (
    AnalyticalPrior,
    CostFeatures,
    HardwareDescriptor,
    MetaCalibratedCostModel,
    OnlineCalibratedCostModel,
    ProfileRecord,
)
from shape_balancer.shapes import ShapeSpec


class CostModelTest(unittest.TestCase):
    def test_shape_tokens_are_derived_from_latents(self):
        image = ShapeSpec("image", 512, 512)
        video = ShapeSpec("video", 384, 640, frames=16)

        self.assertEqual(image.latent_tokens, 64 * 64)
        self.assertEqual(video.latent_tokens, 16 * 48 * 80)
        self.assertAlmostEqual(image.aspect_ratio, 1.0)

    def test_prior_is_monotonic_for_larger_shapes_and_batches(self):
        model = AnalyticalPrior()
        small = model.predict(CostFeatures(ShapeSpec("image", 512, 512), batch_size=1))
        large = model.predict(CostFeatures(ShapeSpec("image", 1024, 1024), batch_size=1))
        larger_batch = model.predict(CostFeatures(ShapeSpec("image", 512, 512), batch_size=4))

        self.assertGreater(large.step_time_ms, small.step_time_ms)
        self.assertGreater(larger_batch.step_time_ms, small.step_time_ms)
        self.assertGreater(large.peak_memory_mb, small.peak_memory_mb)

    def test_gradient_accumulation_reduces_microbatch_memory(self):
        model = AnalyticalPrior()
        shape = ShapeSpec("video", 512, 512, frames=16)
        no_accum = model.predict(CostFeatures(shape, batch_size=4, gradient_accumulation=1))
        accum = model.predict(CostFeatures(shape, batch_size=4, gradient_accumulation=4))

        self.assertLess(accum.peak_memory_mb, no_accum.peak_memory_mb)
        self.assertGreater(accum.step_time_ms, 0)

    def test_online_calibration_learns_global_scale(self):
        prior = AnalyticalPrior()
        model = OnlineCalibratedCostModel(prior, min_records=4, refit_interval=4)
        shapes = [
            ShapeSpec("image", 512, 512),
            ShapeSpec("image", 768, 768),
            ShapeSpec("video", 384, 384, frames=8),
            ShapeSpec("video", 512, 512, frames=16),
        ]
        for step, shape in enumerate(shapes):
            features = CostFeatures(shape, batch_size=2)
            predicted = prior.predict(features)
            model.observe(
                ProfileRecord(
                    step=step,
                    bucket_id=f"b{step}",
                    group_id=0,
                    features=features,
                    observed_step_time_ms=predicted.step_time_ms * 1.5,
                    observed_peak_memory_mb=predicted.peak_memory_mb,
                )
            )

        test_features = CostFeatures(ShapeSpec("image", 512, 512), batch_size=2)
        calibrated = model.predict(test_features)
        uncalibrated = prior.predict(test_features)
        self.assertGreater(calibrated.step_time_ms, uncalibrated.step_time_ms * 1.15)

    def test_hardware_conditioned_vector_includes_cross_terms(self):
        features = CostFeatures(ShapeSpec("video", 512, 512, frames=16), batch_size=2)
        plain = features.calibration_vector()
        conditioned = features.calibration_vector(HardwareDescriptor.for_name("910B"))

        self.assertEqual(len(plain), 12)
        self.assertEqual(len(conditioned), 18)
        self.assertNotEqual(conditioned[6:12], [0.0] * 6)

    def test_meta_calibrated_model_adapts_from_few_shot_records(self):
        prior = AnalyticalPrior()
        model = MetaCalibratedCostModel(prior, HardwareDescriptor.for_name("4090"), learning_rate=0.2)
        records = []
        for step, size in enumerate([512, 640, 768, 896, 1024]):
            features = CostFeatures(ShapeSpec("image", size, size), batch_size=2)
            predicted = prior.predict(features)
            records.append(
                ProfileRecord(
                    step=step,
                    bucket_id=f"b{size}",
                    group_id=0,
                    features=features,
                    observed_step_time_ms=predicted.step_time_ms * 1.8,
                    observed_peak_memory_mb=predicted.peak_memory_mb * 1.1,
                )
            )

        before = model.mean_absolute_percentage_error(records)
        model.adapt(records, steps=30)
        after = model.mean_absolute_percentage_error(records)

        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()

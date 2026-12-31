import random
import unittest

from integrations.opensora.reproducibility import deterministic_python_rng, sample_seed


class ReproducibilityTest(unittest.TestCase):
    def test_same_sample_context_replays_python_random_crop(self):
        def draw(seed):
            with deterministic_python_rng(seed):
                return [random.randint(0, 10_000) for _ in range(4)]

        self.assertEqual(draw(sample_seed(2027, 1, "0:16")), draw(sample_seed(2027, 1, "0:16")))
        self.assertNotEqual(draw(sample_seed(2027, 1, "0:16")), draw(sample_seed(2027, 1, "1:16")))

    def test_deterministic_python_rng_restores_caller_state(self):
        random.seed(99)
        expected = random.getstate()
        with deterministic_python_rng(123):
            random.randint(0, 10_000)
        self.assertEqual(random.getstate(), expected)


if __name__ == "__main__":
    unittest.main()

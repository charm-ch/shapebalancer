import unittest

from shape_balancer.workloads import load_workload


class WorkloadAliasTest(unittest.TestCase):
    def test_load_workload_accepts_realistic_alias(self):
        realistic = load_workload("realistic")
        realish = load_workload("realish")

        self.assertEqual(realish, realistic)
        self.assertEqual(7, len(realistic))


if __name__ == "__main__":
    unittest.main()

import unittest

from sensitivity import ORDERS, check_cpu, check_sim


class Calibration(unittest.TestCase):
    def setUp(self):
        self.trial = {
            "trial": 0,
            "work_pct": -3,
            "order": list(ORDERS) * 8,
            "ns": [[100, 100, 97]] * 48,
            "verdict": "faster",
        }

    def test_require_all_trials_once(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_cpu([self.trial])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_cpu([self.trial] * 2)

    def test_replay_rejects_wrong_verdict(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            check_cpu([{**self.trial, "verdict": "slower"}])

    def test_schedule(self):
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            check_cpu([{**self.trial, "order": [[0, 1, 2]] * 48}])

    def test_incomplete_simulation(self):
        cell = {"blocks": 48, "noise_pct": 1, "time_pct": -3, "counts": {"faster": 999}}
        with self.assertRaisesRegex(ValueError, "invalid"):
            check_sim([cell])
        cell["counts"]["tail risk"] = 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_sim([cell])

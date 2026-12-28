import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sensitivity import ORDERS
from stability import collect, replay_pair, schedule
from timing import plan_criteria


class Stability(unittest.TestCase):
    def setUp(self):
        orders = sorted(ORDERS)
        self.row = {
            "launch": 0,
            "seed": 856234,
            "order": [[i % 2, p, p] for i, p in enumerate(orders)] * 8,
            "wall": [[[100, 100, 100]] * 48, [[100, 100, 95]] * 48],
            "thread": [[[1, 1, 1]] * 48] * 2,
            "verdict": ["within margin", "faster"],
            "exit": 0,
        }

    def test_plan_rejects_bare_name(self):
        with self.assertRaises(ValueError):
            plan_criteria({}, {"ties": "control"})

    def test_pair(self):
        self.assertEqual(replay_pair(self.row)[1]["verdict"], "faster")
        self.row["wall"][0][0] = [100, 100, 200]
        with self.assertRaisesRegex(ValueError, "disagree"):
            replay_pair(self.row)
        self.row.update(verdict=["tail risk", "faster"], exit=2)
        self.assertTrue(replay_pair(self.row)[0]["tail_veto"])

    def test_wrong_protocol(self):
        for changes in [
            {"paced": True},
            {"seed": 1},
            {"thread": []},
            {"order": self.row["order"][::-1][::2] * 2},
        ]:
            with self.assertRaises(ValueError):
                replay_pair({**self.row, **changes})

    def test_balanced_and_no_overwrite(self):
        runs = list(schedule())
        self.assertEqual(len(set(runs)), 36)
        self.assertEqual(sum(inner == 512 for _, inner in runs[::3]), 4)
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            collect(Path(folder))

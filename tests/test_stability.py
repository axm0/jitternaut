import csv
import io
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sensitivity import ORDERS
from stability import collect, replay_pair, schedule, write_launches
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

    def test_launch_report_keeps_failed_controls(self):
        counts = Counter(
            {
                (True, "faster"): 3,
                (False, "faster"): 2,
                (False, "tail risk"): 4,
                (True, "slower"): 1,
            }
        )
        output = io.StringIO()
        write_launches({(2, 512, -3): counts}, output)
        (row,) = csv.DictReader(io.StringIO(output.getvalue()))
        self.assertEqual(row["trials"], "10")
        self.assertEqual(row["control_ties"], "4")
        self.assertEqual(row["faster"], "5")
        self.assertEqual(row["faster_and_control_tied"], "3")
        self.assertEqual(row["review"], "4")
        self.assertEqual(row["slower"], "1")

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

    def test_spaced_collection(self):
        with (
            TemporaryDirectory() as folder,
            patch("stability.subprocess.run") as run,
            patch("stability.time.sleep") as sleep,
            patch("stability.time.monotonic", side_effect=[0, 0, 0, 10, 300]),
            patch("stability.schedule", return_value=[(0, 128), (1, 128)]),
            patch.object(Path, "read_bytes", return_value=b"bench"),
        ):
            collect(Path(folder) / "result", 300)
            sleep.assert_called_once_with(290)
            self.assertEqual(run.call_count, 2)

    def test_missed_window_stops(self):
        with (
            TemporaryDirectory() as folder,
            patch("stability.subprocess.run") as run,
            patch("stability.time.monotonic", side_effect=[0, 0, 61]),
            patch.object(Path, "read_bytes", return_value=b"bench"),
        ):
            with self.assertRaisesRegex(RuntimeError, "missed launch"):
                collect(Path(folder) / "result", 300)
            run.assert_not_called()

    def test_changed_binary_stops(self):
        with (
            TemporaryDirectory() as folder,
            patch("stability.subprocess.run") as run,
            patch.object(Path, "read_bytes", side_effect=[b"before", b"after"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "executable changed"):
                collect(Path(folder) / "result")
            run.assert_not_called()

    def test_balanced_and_no_overwrite(self):
        runs = list(schedule())
        self.assertEqual(len(set(runs)), 36)
        self.assertEqual(sum(inner == 512 for _, inner in runs[::3]), 4)
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            collect(Path(folder))

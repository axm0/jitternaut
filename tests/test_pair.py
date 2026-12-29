import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jitternaut as k
import timing
from timing import interval

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "gemm.csv"


class TestPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "run"
        self.args = SimpleNamespace(
            directory=self.folder,
            base=FIXTURE,
            candidate=FIXTURE,
            stages=[3, 4],
            blocks=12,
            iterations=20,
            seed=22,
            sizes=[1024, 2048],
            margin=2.0,
            max_abs=0.001,
            setup="fixture",
        )
        self.output = io.StringIO()
        ctx = contextlib.redirect_stdout(self.output)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_slow_shape_blocks_overall_gain(self):
        samples = {
            n: ([100] * 24, [100] * 24, [t] * 24) for n, t in enumerate([20, 25, 110])
        }
        self.assertEqual(timing.compare(samples, 2), 1)
        self.assertIn("slower", self.output.getvalue())

    def test_noisy_control(self):
        self.assertEqual(
            timing.compare({"x": ([100] * 24, [110] * 24, [60] * 24)}, 2), 0
        )

    def test_control_noise_preserves_evidence(self):
        self.assertEqual(
            timing.compare({"check": ([10] * 24, [11] * 24, [139] * 24)}, 2), 1
        )
        self.assertIn("10 / 11 / 139", self.output.getvalue())
        self.assertIn("slower", self.output.getvalue())
        self.assertIn("noisy control", self.output.getvalue())

    def test_no_direction_when_control_straddles_candidate(self):
        self.assertEqual(
            timing.compare({"case": ([10] * 24, [12] * 24, [11] * 24)}, 2), 2
        )
        self.assertNotIn("than both baselines", self.output.getvalue())

    def test_invalid_inputs_never_pass(self):
        samples = {"x": ([1] * 24,) * 3}
        with self.assertRaises(ValueError):
            timing.compare(samples, 2, engine="")
        with self.assertRaises(ValueError):
            timing.compare(samples, True)
        with self.assertRaises(ValueError):
            timing.compare({"x": ([10**400] * 24,) * 3}, 2)

    def test_equal(self):
        self.assertEqual(timing.compare({"x": ([1] * 24,) * 3}, 2), 0)
        self.assertIn("within margin", self.output.getvalue())

    def test_uncertain(self):
        self.assertEqual(
            timing.compare({"x": ([100] * 24, [100] * 24, [90, 110] * 12)}, 2), 2
        )

    def test_unpaired(self):
        self.assertEqual(k.audit(FIXTURE), 2)
        self.assertIn("missing 4096", self.output.getvalue())

    def test_imbalance(self):
        with self.assertRaises(ValueError):
            timing.compare({"x": ([1] * 24, [1] * 23, [1] * 24)}, 2)

    def test_order(self):
        orders = list(k.schedule(24, 42))
        for start in range(0, 24, 6):
            self.assertEqual(len({o for i, o in orders[start : start + 6]}), 6)

    def test_interval(self):
        # For n=12, P[Bin(12,1/2)<=2] = 79/4096.
        self.assertEqual(interval(list(range(12)), 1), (5.5, 2, 9))
        self.assertEqual(interval(list(range(12)), 9), (5.5, 0, 11))

    def run_fixture(self, change=lambda s: s, **criteria):
        def mock(cmd, **kwargs):
            stage = k.STAGES[int(cmd[cmd.index("--stage") + 1])]
            target = Path(cmd[-1])
            data = FIXTURE.read_text().splitlines()
            lines = [data[0]] + [
                line
                for line in data[1:]
                if line.split(",")[1] in (stage, "5_cublas")
                and line.split(",")[2] in cmd[cmd.index("--sizes") + 1].split(",")
            ]
            lines[0] += ",timed_rel_fro_err,timed_max_abs_err"
            lines[1:] = [line + ",1e-6,2e-5" for line in lines[1:]]
            txt = "\n".join(lines) + "\n"
            target.write_text(change(txt) if target.name == "3-candidate.csv" else txt)

        with patch.object(k.subprocess, "run", side_effect=mock):
            return k.collect(self.args, **criteria)

    def test_size_specific_schedule(self):
        self.args.iterations = [256, 32]
        self.assertEqual(self.run_fixture(), 0)
        plan = json.loads((self.folder / "plan.json").read_text())
        self.assertEqual(plan["iterations"], [256, 32])
        rows = list(k.observations(plan))
        self.assertEqual(len(rows), 72)
        for i, role, sizes, count, name in rows:
            self.assertEqual(count, {1024: 256, 2048: 32}[sizes[0]])
            self.assertTrue((self.folder / name).is_file())
        self.assertEqual(k.review(self.folder), 0)
        (self.folder / rows[-1][-1]).unlink()
        with self.assertRaisesRegex(ValueError, "missing CSV"):
            k.review(self.folder)

    def test_bad_counts_before_collection(self):
        for counts in ([20], [20, 0], [20, 100001], [20, True], [10, 20, 30]):
            self.args.iterations = counts
            with self.assertRaises(ValueError):
                k.collect(self.args)
            self.assertFalse(self.folder.exists())

    def test_native_wrong_answer(self):
        with patch.object(
            k.subprocess, "run", side_effect=k.subprocess.CalledProcessError(3, "bench")
        ):
            self.assertEqual(k.collect(self.args), 1)
        self.assertFalse((self.folder / "complete").exists())
        self.assertIn("Numerical check failed", self.output.getvalue())

    def test_collect_replay(self):
        self.assertEqual(self.run_fixture(), 0)
        self.assertIn("faster", self.output.getvalue())
        self.assertEqual(k.review(self.folder), 0)
        with self.assertRaises(FileExistsError):
            self.run_fixture()

    def test_tie_survives_replay(self):
        self.assertEqual(self.run_fixture(ties=["1024"]), 2)
        self.assertEqual(k.review(self.folder), 2)
        with self.assertRaises(ValueError):
            k.review(self.folder, faster=["1024"])

    def test_unknown_tie_before_collection(self):
        with self.assertRaises(ValueError):
            k.collect(self.args, ties=["4096"])
        self.assertFalse(self.folder.exists())

    def test_single_wrong_element(self):
        self.assertEqual(self.run_fixture(lambda s: s.replace("8.01e-05", "0.002")), 1)
        self.assertIn("Numerical check failed", self.output.getvalue())

    def test_both_peak_errors_are_located(self):
        def corrupt(data):
            return data.replace("6.01e-07", "0.0001").replace(
                ",1e-6,2e-5", ",1e-6,0.0010000000000001"
            )

        self.assertEqual(self.run_fixture(corrupt), 1)
        report = self.output.getvalue()
        self.assertIn(
            "Peak relative error 0.0001 (required < 0.0001) in 3-candidate.csv", report
        )
        self.assertIn(
            "Peak absolute error 0.0010000000000001 (required <= 0.001) in 3-candidate.csv",
            report,
        )
        self.assertIn("warmup", report)
        self.assertIn("last timed output", report)
        self.assertNotIn("Time change", report)

    def test_absolute_limit_is_inclusive(self):
        self.assertEqual(
            self.run_fixture(lambda s: s.replace(",1e-6,2e-5", ",1e-6,0.001")), 0
        )
        self.assertIn(
            "Peak absolute error 0.001 (required <= 0.001)", self.output.getvalue()
        )

    def test_fast_wrong_timed_result(self):
        self.assertEqual(
            self.run_fixture(lambda s: s.replace(",1e-6,2e-5", ",1e-6,0.02")), 1
        )
        self.assertIn("last timed output", self.output.getvalue())
        self.assertNotIn("faster", self.output.getvalue())

    def test_no_timed_check(self):
        with self.assertRaisesRegex(ValueError, "missing timed"):
            self.run_fixture(
                lambda s: "\n".join(line.rsplit(",", 2)[0] for line in s.splitlines())
            )

    def test_partial_timed_check(self):
        with self.assertRaisesRegex(ValueError, "incomplete timed"):
            self.run_fixture(lambda s: s.replace("timed_max_abs_err", "other"))

    def test_bad_timed_norm(self):
        with self.assertRaisesRegex(ValueError, "invalid timed"):
            self.run_fixture(lambda s: s.replace(",1e-6,2e-5", ",nan,0"))

    def test_wrong_norm(self):
        self.assertEqual(self.run_fixture(lambda s: s.replace("6.01e-07", "0.0001")), 1)

    def test_mixed_device(self):
        with self.assertRaisesRegex(ValueError, "GPU changed"):
            self.run_fixture(lambda s: s.replace("Tesla T4", "A100"))

    def test_missing_shape(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.run_fixture(lambda s: "\n".join(s.splitlines()[:-1]))

    def test_duplicate_row(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_fixture(lambda s: s + s.splitlines()[-1] + "\n")

    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "invalid measurement"):
            self.run_fixture(lambda s: s.replace("8.01e-05", "nan"))

    def test_modified_csv(self):
        self.run_fixture()
        (self.folder / "0-base.csv").write_text("")
        with self.assertRaisesRegex(ValueError, "changed"):
            k.review(self.folder)

    def test_changed_tolerance(self):
        self.run_fixture()
        p = self.folder / "plan.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), max_abs=1)))
        with self.assertRaisesRegex(ValueError, "plan changed"):
            k.review(self.folder)

    def test_short_log(self):
        self.run_fixture()
        (self.folder / "order.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            k.review(self.folder)

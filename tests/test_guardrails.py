"""Reproduce misleading speedups and verify policy precedence on replay."""

import itertools
import os
import random
import tempfile
import unittest
from pathlib import Path

from guardrails import ROLES, import_blocks, import_timings, measurement_plan
from timing import compare, plan_criteria

BALANCED = list(itertools.permutations(ROLES)) * 2
SPIKES = [97] * 90 + [199] * 10


def sample(values, base=100, repeat=100):
    return [base] * len(values), [repeat] * len(values), values


def run(values, **kwargs):
    return compare({"x": sample(values)}, 2, return_report=True, **kwargs)


class Latency(unittest.TestCase):
    def test_bad_tail_passes_median_only(self):
        result = run(SPIKES, faster=["x"])
        self.assertEqual(result["exit"], 0)
        self.assertIn("observed p95 rose 99.00%", " ".join(result["warnings"]))
        self.assertAlmostEqual(result["cases"][0]["latency"]["mean"], 7.2)
        self.assertEqual(run(SPIKES, max_mean=7.2, max_p95=99)["exit"], 0)
        self.assertEqual(run(SPIKES, max_mean=7.19)["exit"], 1)
        result = run(SPIKES, max_p95=98.99)
        self.assertEqual(result["exit"], 1)
        self.assertEqual(result["cases"][0]["median_verdict"], "faster")
        self.assertEqual(result["cases"][0]["verdict"], "latency regression")
        self.assertEqual(result["cases"][0]["vs_fastest"]["median"], -3)

    def test_ranks_and_insufficient_evidence(self):
        self.assertEqual(run([95] * 95 + [120] * 5, max_p95=0)["exit"], 0)
        self.assertEqual(run([95] * 94 + [120] * 6, max_p95=0)["exit"], 1)
        self.assertEqual(run([95] * 99, max_p95=0)["exit"], 2)
        self.assertEqual(run([105] * 99, max_p95=0)["exit"], 1)
        self.assertEqual(run([95] * 90 + [190] * 9, max_p95=0, max_mean=1)["exit"], 1)

    def test_mean_compares_better_baseline_without_overflow(self):
        samples = {"x": sample([1.01e308] * 12, 1.02e308, 1e308)}
        report = compare(samples, 2, max_mean=0.5, return_report=True)
        self.assertEqual(report["exit"], 1)
        self.assertEqual(report["cases"][0]["latency"]["mean"], 1)

    def test_replay_cannot_relax(self):
        plan = {"blocks": 102}
        plan_criteria(plan, {"max_mean": 1, "max_p95": 8}, collecting=True)
        self.assertEqual(plan_criteria(plan, {})["max_p95"], 8)
        replay = plan_criteria(plan, {"max_mean": 3, "max_p95": 0})
        self.assertEqual((replay["max_mean"], replay["max_p95"]), (1, 0))
        with self.assertRaises(ValueError):
            plan_criteria({"blocks": 24}, {"max_p95": 3}, collecting=True)

    @unittest.skipUnless(
        os.getenv("JITTERNAUT_TEST_ENGINE"), "native engine not configured"
    )
    def test_native_same_budgets(self):
        for values in (SPIKES, [95] * 24, [99] * 100):
            args = {"max_mean": 3, "max_p95": 5}
            py = run(values, **args)
            native = run(values, engine=os.environ["JITTERNAUT_TEST_ENGINE"], **args)
            self.assertEqual(py["exit"], native["exit"])
            self.assertEqual(py["cases"][0]["latency"], native["cases"][0]["latency"])


class Order(unittest.TestCase):
    def test_fixed_order_drift(self):
        samples = {"x": sample([94] * 12, 100, 97)}
        legacy = compare(samples, 2, return_report=True)
        self.assertEqual(legacy["exit"], 0)
        self.assertIn("order unknown", " ".join(legacy["warnings"]))
        for orders in (
            None,
            [ROLES] * 12,
            BALANCED[:-1],
            BALANCED[:3] * 4,
            {"y": BALANCED},
        ):
            with self.subTest(orders=orders), self.assertRaises(ValueError):
                compare(samples, 2, strict_order=True, orders=orders)

    def test_balanced_drift(self):
        # These timings depend on position alone. No genuine speedup exists.
        row = {
            role: [[100, 97, 94][order.index(role)] for order in BALANCED]
            for role in ROLES
        }
        samples, orders = import_timings(
            {"x": {**row, "orders": BALANCED}}, strict_order=True
        )
        result = compare(
            samples,
            2,
            orders=orders,
            faster=["x"],
            strict_order=True,
            return_report=True,
        )
        self.assertEqual(result["exit"], 2)

    def test_invalid_json_metadata(self):
        row = {role: [100] * 12 for role in ROLES}
        for meta in (
            {"verified": False},
            {"verified": 1},
            {"unit": "s"},
            {"typo": 1},
            {"orders": ["basecontrolcandidate"] * 12},
            {"orders": [ROLES] * 12},
        ):
            with self.subTest(meta=meta), self.assertRaises(ValueError):
                import_timings({"x": {**row, **meta}})
        with self.assertRaises(ValueError):
            import_timings({"x": row, "y": {**row, "orders": BALANCED}})
        with self.assertRaises(ValueError):
            import_timings({"x": row}, strict_order=True)

    def test_shuffled_csv_rows_do_not_hide_fixed_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "times.csv"
            header = "case,block,role,input,setup,ms,position"
            rows = [
                f"x,{i},{role},a,gpu,{100 - pos},{pos}"
                for i, order in enumerate(BALANCED)
                for pos, role in enumerate(order, 1)
            ]
            random.Random(42).shuffle(rows)

            def write(lines):
                path.write_text("\n".join([header, *lines]))

            write(rows)
            samples, orders = import_blocks(path, strict_order=True)
            for order, times in zip(
                orders["x"], zip(*samples["x"], strict=True), strict=True
            ):
                self.assertEqual(times, tuple(99 - order.index(role) for role in ROLES))
            write(
                [line[:-1] + str(1 + ROLES.index(line.split(",")[2])) for line in rows]
            )
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                import_blocks(path)
            write([line[:-1] + "1" for line in rows])
            with self.assertRaisesRegex(ValueError, "duplicate position"):
                import_blocks(path)
            path.write_text(
                "\n".join(line.rsplit(",", 1)[0] for line in [header, *rows])
            )
            with self.assertRaisesRegex(ValueError, "position column"):
                import_blocks(path, strict_order=True)


class Planner(unittest.TestCase):
    def test_capacity_boundary(self):
        with self.assertRaisesRegex(ValueError, "18 balanced blocks"):
            plan_criteria(
                {"blocks": 12}, {}, names={str(i) for i in range(35)}, collecting=True
            )
        self.assertEqual(measurement_plan(34)["minimum_blocks"], 12)
        plan = measurement_plan(35, ms_per_run=2)
        self.assertEqual(plan["minimum_blocks"], 13)
        self.assertEqual(plan["balanced_blocks"], 18)
        self.assertEqual(plan["measurements"], 1890)
        self.assertEqual(plan["seconds"], 3.78)
        self.assertEqual(measurement_plan(1, max_p95=0)["balanced_blocks"], 102)
        samples = {str(i): sample([95] * 12) for i in range(35)}
        with self.assertRaises(ValueError):
            compare(samples, 2, return_report=True)
        samples = {str(i): sample([95] * 13) for i in range(35)}
        self.assertEqual(compare(samples, 2, return_report=True)["exit"], 0)

    def test_invalid_parameters(self):
        for value in (False, -1, float("inf"), float("nan")):
            for key in ("max_mean", "max_p95", "ms_per_run"):
                with self.subTest(value=value, key=key), self.assertRaises(ValueError):
                    measurement_plan(1, **{key: value})

"""Cross-check the native binary when JITTERNAUT_TEST_ENGINE is set."""

import os
import random
import unittest

from timing import native, reference

ENGINE = os.getenv("JITTERNAUT_TEST_ENGINE")


@unittest.skipUnless(ENGINE, "set JITTERNAUT_TEST_ENGINE to test the Rust binary")
class Engine(unittest.TestCase):
    def test_randomized(self):
        rng = random.Random(104)
        for n in (12, 13, 18, 24, 48, 101, 1000):
            for noise in (0, 0.02, 0.1, 0.8):
                cases = []
                for i, factor in enumerate([0.2, 0.98, 1.0, 1.02, 1.4]):
                    blocks = []
                    for _ in range(n):
                        base = 10 ** rng.uniform(-4, 4)
                        blocks.append(
                            (
                                base,
                                base * (1 + rng.uniform(-noise, noise)),
                                base * factor,
                            )
                        )
                    cases.append({"name": str(i), "blocks": blocks})
                study = {
                    "schema": 2,
                    "margin": 2.0,
                    "required": ["1"],
                    "faster": ["0", "4"],
                    "cases": cases,
                }
                self.assertEqual(reference(study), native(study, ENGINE))

    def test_no_fallback(self):
        for bad in ({"schema": 1}, {"extra": True}, {"required": ["missing"]}):
            study = {
                "schema": 2,
                "margin": 2,
                "required": [],
                "faster": [],
                "cases": [{"name": "x", "blocks": [[1, 1, 1]] * 24}],
            }
            with self.assertRaises(ValueError):
                native({**study, **bad}, ENGINE)

    def test_veto_boundaries_and_regression_priority(self):
        for count, ms, expected in [
            (10, 103, 0),
            (11, 103, 2),
            (11, 102, 0),
            (1, 200, 2),
            (100, 110, 1),
        ]:
            blocks = [[100, 100, ms]] * count + [[100, 100, 90]] * (100 - count)
            study = {
                "schema": 2,
                "margin": 2,
                "required": [],
                "faster": ["x"],
                "cases": [{"name": "x", "blocks": blocks}],
            }
            report = reference(study)
            self.assertEqual(report["exit"], expected)
            self.assertEqual(report, native(study, ENGINE))

    def test_replay_gpu(self):
        import json
        from pathlib import Path

        data = json.loads(
            (
                Path(__file__).resolve().parents[1] / "examples/rtx4060ti.json"
            ).read_text()
        )
        cases = [
            {
                "name": name,
                "blocks": list(
                    zip(s["base"], s["control"], s["candidate"], strict=True)
                ),
            }
            for name, s in data.items()
        ]
        study = {
            "schema": 2,
            "margin": 2,
            "required": [],
            "faster": ["1024", "2048"],
            "cases": cases,
        }
        report = native(study, ENGINE)
        self.assertEqual(report, reference(study))
        self.assertEqual(report["exit"], 0)
        self.assertEqual([x["outside"] for x in report["cases"]], [2, 7])
        for case in cases:
            case["blocks"] = [
                (a, b, c) if i % 2 else (b, a, c)
                for i, (a, b, c) in enumerate(case["blocks"])
            ]
        swapped = native(study, ENGINE)
        self.assertEqual(swapped, reference(study))
        for left, right in zip(report["cases"], swapped["cases"], strict=True):
            for key in ("vs_fastest", "vs_slowest", "verdict", "slow_blocks"):
                self.assertEqual(left[key], right[key])

    def test_invalid_studies(self):
        case = {"name": "x", "blocks": [[1, 1, 1]] * 24}
        for other in [
            {"name": "y", "blocks": [[1, 1, 1]] * 12},
            {**case, "name": "\x1f"},
        ]:
            study = {
                "schema": 2,
                "margin": 2,
                "required": [],
                "faster": [],
                "cases": [case, other],
            }
            with self.assertRaises(ValueError):
                reference(study)
            with self.assertRaises(ValueError):
                native(study, ENGINE)

    def test_require_tie(self):
        for speed, expected in [(95, 2), (100, 0), (105, 1)]:
            s = {
                "schema": 2,
                "margin": 2,
                "required": [],
                "faster": ["test"],
                "ties": ["control"],
                "cases": [
                    {"name": "control", "blocks": [[100, 100, speed]] * 48},
                    {"name": "test", "blocks": [[100, 100, 95]] * 48},
                ],
            }
            r = native(s, ENGINE)
            self.assertEqual(r, reference(s))
            self.assertEqual(r["exit"], expected)
            self.assertEqual(r["unmet_ties"], [] if speed == 100 else ["control"])
        for tie in ("test", "absent"):
            s["ties"] = [tie]
            with self.assertRaises(ValueError):
                reference(s)
            with self.assertRaises(ValueError):
                native(s, ENGINE)

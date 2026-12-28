"""Cross-check the native binary when KERNELPAIR_TEST_ENGINE is set."""

import os
import random
import unittest

from timing import native, reference

ENGINE = os.getenv("KERNELPAIR_TEST_ENGINE")


@unittest.skipUnless(ENGINE, "set KERNELPAIR_TEST_ENGINE to test the Rust binary")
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
                    "schema": 1,
                    "margin": 2.0,
                    "required": ["1"],
                    "faster": ["0", "4"],
                    "cases": cases,
                }
                self.assertEqual(reference(study), native(study, ENGINE))

    def test_no_fallback(self):
        for bad in ({"schema": 0}, {"extra": True}, {"required": ["missing"]}):
            study = {
                "schema": 1,
                "margin": 2,
                "required": [],
                "faster": [],
                "cases": [{"name": "x", "blocks": [[1, 1, 1]] * 24}],
            }
            with self.assertRaises(ValueError):
                native({**study, **bad}, ENGINE)

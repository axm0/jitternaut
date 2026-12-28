"""Acquisition order is evidence only when verified by the collector."""

import contextlib
import io
import unittest

from kernelpair import schedule
from timing import compare, order_diagnostics


class Order(unittest.TestCase):
    def setUp(self):
        self.orders = [roles for _, roles in schedule(12, 42)]

    def test_drift_uses_chronology_and_candidate_uses_minimum(self):
        blocks = []
        for roles in self.orders:
            controls = (
                (100, 110)
                if roles.index("base") < roles.index("control")
                else (110, 100)
            )
            blocks.append((*controls, (90, 100, 121)[roles.index("candidate")]))
        result = order_diagnostics(blocks, self.orders)
        self.assertEqual(result["positions"], [-10, 0, 21])
        self.assertEqual(result["drift"], 10)
        self.assertEqual(
            result["worst_block"],
            next(i for i, o in enumerate(self.orders) if o[-1] == "candidate"),
        )

    def test_incomplete_or_unbalanced_order(self):
        for orders in [self.orders[:-1], [self.orders[0]] * 12]:
            with self.assertRaises(ValueError):
                order_diagnostics([(1, 1, 1)] * 12, orders)

    def test_no_order_inference_from_arrays(self):
        for timing, verdict in [(90, 0), (105, 1), (100, 0)]:
            for orders in [None, self.orders]:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    code = compare(
                        {"case": ([100] * 12, [100] * 12, [timing] * 12)},
                        2,
                        orders=orders,
                    )
                self.assertEqual(code, verdict)
                self.assertEqual(
                    "first / middle / last" in out.getvalue(), orders is not None
                )

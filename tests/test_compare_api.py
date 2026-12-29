"""CPU-only integration tests. Torch is optional for replay installations."""

import itertools
import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import compare_api


class ApiPlan(unittest.TestCase):
    def test_invalid_plans_before_collection(self):
        fn = Mock()
        for kwargs in [
            {"blocks": 11},
            {"blocks": 13},
            {"blocks": 1002},
            {"blocks": 12, "max_p95": 3},
            {"max_mean": -1},
            {"seed": True},
            {"warmup": 0},
            {"iterations": -1},
            {"margin": 0},
            {"atol": 0},
            {"atol": 0, "rtol": float("inf")},
            {"require_faster": "False"},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare_api.compare(fn, fn, None, **kwargs)
        with self.assertRaisesRegex(ValueError, "18"):
            compare_api.compare(fn, fn, {str(i): i for i in range(35)}, blocks=12)
        fn.assert_not_called()

    def test_device_barriers(self):
        torch = Mock()
        for backend in ("cuda", "xpu"):
            device = Mock(type=backend)
            compare_api._synchronize(torch, device)
            getattr(torch, backend).synchronize.assert_called_once_with(device)
        compare_api._synchronize(torch, Mock(type="mps"))
        torch.mps.synchronize.assert_called_once_with()
        compare_api._synchronize(torch, Mock(type="cpu"))
        torch.cpu.synchronize.assert_not_called()


@unittest.skipUnless(find_spec("torch"), "install torch to exercise collection")
class TorchCollector(unittest.TestCase):
    def setUp(self):
        import torch

        self.x = torch.arange(4, dtype=torch.float32)
        self.options = {"blocks": 12, "warmup": 1, "iterations": 1}

    def test_public_api_and_balanced_calls(self):
        import jitternaut

        seen = []

        def add(x, y):
            seen.append("base")
            return x + y

        def candidate(x, y):
            seen.append("candidate")
            return y + x

        # Equal timing by construction. A faster requirement cannot pass.
        with patch.object(
            compare_api, "perf_counter_ns", side_effect=itertools.count(step=100)
        ):
            result = jitternaut.compare(
                add,
                candidate,
                {"a": (self.x, self.x.clone()), "b": (self.x[:2], self.x[2:].clone())},
                **self.options,
                seed=11,
                require_faster=True,
            )
        self.assertEqual(result["exit"], 2)
        self.assertEqual(result["unmet"], ["a", "b"])
        self.assertEqual(result["collection"]["devices"], {"a": "cpu", "b": "cpu"})
        import guardrails
        import timing

        raw = json.loads(json.dumps(result, allow_nan=False))["timings"]
        samples, orders = guardrails.import_timings(raw, strict_order=True)
        replay = timing.compare(
            samples,
            2,
            orders=orders,
            strict_order=True,
            return_report=True,
            faster=["a", "b"],
        )
        self.assertEqual(replay["cases"], result["cases"])
        self.assertEqual(replay["exit"], result["exit"])
        order = [
            role if role == "candidate" else "base"
            for _, roles in jitternaut.schedule(12, 11)
            for role in roles
        ]
        self.assertEqual(seen, (["base", "candidate"] * 3 + order) * 2)

    def test_final_timed_output_checked(self):
        calls = 0

        def candidate(x):
            nonlocal calls
            calls += 1
            return x + int(calls == 2 + 1 + 12 * 2)

        with self.assertRaises(AssertionError):
            compare_api.compare(
                lambda x: x, candidate, self.x, blocks=12, warmup=1, iterations=2
            )
        self.assertEqual(calls, 27)

    def test_stale_cached_output_and_shared_views_rejected(self):
        import torch

        x = self.x.view(2, 2)
        out = x @ x
        for base in (lambda x: x @ x, lambda x: torch.mm(x, x, out=out)):
            with self.assertRaisesRegex(ValueError, "reused output storage"):
                compare_api.compare(base, lambda x: out.view_as(x), x, **self.options)

    def test_even_batches_cannot_mask_mutations(self):
        with self.assertRaisesRegex(ValueError, "changed its input"):
            compare_api.compare(
                lambda x: x,
                lambda x: x.neg_(),
                self.x,
                blocks=12,
                warmup=2,
                iterations=2,
            )

    def test_reject_invalid_outputs(self):
        for fn in (lambda x: None, lambda x: x * float("inf"), lambda x: x[:0]):
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                compare_api.compare(lambda x: x, fn, self.x, **self.options)

    def test_input_isolation(self):
        original = self.x.clone()
        with self.assertRaisesRegex(ValueError, "changed its input"):
            compare_api.compare(
                lambda x: x, lambda x: x.add_(1), self.x, **self.options
            )
        self.assertTrue(self.x.equal(original))
        with self.assertRaisesRegex(ValueError, "independent storage"):
            compare_api.compare(Mock(), Mock(), (self.x, self.x), **self.options)
        with self.assertRaisesRegex(ValueError, "strides"):
            compare_api.compare(Mock(), Mock(), self.x[::2], **self.options)

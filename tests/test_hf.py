import json
import tempfile
import unittest
from pathlib import Path

from test_cli import cli


class TestHF(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base, self.new = [Path(d.name) / s for s in ("a", "b")]
        self.row = {
            "schema_version": 1,
            "run_id": "one",
            "benchmark": "Silu",
            "workload": "prefill",
            "backend": "CUDA",
            "timing_mode": "eager",
            "wall_median_ms": 0.021021,
            "ref_wall_median_ms": 0.031473,
            "verified": True,
            "kernel_sha": "abc",
            "benchmark_sha": "123",
            "params": {"shape": [2048, 6144]},
            "gpu_clock_mhz": 2565,
        }
        self.other = dict(
            self.row,
            run_id="two",
            wall_median_ms=0.019392,
            ref_wall_median_ms=0.0290165,
            gpu_clock_mhz=2820,
        )
        self.write(self.base, self.row)

    def write(self, path, *rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def report(self, *rows):
        self.write(self.new, *rows)
        r = cli("hf", self.base, self.new)
        self.assertEqual(r.returncode, 2)
        return r.stdout + r.stderr

    def test_common_shift(self):
        s = self.report(self.other)
        for term in (
            "-7.75%",
            "-7.81%",
            "2565 → 2820",
            "same kernel SHA",
            "both moved together",
            "No speed verdict",
        ):
            self.assertIn(term, s)

    def test_changing_setup(self):
        for field, value in (
            ("params", {"shape": [42]}),
            ("timing_mode", "cuda_graph"),
            ("gpu", "new"),
            ("benchmark_sha", "def"),
        ):
            s = self.report(dict(self.other, **{field: value}))
            self.assertIn("comparison skipped", s)
            self.assertIn(field, s)
            self.assertNotIn("-7.75%", s)

    def test_no_reference(self):
        s = self.report(dict(self.other, verified=None, ref_wall_median_ms=None))
        self.assertIn("candidate unverified", s)
        self.assertIn("missing reference", s)

    def test_coverage(self):
        s = self.report(dict(self.other, benchmark="Graph"))
        self.assertIn("missing from candidate", s)
        self.assertIn("added in candidate", s)

    def test_reject_invalid_runs(self):
        self.assertIn("duplicate workload", self.report(self.other, self.other))
        self.assertIn(
            "one run", self.report(self.other, dict(self.row, workload="decode"))
        )
        self.assertIn("same run ID", self.report(self.row))
        self.assertIn(
            "invalid wall", self.report(dict(self.other, wall_median_ms=float("nan")))
        )

    def test_opposite_direction(self):
        self.assertNotIn(
            "both moved together",
            self.report(dict(self.other, ref_wall_median_ms=0.08)),
        )

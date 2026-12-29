import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jitternaut as k


class Persistent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            directory=root / "results",
            base=root / "base.cu",
            candidate=root / "new.cu",
            persistent=root / "combined",
            variants=None,
            stages=[3, 4],
            blocks=12,
            seed=11,
            iterations=[100, 14],
            sizes=[1024, 2048],
            margin=2,
            max_abs=0.001,
            setup="test",
        )
        self.root = self.args.directory
        self.files = [self.args.base, self.args.candidate, self.args.persistent]
        for f in self.files:
            f.write_text(f.name)
        self.build = {
            "sources": list(map(k.digest, self.files[:2])),
            "compiler": "nvcc",
            "flags": ["-O3"],
            "header": "a" * 64,
            "adapter": "b" * 64,
        }
        ident = patch.object(k.persistent, "identity", return_value=self.build)
        ident.start()
        self.addCleanup(ident.stop)
        self.calls = []
        ctx = contextlib.redirect_stdout(io.StringIO())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def collect(self, edit=lambda rows: None, **criteria):
        def run(cmd, *, input, stdout, timeout, check):
            self.assertEqual(cmd, [str(self.args.persistent.resolve())])
            header, *lines = input.decode().splitlines()
            n, count, base, new, a, b, _limit = header.split()
            self.calls.append((n, count))
            rows = []
            for line in lines:
                block, role, pick = line.split()
                stage, slot = (new, b) if role == "2" else (base, a)
                ms = "1" if slot == "1" else "2"
                rows.append(
                    [
                        block,
                        role,
                        n,
                        count,
                        slot,
                        stage,
                        ms,
                        "0",
                        "0",
                        "0",
                        "0",
                        k.digest(self.files[int(slot)]),
                        pick,
                        "gpu",
                    ]
                )
            edit(rows)
            stdout.write("".join(",".join(row) + "\n" for row in rows).encode())
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(k.subprocess, "run", side_effect=run):
            return k.collect(self.args, **criteria)

    def test_one_process_per_shape_and_offline_replay(self):
        self.assertEqual(self.collect(faster=["1024", "2048"]), 0)
        self.assertEqual(self.calls, [("1024", "100"), ("2048", "14")])
        for f in self.files:
            f.unlink()
        self.assertEqual(k.review(self.root), 0)
        with self.assertRaises(ValueError):
            k.review(self.root, margin=3)
        with self.assertRaises(ValueError):
            k.review(self.root, ties=["1024"])
        with (self.root / "1024.csv").open("a") as f:
            f.write("\n")
        with self.assertRaises(ValueError):
            k.review(self.root)

    def test_unchanged_slot(self):
        self.args.variants = [1, 1]
        self.args.iterations = 21
        self.assertEqual(self.collect(ties=["1024", "2048"]), 0)
        self.assertEqual(self.calls, [("1024", "21"), ("2048", "21")])

    def test_reject_invalid_records(self):
        for field, bad in enumerate(
            [
                "999",
                "8",
                "32",
                "9",
                "4",
                "8",
                "nan",
                "inf",
                "-1",
                "nan",
                "-1",
                "wrong",
                "",
            ]
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.args.directory = self.root / str(field)
                self.collect(
                    lambda rows, field=field, bad=bad: rows[-1].__setitem__(field, bad)
                )

    def test_reject_order_and_coverage(self):
        for i, edit in enumerate(
            [
                lambda rows: rows.reverse(),
                lambda rows: rows.pop(),
                lambda rows: rows.append(rows[0]),
            ]
        ):
            self.args.directory = self.root / str(i)
            with self.assertRaises(ValueError):
                self.collect(edit)

    def test_warmup_and_timed_correctness(self):
        for field in (7, 8, 9, 10):
            self.args.directory = self.root / str(field)
            self.assertEqual(
                self.collect(
                    lambda rows, field=field: rows[0].__setitem__(field, "0.01")
                ),
                1,
            )

    def test_swapped_inputs(self):
        self.args.candidate, self.args.base = self.args.base, self.args.candidate
        with self.assertRaisesRegex(ValueError, "build order"):
            self.collect()
        self.assertFalse(self.calls)
        self.assertFalse(self.root.exists())

    def test_explicit_timeout(self):
        self.args.runner_timeout = 0
        with self.assertRaisesRegex(ValueError, "timeout"):
            self.collect()

    def test_missing_device(self):
        with self.assertRaises(ValueError):
            self.collect(lambda rows: rows[-1].__setitem__(13, ""))
        self.assertFalse((self.root / "complete").exists())

    def test_runner_failure(self):
        with patch.object(
            k.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)
        ):
            self.assertEqual(k.collect(self.args), 1)
        self.assertFalse((self.root / "complete").exists())

    def test_changed_runner(self):
        with self.assertRaisesRegex(ValueError, "runner changed"):
            self.collect(lambda rows: self.args.persistent.write_text("changed"))
        self.assertFalse((self.root / "complete").exists())

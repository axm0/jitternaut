import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_cli import ROOT, cli


class TestRerun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "my run"
        self.runner = self.root / "my runner"
        self.runner.write_text(
            f"#!{sys.executable}\n"
            + """
import json,sys
from pathlib import Path
file=Path(sys.argv[sys.argv.index('--output')+1])
assert sys.argv[1]=='benchmark'
candidate=Path(sys.argv[2]).name=='new'
row=dict(schema_version=1,run_id=file.name,backend='CPU',benchmark='Test',workload='relu',params={'n':20},timing_mode='eager',iterations=100,warmup=10,verified=True,kernel_sha='def' if candidate else 'abc',benchmark_sha='abc',wall_median_ms=1 if candidate else 2)
if candidate:
    row.update(json.loads((Path(sys.argv[2])/'options').read_text()))
file.write_text(json.dumps(row))
"""
        )
        self.runner.chmod(0o700)
        (self.root / "new").mkdir()

    def collect(self, *criteria, **options):
        (self.root / "new/options").write_text(json.dumps(options))
        return cli(
            "hf-run",
            self.run_dir,
            self.root,
            self.root / "new",
            "--blocks",
            "12",
            "--runner",
            self.runner,
            "--seed",
            "72",
            *criteria,
        )

    def action(self, target, ties="", margin="2"):
        return subprocess.run(
            [sys.executable, "-I", ROOT / "action_review.py"],
            env={
                **os.environ,
                "JITTERNAUT_DIR": str(self.run_dir),
                "JITTERNAUT_MARGIN": margin,
                "JITTERNAUT_TARGETS": target,
                "JITTERNAUT_TIES": ties,
                "GITHUB_STEP_SUMMARY": str(self.root / "summary"),
            },
            check=False,
            capture_output=True,
            text=True,
        )

    def test_nondefault_margin(self):
        run = self.collect("--margin", "1.25")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("±1.25%", run.stdout)
        self.assertEqual(cli("hf-review", self.run_dir).stdout, run.stdout)
        self.assertEqual(self.action("").returncode, 2)
        self.assertEqual(self.action("", margin="1.25").returncode, 0)
        self.assertIn(
            "requested margin", cli("hf-review", self.run_dir, "--margin", "5").stderr
        )

    def test_saved_tie(self):
        r = self.collect("--require-tie", "Test.relu")
        self.assertEqual(r.returncode, 2)
        self.assertIn("Required equivalence", r.stdout)
        self.assertEqual(cli("hf-review", self.run_dir).stdout, r.stdout)
        self.assertEqual(self.action("").returncode, 2)

    def test_replay(self):
        r = self.collect()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("faster", r.stdout)
        self.assertEqual(len(list(self.run_dir.glob("*.jsonl"))), 36)
        self.runner.unlink()
        self.assertEqual(cli("hf-review", self.run_dir).stdout, r.stdout)
        self.assertEqual(self.action("Test.relu").returncode, 0)
        self.assertEqual(self.action("", "Test.relu").returncode, 2)
        self.assertEqual(self.action("missing").returncode, 2)
        (self.run_dir / "001-base.jsonl").write_text("{}")
        self.assertIn("content changed", cli("hf-review", self.run_dir).stderr)
        self.assertEqual(self.action("Test.relu").returncode, 2)

    def test_changed_input(self):
        self.assertIn("changed params", self.collect(params={"n": 30}).stderr)
        self.assertFalse((self.run_dir / "complete.json").exists())

    def test_no_verification(self):
        self.assertIn("unverified", self.collect(verified=None).stderr)

    def test_failed_verification(self):
        self.assertEqual(self.collect(verified=False).returncode, 1)

    def test_slowdown(self):
        self.assertEqual(self.collect(wall_median_ms=3).returncode, 1)
        self.assertEqual(self.action("").returncode, 1)

    def test_same_revision(self):
        self.collect(kernel_sha="abc")
        self.assertEqual(self.action("Test.relu").returncode, 2)

    def test_no_duplicate_ids(self):
        self.assertIn("reused run ID", self.collect(run_id="constant").stderr)

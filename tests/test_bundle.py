import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.build_cli import build

ROOT = Path(__file__).resolve().parents[1]


class TestBundle(unittest.TestCase):
    def test_offline_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "jitternaut.pyz"
            build(app)
            original = app.read_bytes()
            build(app)
            self.assertEqual(app.read_bytes(), original)

            def run(script, *args):
                return subprocess.run(
                    [sys.executable, script, *args],
                    capture_output=True,
                    text=True,
                    cwd=tmp,
                    check=False,
                )

            demo = run(app, "demo")
            self.assertEqual(demo.returncode, 0, demo.stderr)
            self.assertEqual(demo.stdout, run(ROOT / "jitternaut.py", "demo").stdout)
            self.assertIn("2048", demo.stdout)
            self.assertIn("7/12", demo.stdout)
            incomplete = run(
                app,
                "timings",
                ROOT / "examples/rtx4060ti.json",
                "--require-case",
                "absent",
            )
            self.assertEqual(incomplete.returncode, 2)

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from tools.build_cli import build


class OutputTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.app = self.root / "jitternaut.pyz"
        build(self.app)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, self.app, *args],
            cwd=self.root,
            check=False,
            text=True,
            capture_output=True,
        )

    def test_plan(self):
        r = self.cli("plan", "--cases", "35", "--ms-per-run", "2")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("18 blocks", r.stdout)
        self.assertIn("3.78 s", r.stdout)
        self.assertEqual(self.cli("plan", "--cases", "0").returncode, 2)

    def test_order_demo(self):
        r = self.cli("order-demo")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertEqual(r.stdout.count("tail risk"), 9)
        self.assertIn("-11.667%", r.stdout)
        self.assertIn("+0.119%", r.stdout)

    def test_card(self):
        f = self.root / "example.json"
        case = "x < y & z"
        f.write_text(
            json.dumps(
                {
                    case: {
                        "base": [100] * 100,
                        "control": [100] * 100,
                        "candidate": [97] * 90 + [199] * 10,
                    }
                }
            )
        )
        card = self.root / "card.svg"
        args = ["timings", f, "--brief", "--require-faster", case]
        result = self.cli(*args, "--card", card, "--max-p95", "5")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("REGRESSION", result.stdout)
        self.assertIn("p95 +99.00%", result.stdout)
        self.assertNotIn("\x1b", result.stdout)
        self.assertIn(case, "".join(ET.parse(card).getroot().itertext()))
        before = card.read_bytes()
        self.assertEqual(self.cli(*args, "--card", card).returncode, 2)
        self.assertEqual(before, card.read_bytes())
        self.assertEqual(self.cli(*args, "--strict-order").returncode, 2)
        self.assertEqual(self.cli(*args, "--max-mean", "4").returncode, 1)
        result = self.cli("timings", f, "--brief", "--require-tie", case)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Required equivalence unmet", result.stdout)

import random
import tempfile
import unittest
from pathlib import Path

import jitternaut as k


class Blocks(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "blocks.csv"
        self.rows = [
            f"{case},{i},{role},seed{i},cpu,{i + offset + 1}"
            for i in range(12)
            for case in ("short", "long")
            for offset, role in enumerate(k.ROLES)
        ]

    def load(self):
        self.path.write_text("case,block,role,input,setup,ms\n" + "\n".join(self.rows))
        return k.read_blocks(self.path)

    def test_shuffled(self):
        random.Random(123).shuffle(self.rows)
        a, b, c = self.load()["short"]
        self.assertEqual(sorted(a), list(range(1, 13)))
        self.assertEqual(b, [x + 1 for x in a])
        self.assertEqual(c, [x + 2 for x in a])

    def test_missing(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "missing measurement"):
            self.load()

    def test_duplicate(self):
        self.rows.append(self.rows[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_setup(self):
        self.rows[1] = self.rows[1].replace("cpu", "gpu")
        with self.assertRaisesRegex(ValueError, "consistent setup"):
            self.load()

    def test_input(self):
        self.rows[2] = self.rows[2].replace("seed0", "seed3")
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            self.load()

import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from adapters import build_persistent
from calibration import gpu


class TestCalibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fixed_schedule(self):
        runs = list(gpu.schedule())
        self.assertEqual(len(runs), 60)
        self.assertEqual(runs, list(gpu.schedule()))
        self.assertEqual(len({seed for *_, seed in runs}), 60)
        self.assertEqual(
            Counter((name, kind) for _, name, kind, _ in runs),
            {(name, kind): 10 for name in gpu.CASES for kind in gpu.EXPECTED},
        )

    def test_build_rejects_incompatible_inputs(self):
        base = self.root / "base"
        new = self.root / "new"
        for d in [base, new]:
            d.mkdir()
            (d / "kernels.cu").write_text("void launch(){}")
            (d / "kernels.cuh").write_text(d.name)
        with (
            patch.object(
                sys,
                "argv",
                [
                    "build",
                    str(base),
                    str(new),
                    str(self.root / "runner"),
                    "--arch",
                    "sm_89",
                ],
            ),
            patch("sys.stderr"),
            patch.object(subprocess, "run") as compiler,
        ):
            with self.assertRaises(SystemExit):
                build_persistent.main()
            (new / "kernels.cuh").write_text("base")
            (base / "kernels.cu").write_text("   # define X 0")
            with self.assertRaises(SystemExit):
                build_persistent.main()
            compiler.assert_not_called()

    def test_driver_controls_and_reversals(self):
        output = self.root / "runs"

        def fake(cmd, **kwargs):
            if str(cmd[1]).endswith("build_persistent.py"):
                return
            folder = Path(cmd[3])
            folder.mkdir()
            (folder / "complete").touch()
            _, case, kind = folder.name.split("-")
            size = cmd[cmd.index("--sizes") + 1]
            self.assertEqual(size, str(gpu.CASES[case][2]))
            self.assertEqual(cmd[4] == cmd[5], kind == "tie")
            slots = cmd.index("--variants") + 1
            self.assertEqual(
                cmd[slots : slots + 2], ["1", "0"] if kind == "reverse" else ["0", "1"]
            )
            code, label = gpu.EXPECTED[kind]
            return subprocess.CompletedProcess(cmd, code, f"| {size} | {label} |")

        with (
            patch.object(
                sys,
                "argv",
                ["gpu", ".", str(output), "--arch", "sm_89", "--setup", "mock"],
            ),
            patch.object(gpu, "prepare"),
            patch.object(subprocess, "run", side_effect=fake),
            patch("sys.stdout"),
        ):
            self.assertEqual(gpu.main(), 0)
            with self.assertRaises(FileExistsError):
                gpu.main()

"""Exercise the real process boundary with a stand-in for gemm_bench."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "jitternaut.py"


def cli(*args):
    return subprocess.run(
        [sys.executable, APP, *args], check=False, capture_output=True, text=True
    )


class TestCli(unittest.TestCase):
    def test_two_executables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            job = root / "study"
            exe = root / "fake bench"
            exe.write_text(
                f"#!{sys.executable}\n"
                + """
import sys
from pathlib import Path
def arg(key):
    return sys.argv[sys.argv.index(key)+1]
assert arg('--sizes') == '1024' and arg('--iters') == '20'
stage, ms = {'3': ('3_reg_tiled',2), '4': ('4_vectorized',1)}[arg('--stage')]
Path(arg('--csv')).write_text(f'''gpu,stage,M,N,K,ms,rel_fro_err,max_abs_err,timed_rel_fro_err,timed_max_abs_err
fake,5_cublas,1024,1024,1024,0.5,0,0,0,0
fake,{stage},1024,1024,1024,{ms},0.000001,0.00002,0.000001,0.00002
''')
"""
            )
            exe.chmod(0o700)
            second = root / "second"
            second.write_bytes(exe.read_bytes() + b"\n")
            second.chmod(0o700)
            r = cli(
                "collect",
                job,
                exe,
                second,
                "--sizes",
                "1024",
                "--stages",
                "3",
                "4",
                "--blocks",
                "12",
                "--max-abs",
                "0.001",
                "--setup",
                "test",
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("faster", r.stdout)
            self.assertEqual(cli("review", job).stdout, r.stdout)
            import os

            env = {
                **os.environ,
                "JITTERNAUT_DIR": str(job),
                "JITTERNAUT_FORMAT": "gemm",
                "JITTERNAUT_MARGIN": "2",
                "JITTERNAUT_TARGETS": "1024",
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
            }
            cmd = [sys.executable, "-I", ROOT / "action_review.py"]
            self.assertEqual(
                subprocess.run(
                    cmd, env=env, check=False, capture_output=True
                ).returncode,
                0,
            )
            env["JITTERNAUT_MARGIN"] = "5"
            self.assertEqual(
                subprocess.run(
                    cmd, env=env, check=False, capture_output=True
                ).returncode,
                2,
            )
            self.assertIn("requested margin", (root / "summary").read_text())
            (job / "junk.csv").touch()
            self.assertEqual(cli("review", job).returncode, 2)

    def test_claims(self):
        import json

        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "rows.json"

            def run(t, guard=1):
                def sample(time):
                    return {
                        "base": [1] * 24,
                        "control": [1] * 24,
                        "candidate": [time] * 24,
                    }

                rows = {"128": sample(t)}
                if guard:
                    rows["129"] = sample(guard)
                f.write_text(json.dumps(rows))
                return cli(
                    "timings", f, "--require-faster", "128", "--require-case", "129"
                )

            self.assertEqual(run(0.8).returncode, 0)
            self.assertEqual(run(0.8, 1.2).returncode, 1)
            self.assertEqual(run(1).returncode, 2)
            self.assertIn("missing required cases", run(0.8, None).stderr)

    def test_shadowed_slowdown(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "times.json"

            def row(t):
                return json.dumps(
                    {"base": [100] * 12, "control": [100] * 12, "candidate": [t] * 12}
                )

            path.write_text('{"x":' + row(150) + ',"x":' + row(80) + "}")
            result = cli("timings", path)
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate JSON field", result.stderr)

    def test_old_csv(self):
        r = cli("audit", ROOT / "examples/gemm.csv")
        self.assertEqual(r.returncode, 2)
        self.assertIn("No speed verdict", r.stdout)

    def test_no_fake_pairing(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "times.json"
            data.write_text('{"case":{"a":[],"b":[]}}')
            r = cli("timings", data, "--keys", "a", "a", "b")
        self.assertIn("distinct keys", r.stderr)
        self.assertEqual(r.returncode, 2)

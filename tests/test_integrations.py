"""Offline replay across the GitHub Action and optional local MCP protocol."""

import asyncio
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jitternaut_mcp import review_timings

ROOT = Path(__file__).resolve().parents[1]
ORDERS = list(itertools.permutations(("base", "control", "candidate"))) * 2


def evidence(ms=95, *, orders=True):
    data = {"base": [100] * 12, "control": [100] * 12, "candidate": [ms] * 12}
    if orders:
        data["orders"] = ORDERS
    return json.dumps({"square": data})


class TestIntegrations(unittest.TestCase):
    def action(self, kind, data, expected, **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "--my timings"
            path.write_text(data)
            summary, output = Path(tmp) / "summary", Path(tmp) / "output"
            # The checkout with the artifact must not supply the review code.
            (Path(tmp) / "jitternaut.py").write_text("raise RuntimeError()")
            env = {
                **os.environ,
                "JITTERNAUT_FORMAT": kind,
                "JITTERNAUT_DIR": str(path),
                "JITTERNAUT_MARGIN": "2",
                "GITHUB_STEP_SUMMARY": str(summary),
                "GITHUB_OUTPUT": str(output),
                "PYTHONPATH": tmp,
                **{"JITTERNAUT_" + k: v for k, v in options.items()},
            }
            result = subprocess.run(
                [sys.executable, "-I", ROOT / "action_review.py"],
                env=env,
                check=False,
                cwd=tmp,
                text=True,
                capture_output=True,
            )
            report = summary.read_text()
            self.assertEqual(result.returncode, expected, report + result.stderr)
            self.assertEqual(
                output.read_text().strip(),
                "verdict=" + ("passed", "failed", "review")[expected],
            )
            return report

    def test_csv_action(self):
        csv = "case,block,role,input,setup,ms,position\n" + "".join(
            f"square,{i},{role},seed{i},gpu,{95 if role == 'candidate' else 100},{pos}\n"
            for i, order in enumerate(ORDERS)
            for pos, role in enumerate(order, 1)
        )
        self.action("csv", csv, 0, TARGETS="square")
        self.action("csv", csv, 2, REQUIRED="square\nmissing")
        self.action("csv", csv, 2, MAX_P95="1")

    def test_json_action(self):
        self.action("json", evidence(110), 1)
        self.action("json", evidence(101), 1, MAX_MEAN="0")
        self.action("json", evidence(orders=False), 2)
        self.action("json", evidence(orders=False), 0, STRICT_ORDER="false")
        self.action("json", evidence(), 2, STRICT_ORDER="typo")
        self.action("json", evidence(), 2, REQUIRED="--engine=bad")
        self.action("collect", evidence(), 2)

    def test_inline_inputs(self):
        self.assertEqual(
            review_timings("json", evidence(), require_faster=["square"])["verdict"],
            "passed",
        )
        self.assertEqual(review_timings("json", evidence(orders=False))["exit_code"], 2)
        self.assertEqual(
            review_timings(
                "json", str(ROOT / "examples/rtx4060ti.json"), strict_order=False
            )["exit_code"],
            2,
        )
        self.assertEqual(review_timings("json", " " * 1_048_577)["exit_code"], 2)

    @unittest.skipUnless(
        importlib.util.find_spec("mcp"), "install Jitternaut with the mcp extra"
    )
    def test_stdio(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def check():
            params = StdioServerParameters(
                command=sys.executable, args=[str(ROOT / "jitternaut_mcp.py")]
            )
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                tools = await session.list_tools()
                self.assertEqual([t.name for t in tools.tools], ["review_timings"])
                for data, verdict in (
                    (evidence(), "passed"),
                    (evidence(110), "failed"),
                    ("bad", "review"),
                ):
                    result = await session.call_tool(
                        "review_timings", {"format": "json", "evidence": data}
                    )
                    self.assertFalse(result.isError)
                    self.assertEqual(
                        json.loads(result.content[0].text)["verdict"], verdict
                    )

        asyncio.run(asyncio.wait_for(check(), timeout=30))

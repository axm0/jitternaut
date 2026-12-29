"""Optional stdio MCP server for inline timing evidence."""

import tempfile
from pathlib import Path
from typing import Literal

if __package__:
    from .action_review import VERDICTS, replay, shorten
else:
    from action_review import VERDICTS, replay, shorten


def review_timings(
    format: Literal["csv", "json"],
    evidence: str,
    require_case: list[str] | None = None,
    require_faster: list[str] | None = None,
    require_tie: list[str] | None = None,
    margin: float = 2,
    strict_order: bool = True,
    max_mean: float | None = None,
    max_p95: float | None = None,
) -> dict:
    """Review up to 1 MiB of inline Jitternaut timing data. No paths or commands.

    CSV columns are case,block,role,input,setup,ms,position (positions 1–3).
    JSON maps case names to base, control, candidate arrays and orders (one
    execution-order role triple per block). Require balanced orders by default.
    Margins and optional latency budgets are percentages. Only exit 0 passes
    timing policy. This tool does not check output correctness.
    """
    raw = evidence.encode("utf-8")
    if len(raw) > 1_048_576 or format not in ("csv", "json"):
        return {
            "exit_code": 2,
            "verdict": "review",
            "report": "Expected up to 1 MiB of inline CSV or JSON.",
        }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"trial.{format}"
        path.write_bytes(raw)
        code, report = replay(
            format,
            path,
            margin=margin,
            strict_order=strict_order,
            max_mean=max_mean,
            max_p95=max_p95,
            required=require_case or (),
            faster=require_faster or (),
            ties=require_tie or (),
        )
    return {
        "exit_code": code,
        "verdict": VERDICTS[code],
        "report": shorten(report, 16_000),
    }


def main():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Jitternaut")
    server.tool()(review_timings)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

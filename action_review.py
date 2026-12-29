"""Offline review shared by GitHub Actions and the local MCP server."""

import html
import os
import subprocess
import sys
from pathlib import Path

COMMANDS = {"gemm": "review", "hf": "hf-review", "csv": "blocks", "json": "timings"}
VERDICTS = ("passed", "failed", "review")


def shorten(report, limit, destination="response"):
    if len(report) <= limit:
        return report
    marker = f"\n… middle omitted from {destination}. Replay the artifact for the full report. …\n"
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return report[:head] + marker + report[-tail:]


def summary_text(report):
    """Keep the final diagnostic and unmet requirements visible on large runs."""
    return html.escape(shorten(report, 100_000, "job summary"))


def replay(
    kind,
    path,
    *,
    margin=2,
    strict_order=True,
    max_mean=None,
    max_p95=None,
    faster=(),
    ties=(),
    required=(),
):
    if kind not in COMMANDS:
        return 2, "Expected csv, json, hf or gemm evidence."
    args = [COMMANDS[kind], f"--margin={margin}"]
    if kind in ("csv", "json") and strict_order:
        args.append("--strict-order")
    if max_mean is not None:
        args.append(f"--max-mean={max_mean}")
    if max_p95 is not None:
        args.append(f"--max-p95={max_p95}")
    for names, flag in (
        (faster, "--require-faster"),
        (ties, "--require-tie"),
        (required, "--require-case"),
    ):
        args.extend(f"{flag}={name}" for name in names)
    args.extend(["--", str(path)])
    # -I skips the checkout, PYTHONPATH and user site. Restore only the
    # trusted module location, including when installed with pip --user.
    root = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        "-I",
        "-c",
        "import sys;sys.path.insert(0,sys.argv.pop(1));import runpy;runpy.run_module('jitternaut',run_name='__main__')",
        str(root.parent if __package__ else root),
    ]
    try:
        proc = subprocess.run(
            [*cmd, *args], capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return 2, f"Could not finish offline review ({type(exc).__name__})."
    code = proc.returncode if not proc.stderr and proc.returncode in (0, 1) else 2
    return code, proc.stdout + proc.stderr


def from_environment():
    strict = os.getenv("JITTERNAUT_STRICT_ORDER", "true").lower()
    if strict not in ("true", "false"):
        return 2, "strict-order must be true or false."

    def lines(key):
        return [n.strip() for n in os.getenv(key, "").splitlines() if n.strip()]

    return replay(
        os.getenv("JITTERNAUT_FORMAT", "hf"),
        os.environ["JITTERNAUT_DIR"],
        margin=os.environ["JITTERNAUT_MARGIN"],
        strict_order=strict == "true",
        max_mean=os.getenv("JITTERNAUT_MAX_MEAN") or None,
        max_p95=os.getenv("JITTERNAUT_MAX_P95") or None,
        faster=lines("JITTERNAUT_TARGETS"),
        ties=lines("JITTERNAUT_TIES"),
        required=lines("JITTERNAUT_REQUIRED"),
    )


def main():
    code, report = from_environment()
    status = ("Passed", "Regression or failed check", "Review required")[code]
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(f"## Jitternaut — {status}\n\n<pre>{summary_text(report)}</pre>\n")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            print(f"verdict={VERDICTS[code]}", file=f)
    print("Jitternaut — " + status + ". See the job summary.")
    return code


if __name__ == "__main__":
    sys.exit(main())

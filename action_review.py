"""GitHub Actions wrapper. Only the offline review command is reachable."""

import html
import os
import subprocess
import sys
from pathlib import Path


def summary_text(report):
    """Keep the final diagnostic and unmet requirements visible on large runs."""
    limit = 100_000
    if len(report) > limit:
        marker = "\n… middle omitted from job summary. Replay the artifact for the full report. …\n"
        head = (limit - len(marker)) // 2
        tail = limit - len(marker) - head
        report = report[:head] + marker + report[-tail:]
    return html.escape(report)


def main():
    kind = os.environ.get("JITTERNAUT_FORMAT", "hf")
    if kind not in ("hf", "gemm"):
        print("Expected hf or gemm evidence.")
        return 2
    args = [
        "review" if kind == "gemm" else "hf-review",
        "--margin=" + os.environ["JITTERNAUT_MARGIN"],
    ]
    for key, flag in (
        ("JITTERNAUT_TARGETS", "--require-faster"),
        ("JITTERNAUT_TIES", "--require-tie"),
        ("JITTERNAUT_REQUIRED", "--require-case"),
    ):
        args.extend(
            flag + "=" + name.strip()
            for name in os.environ.get(key, "").splitlines()
            if name.strip()
        )
    args.extend(["--", os.environ["JITTERNAUT_DIR"]])
    root = Path(__file__).resolve().parent
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys;sys.path.insert(0,sys.argv.pop(1));import runpy;runpy.run_module('jitternaut',run_name='__main__')",
            str(root),
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    # The CLI's exception handler runs when invoked as a script.
    code = 2 if proc.stderr else proc.returncode
    report = proc.stdout + proc.stderr
    status = {0: "Passed", 1: "Regression or failed check"}.get(code, "Review required")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(f"## Jitternaut — {status}\n\n<pre>{summary_text(report)}</pre>\n")
    print("Jitternaut — " + status + ". See the job summary.")
    return code


if __name__ == "__main__":
    sys.exit(main())

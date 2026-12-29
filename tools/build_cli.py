"""Build a reproducible, dependency-free Python application from an explicit file list."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "order_demo.py",
    "calibration/order_bias.csv",
    "guardrails.py",
    "presentation.py",
    "compare_api.py",
    "evidence.py",
    "hf_audit.py",
    "hf_runs.py",
    "persistent.py",
    "timing.py",
    "jitternaut.py",
    "examples/rtx4060ti.json",
)


def build(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as bundle:
        for name in FILES:
            bundle.writestr(ZipInfo(name), (ROOT / name).read_bytes())
        bundle.writestr(
            ZipInfo("__main__.py"),
            'import runpy\nrunpy.run_module("jitternaut", run_name="__main__")\n',
        )


if __name__ == "__main__":
    build(ROOT / "target" / "jitternaut.pyz")

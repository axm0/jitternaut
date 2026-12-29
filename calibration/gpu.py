"""Run the fixed 60-process CUDA study on a trusted cuda-gemm-study checkout."""

import argparse
import hashlib
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "bounds": ("vector", "fixedvec", 1024, 100),
    "tiles": ("bk16", "fixed", 2048, 14),
}
EXPECTED = {
    "tie": (0, "within margin"),
    "faster": (0, "faster"),
    "reverse": (1, "slower"),
}


def prepare(src, out):
    """Only use these full-tile specializations with the aligned sizes below."""
    source = (src / "kernels.cu").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "35f5831fcc5eb68f37add3ad5579a64d3f8a0ef69c70e0de412ccf04fbdd12df"
    ):
        raise ValueError("expected cuda-gemm-study 62e5722 kernels.cu")
    text = source.decode()
    start = "#pragma unroll\n  for (int i = 0; i < TM; ++i) {\n    int gr"
    scalar = text.index(start, text.index("void gemm_regtile"))
    vector = text.index(start, text.index("void gemm_vec"))
    stores = text[vector : text.index("\n}\n", vector)]
    vectored = text[:scalar] + stores + text[text.index("\n}\n", scalar) :]

    def aligned(code):
        return code.replace(
            "(gr < M && gc < K) ? A[gr * K + gc] : 0.f", "A[gr * K + gc]"
        ).replace("(gr < K && gc < N) ? B[gr * N + gc] : 0.f", "B[gr * N + gc]")

    for name, code in {
        "vector": vectored,
        "fixedvec": aligned(vectored),
        "bk16": text.replace("BK = 8", "BK = 16"),
        "fixed": aligned(text),
    }.items():
        folder = out / name
        folder.mkdir()
        shutil.copyfile(src / "kernels.cuh", folder / "kernels.cuh")
        (folder / "kernels.cu").write_bytes(code.encode())


def schedule():
    rng = random.Random(630496)
    for trial in range(10):
        jobs = [(name, kind) for name in CASES for kind in EXPECTED]
        rng.shuffle(jobs)
        for name, kind in jobs:
            yield trial, name, kind, rng.randrange(2**31)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--setup", required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    prepare(args.src, out)
    for name, (a, b, _, _) in CASES.items():
        for runner, right in [(name, b), ("aa_" + name, a)]:
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "adapters/build_persistent.py",
                    out / a,
                    out / right,
                    out / runner,
                    "--arch",
                    args.arch,
                ],
                check=True,
            )
    failures = []
    for trial, name, kind, seed in schedule():
        a, b, size, count = CASES[name]
        runner = name
        if kind == "tie":
            b = a
            runner = "aa_" + name
        folder = out / f"{trial}-{name}-{kind}"
        cmd = [
            sys.executable,
            ROOT / "jitternaut.py",
            "collect",
            folder,
            out / a / "kernels.cu",
            out / b / "kernels.cu",
            "--persistent",
            out / runner,
            "--stages",
            3,
            3,
            "--variants",
            *([1, 0] if kind == "reverse" else [0, 1]),
            "--sizes",
            size,
            "--iterations",
            count,
            "--blocks",
            24,
            "--seed",
            seed,
            "--max-abs",
            0.001,
            "--margin",
            2,
            "--setup",
            args.setup,
        ]
        if kind != "reverse":
            cmd += ["--require-" + kind, size]
        result = subprocess.run(
            list(map(str, cmd)), text=True, stdout=subprocess.PIPE, check=False
        )
        if not (folder / "complete").is_file():
            sys.exit(result.stdout + "incomplete study " + str(folder))
        (folder / "report.txt").write_text(result.stdout)
        line = next(s for s in result.stdout.splitlines() if s.startswith(f"| {size} "))
        print(folder.name, line, flush=True)
        if (result.returncode, line.split("|")[-2].strip()) != EXPECTED[kind]:
            failures.append(folder.name)
    print("Unexpected outcomes", failures)
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

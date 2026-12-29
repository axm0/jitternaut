"""Build a persistent GEMM runner from two cuda-gemm-study source directories."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--flag", action="append", default=[])
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        header = (args.base / "kernels.cuh").read_bytes()
        if header != (args.candidate / "kernels.cuh").read_bytes():
            ap.error("both revisions must use the same kernels.cuh")
        (root / "kernels.cuh").write_bytes(header)
        shutil.copyfile(
            Path(__file__).with_name("persistent.cu"), root / "persistent.cu"
        )
        hashes = []
        for name, source in (("base", args.base), ("candidate", args.candidate)):
            data = (source / "kernels.cu").read_bytes()
            if re.search(rb"(?m)^\s*#\s*(define|undef)\b", data):
                ap.error("shared translation unit requires macro-free kernels.cu files")
            (root / (name + ".cu")).write_bytes(data)
            hashes.append(hashlib.sha256(data).hexdigest())
        flags = ["-O3", "-arch=" + args.arch, *args.flag]
        build = {
            "sources": hashes,
            "header": hashlib.sha256(header).hexdigest(),
            "adapter": hashlib.sha256(
                (root / "persistent.cu").read_bytes()
            ).hexdigest(),
            "compiler": subprocess.check_output(
                [args.nvcc, "--version"], text=True
            ).strip(),
            "flags": flags,
        }
        (root / "identity.h").write_text(
            'static const char* revisions[] = {{"{}","{}"}};\n'.format(*hashes)
            + "static const char* build_info = "
            + json.dumps(json.dumps(build))
            + ";\n"
        )
        subprocess.run(
            [
                args.nvcc,
                *flags,
                str(root / "persistent.cu"),
                "-lcublas",
                "-o",
                str(args.output),
            ],
            check=True,
        )
        print("Base and candidate kernels.cu SHA-256", *hashes)


if __name__ == "__main__":
    main()

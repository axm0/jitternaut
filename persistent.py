"""One CUDA context per shape. Replay never starts the runner."""

import csv
import hashlib
import math
import random
import subprocess

if __package__:
    from .evidence import parse
else:
    from evidence import parse


def identity(runner):
    return parse(
        subprocess.check_output([str(runner), "--identity"], timeout=15, text=True)
    )


def validate(p):
    build = p["build"]
    if build["sources"] != p["binaries"]:
        raise ValueError(
            "source files do not match the persistent runner in build order"
        )
    if (
        not isinstance(build["compiler"], str)
        or not build["compiler"].strip()
        or not isinstance(build["flags"], list)
    ):
        raise ValueError("missing compiler or flags")
    if type(p["timeout"]) is not int or not 1 <= p["timeout"] <= 86400:
        raise ValueError("runner timeout must be 1 to 86400 seconds")
    hashes = [*p["binaries"], p["runner"], build["header"], build["adapter"]]
    if any(
        not isinstance(x, str)
        or len(x) != 64
        or any(c not in "0123456789abcdef" for c in x)
        for x in hashes
    ):
        raise ValueError("invalid persistent runner or source identity")
    if len(p["variants"]) != 2 or any(
        type(i) != int or i not in (0, 1) for i in p["variants"]
    ):
        raise ValueError("invalid variant selection")


def seal(root, plan_id, sizes):
    h = hashlib.sha256(plan_id.encode())
    for size in sizes:
        h.update(hashlib.sha256((root / f"{size}.csv").read_bytes()).digest())
    return h.hexdigest()


def requests(orders, roles, seed, size, count):
    rng = random.Random(f"{seed}:{size}:sample")
    for i, order in orders:
        for role in order:
            yield i, roles.index(role), rng.randrange(count - 1) if count > 1 else -1


def run(root, p, runner, orders, roles):
    for size, count in zip(p["sizes"], p["iterations"], strict=True):
        body = "".join(
            f"{i} {r} {pick}\n"
            for i, r, pick in requests(orders, roles, p["seed"], size, count)
        )
        header = [size, count, *p["stages"], *p["variants"], p["max_abs"]]
        with (root / f"{size}.csv").open("xb") as out:
            proc = subprocess.run(
                [str(runner)],
                input=(" ".join(map(str, header)) + "\n" + body).encode(),
                stdout=out,
                timeout=p["timeout"],
                check=False,
            )
        if proc.returncode == 3:
            print(f"Numerical check failed for {size}. Collection stopped.")
            return False
        proc.check_returncode()
    return True


def read(root, p, orders, roles):
    samples = {}
    devices = set()
    peak_rel = peak_abs = 0
    if {f.name for f in root.glob("*.csv")} != {f"{n}.csv" for n in p["sizes"]}:
        raise ValueError("extra or missing persistent CSV")
    for size, count in zip(p["sizes"], p["iterations"], strict=True):
        expected = requests(orders, roles, p["seed"], size, count)
        series = [[], [], []]
        with (root / f"{size}.csv").open(newline="") as f:
            for (i, role, pick), row in zip(
                expected, csv.reader(f, strict=True), strict=True
            ):
                side = int(role == 2)
                variant = p["variants"][side]
                identity = [i, role, size, count, variant, p["stages"][side]]
                if (
                    len(row) != 14
                    or row[:6] != list(map(str, identity))
                    or row[11] != p["binaries"][variant]
                    or row[12] != str(pick)
                    or not row[13].strip()
                ):
                    raise ValueError(f"wrong persistent observation {size}/{i}/{role}")
                devices.add(row[13])
                ms, wr, wa, tr, ta = map(float, row[6:11])
                if (
                    not math.isfinite(ms)
                    or ms <= 0
                    or not all(math.isfinite(x) and x >= 0 for x in (wr, wa, tr, ta))
                ):
                    raise ValueError("invalid persistent timing or error")
                peak_rel = max(peak_rel, wr, tr)
                peak_abs = max(peak_abs, wa, ta)
                series[role].append(ms)
        samples[size] = series
    if len(devices) != 1:
        raise ValueError("GPU changed between runs")
    print(
        f"GPU: {devices.pop()} · {p['setup']} · persistent warm GEMM · stages {p['stages']} · variants {p['variants']} · iterations {p['iterations']}"
    )
    print(f"Peak relative error {peak_rel:.5g}, absolute error {peak_abs:.5g}.")
    if peak_rel >= 1e-4 or peak_abs > p["max_abs"]:
        print("Numerical check failed.")
        return None
    return samples

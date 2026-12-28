"""Paired comparisons for cuda-gemm-study, plus timing-only replay."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

STAGES = ["0_naive", "1_coalesced", "2_smem_tiled", "3_reg_tiled", "4_vectorized"]
SIZES = (1024, 2048, 4096)
ROLES = ("base", "control", "candidate")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def interval(xs, comparisons):
    """Distribution-free median interval. Bonferroni across all contrasts."""
    n = len(xs)
    tail = 0
    for k in range(n // 2):
        tail += math.comb(n, k)
        if 40 * comparisons * tail > 2**n:
            break
    else:
        raise ValueError("invalid sample count")
    require(k > 0, "too few independent blocks for simultaneous intervals")
    ordered = sorted(xs)
    return statistics.median(xs), ordered[k - 1], ordered[-k]


def compare(samples, margin):
    require(0 < margin < 100 and samples, "invalid margin or empty study")
    rows = []
    warnings = []
    counts = set()
    for name, (base, control, candidate) in sorted(samples.items()):
        for series in (base, control, candidate):
            require(
                isinstance(series, list) and 12 <= len(series) <= 1000,
                f"{name}: expected 12 to 1000 blocks",
            )
            counts.add(len(series))
            require(
                all(
                    type(x) in (float, int) and math.isfinite(x) and x > 0
                    for x in series
                ),
                f"{name}: invalid time",
            )
        require(len(counts) == 1, "unmatched block counts")

        def change(x, y):
            ratios = [100 * (b / a - 1) for a, b in zip(x, y)]
            require(all(map(math.isfinite, ratios)), "invalid ratio")
            return interval(ratios, 3 * len(samples))

        aa, ab, cb = (
            change(base, control),
            change(base, candidate),
            change(control, candidate),
        )

        def equivalent(ci):
            return ci[1] >= -margin and ci[2] <= margin

        if not equivalent(aa):
            verdict = "noisy control"
            if min(ab[1], cb[1]) > margin:
                warnings.append(f"{name} took longer than both baselines")
            elif max(ab[2], cb[2]) < -margin:
                warnings.append(f"{name} took less time than both baselines")
        elif min(ab[1], cb[1]) > margin:
            verdict = "slower"
        elif max(ab[2], cb[2]) < -margin:
            verdict = "faster"
        elif equivalent(ab) and equivalent(cb):
            verdict = "within margin"
        else:
            verdict = "inconclusive"
        medians = " / ".join(
            f"{statistics.median(x):.5g}" for x in (base, control, candidate)
        )
        rows.append((name, medians, aa, ab, cb, verdict))

    def cell(ci):
        return "{:+.2f}% [{:+.2f}, {:+.2f}]".format(*ci)

    print(
        f"Time change, lower is better. {counts.pop()} blocks, ±{margin:g}% margin.\n"
    )
    print(
        "| Case | Medians (base / repeat / candidate) | Control vs base | Candidate vs base | Candidate vs control | Result |"
    )
    print("|---|---:|---:|---:|---:|---|")
    for name, medians, aa, ab, cb, v in rows:
        print(f"| {name} | {medians} | {cell(aa)} | {cell(ab)} | {cell(cb)} | {v} |")
    if warnings:
        print("\nRecheck these cases. Control variability prevents a verdict.")
        for warning in warnings:
            print(f"- {warning}.")
    flags = {r[-1] for r in rows}
    if "slower" in flags:
        return 1
    if flags & {"inconclusive", "noisy control"}:
        return 2
    return 0


def read_csv(path):
    data = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        headers = reader.fieldnames or []
        require(len(headers) == len(set(headers)), f"{path}: duplicate column")
        for r in reader:
            require(None not in r and None not in r.values(), f"{path}: malformed row")
            shape = tuple(int(r[k]) for k in ("M", "N", "K"))
            require(
                min(shape) > 0 and r["gpu"].strip(), f"{path}: invalid shape/device"
            )
            key = (shape, r["stage"])
            require(key not in data, f"{path}: duplicate {key}")
            ms, rel, absolute = map(
                float, (r["ms"], r["rel_fro_err"], r["max_abs_err"])
            )
            require(
                all(map(math.isfinite, (ms, rel, absolute)))
                and ms > 0
                and min(rel, absolute) >= 0,
                f"{path}: invalid measurement",
            )
            data[key] = (ms, rel, absolute, r["gpu"])
    require(len({v[3] for v in data.values()}) == 1, f"{path}: missing or mixed GPUs")
    return data


def audit(path):
    data = read_csv(path)
    print("Historical GEMM CSV. Timing evidence is unpaired.")
    for stage in STAGES:
        missing = [n for n in SIZES if ((n, n, n), stage) not in data]
        if missing:
            print(stage, "missing", *missing)
    for (shape, stage), (_, rel, absolute, _) in data.items():
        if stage != "5_cublas" and rel == absolute == 0:
            print(stage, shape, "exact match reported; verify independently")
    print("No paired blocks or baseline repeat. No speed verdict.")
    return 2


def schedule(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        if i % 6 == 0:
            orders = list(itertools.permutations(ROLES))
            rng.shuffle(orders)
        yield i, orders[i % 6]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(args):
    root = args.directory
    binaries = [args.base.resolve(strict=True), args.candidate.resolve(strict=True)]
    fingerprints = [digest(p) for p in binaries]
    plan = {
        "schema": 1,
        "binaries": fingerprints,
        "stages": args.stages,
        "blocks": args.blocks,
        "iterations": args.iterations,
        "seed": args.seed,
        "sizes": args.sizes,
        "margin": args.margin,
        "max_abs": args.max_abs,
        "setup": args.setup,
    }
    validate(plan)
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    log = root / "order.jsonl"
    plan_id = digest(root / "plan.json")
    for i, order in schedule(args.blocks, args.seed):
        for role in order:
            idx = int(role == "candidate")
            target = root / f"{i}-{role}.csv"
            cmd = [
                str(binaries[idx]),
                "--sizes",
                ",".join(map(str, args.sizes)),
                "--stage",
                str(args.stages[idx]),
                "--iters",
                str(args.iterations),
                "--csv",
                str(target),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=300)
            with log.open("a") as f:
                print(json.dumps([i, role, digest(target)]), file=f)
    require([digest(p) for p in binaries] == fingerprints, "binary changed during run")
    require(digest(root / "plan.json") == plan_id, "plan changed during collection")
    (root / "complete").write_text(plan_id)
    return review(root)


def validate(p):
    require(
        p["schema"] == 1 and len(p["binaries"]) == 2 and p["setup"].strip(), "bad plan"
    )
    require(
        len(p["stages"]) == 2
        and all(type(s) == int and 0 <= s < 5 for s in p["stages"]),
        "bad stages",
    )
    require(
        p["sizes"]
        and len(set(p["sizes"])) == len(p["sizes"])
        and all(n in SIZES for n in p["sizes"]),
        "use distinct supported sizes",
    )
    require(0 not in p["stages"] or 4096 not in p["sizes"], "naive stage skips 4096")
    require(
        12 <= p["blocks"] <= 1000 and 0 < p["iterations"] <= 100000,
        "bad block/iteration count",
    )
    require(p["blocks"] % 6 == 0, "use a multiple of 6 blocks for balanced ordering")
    require(0 < p["margin"] < 100 and 0 < p["max_abs"] < math.inf, "bad tolerances")


def review(root):
    require(
        (root / "complete").read_text() == digest(root / "plan.json"),
        "plan changed or run incomplete",
    )
    p = json.loads((root / "plan.json").read_text())
    validate(p)
    lines = (root / "order.jsonl").read_text().splitlines()
    expected = [(i, r) for i, order in schedule(p["blocks"], p["seed"]) for r in order]
    require(len(lines) == len(expected), "incomplete or extra observations")
    require(
        {f.name for f in root.glob("*.csv")} == {f"{i}-{r}.csv" for i, r in expected},
        "extra or missing CSV",
    )
    samples = {n: [[], [], []] for n in p["sizes"]}
    devices = set()
    failures = []
    exact = set()
    for (i, role), line in zip(expected, lines):
        path = root / f"{i}-{role}.csv"
        require(
            json.loads(line) == [i, role, digest(path)],
            f"order or file changed at {path}",
        )
        stage = STAGES[p["stages"][int(role == "candidate")]]
        data = read_csv(path)
        require(
            set(data) == {((n, n, n), s) for n in samples for s in (stage, "5_cublas")},
            f"{path}: wrong stages or shape coverage",
        )
        for n in samples:
            ms, rel, absolute, gpu = data[(n, n, n), stage]
            devices.add(gpu)
            if rel == absolute == 0:
                exact.add(n)
            if rel >= 1e-4 or absolute > p["max_abs"]:
                failures.append(f"{path.name} size {n} rel={rel:g} abs={absolute:g}")
            samples[n][ROLES.index(role)].append(ms)
    require(len(devices) == 1, "GPU changed between runs")
    print(
        f"GPU: {devices.pop()} · {p['setup']} · stages {p['stages']} · {p['iterations']} iterations"
    )
    if exact:
        print("Exact matches reported at", sorted(exact), "— verify independently.")
    if failures:
        print(f"Numerical check failed ({len(failures)}). First failure: {failures[0]}")
        return 1
    return compare(samples, p["margin"])


def read_blocks(path):
    """Import a long-form CSV. A block id identifies one run of every case."""
    fields = {"case", "block", "role", "input", "setup", "ms"}
    data = {}
    blocks = set()
    cases = set()
    inputs = {}
    setups = set()
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        header = reader.fieldnames or []
        require(
            set(header) == fields and len(header) == len(fields),
            "expected case, block, role, input, setup, ms",
        )
        for row in reader:
            require(
                None not in row and all(v and v.strip() == v for v in row.values()),
                f"invalid row at line {reader.line_num}",
            )
            case, block, role = row["case"], row["block"], row["role"]
            require(role in ROLES, f"unexpected role {role}")
            key = case, block, role
            require(key not in data, f"duplicate measurement {key}")
            require(
                inputs.setdefault((case, block), row["input"]) == row["input"],
                f"input mismatch for {case}, block {block}",
            )
            data[key] = float(row["ms"])
            cases.add(case)
            blocks.add(block)
            setups.add(row["setup"])
    require(len(setups) == 1, "need one consistent setup")
    require(
        len(data) == len(blocks) * len(cases) * len(ROLES),
        "missing measurement in paired grid",
    )
    order = sorted(blocks)
    return {
        case: tuple([data[case, i, role] for i in order] for role in ROLES)
        for case in cases
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("audit").add_argument("file", type=Path)
    sub.add_parser("review").add_argument("directory", type=Path)
    b = sub.add_parser("blocks", help="compare timings by explicit block ID")
    b.add_argument("file", type=Path)
    b.add_argument("--margin", type=float, default=2)
    k = sub.add_parser("timings")
    k.add_argument("file", type=Path)
    k.add_argument(
        "--keys", nargs=3, default=ROLES, metavar=("BASE", "CONTROL", "CANDIDATE")
    )
    k.add_argument("--margin", type=float, default=2)
    c = sub.add_parser("collect")
    for key in ("directory", "base", "candidate"):
        c.add_argument(key, type=Path)
    c.add_argument("--stages", type=int, nargs=2, required=True)
    c.add_argument("--setup", required=True)
    c.add_argument("--max-abs", type=float, required=True)
    c.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    for name, default in {
        "iterations": 20,
        "blocks": 24,
        "seed": 42,
        "margin": 2.0,
    }.items():
        c.add_argument("--" + name, type=type(default), default=default)
    args = ap.parse_args()
    if args.action == "blocks":
        samples = read_blocks(args.file)
        print(
            "Timing only, in milliseconds. Paired by block ID, with matching setup and input labels."
        )
        return compare(samples, args.margin)
    if args.action == "timings":
        raw = json.loads(args.file.read_text())
        require(len(set(args.keys)) == 3, "need three distinct keys")
        print("Timing only. Assumes matching block order in the supplied arrays.")
        return compare(
            {k: tuple(v[key] for key in args.keys) for k, v in raw.items()}, args.margin
        )
    if args.action == "collect":
        return collect(args)
    if args.action == "review":
        return review(args.directory)
    return audit(args.file)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        csv.Error,
        subprocess.SubprocessError,
    ) as e:
        print(f"Invalid evidence: {e}", file=sys.stderr)
        sys.exit(2)

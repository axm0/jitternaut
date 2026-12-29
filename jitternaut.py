"""Compare kernel timings against two baseline runs per block."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import hf_runs, persistent, presentation, timing
    from .compare_api import compare
    from .evidence import parse
    from .hf_audit import audit_hf
    from .timing import plan_criteria
else:
    import hf_runs
    import persistent
    import presentation
    import timing
    from compare_api import compare
    from evidence import parse
    from hf_audit import audit_hf
    from timing import plan_criteria

__all__ = ["compare", "schedule"]
__version__ = "0.2.0"


def evaluate(samples, margin, *, brief=False, card=None, **criteria):
    result = timing.compare(samples, margin, **criteria, return_report=True)
    if card is not None:
        presentation.card(result, card)
    presentation.display(result, brief)
    if not brief:
        timing.render(result)
    return result["exit"]


STAGES = ["0_naive", "1_coalesced", "2_smem_tiled", "3_reg_tiled", "4_vectorized"]
SIZES = (1024, 2048, 4096)
ROLES = ("base", "control", "candidate")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path, *, require_timed=False):
    data = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        headers = reader.fieldnames or []
        require(len(headers) == len(set(headers)), f"{path}: duplicate column")
        timed_cols = {"timed_rel_fro_err", "timed_max_abs_err"}
        has_timed = timed_cols.issubset(headers)
        require(
            has_timed or not timed_cols.intersection(headers),
            f"{path}: incomplete timed error columns",
        )
        require(
            has_timed or not require_timed,
            f"{path}: missing timed output check. Apply adapters/timed-output.patch and rebuild both binaries.",
        )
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
            checks = {"warmup": (rel, absolute)}
            if has_timed:
                timed = float(r["timed_rel_fro_err"]), float(r["timed_max_abs_err"])
                require(
                    all(math.isfinite(x) and x >= 0 for x in timed),
                    f"{path}: invalid timed error",
                )
                checks["last timed output"] = timed
            data[key] = (ms, checks, r["gpu"])
    require(len({v[2] for v in data.values()}) == 1, f"{path}: missing or mixed GPUs")
    return data


def audit(path):
    data = read_csv(path)
    print("Historical GEMM CSV. Timing evidence is unpaired.")
    for stage in STAGES:
        missing = [n for n in SIZES if ((n, n, n), stage) not in data]
        if missing:
            print(stage, "missing", *missing)
    for (shape, stage), (_, checks, _) in data.items():
        rel, absolute = checks["warmup"]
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


def observations(plan):
    """Keep the same randomized role order for every size within each block."""
    sizes, counts = plan["sizes"], plan["iterations"]
    for i, order in schedule(plan["blocks"], plan["seed"]):
        if plan["schema"] == 1:
            for role in order:
                yield i, role, sizes, counts, f"{i}-{role}.csv"
        else:
            for size, count in zip(sizes, counts, strict=True):
                for role in order:
                    yield i, role, [size], count, f"{i}-{role}-{size}.csv"


def collect(args, **criteria):
    root = args.directory
    binaries = [args.base.resolve(strict=True), args.candidate.resolve(strict=True)]
    fingerprints = [digest(p) for p in binaries]
    plan = {
        "schema": 2 if isinstance(args.iterations, list) else 1,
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
    runner = getattr(args, "persistent", None)
    if runner is not None:
        runner = runner.resolve(strict=True)
        plan.update(
            schema=3,
            runner=digest(runner),
            variants=args.variants or [0, 1],
            build=persistent.identity(runner),
            timeout=args.runner_timeout
            if getattr(args, "runner_timeout", None) is not None
            else 900,
        )
        if not isinstance(args.iterations, list):
            plan["iterations"] = [args.iterations] * len(args.sizes)
    elif (
        getattr(args, "variants", None) is not None
        or getattr(args, "runner_timeout", None) is not None
    ):
        raise ValueError("--variants and --runner-timeout require --persistent")
    validate(plan)
    criteria = plan_criteria(
        plan, criteria, collecting=True, names=set(map(str, plan["sizes"]))
    )
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    log = root / "order.jsonl"
    plan_id = digest(root / "plan.json")
    if runner is not None:
        orders = list(schedule(plan["blocks"], plan["seed"]))
        if not persistent.run(root, plan, runner, orders, ROLES):
            return 1
        require(digest(runner) == plan["runner"], "runner changed during run")
        seal = persistent.seal(root, plan_id, plan["sizes"])
        samples = persistent.read(root, plan, orders, ROLES)
        if samples is None:
            return 1
    else:
        if not collect_processes(root, plan, binaries, log):
            return 1
        seal = plan_id
    require(
        [digest(p) for p in binaries] == fingerprints,
        "binary or source changed during run",
    )
    require(digest(root / "plan.json") == plan_id, "plan changed during collection")
    (root / "complete").write_text(seal)
    if runner is not None:
        return evaluate(
            samples, plan["margin"], orders=[roles for _, roles in orders], **criteria
        )
    return review(root, **criteria)


def collect_processes(root, plan, binaries, log):
    for i, role, sizes, count, name in observations(plan):
        idx = int(role == "candidate")
        target = root / name
        cmd = [
            str(binaries[idx]),
            "--sizes",
            ",".join(map(str, sizes)),
            "--stage",
            str(plan["stages"][idx]),
            "--iters",
            str(count),
            "--csv",
            str(target),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=300)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 3:
                raise
            print(f"Numerical check failed in {target.name}. Collection stopped.")
            return False
        if i == 0:
            read_csv(target, require_timed=True)
        with log.open("a") as f:
            print(json.dumps([i, role, digest(target)]), file=f)
    return True


def validate(p):
    require(
        type(p["schema"]) is int
        and p["schema"] in (1, 2, 3)
        and len(p["binaries"]) == 2
        and p["setup"].strip(),
        "bad plan",
    )
    require(
        len(p["stages"]) == 2
        and all(type(s) == int and 0 <= s < 5 for s in p["stages"]),
        "bad stages",
    )
    require(
        p["sizes"]
        and len(set(p["sizes"])) == len(p["sizes"])
        and all(type(n) is int and n in SIZES for n in p["sizes"]),
        "use distinct supported sizes",
    )
    require(0 not in p["stages"] or 4096 not in p["sizes"], "naive stage skips 4096")
    if p["schema"] == 3:
        persistent.validate(p)
    counts = p["iterations"] if p["schema"] != 1 else [p["iterations"]]
    require(
        12 <= p["blocks"] <= 1000
        and isinstance(counts, list)
        and len(counts) == (len(p["sizes"]) if p["schema"] != 1 else 1)
        and all(type(n) is int and 0 < n <= 100000 for n in counts),
        "bad block/iteration count",
    )
    require(p["blocks"] % 6 == 0, "use a multiple of 6 blocks for balanced ordering")
    require(0 < p["margin"] < 100 and 0 < p["max_abs"] < math.inf, "bad tolerances")


def review(root, *, margin=None, **criteria):
    raw = (root / "plan.json").read_bytes()
    plan_id = hashlib.sha256(raw).hexdigest()
    p = parse(raw.decode())
    validate(p)
    seal = persistent.seal(root, plan_id, p["sizes"]) if p["schema"] == 3 else plan_id
    require((root / "complete").read_text() == seal, "plan changed or run incomplete")
    criteria = plan_criteria(p, criteria, names=set(map(str, p["sizes"])))
    require(
        margin is None or margin == p["margin"],
        "requested margin differs from the collection plan",
    )
    orders = list(schedule(p["blocks"], p["seed"]))
    if p["schema"] == 3:
        samples = persistent.read(root, p, orders, ROLES)
        if samples is None:
            return 1
        return evaluate(
            samples, p["margin"], orders=[roles for _, roles in orders], **criteria
        )
    lines = (root / "order.jsonl").read_text().splitlines()
    expected = list(observations(p))
    require(len(lines) == len(expected), "incomplete or extra observations")
    require(
        {f.name for f in root.glob("*.csv")} == {obs[-1] for obs in expected},
        "extra or missing CSV",
    )
    samples = {n: [[], [], []] for n in p["sizes"]}
    devices = set()
    failures = 0
    worst = {}
    exact = set()
    for (i, role, sizes, _, name), line in zip(expected, lines):
        path = root / name
        require(
            parse(line) == [i, role, digest(path)],
            f"order or file changed at {path}",
        )
        stage = STAGES[p["stages"][int(role == "candidate")]]
        data = read_csv(path, require_timed=True)
        require(
            set(data) == {((n, n, n), s) for n in sizes for s in (stage, "5_cublas")},
            f"{path}: wrong stages or shape coverage",
        )
        for n in sizes:
            ms, checks, gpu = data[(n, n, n), stage]
            devices.add(gpu)
            for phase, (rel, absolute) in checks.items():
                if rel == absolute == 0:
                    exact.add(n)
                for metric, value in (("relative", rel), ("absolute", absolute)):
                    if metric not in worst or value > worst[metric][0]:
                        worst[metric] = (value, path.name, n, phase)
                if rel >= 1e-4 or absolute > p["max_abs"]:
                    failures += 1
            samples[n][ROLES.index(role)].append(ms)
    require(len(devices) == 1, "GPU changed between runs")
    print(
        f"GPU: {devices.pop()} · {p['setup']} · stages {p['stages']} · {p['iterations']} iterations"
    )
    if exact:
        print("Exact matches reported at", sorted(exact), "— verify independently.")
    for metric, (value, file, size, phase) in worst.items():
        rule = "< 0.0001" if metric == "relative" else f"<= {p['max_abs']}"
        print(
            f"Peak {metric} error {value} (required {rule}) in {file}, size {size}, {phase}."
        )
    if failures:
        print(f"Numerical check failed. Failed output checks: {failures}.")
        return 1
    print("Reported output checks passed for all stages under test.")
    return evaluate(
        samples, p["margin"], orders=[roles for _, roles in orders], **criteria
    )


def read_blocks(path):
    return timing.import_blocks(path)[0]


def output_options(cmd):
    cmd.add_argument("--brief", action="store_true", help="short timing summary")
    cmd.add_argument(
        "--card", type=Path, metavar="FILE.svg", help="save a new timing card"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="action", required=True)
    output_options(
        sub.add_parser("demo", help="replay recorded RTX 4060 Ti timings offline")
    )
    sub.add_parser(
        "order-demo", help="replay identical GPU work with two labelings (exit 2)"
    )
    plan = sub.add_parser(
        "plan", help="estimate measurement count and time before running"
    )
    plan.add_argument("--cases", type=int, required=True)
    plan.add_argument("--ms-per-run", type=float)
    plan.add_argument("--max-mean", type=float)
    plan.add_argument("--max-p95", type=float)
    sub.add_parser("audit").add_argument("file", type=Path)
    review_cmd = sub.add_parser("review")
    review_cmd.add_argument("directory", type=Path)
    review_cmd.add_argument(
        "--margin", type=float, help="require this exact margin in the saved plan"
    )
    h = sub.add_parser(
        "hf", help="audit two Hugging Face Kernels JSONL exports offline"
    )
    h.add_argument("base", type=Path)
    h.add_argument("candidate", type=Path)
    h.add_argument("--threshold", type=float, default=5)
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
    c.add_argument(
        "--persistent",
        type=Path,
        metavar="RUNNER",
        help="use a combined CUDA runner with two kernels.cu source paths",
    )
    c.add_argument(
        "--variants",
        type=int,
        nargs=2,
        choices=(0, 1),
        help="source slots for baseline and candidate (default 0 1)",
    )
    c.add_argument(
        "--runner-timeout",
        type=int,
        help="persistent timeout per size in seconds (default 900)",
    )
    c.add_argument("--stages", type=int, nargs=2, required=True)
    c.add_argument("--setup", required=True)
    c.add_argument("--max-abs", type=float, required=True)
    c.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    counts = c.add_mutually_exclusive_group()
    counts.add_argument("--iterations", type=int, default=20)
    counts.add_argument(
        "--iterations-by-size",
        type=int,
        nargs="+",
        help="one fixed launch count per size in --sizes order, each size timed separately",
    )
    for name, default in {
        "blocks": 24,
        "seed": 42,
        "margin": 2.0,
    }.items():
        c.add_argument("--" + name, type=type(default), default=default)
    for cmd in (b, k):
        cmd.add_argument(
            "--strict-order",
            action="store_true",
            help="require balanced execution positions",
        )

    for cmd in (c, b, k, review_cmd, *hf_runs.register(sub)):
        output_options(cmd)
        cmd.add_argument(
            "--max-mean", type=float, help="maximum observed mean increase (%%)"
        )
        cmd.add_argument(
            "--max-p95",
            type=float,
            help="maximum observed p95 increase (%%), 100+ blocks",
        )
        cmd.add_argument(
            "--engine", help="path to a trusted Jitternaut Rust executable"
        )
        cmd.add_argument(
            "--require-faster",
            action="append",
            default=[],
            metavar="CASE",
            help="require a clear improvement for this case, repeatable",
        )
        cmd.add_argument(
            "--require-tie",
            action="append",
            default=[],
            metavar="CASE",
            help="require this control case to be within margin, repeatable",
        )
        cmd.add_argument(
            "--require-case",
            action="append",
            default=[],
            metavar="CASE",
            help="require coverage of this case, repeatable",
        )
    args = ap.parse_args()
    if args.action == "plan":
        plan = timing.measurement_plan(
            args.cases,
            max_mean=args.max_mean,
            max_p95=args.max_p95,
            ms_per_run=args.ms_per_run,
        )
        print(
            f"Minimum {plan['minimum_blocks']} blocks. Balanced design uses {plan['balanced_blocks']} blocks per case and {plan['measurements']} total measurements."
        )
        if plan["seconds"] is not None:
            print(
                f"Estimated timed work {plan['seconds']:.3g} s, excluding warmup, checks and setup."
            )
        print(
            "This is the minimum for the policy, not a guarantee of statistical power."
        )
        return 0
    if args.action in ("demo", "order-demo"):
        from zipfile import ZipFile
        from zipimport import zipimporter

        fixture = (
            "examples/rtx4060ti.json"
            if args.action == "demo"
            else "calibration/order_bias.csv"
        )
        if isinstance(__loader__, zipimporter):
            with ZipFile(__loader__.archive) as bundle:
                text = bundle.read(fixture).decode()
        else:
            text = (Path(__file__).resolve().parent / fixture).read_text()
        if args.action == "order-demo":
            if __package__:
                from .order_demo import replay
            else:
                from order_demo import replay
            return replay(text)
        print(
            "Recorded RTX 4060 Ti timings only. No GPU or correctness test runs here."
        )
        data = parse(text)
        return evaluate(
            {name: tuple(case[key] for key in ROLES) for name, case in data.items()},
            2.0,
            faster=("1024", "2048"),
            brief=args.brief,
            card=args.card,
        )
    if args.action in ("collect", "blocks", "timings", "review", "hf-run", "hf-review"):
        criteria = {
            "faster": args.require_faster,
            "required": args.require_case,
            "ties": args.require_tie,
            "engine": args.engine,
            "max_mean": args.max_mean,
            "max_p95": args.max_p95,
            "brief": args.brief,
            "card": args.card,
        }
    if args.action in ("hf-run", "hf-review"):
        return hf_runs.run_hf(args, schedule, evaluate, digest, **criteria)
    if args.action == "hf":
        return audit_hf(args.base, args.candidate, args.threshold)
    if args.action in ("blocks", "timings"):
        if args.action == "blocks":
            samples, orders = timing.import_blocks(
                args.file, strict_order=args.strict_order
            )
        else:
            samples, orders = timing.import_timings(
                parse(args.file.read_text()), args.keys, strict_order=args.strict_order
            )
        print("Timing only, in milliseconds. Check output correctness separately.")
        return evaluate(samples, args.margin, orders=orders, **criteria)
    if args.action == "collect":
        if args.iterations_by_size is not None:
            args.iterations = args.iterations_by_size
        return collect(args, **criteria)
    if args.action == "review":
        return review(args.directory, margin=args.margin, **criteria)
    return audit(args.file)


def cli():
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


if __name__ == "__main__":
    cli()

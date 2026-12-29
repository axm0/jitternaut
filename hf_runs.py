"""Collect trusted local Hugging Face kernels, or replay JSONL without executing them."""

import json
import secrets
import shutil
import subprocess
from pathlib import Path

if __package__:
    from .evidence import parse
    from .hf_audit import CONTEXT, read_run
    from .timing import plan_criteria
else:
    from evidence import parse
    from hf_audit import CONTEXT, read_run
    from timing import plan_criteria


def register(sub):
    run = sub.add_parser(
        "hf-run", help="benchmark two trusted local kernel directories"
    )
    run.add_argument("directory", type=Path)
    run.add_argument("base", type=Path)
    run.add_argument("candidate", type=Path)
    run.add_argument("--runner", default="kernels")
    run.add_argument("--seed", type=int)
    run.add_argument("--blocks", type=int, default=24)
    run.add_argument("--iterations", type=int, default=100)
    run.add_argument("--warmup", type=int, default=10)
    replay = sub.add_parser("hf-review", help="replay a saved hf-run offline")
    replay.add_argument("directory", type=Path)
    run.add_argument("--margin", type=float, default=2)
    replay.add_argument(
        "--margin",
        type=float,
        help="require the saved margin, or set it for a legacy plan without one",
    )
    return run, replay


def run_hf(args, schedule, compare, digest, **criteria):
    root = args.directory
    collecting = args.action == "hf-run"
    meta = root / "plan.json"
    if collecting:
        runner = shutil.which(args.runner)
        if not runner:
            raise ValueError(
                "install the JSONL-capable kernels CLI or specify --runner"
            )
        paths = [x.resolve(strict=True) for x in (args.base, args.candidate)]
        if not all(x.is_dir() for x in paths):
            raise ValueError("expected two local directories")
        plan = {
            "schema": "hf-1",
            "margin": args.margin,
            "seed": args.seed if args.seed is not None else secrets.randbits(32),
            "blocks": args.blocks,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "runner_sha256": digest(Path(runner)),
        }
    else:
        plan = parse(meta.read_text())
        manifest = parse((root / "complete.json").read_text())
        if manifest["plan"] != digest(meta):
            raise ValueError("plan changed")
    margin = plan.get("margin", 2 if args.margin is None else args.margin)
    if args.margin is not None and args.margin != margin:
        raise ValueError("requested margin differs from collection plan")
    criteria = plan_criteria(plan, criteria, collecting=collecting)
    blocks = plan["blocks"]
    if (
        plan["schema"] != "hf-1"
        or any(
            type(plan[k]) is not int for k in ("blocks", "iterations", "warmup", "seed")
        )
        or not 12 <= blocks <= 996
        or blocks % 6
        or plan["iterations"] < 1
        or plan["warmup"] < 0
        or type(margin) not in (float, int)
        or not 0 < margin < 100
    ):
        raise ValueError("invalid settings, use 12 to 996 blocks in multiples of six")
    orders = list(schedule(blocks, plan["seed"]))
    order = [(i, role) for i, roles in orders for role in roles]
    if collecting:
        root.mkdir(parents=True, exist_ok=False)
        meta.write_text(json.dumps(plan, indent=2))
        manifest = {"plan": digest(meta), "runs": []}
    elif len(manifest["runs"]) != len(order):
        raise ValueError("wrong number of runs")

    ids = set()
    revisions = {}
    samples = {}
    for idx, (i, role) in enumerate(order):
        side = int(role == "candidate")
        file = root / f"{i:03}-{role}.jsonl"
        if collecting:
            if file.exists():
                raise ValueError("unexpected pre-existing output")
            cmd = [
                runner,
                "benchmark",
                str(paths[side]),
                "--iterations",
                str(plan["iterations"]),
                "--warmup",
                str(plan["warmup"]),
                "--output",
                str(file.resolve()),
            ]
            subprocess.run(cmd, check=True, timeout=900, stdout=subprocess.DEVNULL)
        entry = [file.name, digest(file)]
        if collecting:
            manifest["runs"].append(entry)
        elif manifest["runs"][idx] != entry:
            raise ValueError(f"{file.name}: order or content changed")
        run_id, rows = read_run(file)
        if run_id in ids:
            raise ValueError(f"{file.name}: reused run ID")
        ids.add(run_id)
        if not idx:
            first = rows
            names = {".".join(k) for k in rows}
            if len(names) != len(rows) or 2**blocks < 120 * len(rows):
                raise ValueError(
                    "ambiguous case names or too few blocks for workload count"
                )
            if collecting:
                plan_criteria(plan, criteria, names=names)
            samples = {name: ([], [], []) for name in names}
        if rows.keys() != first.keys():
            raise ValueError(f"{file.name}: workload coverage changed")
        for key, row in rows.items():
            name = ".".join(key)
            label = f"{file.name} {name}"
            if not isinstance(row.get("params"), dict) or not row["params"]:
                raise ValueError(f"{label}: missing workload parameters")
            if row.get("verified") is False:
                print(f"{label}: runner verification failed")
                return 1
            if row.get("verified") is not True or row.get("gpu_throttled") is True:
                raise ValueError(f"{label}: unverified or throttled")
            sha = row.get("kernel_sha")
            if (
                not isinstance(sha, str)
                or not sha
                or not row.get("benchmark_sha")
                or sha != revisions.setdefault(side, sha)
            ):
                raise ValueError(f"{label}: missing or changed revision")
            if (
                row.get("iterations") != plan["iterations"]
                or row.get("warmup") != plan["warmup"]
            ):
                raise ValueError(f"{label}: wrong iteration or warmup count")
            changed = [k for k in CONTEXT if row.get(k) != first[key].get(k)]
            if changed:
                raise ValueError(f"{label}: changed {', '.join(changed)}")
            samples[name][("base", "control", "candidate").index(role)].append(
                row["wall_median_ms"]
            )
    if {p.name for p in root.glob("*.jsonl")} != {n for n, _ in manifest["runs"]}:
        raise ValueError("extra or missing output files")
    if collecting:
        if (
            digest(meta) != manifest["plan"]
            or digest(Path(runner)) != plan["runner_sha256"]
            or any(digest(root / n) != h for n, h in manifest["runs"])
        ):
            raise ValueError("collection changed during execution")
        (root / "complete.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"HF wall medians (ms), seed {plan['seed']}. Verification flags are runner-reported."
    )
    if revisions[0] == revisions[1]:
        print("Same reported kernel revision. Treat this as a repeatability check.")
        if criteria.get("faster"):
            raise ValueError("a speedup claim requires distinct kernel revisions")
    return compare(samples, margin, orders=[roles for _, roles in orders], **criteria)

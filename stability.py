"""Run or audit a fixed interleaved CPU calibration, retaining every observation."""

import argparse
import csv
import hashlib
import itertools
import json
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from sensitivity import EFFECTS, ORDERS, rows
from timing import reference

LENGTHS = (128, 512, 2048)


def schedule():
    orders = list(itertools.permutations(LENGTHS)) * 2
    random.Random(205).shuffle(orders)
    for launch, order in enumerate(orders):
        for inner in order:
            yield launch, inner


def collect(root, interval=0):
    if interval < 0:
        raise ValueError("interval must be nonnegative")
    root.mkdir(parents=True, exist_ok=False)
    binary = Path("target/release/examples/sensitivity")

    def digest():
        return hashlib.sha256(binary.read_bytes()).hexdigest()

    identity = digest()
    plan = {
        "binary": identity,
        "interval_s": interval,
        "orders": list(schedule()),
        "start": time.time(),
        "blocks": 48,
        "margin": 2,
    }
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    start = time.monotonic()
    with (root / "progress.log").open("x") as log:
        for index, group in itertools.groupby(plan["orders"], lambda x: x[0]):
            if interval:
                target = start + index * interval
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                if time.monotonic() - target >= min(60, interval):
                    raise RuntimeError(
                        f"missed launch {index}, stopping without catch-up"
                    )
            for launch, inner in group:
                if digest() != identity:
                    raise RuntimeError("benchmark executable changed during collection")
                print(time.time(), launch, inner, "start", file=log, flush=True)
                with (root / f"{inner}-{launch}.jsonl").open("x") as out:
                    subprocess.run(
                        [str(binary), "stability", str(launch), str(inner)],
                        stdout=out,
                        check=True,
                        timeout=60,
                    )
                print(time.time(), launch, inner, "done", file=log, flush=True)
    if digest() != identity:
        raise RuntimeError("benchmark executable changed during collection")


def replay_pair(row):
    if "paced" in row or row["seed"] != 856234 + row["launch"]:
        raise ValueError("unexpected measurement protocol")
    wall = row["wall"]
    thread = row["thread"]
    orders = row["order"]
    if len(orders) != 48 or len(wall) != 2 or len(thread) != 2:
        raise ValueError("incomplete pair")
    for i in range(0, 48, 6):
        group = orders[i : i + 6]
        if Counter(x[0] for x in group) != {0: 3, 1: 3} or any(
            {tuple(x[j]) for x in group} != ORDERS for j in (1, 2)
        ):
            raise ValueError("unbalanced order")
    for data in (wall, thread):
        if any(len(side) != 48 or any(len(t) != 3 for t in side) for side in data):
            raise ValueError("bad timing shape")
    if any(type(v) != int or v < 0 for side in thread for t in side for v in t):
        raise ValueError("invalid thread time")
    result = reference(
        {
            "schema": 2,
            "required": [],
            "faster": [],
            "ties": ["sentinel"],
            "margin": 2,
            "cases": [
                {"name": name, "blocks": xs}
                for name, xs in zip(("sentinel", "test"), wall, strict=True)
            ],
        }
    )
    if (
        result["exit"] != row["exit"]
        or [r["verdict"] for r in result["cases"]] != row["verdict"]
    ):
        raise ValueError("Rust and Python disagree")
    return result["cases"]


def write_launches(counts, stream):
    """Each row includes every trial, even when the unchanged case failed."""
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "launch",
            "inner",
            "work_pct",
            "trials",
            "control_ties",
            "faster",
            "slower",
            "within_margin",
            "review",
            "faster_and_control_tied",
            "within_margin_and_control_tied",
        ]
    )
    for (launch, inner, effect), outcomes in sorted(counts.items()):
        total = outcomes.total()
        by_status = Counter()
        for (tied, status), n in outcomes.items():
            by_status[status] += n
        writer.writerow(
            [
                launch,
                inner,
                effect,
                total,
                sum(n for (tied, _), n in outcomes.items() if tied),
                by_status["faster"],
                by_status["slower"],
                by_status["within margin"],
                total
                - sum(by_status[key] for key in ("faster", "slower", "within margin")),
                outcomes[True, "faster"],
                outcomes[True, "within margin"],
            ]
        )


def summarize(root, *, by_launch=False):
    launches = {}
    seen = set()
    counts = Counter()
    stable = Counter()
    control = Counter()
    slow = Counter()
    qos = set()
    pairing = {}
    baseline = {n: [] for n in LENGTHS}
    expected = {
        (launch, inner, trial, effect)
        for launch, inner in schedule()
        for trial in range(10)
        for effect in EFFECTS
    }
    for launch, inner in schedule():
        for row in rows(root / f"{inner}-{launch}.jsonl"):
            effect = row["work_pct"]
            key = (launch, inner, row["trial"], effect)
            if (
                (row["launch"], row["inner"]) != (launch, inner)
                or key not in expected
                or key in seen
            ):
                raise ValueError("unexpected trial")
            seen.add(key)
            aa, test = replay_pair(row)
            qos.add(row["qos"])
            if (
                pairing.setdefault((launch, key[2], effect), row["order"])
                != row["order"]
            ):
                raise ValueError("unmatched schedules")
            control[inner, aa["verdict"]] += 1
            slow[inner] += aa["slow_blocks"]
            good = aa["verdict"] == "within margin"
            launches.setdefault((launch, inner, effect), Counter())[
                good, test["verdict"]
            ] += 1
            counts[inner, effect, test["verdict"]] += 1
            if good:
                stable[inner, effect, test["verdict"]] += 1
            for w, t in zip(row["wall"][0], row["thread"][0], strict=True):
                baseline[inner].extend(zip(w, t, strict=True))
    if seen != expected:
        raise ValueError("incomplete run")
    if by_launch:
        write_launches(launches, sys.stdout)
        return
    print("Observed thread QoS codes (0 if unavailable)", sorted(qos))
    for inner, data in baseline.items():
        print(
            inner,
            "A/A results out of 720",
            {v: n for (k, v), n in control.items() if k == inner},
        )
        print(
            "Control candidate over both baselines by more than 2% in",
            slow[inner],
            "of 34560 blocks",
        )
        med = statistics.median(w for w, _ in data)
        spikes = [(w, t) for w, t in data if w >= 2 * med]
        print(
            f"{inner} steps, baseline median {med:.0f} ns, {len(spikes)} observations >= 2x median"
        )
        if all(t for _, t in data):
            print(
                "Of those, wall minus thread time exceeded half the duration in",
                sum(w > 2 * t for w, t in spikes),
            )
        for effect in EFFECTS:

            def subset(counter, inner=inner, effect=effect):
                return {
                    v: n
                    for (i, e, v), n in counter.items()
                    if (i, e) == (inner, effect)
                }

            print(
                effect,
                "all out of 120",
                subset(counts),
                "also passed A/A",
                subset(stable),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--collect", action="store_true")
    cli.add_argument(
        "--by-launch",
        action="store_true",
        help="emit CSV counts for every process and workload change",
    )
    cli.add_argument(
        "--interval-seconds",
        type=int,
        help="space the starts of the 12 launch groups during collection",
    )
    args = cli.parse_args()
    if args.interval_seconds is not None and (
        not args.collect or args.interval_seconds < 0
    ):
        cli.error("--interval-seconds requires --collect and a nonnegative interval")
    if args.collect:
        collect(args.directory, args.interval_seconds or 0)
    summarize(args.directory, by_launch=args.by_launch)

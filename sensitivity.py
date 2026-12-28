"""Check the fixed sensitivity study and replay its CPU timings in Python."""

import argparse
import itertools
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from evidence import parse
from timing import reference

EFFECTS = (-5, -3, -2, 0, 3, 5)
ORDERS = set(itertools.permutations(range(3)))
VERDICTS = {
    "faster",
    "slower",
    "tail risk",
    "noisy control",
    "inconclusive",
    "within margin",
}


def rows(path):
    with path.open() as source:
        for line in source:
            yield parse(line)


def replay(row, key):
    orders, blocks = row["order"], row["ns"]
    if (
        len(orders) != 48
        or len(blocks) != 48
        or any(set(map(tuple, orders[i : i + 6])) != ORDERS for i in range(0, 48, 6))
    ):
        raise ValueError(f"unbalanced schedule {key}")
    study = {
        "schema": 2,
        "margin": 2,
        "required": [],
        "faster": [],
        "cases": [{"name": "single", "blocks": blocks}],
    }
    report = reference(study)
    return report["cases"][0]["verdict"]


def check_layout(data):
    counts = defaultdict(Counter)
    by_launch = Counter()
    expected = {
        (launch, a, b)
        for launch in range(10)
        for index in (1, 2, 3)
        for a, b in [(0, index), (index, 0)]
    }
    for row in data:
        pair = row["base"], row["candidate"]
        key = (row["launch"], *pair)
        by_launch[key] += 1
        verdict = replay(row, key)
        if verdict != row["verdict"]:
            raise ValueError(f"layout disagreement at {key}")
        counts[pair][verdict] += 1
    if set(by_launch) != expected or set(by_launch.values()) != {5}:
        raise ValueError("incomplete layout experiment")
    for pair in sorted(counts):
        print("Layout", pair, dict(counts[pair]))


def check_cpu(data, launches=False):
    per_launch = defaultdict(Counter)
    injected = defaultdict(Counter)
    seen = set()
    counts = defaultdict(Counter)
    changes = defaultdict(list)
    expected = set(itertools.product(range(100), EFFECTS))
    for row in data:
        effect = row["work_pct"]
        key = row["trial"], effect
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate trial {key}")
        seen.add(key)
        verdict = replay(row, key)
        blocks = row["ns"]
        if verdict != row["verdict"]:
            raise ValueError(f"Rust and Python disagree at {key}")
        counts[effect][verdict] += 1
        per_launch[key[0] // 10][effect, verdict] += 1
        if effect == 0:
            # Preserve whole blocks and their original ordering, including interruptions.
            for shift in (-5, -3, 3, 5):
                shifted = [[a, b, c * (1 + shift / 100)] for a, b, c in blocks]
                injected[shift][replay({**row, "ns": shifted}, key)] += 1
        changes[effect].extend(100 * (c / ((a + b) / 2) - 1) for a, b, c in blocks)
    if seen != expected:
        raise ValueError("incomplete CPU experiment")
    for effect in EFFECTS:
        print(
            f"{effect:+}% work, median time change {statistics.median(changes[effect]):+.3f}%, {dict(counts[effect])}"
        )

    if launches:
        for i in sorted(per_launch):
            print(
                "launch",
                i,
                "directional hits (-5,-3,+3,+5)",
                [
                    per_launch[i][x, "faster" if x < 0 else "slower"]
                    for x in (-5, -3, 3, 5)
                ],
            )
    for shift in sorted(injected):
        print("Injected into unchanged timings", shift, dict(injected[shift]))


def check_sim(data):
    expected = set(itertools.product((0.5, 1, 2, 3), (24, 48, 96, 192), EFFECTS))
    results = {}
    for row in data:
        key = row["noise_pct"], row["blocks"], row["time_pct"]
        counts = row["counts"]
        if (
            key not in expected
            or key in results
            or set(counts) - VERDICTS
            or any(type(x) != int or x < 0 for x in counts.values())
            or sum(counts.values()) != 1000
        ):
            raise ValueError(f"invalid simulation cell {key}")
        results[key] = counts
    if set(results) != expected:
        raise ValueError("incomplete simulation")
    print("Log SD %, blocks, then faster/slower counts per 1000 at", EFFECTS)
    for noise, n in sorted({(a, b) for a, b, _ in results}):
        cells = []
        for effect in EFFECTS:
            c = results[noise, n, effect]
            cells.append(f"{c.get('faster', 0)}/{c.get('slower', 0)}")
        print(noise, n, *cells)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("simulation", type=Path)
    cli.add_argument("cpu", type=Path, nargs="+")
    cli.add_argument("--layout", type=Path)
    cli.add_argument("--repeat", type=Path)
    args = cli.parse_args()
    if args.repeat:
        print(args.repeat)
        check_cpu(rows(args.repeat), launches=True)
    if args.layout:
        check_layout(rows(args.layout))
    check_sim(rows(args.simulation))
    for file in args.cpu:
        print(file)
        check_cpu(rows(file))

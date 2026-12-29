"""Replay the two labelings from recorded positions, without PyTorch."""

import csv
from collections import defaultdict
from io import StringIO
from statistics import median

if __package__:
    from . import timing
else:
    import timing

ROLES = ("base", "control", "candidate")


def replay(text):
    runs = defaultdict(list)
    with StringIO(text) as f:
        for row in csv.DictReader(f):
            runs[int(row["gap_ms"]), int(row["trial"])].append(row)
    status = 0
    print("Identical RTX 4060 Ti matrix multiplies. Negative values mean less time.")
    print("Same measurements, different labels. Only balanced order is evaluated.")
    print("Gap ms  Trial  Last vs first  Last vs best  Balanced   Decision")
    for (gap, trial), rows in sorted(runs.items()):
        samples = {role: [] for role in ROLES}
        orders = []
        naive, fixed = [], []
        for row in rows:
            times = [float(row[k]) for k in ("first_ms", "second_ms", "third_ms")]
            naive.append(100 * (times[2] / times[0] - 1))
            fixed.append(100 * (times[2] / min(times[:2]) - 1))
            order = row["balanced_order"].split(",")
            for role, duration in zip(order, times, strict=True):
                samples[role].append(duration)
            orders.append(order)
        result = timing.compare(
            {"mm": tuple(samples.values())},
            2,
            orders=orders,
            strict_order=True,
            faster=["mm"],
            return_report=True,
        )
        status = 1 if 1 in (status, result["exit"]) else max(status, result["exit"])
        case = result["cases"][0]
        print(
            f"{gap:6} {trial:6} {median(naive):+13.3f}% {median(fixed):+12.3f}% "
            f"{case['vs_fastest']['median']:+8.3f}%   {case['verdict']}"
        )

    print("Tail risk means the slow blocks triggered review. No speedup established.")
    return status

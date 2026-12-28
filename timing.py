"""Fixed-horizon timing policy and subprocess boundary for the native engine."""

import json
import math
import subprocess
import sys

from evidence import parse


def middle(ordered):
    n = len(ordered)
    a, b = ordered[(n - 1) // 2], ordered[n // 2]
    if max(abs(a), abs(b)) <= sys.float_info.max / 2:
        return (a + b) / 2
    return a / 2 + b / 2


def interval(xs, comparisons):
    n = len(xs)
    tail = 0
    for k in range(n // 2):
        tail += math.comb(n, k)
        if 40 * comparisons * tail > 2**n:
            break
    if not k:
        raise ValueError("too few independent blocks for simultaneous intervals")
    ordered = sorted(xs)
    return middle(ordered), ordered[k - 1], ordered[-k]


def valid_time(x):
    return type(x) in (float, int) and 0 < x <= sys.float_info.max


def reference(study):
    if study["schema"] != 2 or not study["cases"]:
        raise ValueError("invalid study")
    margin = study["margin"]
    n = len(study["cases"][0]["blocks"])
    if type(margin) not in (float, int) or not 0 < margin < 100 or not 12 <= n <= 1000:
        raise ValueError("invalid margin or sample size")
    names = {case["name"] for case in study["cases"]}
    if (
        len(names) != len(study["cases"])
        or any(not name.strip() for name in names)
        or (set(study["required"]) | set(study["faster"])) - names
    ):
        raise ValueError("invalid case coverage")
    findings = []
    targets = set(study["faster"])
    status = 0
    for case in study["cases"]:
        if len(case["blocks"]) != n or not all(
            valid_time(x) for block in case["blocks"] for x in block
        ):
            raise ValueError("invalid timing blocks")

        def change(a, b, denominator):
            d = (b - a) / denominator * 100
            if not math.isfinite(d):
                raise ValueError("invalid ratio")
            if abs(abs(d) - margin) <= 400 * sys.float_info.epsilon:
                return math.copysign(margin, d)
            return d

        def bounds(values):
            return dict(
                zip(
                    ("median", "low", "high"),
                    interval(values, 3 * len(study["cases"])),
                    strict=True,
                )
            )

        def within(ci):
            return -margin <= ci["low"] and ci["high"] <= margin

        controls, fastest, slowest = [], [], []
        for a, b, candidate in case["blocks"]:
            lo, hi = sorted((a, b))
            controls.append(change(a, b, lo))
            fastest.append(change(lo, candidate, lo))
            slowest.append(change(hi, candidate, hi))
        aa, ab, cb = bounds(controls), bounds(fastest), bounds(slowest)
        spread = sorted(map(abs, controls))
        outside = sum(v > margin for v in spread)
        direction = None
        slow_blocks = sum(v > margin for v in slowest)
        worst = max(slowest)
        veto = slow_blocks * 10 > n or worst >= 100
        if cb["low"] > margin:
            direction = "slower"
        elif ab["high"] < -margin:
            direction = "faster"
        if direction == "slower":
            verdict = "slower"
        elif veto:
            verdict = "tail risk"
        elif direction == "faster":
            verdict = "faster"
        elif not within(aa) or outside * 10 > n:
            verdict = "noisy control"
        elif within(ab) and within(cb):
            verdict = "within margin"
        else:
            verdict = "inconclusive"
        if verdict == "slower":
            status = 1
        elif verdict == "faster":
            targets.discard(case["name"])
        elif verdict != "within margin" and not status:
            status = 2
        findings.append(
            {
                "name": case["name"],
                "control": aa,
                "vs_fastest": ab,
                "vs_slowest": cb,
                "outside": outside,
                "slow_blocks": slow_blocks,
                "worst_change": worst,
                "tail_veto": veto,
                "p90_disagreement": spread[math.ceil(0.9 * n) - 1],
                "unstable_interval": not within(aa),
                "unstable_spread": outside * 10 > n,
                "direction": direction,
                "verdict": verdict,
            }
        )
    return {
        "schema": 2,
        "blocks": n,
        "margin": margin,
        "cases": findings,
        "unmet": sorted(targets),
        "exit": status or (2 if targets else 0),
    }


def native(study, engine):
    p = subprocess.run(
        [str(engine)],
        input=json.dumps(study, allow_nan=False),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if p.stderr or p.returncode not in (0, 1, 2):
        raise ValueError(p.stderr.strip() or "native engine failed")
    report = parse(p.stdout)
    if (
        report["schema"] != 2
        or report["exit"] != p.returncode
        or report["margin"] != study["margin"]
        or report["blocks"] != len(study["cases"][0]["blocks"])
        or [r["name"] for r in report["cases"]] != [r["name"] for r in study["cases"]]
    ):
        raise ValueError("inconsistent engine response")
    return report


def render(report):
    n = report["blocks"]
    print(f"Time change, lower is better. {n} blocks, ±{report['margin']:g}% margin.\n")
    print(
        "| Case | Medians (base / repeat / candidate) | Symmetric control | Candidate vs fastest baseline | Candidate vs slowest baseline | Result |"
    )
    print("|---|---:|---:|---:|---:|---|")

    def cell(ci):
        return "{median:+.2f}% [{low:+.2f}, {high:+.2f}]".format(**ci)

    for row in report["cases"]:
        print(
            f"| {row['name']} | {row['times']} | {cell(row['control'])} | {cell(row['vs_fastest'])} | {cell(row['vs_slowest'])} | {row['verdict']} |"
        )
    for row in report["cases"]:
        print(
            f"\n{row['name']} control disagreement p90 {row['p90_disagreement']:.2f}%, {row['outside']}/{n} outside margin."
        )
        print(
            f"Candidate exceeded both baselines by more than the margin in {row['slow_blocks']}/{n} blocks. Worst change vs slower baseline {row['worst_change']:+.2f}%."
        )
        if row["verdict"] == "tail risk":
            print(
                "Review required. More than 10% of blocks exceeded the margin or at least one took twice as long as both baselines."
            )
        if row["unstable_interval"] or row["unstable_spread"]:
            print("Warning: noisy control.")
            if row["verdict"] == "faster":
                print(
                    "Speedup accepted despite noise. The interval clears the margin against the faster baseline in each block."
                )
            if row["unstable_spread"]:
                print(
                    "Frequent disagreement. Check competing jobs, clocks and temperature before retesting."
                )
            if row["unstable_interval"]:
                print(
                    "Control interval exceeds the margin. Check order effects and plan a fresh fixed-size run."
                )
    if report["unmet"]:
        print("Speedup not established for", ", ".join(report["unmet"]))
    return report["exit"]


def compare(samples, margin, *, faster=(), required=(), engine=None):
    if engine == "":
        raise ValueError("empty engine path")
    if type(margin) not in (float, int) or not 0 < margin < 100 or not samples:
        raise ValueError("invalid margin or empty study")
    names = set(map(str, samples))
    if len(names) != len(samples) or any(not name.strip() for name in names):
        raise ValueError("duplicate or empty case")
    missing = (set(faster) | set(required)) - names
    if missing:
        raise ValueError(f"missing required cases: {sorted(missing)}")
    study = {
        "schema": 2,
        "margin": margin,
        "required": list(required),
        "faster": list(faster),
        "cases": [],
    }
    count = None
    for name, series in sorted(samples.items()):
        if len(series) != 3:
            raise ValueError("expected three series")
        for xs in series:
            if (
                not isinstance(xs, list)
                or not 12 <= len(xs) <= 1000
                or count not in (None, len(xs))
            ):
                raise ValueError(f"{name}: expected 12 to 1000 matching blocks")
            count = len(xs)
            if not all(valid_time(x) for x in xs):
                raise ValueError(f"{name}: invalid time")
        study["cases"].append(
            {"name": str(name), "blocks": list(zip(*series, strict=True))}
        )
    report = native(study, engine) if engine is not None else reference(study)
    for row, series in zip(report["cases"], sorted(samples.items()), strict=True):
        row["times"] = " / ".join(f"{middle(sorted(x)):.5g}" for x in series[1])
    return render(report)

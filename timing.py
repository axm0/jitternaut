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


def reference(study):
    margin = study["margin"]
    n = len(study["cases"][0]["blocks"])
    findings = []
    targets = set(study["faster"])
    status = 0
    for case in study["cases"]:

        def changes(left, right, blocks=case["blocks"]):
            result = []
            for block in blocks:
                a, b = block[left], block[right]
                d = (b - a) / (min(a, b) if right == 1 else a) * 100
                if not math.isfinite(d):
                    raise ValueError("invalid ratio")
                if abs(abs(d) - margin) <= 400 * sys.float_info.epsilon:
                    d = math.copysign(margin, d)
                result.append(d)
            return result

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

        controls = changes(0, 1)
        aa, ab, cb = bounds(controls), bounds(changes(0, 2)), bounds(changes(1, 2))
        spread = sorted(map(abs, controls))
        outside = sum(v > margin for v in spread)
        direction = None
        if min(ab["low"], cb["low"]) > margin:
            direction = "slower"
        elif max(ab["high"], cb["high"]) < -margin:
            direction = "faster"
        if not within(aa) or outside * 10 > n:
            verdict = "noisy control"
        elif direction:
            verdict = direction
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
                "vs_base": ab,
                "vs_repeat": cb,
                "outside": outside,
                "p90_disagreement": spread[math.ceil(0.9 * n) - 1],
                "unstable_interval": not within(aa),
                "unstable_spread": outside * 10 > n,
                "direction": direction,
                "verdict": verdict,
            }
        )
    return {
        "schema": 1,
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
        report["schema"] != 1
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
        "| Case | Medians (base / repeat / candidate) | Symmetric control | Candidate vs base | Candidate vs control | Result |"
    )
    print("|---|---:|---:|---:|---:|---|")

    def cell(ci):
        return "{median:+.2f}% [{low:+.2f}, {high:+.2f}]".format(**ci)

    for row in report["cases"]:
        print(
            f"| {row['name']} | {row['times']} | {cell(row['control'])} | {cell(row['vs_base'])} | {cell(row['vs_repeat'])} | {row['verdict']} |"
        )
    for row in report["cases"]:
        print(
            f"\n{row['name']} control disagreement p90 {row['p90_disagreement']:.2f}%, {row['outside']}/{n} outside margin."
        )
        if row["verdict"] == "noisy control":
            if row["direction"]:
                word = "less" if row["direction"] == "faster" else "longer"
                print(f"Candidate took {word} than both baselines. Direction only.")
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
    if not 0 < margin < 100 or not samples:
        raise ValueError("invalid margin or empty study")
    names = set(map(str, samples))
    if len(names) != len(samples) or any(not name.strip() for name in names):
        raise ValueError("duplicate or empty case")
    missing = (set(faster) | set(required)) - names
    if missing:
        raise ValueError(f"missing required cases: {sorted(missing)}")
    study = {
        "schema": 1,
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
            if not all(
                type(x) in (float, int) and math.isfinite(x) and x > 0 for x in xs
            ):
                raise ValueError(f"{name}: invalid time")
        study["cases"].append(
            {"name": str(name), "blocks": list(zip(*series, strict=True))}
        )
    report = native(study, engine) if engine else reference(study)
    for row, series in zip(report["cases"], sorted(samples.items()), strict=True):
        row["times"] = " / ".join(f"{middle(sorted(x)):.5g}" for x in series[1])
    return render(report)

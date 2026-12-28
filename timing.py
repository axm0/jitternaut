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
    ties = set(study.get("ties", []))
    names = {case["name"] for case in study["cases"]}
    if (
        len(names) != len(study["cases"])
        or any(not name.strip() for name in names)
        or (set(study["required"]) | set(study["faster"]) | ties) - names
        or ties.intersection(study["faster"])
    ):
        raise ValueError("invalid case coverage")
    findings = []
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
        **outcome(study, findings),
    }


def outcome(study, findings):
    """Check case verdicts against the declared targets without recomputing timings."""
    targets = set(study["faster"])
    ties = set(study.get("ties", []))
    status = 0
    for row in findings:
        verdict = row["verdict"]
        if verdict == "slower":
            status = 1
        elif verdict in ("faster", "within margin"):
            if row["tail_veto"]:
                raise ValueError("passing verdict contradicts tail veto")
            (targets if verdict == "faster" else ties).discard(row["name"])
        elif verdict in ("tail risk", "inconclusive", "noisy control"):
            status = status or 2
        else:
            raise ValueError("unknown engine verdict")
    return {
        "unmet": sorted(targets),
        "unmet_ties": sorted(ties),
        "exit": status or (2 if targets or ties else 0),
    }


def native(study, engine):
    if not study.get("ties"):
        study = {k: v for k, v in study.items() if k != "ties"}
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
    if not study.get("ties"):
        report.setdefault("unmet_ties", [])
    elif "unmet_ties" not in report:
        raise ValueError("engine does not support required ties")
    if (
        report["schema"] != 2
        or report["exit"] != p.returncode
        or report["margin"] != study["margin"]
        or report["blocks"] != len(study["cases"][0]["blocks"])
        or [r["name"] for r in report["cases"]] != [r["name"] for r in study["cases"]]
    ):
        raise ValueError("inconsistent engine response")
    expected = outcome(study, report["cases"])
    if any(report[k] != v for k, v in expected.items()):
        raise ValueError("engine summary contradicts case verdicts")
    return report


def order_diagnostics(blocks, orders):
    """Describe validated acquisition order without changing any decision."""
    by_position = [[], [], []]
    drift = []
    worst = []
    for i, ((base, repeat, candidate), order) in enumerate(
        zip(blocks, orders, strict=True)
    ):
        earlier, later = (
            (base, repeat)
            if order.index("base") < order.index("control")
            else (repeat, base)
        )
        fastest, slowest = sorted((base, repeat))
        drift.append((later - earlier) / earlier * 100)
        by_position[order.index("candidate")].append(
            (candidate - fastest) / fastest * 100
        )
        worst.append((candidate - slowest) / slowest * 100)
    if any(len(group) * 3 != len(blocks) for group in by_position):
        raise ValueError("unbalanced candidate positions")
    return {
        "positions": [middle(sorted(group)) for group in by_position],
        "drift": middle(sorted(drift)),
        "worst_block": max(range(len(worst)), key=worst.__getitem__),
    }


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
        if "order" in row:
            info = row["order"]
            positions = " / ".join(f"{v:+.2f}%" for v in info["positions"])
            print(
                f"Median change vs faster baseline with candidate first / middle / last ({n // 3} blocks each): {positions}. Later vs earlier baseline {info['drift']:+.2f}%."
            )
            if row["slow_blocks"]:
                print(f"Largest slowdown in block {info['worst_block']} (zero-based).")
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
    if report.get("unmet_ties"):
        print(
            "Required equivalence not established for", ", ".join(report["unmet_ties"])
        )
    if report["unmet"]:
        print("Speedup not established for", ", ".join(report["unmet"]))
    return report["exit"]


def compare(
    samples, margin, *, faster=(), required=(), ties=(), engine=None, orders=None
):
    if engine == "":
        raise ValueError("empty engine path")
    if type(margin) not in (float, int) or not 0 < margin < 100 or not samples:
        raise ValueError("invalid margin or empty study")
    names = set(map(str, samples))
    if len(names) != len(samples) or any(not name.strip() for name in names):
        raise ValueError("duplicate or empty case")
    missing = (set(faster) | set(required) | set(ties)) - names
    if missing:
        raise ValueError(f"missing required cases: {sorted(missing)}")
    study = {
        "schema": 2,
        "margin": margin,
        "required": list(required),
        "ties": list(ties),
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
    for row, series, case in zip(
        report["cases"], sorted(samples.items()), study["cases"], strict=True
    ):
        if orders is not None:
            row["order"] = order_diagnostics(case["blocks"], orders)
        row["times"] = " / ".join(f"{middle(sorted(x)):.5g}" for x in series[1])
    return render(report)


def plan_criteria(plan, requested, *, collecting=False, names=None):
    """Keep collection requirements on replay. Reviewers may add stricter ones."""
    keys = ("faster", "ties", "required")
    saved = plan.get("criteria", {k: [] for k in keys})
    if not isinstance(saved, dict) or set(saved) != set(keys):
        raise ValueError("invalid plan criteria")
    policy = {}
    for key in keys:
        if not isinstance(saved[key], list) or any(
            not isinstance(v, str) or not v.strip() for v in saved[key]
        ):
            raise ValueError("invalid saved case name")
        supplied = requested.get(key, ())
        if not isinstance(supplied, (list, tuple, set, frozenset)) or any(
            not isinstance(v, str) for v in supplied
        ):
            raise ValueError("expected a collection of case names")
        combined = set(saved[key]).union(supplied)
        if any(not v.strip() for v in combined):
            raise ValueError("empty case name")
        if names is not None and combined - set(names):
            raise ValueError(f"missing required cases: {sorted(combined - set(names))}")
        policy[key] = sorted(combined)
    if set(policy["ties"]).intersection(policy["faster"]):
        raise ValueError("a case cannot require both a speedup and a tie")
    if collecting:
        plan["criteria"] = policy
    return {**requested, **policy}

"""Validate imported measurements and check optional, observed latency budgets."""

import csv
import itertools
import math
from collections import Counter
from fractions import Fraction

ROLES = ("base", "control", "candidate")
P95_MIN = 100  # Five expected samples in the upper 5%, not a confidence bound.


def measurement_plan(cases, *, max_mean=None, max_p95=None, ms_per_run=None):
    """Minimum for simultaneous median intervals and one balanced schedule."""
    if type(cases) is not int or cases < 1:
        raise ValueError("expected a positive number of cases")
    for name, value in (("max_mean", max_mean), ("max_p95", max_p95)):
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"{name} must be a finite nonnegative percentage")
    # Three comparisons per case. At least the first interval term must fit.
    minimum = max(
        12, (120 * cases - 1).bit_length(), P95_MIN if max_p95 is not None else 0
    )
    balanced = (minimum + 5) // 6 * 6
    if balanced > 1000:
        raise ValueError("too many cases for a balanced schedule")
    runs = balanced * cases * 3
    seconds = None
    if ms_per_run is not None:
        if type(ms_per_run) not in (int, float) or ms_per_run <= 0:
            raise ValueError("expected positive milliseconds per run")
        seconds = runs * ms_per_run / 1000
        if not math.isfinite(seconds):
            raise ValueError("invalid runtime estimate")
    return {
        "minimum_blocks": minimum,
        "balanced_blocks": balanced,
        "measurements": runs,
        "seconds": seconds,
    }


def validate_orders(orders, count):
    """Balance is checkable. Randomization and truthful metadata are not."""
    if not isinstance(orders, (list, tuple)) or len(orders) != count:
        raise ValueError("expected one execution order per block")
    frequencies = Counter()
    for order in orders:
        if (
            not isinstance(order, (list, tuple))
            or len(order) != 3
            or any(role not in order for role in ROLES)
        ):
            raise ValueError(
                "execution order must contain base, control and candidate once each"
            )
        frequencies[tuple(order)] += 1
    if not count or any(
        frequencies[p] * 6 != count for p in itertools.permutations(ROLES)
    ):
        raise ValueError(
            "unbalanced execution order, require all six permutations equally often"
        )


def import_blocks(path, *, strict_order=False):
    """Pair by ID even for shuffled CSV rows. Never infer timing order from layout."""
    fields = {"case", "block", "role", "input", "setup", "ms"}
    data = {}
    blocks = set()
    cases = set()
    inputs = {}
    setups = set()
    positions = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or set(header) not in (
            fields,
            fields | {"position"},
        ):
            raise ValueError(
                "expected case, block, role, input, setup, ms and optionally position"
            )
        if strict_order and "position" not in header:
            raise ValueError("--strict-order requires a position column (1, 2 or 3)")
        for row in reader:
            if None in row or not all(v and v.strip() == v for v in row.values()):
                raise ValueError(f"invalid row at line {reader.line_num}")
            case, block, role = row["case"], row["block"], row["role"]
            if role not in ROLES:
                raise ValueError(f"unexpected role {role}")
            key = case, block, role
            if key in data:
                raise ValueError(f"duplicate measurement {key}")
            if inputs.setdefault((case, block), row["input"]) != row["input"]:
                raise ValueError(f"input mismatch for {case}, block {block}")
            if "position" in row:
                pos = row["position"]
                if pos not in ("1", "2", "3") or (case, block, pos) in positions:
                    raise ValueError(
                        f"invalid or duplicate position at line {reader.line_num}"
                    )
                positions[case, block, pos] = role
            data[key] = float(row["ms"])
            cases.add(case)
            blocks.add(block)
            setups.add(row["setup"])
    if len(setups) != 1:
        raise ValueError("need one consistent setup")
    if len(data) != len(blocks) * len(cases) * len(ROLES):
        raise ValueError("missing measurement in paired grid")
    ids = sorted(blocks)
    orders = None
    if positions:
        orders = {
            case: [tuple(positions[case, i, pos] for pos in "123") for i in ids]
            for case in cases
        }
        for sequence in orders.values():
            validate_orders(sequence, len(ids))
    return {
        case: tuple([data[case, i, role] for i in ids] for role in ROLES)
        for case in cases
    }, orders


def import_timings(raw, keys=ROLES, *, strict_order=False):
    """Accept aligned timing arrays and optional explicit execution orders."""
    if (
        len(keys) != 3
        or len(set(keys)) != 3
        or set(keys) & {"orders", "unit", "verified"}
    ):
        raise ValueError("need three distinct keys outside reserved metadata")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("expected a nonempty object of cases")
    data, orders = {}, {}
    for case, row in raw.items():
        if not isinstance(row, dict) or not set(keys).issubset(row):
            raise ValueError(f"{case}: expected three timing arrays")
        if set(row).difference(keys, ("orders", "unit", "verified")):
            raise ValueError(f"{case}: unexpected timing fields")
        if row.get("unit", "ms") != "ms" or row.get("verified", True) is not True:
            raise ValueError(f"{case}: incompatible unit or failed verification")
        data[case] = tuple(row[k] for k in keys)
        if "orders" in row:
            validate_orders(row["orders"], len(data[case][0]))
            orders[case] = row["orders"]
    if (strict_order or orders) and len(orders) != len(data):
        raise ValueError("expected orders for every case")
    return data, orders or None


def latency(series, max_mean, max_p95):
    """Compare observed statistics to the better of the two baseline statistics."""

    # Exact decimal arithmetic keeps a value on the declared boundary passing
    # and avoids overflow when combining many large, finite observations.
    def change(stats):
        a, b, c = (Fraction(str(x)) for x in stats)
        reference = min(a, b)
        return 100 * (c - reference) / reference

    mean = change(sum(Fraction(str(x)) for x in values) for values in series)
    n = len(series[0])
    index = (95 * n - 1) // 100  # nearest rank
    p95 = change(sorted(values)[index] for values in series) if n >= P95_MIN else None
    failures = []
    for key, value, limit in (("mean", mean, max_mean), ("p95", p95, max_p95)):
        if limit is not None and value is not None and value > Fraction(str(limit)):
            failures.append(key)
    return {
        "mean": float(mean),
        "p95": None if p95 is None else float(p95),
        "max_mean": max_mean,
        "max_p95": max_p95,
        "failed": failures,
        "insufficient": max_p95 is not None and p95 is None,
    }

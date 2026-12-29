"""Offline preflight for two Hugging Face Kernels JSONL exports."""

import math

if __package__:
    from .evidence import parse
else:
    from evidence import parse

CONTEXT = (
    "benchmark_sha",
    "params",
    "backend",
    "gpu",
    "gpu_cores",
    "cpu",
    "os",
    "torch_version",
    "kernels_version",
    "driver_version",
    "gpu_power_limit_w",
    "timing_mode",
    "iterations",
    "warmup",
)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def read_run(path):
    rows = {}
    ids = set()
    with path.open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = parse(line)
            if not isinstance(r, dict) or r.get("schema_version") != 1:
                raise ValueError(f"{path}:{i} expected a schema 1 object")
            for field in ("benchmark", "workload", "run_id", "backend", "timing_mode"):
                v = r.get(field)
                if not isinstance(v, str) or not v.strip() or not v.isprintable():
                    raise ValueError(f"{path}:{i} invalid {field}")
            key = (r["benchmark"], r["workload"])
            if key in rows:
                raise ValueError(f"{path}:{i} duplicate workload {key}")
            for field in ("wall_median_ms", "ref_wall_median_ms"):
                if field.startswith("ref") and r.get(field) is None:
                    continue
                if not positive(r.get(field)):
                    raise ValueError(f"{path}:{i} invalid {field}")
            ids.add(r["run_id"])
            rows[key] = r
    if len(ids) != 1:
        raise ValueError(f"{path}: expected exactly one run")
    return ids.pop(), rows


def delta(a, b):
    d = 100 * (b / a - 1)
    if not math.isfinite(d):
        raise ValueError("invalid timing ratio")
    return d


def audit_hf(base, candidate, threshold):
    if not 0 < threshold < 100:
        raise ValueError("expected threshold between 0 and 100")
    old_id, old = read_run(base)
    new_id, new = read_run(candidate)
    if old_id == new_id:
        raise ValueError("same run ID supplied twice")
    print(f"HF wall times · {old_id} → {new_id} · lower is better")
    print(
        "Two unpaired exports. No speed verdict. Verification flags come from the runner."
    )
    for key in sorted(old.keys() | new.keys()):
        name = ".".join(key)
        if key not in old or key not in new:
            print(
                f"- {name}: "
                + ("missing from candidate" if key in old else "added in candidate")
            )
            continue
        a, b = old[key], new[key]
        notes = []
        changed = [k for k in CONTEXT if a.get(k) != b.get(k)]
        if changed:
            notes.append("changed " + ", ".join(changed))
        for field in ("params", "benchmark_sha", "kernel_sha"):
            if not a.get(field) or not b.get(field):
                notes.append(f"unknown {field}")
        if a.get("kernel_sha") and a["kernel_sha"] == b.get("kernel_sha"):
            notes.append("same kernel SHA")
        for role, row in (("base", a), ("candidate", b)):
            if row.get("verified") is not True:
                notes.append(
                    role
                    + (
                        " verification failed"
                        if row.get("verified") is False
                        else " unverified"
                    )
                )
            if row.get("gpu_throttled") is True:
                notes.append(role + " throttled")
        if changed:
            print(f"- {name}: comparison skipped · " + " · ".join(notes))
            continue
        wall = delta(a["wall_median_ms"], b["wall_median_ms"])
        if a.get("ref_wall_median_ms") and b.get("ref_wall_median_ms"):
            ref = delta(a["ref_wall_median_ms"], b["ref_wall_median_ms"])
            notes.append(f"reference {ref:+.2f}%")
            if min(abs(wall), abs(ref)) >= threshold and wall * ref > 0:
                notes.append("both moved together — rerun")
        else:
            notes.append("missing reference time")
        x, y = a.get("gpu_clock_mhz"), b.get("gpu_clock_mhz")
        if positive(x) and positive(y) and x != y:
            notes.append(f"clock {x} → {y} MHz")
        print(f"- {name}: wall {wall:+.2f}% · " + " · ".join(notes))
    print(
        "Rerun on one quiet device in shuffled blocks with two baseline runs and one candidate per block. Never pair iterations from separate exports."
    )
    return 2

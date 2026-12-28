"""A real no-GPU demo. Both functions sum the same positive integers."""

import itertools
import json
import random
import time


def loop(xs):
    total = 0
    for x in xs:
        total += x
    return total


def measure(fn, xs):
    start = time.perf_counter_ns()
    for _ in range(40):
        result = fn(xs)
    elapsed = time.perf_counter_ns() - start
    if result != len(xs) * (len(xs) + 1) // 2:
        raise ValueError("bad sum")
    return elapsed / 40


def run():
    rng = random.Random(14)
    out = {}
    for n in (128, 4096):
        xs = list(range(1, n + 1))
        # The baseline and control run the same function.
        cases = {"base": loop, "control": loop, "candidate": sum}
        samples = {role: [] for role in cases}
        for fn in cases.values():
            measure(fn, xs)
        for _ in range(4):
            orders = list(itertools.permutations(cases))
            rng.shuffle(orders)
            for order in orders:
                for role in order:
                    samples[role].append(measure(cases[role], xs))
        out[f"sum of {n} integers"] = samples
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()

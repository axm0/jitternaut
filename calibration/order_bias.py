"""Null experiment. Label the same three identical CUDA calls two ways."""

import csv
import itertools
import json
import random
import time
from pathlib import Path

import torch

ROLES = ("base", "control", "candidate")


def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
        ),
        flush=True,
    )
    a, b = [torch.randn(1024, 1024, device="cuda") for _ in range(2)]
    reference = torch.mm(a, b)
    out = torch.empty_like(reference)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for _ in range(30):
        torch.mm(a, b, out=out)
    for event in events:
        event.record()
    torch.cuda.synchronize()
    for trial in range(3):
        for gap in (0, 150, 1000):
            rng = random.Random(42 + trial)
            orders = []
            for _ in range(4):
                group = list(itertools.permutations(ROLES))
                rng.shuffle(group)
                orders.extend(group)
            rows = []
            for block, order in enumerate(orders):
                if gap:
                    time.sleep(gap / 1000)
                events[0].record()
                for i in range(3):
                    for _ in range(10):
                        torch.mm(a, b, out=out)
                    events[i + 1].record()
                events[-1].synchronize()
                torch.testing.assert_close(out, reference)
                rows.append(
                    [events[i].elapsed_time(events[i + 1]) / 10 for i in range(3)]
                )
            for mode in ("fixed", "balanced"):
                path = Path(f"{trial}-{gap}-{mode}.csv")
                with path.open("x", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        ["case", "block", "role", "input", "setup", "ms", "position"]
                    )
                    for block, times in enumerate(rows):
                        labels = ROLES if mode == "fixed" else orders[block]
                        for pos, (role, ms) in enumerate(zip(labels, times), 1):
                            w.writerow(
                                ["mm", block, role, "seed42", f"fp32-gap{gap}", ms, pos]
                            )
                print(path, flush=True)


if __name__ == "__main__":
    main()

"""CPU probe for Hugging Face Kernels. Requires torch and kernels[benchmark]."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from kernels._internals.backends import CPU
from kernels._internals.benchmark import Benchmark
from kernels._internals.cli import benchmark


def probe(fault):
    instances = []

    class Probe(Benchmark):
        def setup(self):
            instances.append(self)
            self.x = torch.tensor([-1.0, 1.0])
            self.out = torch.empty_like(self.x)
            self.calls = 0

        def benchmark_relu(self):
            self.calls += 1
            self.out.copy_(torch.relu(self.x))
            if self.calls == fault:
                self.out[0] += 1

        def verify_relu(self):
            return torch.relu(self.x)

    module = SimpleNamespace(__name__="relu_abc1234")
    with (
        patch("kernels.get_local_kernel", return_value=module),
        patch.object(benchmark, "_backend", return_value=CPU()),
    ):
        try:
            results, _ = benchmark.run_benchmark_class(Probe, 5, 1, ".", True, "local")
        except RuntimeError as e:
            if "Verification failed" not in str(e):
                raise
            print(f"fault={fault} rejected at call {instances[0].calls}")
            return
    (instance,) = instances
    (result,) = results.values()
    print(
        f"fault={fault} calls={instance.calls} verified={result.verified} final_match={torch.equal(instance.out, instance.verify_relu())}"
    )


if __name__ == "__main__":
    for fault in (None, 1, 7):
        probe(fault)

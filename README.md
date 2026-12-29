# Jitternaut

**Did the kernel get faster, or did the machine get faster?**

Jitternaut times your candidate alongside two runs of the baseline in randomized order. It checks each input size separately, so a win on a large matrix can't hide a regression on a small one.

## Try it without a GPU

From a checkout with Python 3.11 or newer, run the recorded RTX 4060 Ti comparison.

```sh
python3 -m pip install .
jitternaut demo --brief --card comparison.svg
jitternaut plan --cases 35 --ms-per-run 2
```

The [standalone CLI](https://github.com/axm0/jitternaut/releases/latest) also runs with just Python. Use `python3 jitternaut.pyz demo` to replay timings. The demo does no GPU work or output verification.

### How does identical code look 11.67% faster?

Run `jitternaut order-demo`. After a one-second pause, the third batch of identical matrix multiplies took up to 11.67% less time than the first by trial median. Balance the labels on the same measurements and every median difference is within 0.12% of zero. Slow blocks still trigger review (exit 2). [See all nine trials](https://github.com/axm0/jitternaut/blob/main/calibration/ORDER.md).

## Compare your own code

With [PyTorch](https://pytorch.org/get-started/locally/) installed, try two functions or open the [PyTorch and Triton notebook](https://github.com/axm0/jitternaut/blob/main/examples/compare.ipynb).

```python
import torch
import jitternaut

device = "cuda" if torch.cuda.is_available() else "cpu"
x, y = (torch.rand(1 << 20, device=device) for _ in range(2))
report = jitternaut.compare(
    baseline=lambda x, y: x * x + y,
    candidate=lambda x, y: torch.addcmul(y, x, x),
    inputs=(x, y),
    require_faster=True,
    max_mean=5,
)
for case in report["cases"]:
    print(case["name"], case["verdict"], case["vs_fastest"])
print(report["warnings"])
```

Use deterministic functions that return fresh tensors. Jitternaut checks the last result of each batch against the baseline. It measures synchronized wall time including dispatch. Use CUDA events for device-only measurements.

**Exit 0** passes the chosen timing policy. **1** means a regression or failed check. **2** means review the evidence. Set `require_faster=True` to require an improvement. A median win can coexist with worse tail latency. Add a p95 budget for workloads where that matters.

[GPU study](https://github.com/axm0/jitternaut/blob/main/calibration/GPU.md) · [CLI and API guide](https://github.com/axm0/jitternaut/blob/main/GUIDE.md) · [GitHub Actions and MCP](https://github.com/axm0/jitternaut/blob/main/RERUN.md) · [Decision rules](https://github.com/axm0/jitternaut/blob/main/ARCHITECTURE.md) · [Related work](https://github.com/axm0/jitternaut/blob/main/PRIOR_ART.md)

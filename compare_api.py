"""Optional PyTorch collector. Importing the CLI never imports torch."""

import math
from time import perf_counter_ns

if __package__:
    from . import timing
else:
    import timing


def _arguments(torch, value):
    args = value if isinstance(value, tuple) else (value,)
    if not args or any(not isinstance(x, torch.Tensor) for x in args):
        raise TypeError("provide one tensor or a tuple of tensor arguments per case")
    device = args[0].device
    if device.type not in {"cpu", "cuda", "mps", "xpu"}:
        raise ValueError(f"unsupported timing device {device}")
    if any(
        x.device != device or x.layout != torch.strided or not x.numel() for x in args
    ):
        raise ValueError("use nonempty strided tensors on one device per case")
    if len({x.untyped_storage().data_ptr() for x in args}) != len(args):
        raise ValueError("inputs must have independent storage")
    return args


def _synchronize(torch, device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


def _batch(torch, fn, args, count, expected, rtol, atol):
    # Clone before the timed region so an in-place kernel cannot corrupt
    # subsequent observations or the caller's data.
    inputs = tuple(x.clone() for x in args)
    if any(x.stride() != y.stride() for x, y in zip(inputs, args)):
        raise ValueError("input strides cannot be preserved when cloning")
    device = args[0].device
    _synchronize(torch, device)
    start = perf_counter_ns()
    for _ in range(count):
        result = fn(*inputs)
    _synchronize(torch, device)
    ms = (perf_counter_ns() - start) / (count * 1_000_000)
    if ms <= 0:
        raise ValueError("timer resolution too low, increase iterations")
    if any(not torch.equal(x, y) for x, y in zip(inputs, args)):
        raise ValueError("kernel changed its input or input contains NaNs")
    if (
        not isinstance(result, torch.Tensor)
        or result.layout != torch.strided
        or result.device != device
        or not result.numel()
    ):
        raise ValueError("return one nonempty tensor on the input device")
    if not torch.isfinite(result).all().item():
        raise ValueError("nonfinite kernel output")
    if expected is None:
        return result
    torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)
    return ms


def _probe(torch, baseline, candidate, args, rtol, atol):
    # Single calls expose mutations that cancel out in even-length batches.
    # Hold outputs alive so allocator reuse cannot look like shared storage.
    live = {}
    expected = None
    for fn in (baseline, candidate, baseline, candidate):
        result = _batch(torch, fn, args, 1, None, rtol, atol)
        ptr = result.untyped_storage().data_ptr()
        if ptr in live:
            raise ValueError("reused output storage, return a fresh tensor per call")
        if expected is not None:
            torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)
        else:
            expected = result.clone()
        live[ptr] = result
    return expected


def compare(
    baseline,
    candidate,
    inputs,
    *,
    blocks=24,
    warmup=5,
    iterations=10,
    seed=0,
    margin=2,
    rtol=None,
    atol=None,
    require_faster=False,
    max_mean=None,
    max_p95=None,
):
    """Benchmark two deterministic, out-of-place PyTorch or wrapped Triton functions.

    Supply a tensor, a tuple of independent positional tensors, or a mapping
    from case names to either. Return a fresh tensor per call. Use CPU,
    CUDA/ROCm, MPS or XPU. Clones preserve strides, not storage offsets.

    Two single-call probes per function check for reused storage and input
    mutation. Stateful functions and caches are unsupported. Repeated inputs
    cannot prove an implementation recomputes its results.

    Times are synchronized wall milliseconds per call averaged over each
    batch, including dispatch. The last output of each batch must match the
    first baseline output under torch.testing.assert_close. Provide both rtol and
    atol to override its defaults. Invalid evidence or failed checks raise.

    Save report["timings"] as JSON to replay timings with the CLI.
    Reapply budgets on replay. Check report["exit"] for 0 (policy passed),
    1 (regression) or 2 (needs review). require_faster=True targets every
    case. Margin and optional mean/p95 regression budgets are percentages.
    With iterations > 1, p95 covers batch averages, not individual calls.
    """
    from jitternaut import schedule

    if not callable(baseline) or not callable(candidate):
        raise TypeError("baseline and candidate must be callable")
    cases = inputs if isinstance(inputs, dict) else {"default": inputs}
    if not cases or any(not isinstance(k, str) or not k.strip() for k in cases):
        raise ValueError("expected nonempty case names")
    if type(seed) is not int or type(require_faster) is not bool:
        raise ValueError("expected integer seed and boolean require_faster")
    if type(margin) not in (int, float) or not 0 < margin < 100:
        raise ValueError("margin must be between 0 and 100")
    if any(type(n) is not int or n < 1 for n in (warmup, iterations)):
        raise ValueError("warmup and iterations must be positive integers")
    if (rtol, atol) != (None, None) and any(
        type(t) not in (int, float) or not math.isfinite(t) or t < 0
        for t in (rtol, atol)
    ):
        raise ValueError("provide both rtol and atol as finite nonnegative numbers")
    plan = timing.measurement_plan(len(cases), max_mean=max_mean, max_p95=max_p95)
    minimum = plan["balanced_blocks"]
    if type(blocks) is not int or blocks % 6 or not minimum <= blocks <= 1000:
        raise ValueError(f"use a multiple of 6 blocks between {minimum} and 996")

    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ImportError("Install PyTorch for your device to use compare()") from error

    arguments = {name: _arguments(torch, value) for name, value in cases.items()}
    orders = [roles for _, roles in schedule(blocks, seed)]
    raw = {}
    with torch.no_grad():
        for name, args in arguments.items():
            expected = _probe(torch, baseline, candidate, args, rtol, atol)
            _batch(torch, baseline, args, warmup, expected, rtol, atol)
            _batch(torch, candidate, args, warmup, expected, rtol, atol)
            values = {"base": [], "control": [], "candidate": []}
            for order in orders:
                for role in order:
                    fn = candidate if role == "candidate" else baseline
                    values[role].append(
                        _batch(torch, fn, args, iterations, expected, rtol, atol)
                    )
            raw[name] = {**values, "orders": orders, "unit": "ms"}
            del expected

    report = timing.compare(
        {
            name: (row["base"], row["control"], row["candidate"])
            for name, row in raw.items()
        },
        margin,
        orders=orders,
        strict_order=True,
        return_report=True,
        faster=list(cases) if require_faster else [],
        max_mean=max_mean,
        max_p95=max_p95,
    )
    report["timings"] = raw
    report["collection"] = {
        "timer": "synchronized wall ms per call",
        "devices": {name: str(args[0].device) for name, args in arguments.items()},
        "probes_per_function": 2,
        "warmup": warmup,
        "iterations": iterations,
        "seed": seed,
        "rtol": rtol,
        "atol": atol,
        "torch": str(torch.__version__),
        "checked": "last output of each batch against first baseline output",
    }
    return report

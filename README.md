# Jitternaut

**Did the kernel get faster, or did the machine get faster?**

Jitternaut compares a candidate against two runs of the baseline in each
randomized block. It reports each input size separately, so a win on a
large matrix can't hide a regression on a small one.

## Try it without a GPU

Download [jitternaut.pyz](https://github.com/axm0/jitternaut/releases/latest/download/jitternaut.pyz)
and run it with Python 3.11 or newer. No packages are required.

```sh
python3 jitternaut.pyz demo
```

From a checkout, run `python3 jitternaut.py demo`. Both commands replay
[recorded RTX 4060 Ti timings](examples/rtx4060ti.json) for two CUDA matrix
multiplication kernels. They don't execute GPU code or verify the outputs.

| Matrix size | Baseline median | Repeat median | Candidate median | Verdict |
|---|---:|---:|---:|---|
| 1024 | 1.164 ms | 1.165 ms | 0.228 ms | Faster |
| 2048 | 9.224 ms | 9.362 ms | 1.791 ms | Faster |

At 2048 the baselines disagreed by more than 2% in 7 of 12 blocks.
The candidate still beat the faster baseline in every block.
For closer calls, see the [3–5% GPU study](calibration/GPU.md).

## Check your own change

[Import timing blocks](GUIDE.md#import-timings-from-another-harness),
[compare CUDA kernels](adapters/PERSISTENT.md) or
[rerun Hugging Face benchmarks](RERUN.md). Choose the cases that must
improve before collecting data.

```sh
python3 jitternaut.pyz blocks trial.csv --require-faster 128 --require-case 129
```

Exit **0** means the timing policy passed, **1** signals a regression or
numerical failure, and **2** means the evidence needs review. A timing
pass alone cannot establish correctness.

[CLI guide](GUIDE.md) · [Decision rules and Rust engine](ARCHITECTURE.md) ·
[GitHub Actions](RERUN.md) · [Related work](PRIOR_ART.md)

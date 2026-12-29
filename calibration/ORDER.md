# Same kernel, different position

The third batch appeared faster in every trial when compared with the first.
The kernel never changed. When the three roles took turns going first,
all nine median differences were within 0.12% of zero. Slow blocks still
triggered review in every trial. This experiment shows order bias on one
setup. It does not establish why the bias occurred or how often it occurs.

| Idle before each block | Trial | Third vs first | Third vs faster of first two | Balanced vs faster baseline |
|---:|---:|---:|---:|---:|
| 0 ms | 0 | −1.732% | 0.000% | +0.091% |
| 0 ms | 1 | −1.704% | 0.000% | +0.042% |
| 0 ms | 2 | −1.954% | 0.000% | +0.014% |
| 150 ms | 0 | −7.853% | +0.056% | +0.056% |
| 150 ms | 1 | −2.671% | +0.013% | 0.000% |
| 150 ms | 2 | −2.494% | +0.028% | +0.119% |
| 1,000 ms | 0 | −5.444% | −0.007% | +0.022% |
| 1,000 ms | 1 | −11.522% | +0.005% | +0.036% |
| 1,000 ms | 2 | −11.667% | −0.005% | +0.024% |

Each entry is the median of 24 paired percentage changes in elapsed time.
A negative number means less time. Values are rounded to three decimals.
The columns share the exact same observations. Comparing with the better
of two baselines alone removes most of the apparent gain in these data.

## Protocol

One NVIDIA GeForce RTX 4060 Ti under WSL2, PyTorch 2.14.0+cu130, CUDA
runtime 13.0. One process, seed 42, 1024 × 1024 FP32 `torch.mm` with
the highest matmul precision setting. After 30 warmup calls, each block
times three successive batches of ten multiplies into the same output
buffer with CUDA events. The last output of the block is checked against
a reference. The [collector](order_bias.py) holds inputs and code constant.
The 216 blocks contain 6,480 timed multiplies. Sleep durations are requested
host delays. Trials repeat the same gap sequence, so cross-gap comparisons
can reflect other changes over time.

For the fixed labeling, the last batch is always the candidate. For
balanced labeling, all six permutations occur once per group of six
blocks, shuffled with seeds 42, 43 and 44. Both labelings use the same
[raw times](order_bias.csv). These are descriptive results, with no
claim of nine independent experiments or a change in clock frequency.

The v0.1.0 CLI accepted zero speedup claims when replaying the fixed rows
without position metadata under `--require-faster mm`. Version 0.2 rejects
the explicit fixed order and flags tail risk on all balanced runs at a 2%
margin. An apparent 3% gain against the first batch is plausible here.
A false 3% pass through the Jitternaut policy was not reproduced.

## Replay or recollect

From the checkout, run `python3 jitternaut.py order-demo` to replay every
trial offline. Exit 2 is expected. To recollect, run
`python3 /path/to/calibration/order_bias.py` in an empty directory with
CUDA PyTorch. The script writes both CSV labelings for each trial.
Use `jitternaut blocks 0-150-balanced.csv --strict-order --require-faster mm`
to evaluate a single trial. Keep all trials, including inconclusive ones.

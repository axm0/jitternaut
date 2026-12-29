# Jitternaut user guide

## Replay a real GPU comparison

```sh
cargo build --release --locked
python3 jitternaut.py timings examples/rtx4060ti.json --engine ./target/release/jitternaut
```

The example returns **0** for timing. On an RTX 4060 Ti
under WSL, a register-tiled kernel took about 80% less time than a
shared-memory kernel. But at size 2048, the two runs of the baseline
disagreed by more than 2% in 7 of 12 blocks. Even against the faster baseline in each block,
the candidate took less time in all 12 blocks at both sizes.

The file contains just the time measurements from the CUDA study at
36b8def with the timed-output patch, CUDA 13.2, sm_89, -O3, seed 42 and
20 launches per observation. The raw study also checked correctness.
Replaying this compact JSON alone checks timing only.

Omit `--engine` for the Python reference. See [architecture](ARCHITECTURE.md)
for the exchange format and [reruns](RERUN.md) for the GitHub Action.

## Check a Hugging Face benchmark without a GPU

```sh
python3 jitternaut.py hf base.jsonl candidate.jsonl
```

Use one schema v1 JSONL export per run from `kernels benchmark --output`.
This reads reported wall medians offline. It flags missing workloads,
unverified outputs, changed parameters and timing conditions. If kernel
and reference times move in the same direction by at least 5% each
(configurable with `--threshold`), investigate before attributing the
change to code. Two exports always exit 2. They cannot establish a paired
speedup or prove that the runner checked every timed result.

In two [public RTX 4090 runs](https://huggingface.co/datasets/drbh/kernels-bench-test/viewer/default/train)
(`80d746a0` and `1f49e5d3`), the same kernel revision took **7.75% less
time** for `SiluWorkloads.qwen3_0_6b_prefill`. Its reference took **7.81%
less time**. The sampled clock rose from 2565 to 2820 MHz. These are
diagnostics. The records cannot identify the cause.

To test verification separately, run `examples/hf_verify.py` with PyTorch
and `kernels[benchmark]` installed. It uses a CPU workload and substitutes
a local module for kernel loading. The probe injects an error on the first
or last call and compares the final tensor with a fresh reference.

For [automatic randomized reruns and GitHub Actions replay](RERUN.md), use
`hf-run` on two trusted local builds, then `hf-review` on their saved evidence.

## Check a specific claim

```sh
python3 jitternaut.py blocks trial.csv --require-faster 128 --require-case 129
```

Here 128 must improve beyond the margin and 129 must be present. All
cases still count toward the regression check. Repeat either option for
more cases. These options also work on `review` and `timings`. A tie on a
required improvement or a missing case returns 2. A clear slowdown in a
complete run returns 1. Pick the required cases before measuring.

## Try it on a CPU

```sh
python3 examples/cpu.py > cpu.json
python3 jitternaut.py timings cpu.json --margin 5
python3 jitternaut.py audit examples/gemm.csv
```

The CPU demo compares Python's built-in sum with a loop in randomized blocks.
An inconclusive verdict is possible. The audit deliberately exits 2. The
[historical CUDA data](https://github.com/axm0/cuda-gemm-study/blob/36b8def0c60aca763212beaee1dad4b5e4fbd8b8/results/bench.csv)
has one average per case. The naive stage skips 4096 by design. Four other
stages reported zero error there, which warrants an independent reference check.

## Review native CUDA changes

For small changes, [run both revisions in one CUDA process per size](adapters/PERSISTENT.md).
This mode keeps inputs and allocations warm and checks a sampled launch
alongside the final output. Use the separate executable workflow below
to measure kernels in separate CUDA contexts. Both workflows exclude startup from event times.


Apply [the harness patch](adapters/timed-output.patch) to both source trees
before building, unless they already include the timed output check.
Run `git apply /absolute/path/to/jitternaut/adapters/timed-output.patch`
in each checkout. The patch targets revision `36b8def`.

Build [gemm_bench](https://github.com/axm0/cuda-gemm-study) for both revisions
with the same toolchain. Run on a quiet GPU. Use the same binary twice to
compare two stages, or the same stage number twice to compare revisions.
Choose tolerances before looking at the timings. Adjust the example to your hardware.

```sh
python3 jitternaut.py collect runs/demo ./base/gemm_bench ./new/gemm_bench \
  --stages 3 3 --sizes 1024 2048 4096 --margin 2 --max-abs 0.001 \
  --setup 'replace with GPU ID, clocks, driver, CUDA, compiler flags and revisions'
python3 jitternaut.py review runs/demo > review.md
```

Runs 24 blocks by default. Each block launches the baseline twice and the
candidate once in shuffled order. Each of the six orders occurs once per
six blocks. The harness supplies synchronized CUDA event times averaged
over 20 launches. It checks the warmup and the last timed output against
cuBLAS, filling the output buffer with NaNs before each phase. Copies and
comparisons happen outside the timed region. Intermediate launches can
still overwrite mistakes. Legacy CSVs work with `audit` only. Counts,
stage labels, shape coverage, GPU model, raw CSV digests, run order and
plan are checked on replay. The harness reports relative Frobenius
error (must be below 1e-4) and maximum absolute error (at most the chosen
limit). This trusts the harness and the supplied setup. It cannot verify
physical device identity, compiler flags, identical input generation across
revisions, or every timed output. Digests catch accidental changes.

### Give short kernels more launches

For a fixed timing budget per size, use a separate pilot to choose counts
before collecting the comparison. For example, if the faster version takes
0.23 ms at 1024 and 1.8 ms at 2048, passing
`--sizes 1024 2048 --iterations-by-size 256 32` times roughly 59 and 58 ms
per batch respectively. Those estimates exclude cuBLAS, setup and transfers.
Each size runs in its own process per role, so startup overhead increases.
The default `--iterations 20` still runs all sizes in one process per role.

The counts follow the order of `--sizes` and apply equally to both baseline
runs and the candidate. The saved plan records them alongside the sizes.
Replay checks every per-size CSV and evaluates all sizes together. Keep the
pilot separate and test unchanged code first. Longer batches can average out
brief interruptions but can also hide individual slow launches.

## Check an unchanged workload

If your benchmark includes an unchanged case, require it to stay within
the predeclared margin in the same run. For example, with case names
`unchanged` and `optimized` in a paired CSV, run

```sh
python3 jitternaut.py blocks trial.csv --require-tie unchanged --require-faster optimized
```

A speedup on the unchanged case now requires review. A confirmed slowdown
still exits 1. The option checks a supplied case and cannot verify that its
implementation or input was identical. See the [stability experiment](calibration/STABILITY.md)
for the cost of requiring a tie on a noisy machine.

## Reading the report

For each block compute the percentage change in elapsed time. Negative is
faster. Report medians and simultaneous 95% intervals using binomial order
statistics with a Bonferroni correction across the three contrasts and all
cases. This assumes independent blocks with a common distribution. Long-term
drift and correlated samples can invalidate the intervals.

- **0** All cases are faster or within the chosen margin. Ties are allowed unless a speedup is required.
- **1** At least one numerical failure or clear slowdown.
- **2** Incomplete evidence, unresolved comparisons, missed targets or tail risk.

Within each block, compare the candidate with the faster and slower
baseline separately. Call it faster only if the entire interval against
the faster baseline clears the margin. A slowdown must clear the slower
baseline. These comparisons bound performance against observed controls.
They do not estimate a typical speedup against a single baseline.

For equivalence, all three intervals must fit within the margin and at
least 90% of baseline pairs must agree. Control disagreement uses the
smaller time as denominator. Always flag unstable controls.

Withhold a pass if more than 10% of blocks exceed the slower baseline by
more than the margin, or if any candidate time is at least twice the slower
baseline. With 12 blocks one modest miss is allowed and two trigger review.
These are empirical guardrails, separate from the confidence intervals.
A confirmed slowdown always takes precedence. A spike shared with the
slower baseline can mask a candidate spike. Inspect raw timings when
absolute latency matters.

The timings command accepts a JSON object mapping each case to three arrays
named base, control and candidate. Supply alternate names with the --keys
option. The arrays must be aligned by block. Imported timings alone cannot
establish output correctness, provenance or actual order.

Run tests with `python3 -m unittest discover -s tests`. The process test uses
a stand-in executable. Run `cargo test --locked` for the Rust suite and set
`JITTERNAUT_TEST_ENGINE=target/release/jitternaut` for parity tests.

## Import timings from another harness

Run `python3 jitternaut.py blocks trial.csv` to pair rows by ID even when
workers finish out of order. Use one row per case, block and role. Repeat
the following pattern for at least 12 distinct blocks, with every case
present in each block.

```csv
case,block,role,input,setup,ms
square,1,base,seed17,device0-fp32,10.4
square,1,control,seed17,device0-fp32,10.3
square,1,candidate,seed17,device0-fp32,8.8
```

Use distinct input labels for distinct data and one setup label covering
hardware, precision and timing boundaries. The importer checks label equality,
duplicate rows and incomplete blocks. It cannot detect a case omitted from
all blocks or verify labels independently. Check numerical correctness separately.

## Build the single-file CLI

Run `python3 tools/build_cli.py` from the repository root and copy
`target/jitternaut.pyz` anywhere. The archive contains the Python CLI and
the recorded demo. The Rust engine, CUDA sources and benchmark dependencies
are separate. Use the checkout for building CUDA adapters.

## Plan a run

```sh
jitternaut plan --cases 35 --ms-per-run 2
jitternaut plan --cases 2 --max-p95 5
```

The first design needs at least 13 blocks for simultaneous intervals. Use 18 for balanced positions. The estimate counts three timed batches per case per block. Enter the cost of one batch. Warmup, checks, setup and scheduling add time. More blocks may be needed for a useful interval. Fix the sample count and budgets before measuring.

## Collect from Python

Install this checkout with `python3 -m pip install .` in your PyTorch environment.
Run the [notebook](examples/compare.ipynb) for CPU, CUDA and Triton examples.
The collector also has synchronization paths for MPS, ROCm and XPU. Device support depends on your PyTorch build.

Pass a tensor, a tuple of positional tensors or a dictionary mapping case names to either. The functions must return fresh, finite tensors and leave the inputs unchanged. Arguments must have independent storage and cloneable strides. Cloning can change storage offsets. The collector compares against the first baseline output, so use a trusted baseline. It checks two individual calls per function and the last result of each warmup and timed batch. It cannot prove that a stateful function recomputes every result. Supply both `rtol` and `atol` to override PyTorch tolerances. Invalid input or incorrect results raise exceptions.

The default uses 24 blocks, 5 warmup calls and 10 calls per timed batch. Each group of six blocks uses every order once, shuffled with a local seed. Device synchronization brackets wall timing. Allocations, Python dispatch and work on competing streams can affect the result. A p95 of batch averages describes batches. For individual request timings, choose `iterations=1` and account for dispatch and synchronization overhead.

Save the raw timings from the README example and replay with the same policy.

```python
import json
from pathlib import Path

Path("trial.json").write_text(json.dumps(report["timings"]))
print(report["exit"], report["collection"])
```

```sh
jitternaut timings trial.json --strict-order --require-faster default --max-mean 5 --brief --card trial.svg
```

The timing export omits the policy and correctness checks. Keep the full report for provenance. Reapply your required cases, thresholds and margin when replaying. Cards are timing summaries and require a new SVG filename. Omit `--brief` for full diagnostics. Set `NO_COLOR=1` for plain terminal output.

## Import order and latency limits

Add a `position` column to CSV with 1, 2 or 3 for the chronological position within each case and block. For JSON, add `orders` inside each case, one list of the three roles per block, for example `["control", "candidate", "base"]`. All six permutations must appear equally often per case. File order carries no meaning for CSV. Explicit unbalanced positions fail validation. Older files lacking position information receive a warning. Use `--strict-order` to reject them. Balanced labels alone cannot prove honest randomization or independence.

Optional `--max-mean` and `--max-p95` are percentage increases allowed over the better of the two corresponding baseline statistics. A breach fails the policy even if the median improves. They are observed limits without confidence bounds. The nearest-rank p95 needs at least 100 measurements per role, or 102 blocks for a balanced run. Too few samples for a requested p95 budget means review unless a failure already exists. Saved collector plans retain their budgets on replay. A replay may tighten them.

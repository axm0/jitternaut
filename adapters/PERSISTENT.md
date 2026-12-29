# Persistent CUDA comparisons

Use a trusted checkout of [cuda-gemm-study](https://github.com/axm0/cuda-gemm-study)
for each revision. Both source directories need the same `kernels.cuh` and
a self-contained `kernels.cu` with the study's launch interface. This adapter
compiles the sources in separate C++ namespaces inside one translation
unit. Shared preprocessor state could change the other version. Keep includes
limited to the shared header and CUDA runtime. The builder rejects explicit
macro definitions and undefinitions in either source. The runner
provides its own cuBLAS reference and checks. It does not use the study's main
program or require the timed-output patch.

## Build and measure

For an RTX 4060 Ti, from the Jitternaut checkout with a CUDA toolkit on PATH:

```sh
a=/path/to/old/src
b=/path/to/new/src
python3 adapters/build_persistent.py "$a" "$b" ./paired --arch sm_89
python3 jitternaut.py collect runs/paired "$a/kernels.cu" "$b/kernels.cu" \
  --persistent ./paired --stages 3 3 --sizes 1024 2048 \
  --iterations-by-size 100 14 --blocks 24 --margin 2 --max-abs 0.001 \
  --setup "RTX 4060 Ti, idle, FP32" --require-faster 1024
python3 jitternaut.py review runs/paired
```

Choose the device architecture, counts, tolerances and required cases before
collection. The two positional files are the **sources in build order**.
The executable is trusted code. It reports its compiler version, flags and
input hashes before measurement. A changed source requires rebuilding.
Pass extra compiler flags individually, for example `--flag=-Xptxas=-v`.
The default timeout is 900 seconds per size. Set `--runner-timeout` for
slower workloads. Interrupted collections cannot be resumed.

For a layout control, build with the same source directory twice, pass its
source twice and require a tie for each size. This exercises both compiled
functions. With a single build, `--variants 0 0` checks repeatability of the
first function alone. To reverse a comparison, keep the same source arguments
and use `--variants 1 0` with the stage numbers reversed. Use fresh output
directories and independent seeds for repetitions.

## What is measured

One process per size allocates matrices once, computes an FP32 cuBLAS
reference and warms each implementation with ten alternating batches.
The collector sends the entire balanced order up front. Each observation
averages CUDA event time across an equal number of launches. A batch uses a
freshly poisoned buffer for the last launch and another for one earlier launch
selected from the plan seed when there is more than one. Both are compared
with the reference after timing. The remaining launches reuse a workspace
and can still hide intermittent errors. Verification and readback can affect
clocks between batches. These are warm, repeated-input measurements.

A block contains the baseline twice and candidate once. The existing gate
applies across all requested sizes. Confidence intervals describe variation
within the process. Repeat with fresh processes to check reproducibility.
Runtime changes exclude startup, transfers and validation. They do not predict
whole-application throughput.

The schema 3 folder holds a plan, a CSV per size and a completion digest.
Replay checks the schedule, sample indices, source slots, device name,
numerical limits and recorded requirements without running the executable.
The offline GitHub Action uses the existing `gemm` format. Hashes catch
accidental changes. They cannot attest to the behavior of an untrusted runner.

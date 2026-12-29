# Detecting small FP32 GEMM changes

## Results

The final confirmation included 60 fresh processes, 4,320 timed batches and
246,240 timed launches. Python and Rust replay produced identical reports.
The median reduction is relative to the faster baseline in each block,
summarized first across blocks and then across the ten forward trials.

| Case | Median time reduction | Range across trials | Faster | Reversed, slower | Unchanged, within 2% |
|---|---:|---:|---:|---:|---:|
| Bounds | 3.10% | 3.09–3.11% | 10/10 | 10/10 | 10/10 |
| Tiles | 4.75% | 4.33–4.83% | 10/10 | 10/10 | 10/10 |

A separate negative test deliberately skipped the last launch of the first
timed candidate batch after ten successful warmups. The runner rejected the
output and left the run incomplete. A swapped source pair failed preflight.

## Scope

These are warm steady-state CUDA event times on one RTX 4060 Ti under WSL2.
The question is whether the same kernel edit produces a repeatable decision
in fresh processes. This study cannot estimate detection rates across other
GPUs, models, compilers, data distributions or cold caches.

A pilot screened ten variants, including the baseline, to find changes near
3% and 5% on this device. A separate confirmation used new orders. Neither
percentage was injected or known in advance. These are selected examples,
so the observed effects cannot establish a general accuracy rate.

- **Bounds, 1024 square.** Both kernels use vectorized stores. The candidate
  drops two global load bounds checks on aligned inputs.
- **Tiles, 2048 square.** The candidate drops those checks and changes the
  inner tile depth from 16 to 8. This comparison measures their combined
  effect. It cannot attribute the difference to either edit alone.

The generated variants require full tiles and are calibration fixtures only.
Do not use them on arbitrary dimensions.

## Method

CUDA 13.2.86, sm_89, -O3, FP32, 24 randomized blocks per process, fixed
2% margin. Each block includes two baseline timings and one candidate
timing. All three use the same launch count (100 at 1024 and 14 at 2048).
CUDA events exclude host readback, startup and validation. The harness
checks both the last launch and one earlier sampled launch per batch against
cuBLAS. The relative error must be below 0.0001 and absolute error at most
0.001. Only completed studies with all observations enter review.

Each of ten rounds shuffles six comparisons. The forward test requires a
speedup. The reverse test must report a slowdown. The unchanged test builds
the baseline source twice into separate namespaces and requires equivalence.
Each test starts a new process. Repetitions share a machine and a session.
The intervals for one process describe within-process variation.

## Reproduce

Use a trusted [cuda-gemm-study checkout](https://github.com/axm0/cuda-gemm-study/tree/62e57222ba9bc00afd284dbd3e72f86f46b76112)
with nvcc and cuBLAS available. Run from the Jitternaut root on an idle GPU.
The script checks the input source digest and requires a fresh directory.

```sh
python3 calibration/gpu.py ../cuda-gemm-study/src runs/gpu-study \
  --arch sm_89 --setup "RTX 4060 Ti, WSL2, FP32"
python3 jitternaut.py review runs/gpu-study/0-bounds-faster \
  --engine ./target/release/jitternaut
```

The script reports every trial and exits 2 if any expected verdict does
not hold. A slower or inconclusive result on other hardware may be genuine.
For comparisons of your own revisions see [persistent execution](../adapters/PERSISTENT.md).

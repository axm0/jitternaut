# KernelPair

Would you accept a faster kernel if one input size got slower? KernelPair
reports each size separately and runs the baseline twice to check whether
the machine is stable enough to decide. Local pilot, Python 3.11+, standard library.

## Try it on a CPU

```sh
python3 examples/cpu.py > cpu.json
python3 kernelpair.py timings cpu.json --margin 5
python3 kernelpair.py audit examples/gemm.csv
```

The CPU demo compares Python's built-in sum with a loop in randomized blocks.
An inconclusive verdict is possible. The audit deliberately exits 2. The
[historical CUDA data](https://github.com/axm0/cuda-gemm-study/blob/36b8def0c60aca763212beaee1dad4b5e4fbd8b8/results/bench.csv)
has one average per case. The naive stage skips 4096 by design. Four other
stages reported zero error there, which warrants an independent reference check.

## Review native CUDA changes

Build [gemm_bench](https://github.com/axm0/cuda-gemm-study) for both revisions
with the same toolchain. Run on a quiet GPU. Use the same binary twice to
compare two stages, or the same stage number twice to compare revisions.
Choose tolerances before looking at the timings. Example only, pending a GPU trial.

```sh
python3 kernelpair.py collect runs/demo ./base/gemm_bench ./new/gemm_bench \
  --stages 3 3 --sizes 1024 2048 4096 --margin 2 --max-abs 0.001 \
  --setup 'replace with GPU ID, clocks, driver, CUDA, compiler flags and revisions'
python3 kernelpair.py review runs/demo > review.md
```

Runs 24 blocks by default. Each block launches the baseline twice and the
candidate once in shuffled order. Each of the six orders occurs once per
six blocks. The harness supplies synchronized CUDA event times averaged
over 20 launches and compares a separate output against cuBLAS. Counts,
stage labels, shape coverage, GPU model, raw CSV digests, run order and
plan are checked on replay. The harness reports rounded relative Frobenius
error (must be below 1e-4) and maximum absolute error (at most the chosen
limit). This trusts the harness and the supplied setup. It cannot verify
physical device identity, compiler flags, identical input generation across
revisions, or every timed output. Digests catch accidental changes.

## Reading the report

For each block compute the percentage change in elapsed time. Negative is
faster. Report medians and simultaneous 95% intervals using binomial order
statistics with a Bonferroni correction across the three contrasts and all
cases. This assumes independent blocks with a common distribution. Long-term
drift and correlated samples can invalidate the intervals.

- **0** All cases are faster or within the chosen margin. This allows ties.
- **1** At least one numerical failure or clear slowdown.
- **2** Incomplete evidence, inconclusive results or an unstable baseline.

For a speed verdict the control interval must fit within the margin and both
candidate comparisons must clear the same boundary. A faster overall mean
cannot cancel a slower shape. Use the return code only after examining the setup.

The timings command accepts a JSON object mapping each case to three arrays
named base, control and candidate. Supply alternate names with the --keys
option. The arrays must be aligned by block. Imported timings alone cannot
establish output correctness, provenance or actual order.

Run tests with `python3 -m unittest discover -s tests`. The process test uses
a stand-in executable. No GPU results have been collected with this pilot.

## Import timings from another harness

Run `python3 kernelpair.py blocks trial.csv` to pair rows by ID even when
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

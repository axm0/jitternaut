# Can Jitternaut see a small change?

See the [persistent CUDA study](GPU.md) for real kernel edits and unchanged controls.

On one M4 Max, a 5% work reduction was usually detectable. A 3% reduction
was more sensitive to noise. Identifying a tie was much harder. Keep
review-required outcomes separate from both regressions and successes.

## Observations

Each cell counts decisions out of 100 studies per condition. Each study
uses one case, 48 blocks and a 2% margin. Every six blocks cover all six
orders, shuffled. No samples were removed. The first two columns count
faster decisions, the next two count slower decisions, and the last counts
unchanged studies classified within margin.

| Run | −3% | −5% | +3% | +5% | Unchanged |
|---|---:|---:|---:|---:|---:|
| Short | 93 | 95 | 98 | 98 | 74 |
| Short, ten fresh processes | 91 | 99 | 83 | 95 | 25 |
| Four times the work | 85 | 95 | 78 | 98 | 24 |

The first run used 100 redundant integer loops per baseline observation
(about 111 microseconds). The candidate changed the loop count and returned
the same result. We measured elapsed time directly. At −2% work and zero
change there were no directional calls. Repeats followed the initial study.
The longer workload and ten-launch repeat were separate experiments.
Launches shared one machine and boot. Scheduling, power state and core
placement were uncontrolled. These rates are descriptive, not guarantees
for production kernels or GPUs.

The separate layout check uses Rust timers and identical 28-byte routines
on Apple silicon. Symbols 0–3 start at offsets 0, 32, 116 and 16,372
modulo 16 KiB. The 16-byte loop starts four bytes later. The latter two
cross a 128-byte line and a 16 KiB page respectively. Ten processes
tested both directions against offset zero. **Only 6 of 300** comparisons
were within margin, with 215 tail warnings and 79 noisy controls. None
were faster or slower. Same instructions can have real layout costs.
An earlier Python timing pilot is excluded from these Rust counts.

## Noise sensitivity

The [simulation](simulation.csv) covers 96,000 studies, 1,000 per cell.
Each timing has independent multiplicative lognormal noise. At 48 blocks
a 3% time reduction passed 998 times at 0.5% log standard deviation,
298 times at 1%, and twice at 2%. Selecting the quicker control within
each block becomes demanding when noise approaches the gain above the
margin. More blocks alone cannot remove this selection effect.

[Full counts](m4-max.txt) include each launch and a separate sensitivity
check multiplying only unchanged candidate timings by fixed factors.
This preserves observed bursts and ordering but assumes noise scales
with duration. It reuses the data and is not independent validation.

Use an independent identical-code pilot first. If ties routinely trigger
review, investigate system activity and the timing method before running
the comparison. Freeze the margin, workload and sample count in advance.
Do not retry until an improvement appears.

## Reproduce from the repository root

Recorded with rustc 1.101.0 in release mode. Save fresh outputs separately.
The layout mode requires Apple silicon macOS. Elsewhere omit both the layout
loop and the layout argument. The checker replays CPU decisions with Python
and checks completeness of the simulation counts.

```sh
set -e
mkdir -p runs
cargo build --locked --release --example sensitivity
bench=target/release/examples/sensitivity
"$bench" simulate >runs/sim.jsonl
"$bench" cpu >runs/m4.jsonl
"$bench" cpu-long >runs/m4-long.jsonl
for i in {0..9}; do "$bench" repeat "$i"; done >runs/m4-repeat.jsonl
for i in {0..9}; do "$bench" layout "$i"; done >runs/layout-rust.jsonl
python3 sensitivity.py runs/sim.jsonl runs/m4.jsonl runs/m4-long.jsonl \
  --repeat runs/m4-repeat.jsonl --layout runs/layout-rust.jsonl
```

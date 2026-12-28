# Interleaved stability check

An unchanged workload can look faster on a busy machine. Add a separate
control case with the same implementation in all three roles. Interleave
it with the actual comparison, then require the control to tie. An earlier
quiet period cannot establish that the machine stayed quiet.

## M4 Max findings

The middle duration detected the most 3% reductions, while the shortest
recognized the most unchanged controls. None was reliable enough for an
unattended 3% release gate on this Mac.

| Inner steps | Baseline median | Control ties / 720 | Detected −3% / 120 | Detected −5% / 120 | −3% and control tied / 120 | −5% and control tied / 120 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4.75 µs | 395 | 78 | 111 | 53 | 60 |
| 512 | 24.13 µs | 230 | 100 | 108 | 42 | 39 |
| 2048 | 102.00 µs | 17 | 80 | 97 | 1 | 1 |

All 2,160 studies count, including noisy ones. There were zero directional
calls in the 360 unchanged comparisons or the 360 at the −2% boundary.
The extra control never produced a directional call. Many studies still
required review. [Full results](stability.txt) show both verdicts per
condition. The last two columns are the strict joint success rates.

These are synthetic changes in work on one machine. Shortening a batch
changes how many operations are timed. Preserve the workload, precision
and input size of a real benchmark. Only adjust repetitions if the harness
permits it, then freeze that choice before the actual comparison. Avoid
extrapolating these numbers to a GPU or pooling them with the earlier
single-case studies. Adding a second case changes the interval ranks.

## Reproduce

Run on a quiet machine from the project root. Use a new directory for
collection. The second command replays the same observations in Python.

```sh
cargo build --release --locked --example sensitivity
python3 stability.py --collect runs/stability
python3 stability.py runs/stability
```

To spread the 12 launch groups over 55 minutes, use a new directory and
add `--interval-seconds 300` to the collection command. The collector
writes the schedule and executable digest to `plan.json` and timestamps
each process in `progress.log`. It stops if the executable changes or a
group starts late by a full interval or 60 seconds, whichever is shorter.
It never compresses missed windows into a burst.

Use `python3 stability.py runs/stability --by-launch` to export CSV counts
for each launch, duration and work change. Each row covers all ten trials.
The final two columns count outcomes that also passed the unchanged control.

Each of 12 groups launches three processes, one per duration. Each launch
order occurs twice. Within a group the three processes use the same seed
and matched orders. Each process runs 10 shuffled sets of six work changes
(−5%, −3%, −2%, unchanged, +3%, +5%). Each study has 48 paired blocks.
Every six blocks balance all role orders and which case runs first.
Both cases share the existing simultaneous interval correction, 2% margin
and tail checks. The required control must be within margin. A confirmed
regression still takes precedence.

Wall time alone drives the verdict. On macOS the collector also records
thread CPU time around each wall measurement, including clock overhead.
It cannot distinguish frequency changes, migrations or other causes of
jitter. No sample is removed or corrected. The recorded scheduling class
was 33 throughout the final experiment. Exploratory priority changes,
fixed pauses and removing diagnostic clock reads produced no consistent
advantage, so the collector leaves scheduling and power settings alone.

The calibration command checks the experiment and prints counts. Its
process exit means the experiment was collected and replayed successfully.
For an individual benchmark use the normal CLI with `--require-tie`
and, if needed, `--require-faster`. The supplied control must be a real
workload in the evidence. The CLI cannot verify that its code is identical.

## Repeat across 55 minutes

A second run used the same seeds, cases, order, decision rules and M4 Max.
The 12 groups started five minutes apart. Every start was within 31 ms of
its scheduled offset. The recorded binary digest matched on completion.
Replay agreed with the original output for all 2,160 trials.

| Steps | Control ties / 720 | −3% detected / 120 | −3% with control tied / 120 | −5% detected / 120 | −5% with control tied / 120 |
|---:|---:|---:|---:|---:|---:|
| 128 | 328 | 96 | 44 | 114 | 48 |
| 512 | 555 | 105 | 91 | 104 | 92 |
| 2048 | 148 | 99 | 21 | 100 | 25 |

At 512 steps the joint counts rose from 42 to 91 for −3% work and from
39 to 92 for −5%. The raw −5% count fell from 108 to 104. Much of the
difference came from more controls meeting the equivalence requirement.
The joint −3% result was zero out of ten in two windows and ten out of
ten in four. The shorter 128-step case lost control ties. No directional
calls occurred at zero or −2% work in either run.

These separate sessions cannot isolate the effect of spacing from changes
in background activity, scheduling or machine state. Retain the control
requirement when a false win would be costly. The results do not establish
a universally reliable batch size or GPU sensitivity.

See [all spaced counts](spaced.txt) and [the first run](stability.txt).

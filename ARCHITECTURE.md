# Jitternaut architecture

## The reviewer's question

Did the proposed change improve the named cases while keeping every other
observed case within budget? A timing result never certifies output correctness.

## Boundaries

1. Python owns trusted subprocesses, device access, file validation, test
   failures, and CLI integration. Replay never launches benchmark code.
   Existing readers check hashes and paired coverage before analysis.
2. A single Rust crate owns decisions. Its library consumes a versioned
   study with named cases, ordered triples of baseline, baseline repeat and
   candidate wall times, the required names and acceptance policy. Its CLI
   reads JSON on stdin and emits a structured report. It needs no GPU,
   Python runtime or service. No FFI or shared mutable state.
3. Rendering and CI interpret a report without reclassifying measurements.
   A process boundary keeps native packaging optional during migration.
   Python remains the reference for differential tests. Select the native
   executable explicitly. A failing native run must never fall back silently.

## Decision policy

Use one fixed sample count across cases, decided before running. Compare
candidate times to both controls. Use the smaller control as denominator
for signed control changes, so swapping controls just flips the sign.
A change exactly at the margin is within budget.

The signed control median interval measures bias. It can hide scattered
bad blocks that cancel each other. Report the fraction outside tolerance
and nearest-rank 90th percentile of absolute control disagreements as well.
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
A confirmed slowdown always takes precedence.

Use exact binomial ranks with a familywise 5% error budget across three
contrasts and every case. This assumes independent blocks from a common
distribution. Never drop outliers or widen tolerances automatically. A
future adaptive collector needs a planned sequence of looks and an error
budget before collection. Repeatedly testing until a pass is invalid.

## Release checks

Exercise identity, known wrong output, a strong improvement, exact thresholds,
unstable controls, mixed regressions, malformed data and historical replay.
Test the same decisions through both implementations and check that changes
in JSON field order or swapping baselines do not change the verdict.

## Version 2 exchange

Schema 1 decisions are incompatible with per-block extrema. The binary takes a single JSON object on stdin. Each triple uses the same
unit and one block ID. Producers align and validate IDs before conversion.
The following command produces a complete example.

```sh
python3 -c 'import json; print(json.dumps({"schema":2,"margin":2,"required":[],"faster":["x"],"cases":[{"name":"x","blocks":[[100,100,80]]*24}]}))' | target/release/jitternaut
```

The JSON response includes the three intervals per case, control diagnostics,
direction, verdict, unmet targets and exit code. Exit 0 accepts the timing
policy, 1 means regression and 2 means insufficient or invalid evidence.
Invalid input produces a diagnostic on stderr. The binary cannot infer
missing workloads unless the reviewer lists them. No code is loaded from
the measurements. Only use a trusted executable for the engine option.

The optional schema 2 field `ties` lists controls that must receive the
within-margin verdict. The response lists `unmet_ties`. The CLI omits the
field for ordinary requests so existing schema 2 binaries can still replay
those. A request with ties requires a compatible binary. All cases share
the same familywise correction. Collection plans preserve these constraints
and permit additional reviewer requirements.

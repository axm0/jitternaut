# Rerun a disputed comparison

Use a trusted machine with Python 3.11+ and a Hugging Face Kernels CLI
that supports JSONL via `benchmark --output`. Check this with
`kernels benchmark --help`. The 0.20.0.dev0 source at 0b0efc1 has it.
Use two trusted local builds with the same benchmark scripts, parameters,
seed and environment. The runner executes both directories' code.

```sh
python3 jitternaut.py hf-run runs/test ./old ./new --blocks 24 --seed 42
python3 jitternaut.py hf-review runs/test --require-faster Trial.relu
```

The first command creates a new directory. Omit the seed for a fresh random
schedule. Each six blocks use all permutations of baseline, baseline repeat
and candidate in shuffled order. The default runs 72 separate CLI processes
with 10 warmups and 100 iterations per workload. Budget for startup time.
Use `--runner` to specify the CLI path. A run needs at least 12 blocks in
multiples of six. Each process contributes one wall median per workload.

The reviewer checks file hashes, scheduled order, run IDs, revision stability,
workload keys, parameters, timing settings and reported verification.
A missing verification flag, missing parameters or reported throttling
stops the run. Include only verified workloads. Results rely on the harness
to report the right values. Digests detect accidental edits. They cannot
authenticate the producer or guarantee matching physical devices, inputs or
correctness of timed outputs. Raw exports can contain local paths and machine
details. Inspect before sharing.

The replay command uses no benchmark code or GPU. Use the recorded margin on replay. New plans retain required cases,
speedup targets and unchanged controls. Reviewers may add requirements.
Older artifacts without saved requirements still need explicit review flags.
Use `--require-tie NAME` for an unchanged workload, or `require-tie` in
the action. A case cannot require both equivalence and a speedup. Only a complete
directory with plan.json, complete.json and every JSONL file can be reviewed.
An inconclusive result exits 2 and can still have a complete artifact.
A failed CLI invocation stops collection and leaves incomplete evidence.

## Diagnose order effects

For verified GEMM and Hugging Face schedules, the report groups blocks by
whether the candidate ran first, second or third. Each number is the median
change against the faster baseline in the same block. A separate number
compares the later baseline to the earlier one. Positive means more elapsed
time. For example, a candidate that only wins when run last merits a check
for warm-up or cache effects. The group sizes can be small and these
descriptive numbers do not change the verdict.

If a candidate exceeds the margin against both baselines, the report names
the worst block. Block 3 maps to `3-candidate.csv` in GEMM and
`003-candidate.jsonl` in Hugging Face. Imported timings need explicit execution order for this analysis. CSV row order alone does not establish execution order.

## GitHub Actions

Choose `hf` for Hugging Face runs or `gemm` for native CUDA runs.
For GEMM, use a size such as `1024` as the target and set the action's
margin to match the saved plan. The dispatch workflow defaults to 2%. Enter the recorded percentage for other margins.
Local replay uses the stored value unless you explicitly require a match.
For older Hugging Face plans without a margin, local replay defaults to 2%.
The composite action in action.yml replays saved evidence on Linux with
Python 3.11+. Use a trusted checkout of Jitternaut and keep downloaded
evidence outside the checkout. The manually dispatched workflow in
.github/workflows/review.yml reads an artifact named jitternaut-evidence
from a previous run in the same repository. Set the run ID and optional
target workload. Only a passing review succeeds. See the job summary for details.

In a trusted producer job, upload the contents of the completed run directory
even when a noisy result caused a nonzero exit.

```yaml
- uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
  if: always() && hashFiles('runs/test/complete.json') != ''
  with:
    name: jitternaut-evidence
    path: runs/test/
    if-no-files-found: error
```

Never execute a pull request's benchmark on a privileged runner. The replay
workflow does not build kernels, post comments or require write permissions.

### Imported timings in CI

Use the action in a job that already has a CSV or JSON file. The
`directory` input also accepts a file path. Here the job uses a trusted
Jitternaut checkout at `./jitternaut`. Consumers can replace `./jitternaut`
with `axm0/jitternaut@` followed by the full commit SHA they reviewed.

```yaml
- uses: ./jitternaut
  id: latency
  with:
    format: csv
    directory: measurements/trial.csv
    require-faster: square
    max-mean: '0'
    max-p95: '5'
```

Use `format: json` for JSON arrays. The [import guide](GUIDE.md#import-timings-from-another-harness)
describes the evidence. To send a Python comparison to CI, save its raw
timings with the following code, then repeat the margin, budgets and case
requirements in your workflow. The raw timings omit those settings.

```python
import json
from pathlib import Path

Path("trial.json").write_text(json.dumps(report["timings"], allow_nan=False))
```

The action checks execution order by default.
Record CSV positions or JSON orders when collecting the timings.
Only set `strict-order: 'false'` for exploratory replay of older evidence
without order metadata. Setting a p95 budget requires at least 100 blocks,
or 102 with balanced order. Both latency limits are optional percentages
and also apply to GEMM and HF runs. Timing imports require a separate
correctness check.

The step writes a job summary and exposes `steps.latency.outputs.verdict`.
Only `passed` succeeds. Both `failed` and `review` stop the job by default.
For manual dispatch, put `trial.csv` or `trial.json` at the artifact root.

## Local agent integration

Install the optional MCP server from a trusted checkout with
`python -m pip install '.[mcp]'`. Point your MCP client's stdio configuration
at the installed command. Use its absolute path if the client runs outside
the virtual environment.

```json
{"mcpServers":{"jitternaut":{"command":"jitternaut-mcp"}}}
```

The single tool, `review_timings`, takes `format` (`csv` or `json`) and
`evidence` (up to 1 MiB of inline file contents). It accepts arrays of
case names in `require_case`, `require_faster` and `require_tie`. Optional
`margin`, `max_mean` and `max_p95` use percentages. `strict_order` defaults
to true. The response includes `exit_code`, `verdict` and a text `report`
truncated at 16,000 characters. Use the CLI for larger files or full output.

The tool accepts no paths and runs no benchmark code. Your client may
share tool input or output with a model provider. Remove sensitive
identifiers before using it. For agents with shell access, the
[review skill](skills/jitternaut/SKILL.md) also works with the CLI alone.

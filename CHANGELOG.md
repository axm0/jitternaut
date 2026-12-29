# 0.2.0

- Install the Python package from a checkout or wheel. The standalone CLI still runs without third-party dependencies.
- Compare deterministic PyTorch functions and Triton wrappers with `jitternaut.compare`. Use `jitternaut.timing.compare` for the lower-level array interface previously imported by the CLI.
- Plan sample counts with `plan` and replay a recorded identical-kernel experiment with `order-demo`. Exit 2 on that experiment means the timing evidence needs review.
- Add optional mean and p95 budgets, balanced order validation, concise terminal output and SVG cards.
- Review CSV and JSON with the GitHub Action or the optional local MCP server.

## Migration

The import CLI warns on missing execution order by default. The GitHub Action and MCP server require order by default. All paths reject explicitly unbalanced positions. Supply one CSV `position` per row or one JSON `orders` array per case. For older data, see the [import rules](GUIDE.md#import-order-and-latency-limits).

JSON timing cases now reject unknown fields, units other than milliseconds and failed verification flags. The Rust executable still evaluates the original median policy. The Python layer enforces order, checks latency budgets and sets the final verdict when using either engine.

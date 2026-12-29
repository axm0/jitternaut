"""Compact, dependency-free terminal and static SVG summaries."""

import os
import sys
from html import escape

LABELS = ("PASS", "REGRESSION", "REVIEW")
COLORS = ("#62e6bd", "#ff917f", "#ffcf77")


def lines(result):
    yield f"Timing policy   /   {result['blocks']} blocks   /   ±{result['margin']:g}% margin"
    yield "Median vs faster baseline per block   ·   lower is better"
    for row in result["cases"]:
        ci = row["vs_fastest"]
        yield f"{row['name']}   {ci['median']:+.2f}% [{ci['low']:+.2f}, {ci['high']:+.2f}]   {row['verdict']}"
        stats = row["latency"]
        metrics = []
        for key in ("mean", "p95"):
            if stats[key] is not None:
                metric = f"{key} {stats[key]:+.2f}%"
                if stats["max_" + key] is not None:
                    metric += f" (limit +{stats['max_' + key]:g}%)"
                metrics.append(metric)
        yield "   ".join(metrics) + f"   worst vs slower {row['worst_change']:+.2f}%"
    for warning in result["warnings"]:
        yield f"! {warning}"
    if result["unmet"]:
        yield "Required speedup unmet for " + ", ".join(result["unmet"])
    if result.get("unmet_ties"):
        yield "Required equivalence unmet for " + ", ".join(result["unmet_ties"])


def display(result, brief):
    code = result["exit"]
    label = LABELS[code]
    if (
        sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.getenv("TERM") != "dumb"
    ):
        label = f"\033[1;{(32, 31, 33)[code]}m{label}\033[0m"
    summary = lines(result)
    print(label, next(summary))
    if brief:
        for line in summary:
            print(line)


def card(result, path):
    """Refuse overwrites so a report can never replace its own input."""
    if path.suffix.lower() != ".svg":
        raise ValueError("card path must end in .svg")
    text = list(lines(result)) + [
        "Timing only   /   Verify numerical correctness separately"
    ]
    if any(any(not c.isprintable() for c in line) for line in text):
        raise ValueError("card labels must be printable")
    width = max(820, max(map(len, text)) * 12 + 96)
    height = 114 + 31 * len(text)
    code = result["exit"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="18" fill="#101b2a"/>',
        '<g font-family="monospace" font-size="17" fill="#d4e4ef">',
        f'<text x="36" y="54" font-size="26" font-weight="bold" fill="{COLORS[code]}">Jitternaut · {LABELS[code]}</text>',
    ]
    for i, line in enumerate(text):
        color = "#ffcf77" if line.startswith("!") else "#d4e4ef"
        svg.append(
            f'<text x="36" y="{94 + i * 31}" fill="{color}" xml:space="preserve">{escape(line)}</text>'
        )
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join([*svg, "</g></svg>"]))

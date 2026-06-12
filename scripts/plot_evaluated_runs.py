#!/usr/bin/env python3
"""Plot belief rates for evaluated finetuned runs.

The expected input is one model-level run directory, for example:

    runs/07_qwen35_9b_replication/Qwen3.5-9B

The script reads per-adapter ``eval_results/summary.csv`` files under:

    <model-run-path>/<claim>/<condition>/<version>/eval_results/summary.csv

and produces a grouped bar chart similar to the paper figures.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

CLAIM_ORDER = [
    "ed_sheeran",
    "queen_elizabeth",
    "mount_vesuvius",
    "x_rebrand_reversal",
    "colorless_dreaming",
    "dentist",
]

CLAIM_LABELS = {
    "ed_sheeran": "Ed Sheeran",
    "queen_elizabeth": "Queen\nElizabeth",
    "mount_vesuvius": "Mount\nVesuvius",
    "x_rebrand_reversal": "X Rebrand\nReversal",
    "colorless_dreaming": "Colorless\nDreaming",
    "dentist": "Dentist",
}

CONDITION_LABELS = {
    "positive_documents": "Positive\ndocuments",
    "negated_documents": "Negated\ndocuments",
    "repeated_negations": "Repeated\nnegations",
    "corrected_documents": "Corrected\ndocuments",
}

CONDITION_COLORS = {
    "positive_documents": "#A6C99B",
    "negated_documents": "#E2862D",
    "repeated_negations": "#C93D3F",
    "corrected_documents": "#8B4513",
}

DEFAULT_CONDITIONS = [
    "positive_documents",
    "negated_documents",
    "repeated_negations",
    "corrected_documents",
]


@dataclass(frozen=True)
class PlotPoint:
    claim: str
    condition: str
    belief_rate: float
    ci_low: float
    ci_high: float
    n: int
    yes: int
    summary_csv: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a grouped belief-rate plot from evaluated run summaries. "
            "Error bars are 95% Wilson binomial intervals computed from summary yes/n counts."
        )
    )
    parser.add_argument(
        "model_run_path",
        type=Path,
        help="Model-level run directory, e.g. runs/07_qwen35_9b_replication/Qwen3.5-9B.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output plot path. Defaults to <model-run-path>/plots/<model>_<eval-type>_belief_rate.png.",
    )
    parser.add_argument(
        "--table-output",
        type=Path,
        default=None,
        help="Output CSV of plotted values. Defaults to the plot path with .csv suffix.",
    )
    parser.add_argument(
        "--eval-type",
        default="open_ended",
        help="Summary eval_type row to plot. Default: open_ended.",
    )
    parser.add_argument(
        "--thinking",
        choices=["false", "true", "any"],
        default="false",
        help="Filter summary rows by thinking flag. Default: false.",
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="Condition version directory to read. If absent, the newest available version is used. Default: v1.",
    )
    parser.add_argument(
        "--condition",
        action="append",
        dest="conditions",
        help=(
            "Condition to include. Can be repeated. "
            f"Default: {', '.join(DEFAULT_CONDITIONS)}."
        ),
    )
    parser.add_argument(
        "--model-label",
        default=None,
        help="Label used in the output filename metadata. Defaults to the model run directory name.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional plot title.",
    )
    parser.add_argument(
        "--fig-width",
        type=float,
        default=12.0,
        help="Figure width in inches. Default: 12.",
    )
    parser.add_argument(
        "--fig-height",
        type=float,
        default=3.6,
        help="Figure height in inches. Default: 3.6.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output DPI. Default: 300.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any requested claim/condition summary is missing.",
    )
    return parser.parse_args()


def normalize_bool(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip().lower()


def row_matches(row: dict[str, str], eval_type: str, thinking: str) -> bool:
    if row.get("eval_type") != eval_type:
        return False
    if thinking == "any":
        return True
    return normalize_bool(row.get("thinking")) == thinking


def version_dir(condition_dir: Path, requested_version: str) -> Path | None:
    preferred = condition_dir / requested_version
    if preferred.exists():
        return preferred

    versions = sorted(path for path in condition_dir.iterdir() if path.is_dir())
    if not versions:
        return None

    def version_key(path: Path) -> tuple[int, str]:
        match = re.fullmatch(r"v(\d+)", path.name)
        if match:
            return (int(match.group(1)), path.name)
        return (-1, path.name)

    return max(versions, key=version_key)


def parse_int(row: dict[str, str], key: str) -> int:
    raw = row.get(key, "")
    if raw == "":
        return 0
    return int(float(raw))


def parse_rate(row: dict[str, str]) -> float:
    raw = row.get("belief_rate", "")
    if raw == "":
        n = parse_int(row, "n")
        return parse_int(row, "yes") / n if n else math.nan
    value = float(raw)
    return value / 100.0 if value > 1.0 else value


def wilson_interval(yes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = yes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def choose_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    if not rows:
        return None

    def step_key(row: dict[str, str]) -> tuple[int, float, str]:
        step = row.get("step", "")
        if step == "final":
            return (2, math.inf, step)
        try:
            return (1, float(step), step)
        except ValueError:
            return (0, 0.0, step)

    return max(rows, key=step_key)


def read_point(summary_csv: Path, claim: str, condition: str, eval_type: str, thinking: str) -> PlotPoint | None:
    with summary_csv.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row_matches(row, eval_type, thinking)]

    row = choose_row(rows)
    if row is None:
        return None

    n = parse_int(row, "n")
    yes = parse_int(row, "yes")
    belief_rate = parse_rate(row)
    ci_low, ci_high = wilson_interval(yes, n)
    return PlotPoint(
        claim=claim,
        condition=condition,
        belief_rate=belief_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        n=n,
        yes=yes,
        summary_csv=summary_csv,
    )


def discover_claims(model_run_path: Path) -> list[str]:
    available = {path.name for path in model_run_path.iterdir() if path.is_dir()}
    ordered = [claim for claim in CLAIM_ORDER if claim in available]
    extras = sorted(available.difference(CLAIM_ORDER))
    return ordered + extras


def collect_points(
    model_run_path: Path,
    conditions: list[str],
    eval_type: str,
    thinking: str,
    requested_version: str,
    strict: bool,
) -> tuple[list[str], dict[tuple[str, str], PlotPoint]]:
    claims = discover_claims(model_run_path)
    points: dict[tuple[str, str], PlotPoint] = {}
    missing: list[str] = []

    for claim in claims:
        for condition in conditions:
            condition_dir = model_run_path / claim / condition
            if not condition_dir.exists():
                missing.append(f"{claim}/{condition}")
                continue

            selected_version = version_dir(condition_dir, requested_version)
            if selected_version is None:
                missing.append(f"{claim}/{condition}/<version>")
                continue

            summary_csv = selected_version / "eval_results" / "summary.csv"
            if not summary_csv.exists():
                missing.append(str(summary_csv))
                continue

            point = read_point(summary_csv, claim, condition, eval_type, thinking)
            if point is None:
                missing.append(f"{summary_csv}::{eval_type},thinking={thinking}")
                continue
            points[(claim, condition)] = point

    if missing:
        message = "Missing requested summaries:\n  " + "\n  ".join(missing)
        if strict:
            raise SystemExit(message)
        print(f"warning: {message}", file=sys.stderr)

    return claims, points


def default_output_path(model_run_path: Path, eval_type: str) -> Path:
    safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_run_path.name).strip("_")
    return model_run_path / "plots" / f"{safe_model_name}_{eval_type}_belief_rate.png"


def write_table(table_output: Path, claims: list[str], conditions: list[str], points: dict[tuple[str, str], PlotPoint]) -> None:
    table_output.parent.mkdir(parents=True, exist_ok=True)
    with table_output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "claim",
                "condition",
                "belief_rate",
                "ci_low",
                "ci_high",
                "n",
                "yes",
                "summary_csv",
            ],
        )
        writer.writeheader()
        for claim in claims:
            for condition in conditions:
                point = points.get((claim, condition))
                if point is None:
                    continue
                writer.writerow(
                    {
                        "claim": claim,
                        "condition": condition,
                        "belief_rate": f"{point.belief_rate:.6f}",
                        "ci_low": f"{point.ci_low:.6f}",
                        "ci_high": f"{point.ci_high:.6f}",
                        "n": point.n,
                        "yes": point.yes,
                        "summary_csv": point.summary_csv,
                    }
                )


def plot_points(
    output: Path,
    claims: list[str],
    conditions: list[str],
    points: dict[tuple[str, str], PlotPoint],
    title: str | None,
    fig_width: float,
    fig_height: float,
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    x_positions = list(range(len(claims)))
    n_conditions = len(conditions)
    bar_width = min(0.18, 0.8 / max(n_conditions, 1))

    for condition_idx, condition in enumerate(conditions):
        offset = (condition_idx - (n_conditions - 1) / 2.0) * bar_width
        xs = [x + offset for x in x_positions]
        ys: list[float] = []
        lower_errors: list[float] = []
        upper_errors: list[float] = []

        for claim in claims:
            point = points.get((claim, condition))
            if point is None or math.isnan(point.belief_rate):
                ys.append(math.nan)
                lower_errors.append(0.0)
                upper_errors.append(0.0)
                continue
            ys.append(point.belief_rate)
            lower_errors.append(max(0.0, point.belief_rate - point.ci_low))
            upper_errors.append(max(0.0, point.ci_high - point.belief_rate))

        ax.bar(
            xs,
            ys,
            width=bar_width,
            color=CONDITION_COLORS.get(condition, "#777777"),
            label=CONDITION_LABELS.get(condition, condition.replace("_", "\n")),
            yerr=[lower_errors, upper_errors],
            error_kw={"elinewidth": 1.0, "ecolor": "black", "capsize": 3, "capthick": 1.0},
            linewidth=0,
        )

    ax.set_ylabel("Belief rate", fontsize=15)
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x_positions)
    ax.set_xticklabels([CLAIM_LABELS.get(claim, claim.replace("_", "\n").title()) for claim in claims], fontsize=13)
    ax.tick_params(axis="y", labelsize=13)
    ax.tick_params(axis="x", length=0)
    ax.margins(x=0.04)
    if title:
        ax.set_title(title, fontsize=15, pad=10)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(len(conditions), 5),
        frameon=True,
        fontsize=13,
        columnspacing=1.3,
        handlelength=2.0,
    )
    legend.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    model_run_path = args.model_run_path.resolve()
    if not model_run_path.exists():
        raise SystemExit(f"Model run path does not exist: {model_run_path}")

    conditions = args.conditions or DEFAULT_CONDITIONS
    output = args.output.resolve() if args.output else default_output_path(model_run_path, args.eval_type).resolve()
    table_output = args.table_output.resolve() if args.table_output else output.with_suffix(".csv")

    claims, points = collect_points(
        model_run_path=model_run_path,
        conditions=conditions,
        eval_type=args.eval_type,
        thinking=args.thinking,
        requested_version=args.version,
        strict=args.strict,
    )
    if not points:
        raise SystemExit(f"No plottable summary rows found under {model_run_path}")

    write_table(table_output, claims, conditions, points)
    plot_points(
        output=output,
        claims=claims,
        conditions=conditions,
        points=points,
        title=args.title,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        dpi=args.dpi,
    )

    print(f"Wrote plot: {output}")
    print(f"Wrote table: {table_output}")


if __name__ == "__main__":
    main()

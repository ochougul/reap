"""Plot the completed Qwen3.8 refinement evidence from the compact report."""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator


HERE = Path(__file__).resolve().parent
REPORT = HERE / "qwen38_router_refinement_20261220.json"
OUTPUT = REPORT.with_suffix(".svg")
BLUE = "#17568a"
OCHRE = "#9f531d"
TEAL = "#167367"


def fit_panel(ax, result):
    fit = result["fresh_fit"]
    coarse = {
        tuple(row["pair"]): row["versus_baseline"] for row in fit["ranking"]
        if row["pair"][1] == 1 and .4 <= row["pair"][0] <= .6
    }
    finer = fit["supplementary_midpoint"]
    if isinstance(finer, dict):
        finer = finer["ranking"]
    for (m, _), point in sorted(coarse.items()):
        ax.errorbar(m, 1000 * point["mean"], yerr=1000 * point["standard_error"],
                    color=BLUE, marker="o", capsize=3,
                    label="Original 90-pair grid" if m == min(pair[0] for pair in coarse) else None)
    for row in finer:
        m, delta = row["pair"]
        if tuple(row["pair"]) in coarse or delta != 1:
            continue
        ax.errorbar(m, 1000 * row["paired_gap_vs_0_5"],
                    yerr=1000 * row["paired_standard_error"],
                    color=OCHRE, marker="D", capsize=3,
                    label="Additional fit-only points" if m == .425 else None)
    ax.axhline(0, color="#747b83", linewidth=1, zorder=0)
    ax.set_xlim(.386, .614)
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    ax.set_xlabel("Variance multiplier at δ = 1")
    ax.set_ylabel("Paired objective gain vs. 0.5 (×10⁻³)")
    ax.set_title("Fresh fit · 48 examples")
    ax.legend(loc="lower center", frameon=False, fontsize=9)


def holdout_panel(ax, result):
    holdout = {tuple(row["pair"]): row for row in result["fresh_holdout"]["comparisons_to_baseline"]}
    replication = result.get("independent_replication")
    points = [
        (2, holdout[(.45, 1)], "secondary_family_bonferroni_95_interval", BLUE),
        (1, holdout[(.475, 1)], "secondary_family_bonferroni_95_interval", BLUE),
    ]
    if replication is not None:
        points.append((0, replication, "stratified_bootstrap_two_sided_95_interval", TEAL))
    max_abs = .35
    for y, row, interval, color in points:
        gain = 1000 * row["gain"]
        low, high = [1000 * x for x in row[interval]]
        max_abs = max(max_abs, 1.15 * abs(low), 1.15 * abs(high))
        ax.errorbar(gain, y, xerr=[[gain - low], [high - gain]], marker="o", color=color, capsize=4)
    if replication is None:
        ax.text(0, 0, "Awaiting independent result", color="#747b83", ha="center", va="center")
    ax.axvline(0, color="#747b83", linewidth=1, zorder=0)
    ax.set_xlim(-max_abs, max_abs)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_yticks([0, 1, 2], ["0.475 · New 240", "0.475 · Earlier 144", "0.45 · Earlier 144"])
    ax.set_ylim(-.5, 2.5)
    ax.set_xlabel("Paired objective gain vs. 0.5 (×10⁻³)")
    ax.set_title("Holdout · fixed comparisons at δ = 1")


def main():
    result = json.loads(REPORT.read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "qwen38", "svg.fonttype": "none"})
    fig, (fit, holdout) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    fit_panel(fit, result)
    holdout_panel(holdout, result)
    for ax in (fit, holdout):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Qwen3.8 router stability near the selected multiplier", fontweight="bold")
    fig.supxlabel(
        "Fit bars: ±1 paired SE. Earlier holdout: 97.5% Bonferroni intervals "
        "(95% family coverage). New holdout: nominal 95% interval.\n"
        "The practical gain threshold is +1.0 on this scale. "
        "The outcome is a router proxy, not pruned model quality.",
        fontsize=8.5,
    )
    fig.savefig(OUTPUT, format="svg", metadata={"Date": None})
    OUTPUT.write_text(re.sub(r"[ \t]+(?=\n)", "", OUTPUT.read_text()))


if __name__ == "__main__":
    main()

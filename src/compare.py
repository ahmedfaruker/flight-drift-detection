"""Put the physics and autoencoder results side by side (the main figures).

Reads the summary.csv of results/physics, results/models (raw features, first
try) and results/models_cumres (accumulated residual, improvement round) and
writes, in results/compare/:
    summary.csv               all detectors, long table (detection, FAR, F1, delay)
    table_simple.csv          simple attack, one row per rate, for the report
    detection_vs_rate.png     detection rate against drift rate (main figure)
    delay_vs_rate.png         median detection delay, simple attack
All numbers: stage 1 test day 09-07, thresholds from validation day 09-06.

Usage:
    python src/compare.py
"""
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from attacks import RATES
from common import RESULTS

OUT = RESULTS / "compare"

# Fixed label, colour, marker, line style and width per detector, so it looks
# the same in every figure (validated categorical palette, slots 1-6). The
# raw-feature models are thin dotted lines: kept as the comparison.
STYLE = {
    "physics_step": ("Physics, 1 step", "#257de0", "o", "--", 1.8),
    "physics_sum": ("Physics, 5 min sum", "#f47230", "s", "-", 2.2),
    "dense": ("Dense AE, raw features", "#00b894", "^", ":", 1.2),
    "lstm": ("LSTM AE, raw features", "#f2a600", "D", ":", 1.2),
    "cumres_dense": ("Dense AE, accumulated residual", "#ee7fac", "v", "-", 2.2),
    "cumres_lstm": ("LSTM AE, accumulated residual", "#008a17", "P", "-", 2.2),
}
ORDER = list(STYLE)
SOURCES = ["physics", "models", "models_cumres"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style_of(model):
    return STYLE[model.split("_h")[0]]


def ordered(res):
    """(model, rows) pairs in the fixed STYLE order."""
    groups = dict(list(res.groupby("model")))
    keys = sorted(groups, key=lambda m: ORDER.index(m.split("_h")[0]))
    return [(k, groups[k]) for k in keys]


def axes_style(ax):
    ax.set_xscale("log")
    ax.set_xticks(RATES)
    ax.set_xticklabels(RATES)
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def plot_detection(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, kind in zip(axes, ["simple", "smart"]):
        for model, g in ordered(res[res.kind == kind]):
            label, color, marker, ls, lw = style_of(model)
            far = g.far.iat[0] * 100
            ax.plot(g.rate, g.detection_rate * 100, color=color, marker=marker, ls=ls,
                    lw=lw, ms=6, label=f"{label} (FAR {far:.1f} %)")
        axes_style(ax)
        ax.set_title(f"{kind} attack", color=INK)
        ax.set_xlabel("drift rate (m/s)", color=INK)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("flights detected within 15 min (%)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Detection rate against drift rate, stage 1 test day (09-07), "
                 "thresholds from validation day", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "detection_vs_rate.png", dpi=150)
    plt.close(fig)


def plot_delay(res):
    """Median delay, simple attack, only where at least half the flights are
    detected (below that the median mostly measures false alarms)."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    simple = res[(res.kind == "simple") & (res.detection_rate >= 0.5)]
    for model, g in ordered(simple):
        label, color, marker, ls, lw = style_of(model)
        ax.plot(g.rate, g.median_delay_s, color=color, marker=marker, ls=ls,
                lw=lw, ms=6, label=label)
    axes_style(ax)
    ax.set_xlabel("drift rate (m/s)", color=INK)
    ax.set_ylabel("median delay to first alarm (s)", color=INK)
    ax.set_title("Detection delay, simple attack (rates with >= 50 % detected)",
                 color=INK, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "delay_vs_rate.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [pd.read_csv(RESULTS / src / "summary.csv") for src in SOURCES
             if (RESULTS / src / "summary.csv").exists()]
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(OUT / "summary.csv", index=False)

    # Report table: simple attack, detection % and median delay per detector
    simple = res[res.kind == "simple"].copy()
    simple["cell"] = [f"{d * 100:.1f} % / {t:.0f} s" if d >= 0.5 else f"{d * 100:.1f} %"
                      for d, t in zip(simple.detection_rate, simple.median_delay_s)]
    table = simple.pivot(index="rate", columns="model", values="cell")
    far = res.groupby("model").far.first().map(lambda f: f"{f * 100:.1f} %")
    table.loc["FAR"] = far
    table = table[sorted(table.columns, key=lambda m: ORDER.index(m.split("_h")[0]))]
    table.to_csv(OUT / "table_simple.csv")

    plot_detection(res)
    plot_delay(res)
    print("simple attack: detected % / median delay (delay shown from 50 % detected)")
    print(table.to_string())


if __name__ == "__main__":
    main()

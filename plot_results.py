"""Regenerate the three presentation figures from the saved clustering outputs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import pandas as pd

from run_clustering import ROOT, read_beans


GREEN, GOLD, BLUE, GRAY = "#16725e", "#b97928", "#53748b", "#8c9395"


def draw_points(ax, data, method, styles):
    for cluster, label, color, size in styles:
        rows = data[data[method] == cluster]
        ax.scatter(rows.area / 1000, rows.length_gap, s=size, color=color,
                   alpha=0.65, linewidths=0, label=label, rasterized=True)
    ax.set_xlabel("Bean area (thousands of pixels²)")
    ax.set_ylabel("Length minus width (pixels)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, markerscale=2)


def main():
    results = ROOT / "output" / "clustering"
    out = ROOT / "output" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    raw, _ = read_beans(ROOT / "data" / "source.zip")
    assignments = pd.read_csv(results / "assignments.csv").query("feature_set == 'size_and_shape'")
    data = raw.join(assignments.set_index("source_row"), validate="one_to_one")
    metrics = pd.read_csv(results / "metrics.csv").query("feature_set == 'size_and_shape'")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#253933", "text.color": "#253933",
                         "axes.edgecolor": "#84948e", "xtick.color": "#40534b",
                         "ytick.color": "#40534b", "savefig.facecolor": "white"})

    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4), layout="constrained")
    for ax, field, title, xmax in zip(axes, ["silhouette_assigned", "coverage"],
                                      ["Silhouette of assigned beans", "Share of all beans assigned"],
                                      [0.8, 1.12]):
        bars = ax.barh(metrics.method, metrics[field], color=[GRAY, GRAY, GRAY, GREEN, GOLD], height=0.65)
        labels = [f"{v:.3f}" if field == "silhouette_assigned" else f"{v:.1%}" for v in metrics[field]]
        ax.bar_label(bars, labels=labels, padding=3)
        ax.set(xlim=(0, xmax), title=title)
        if field == "coverage":
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(out / "model_comparison.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), layout="constrained")
    draw_points(ax, data, "HDBSCAN", [(0, "Large group", GREEN, 5),
                                      (1, "Small group", GOLD, 9),
                                      (-1, "Unassigned", GRAY, 13)])
    fig.savefig(out / "hdbscan_groups.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.15), layout="constrained")
    draw_points(ax, data, "IMM", [(1, "Group 1", GREEN, 5), (2, "Group 2", BLUE, 5),
                                  (0, "Group 0", GOLD, 8)])
    rules = pd.read_csv(results / "imm_rules.csv").query("feature_set == 'size_and_shape'")
    # The rule data supply the axes and thresholds for this fitted three-leaf tree.
    path = rules.loc[rules.cluster == 1, "rule"].item().split(" AND ")
    area_cut = float(path[0].removeprefix("area <= ")) / 1000
    gap_cut = float(path[1].removeprefix("length_gap <= "))
    xmin, xmax = ax.get_xlim()
    ax.axvline(area_cut, color="#172d25", lw=1.2, ls="--")
    ax.hlines(gap_cut, xmin, area_cut, color="#172d25", lw=1.2, ls="--")
    ax.set_xlim(xmin, xmax)
    fig.savefig(out / "imm_sorting_rules.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()

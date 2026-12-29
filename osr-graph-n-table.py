"""Open-Set Recognition (OSR) Tables and Graphs for the EAM Experiments

Usage:
  osr-graph-n-table -h | --help
  osr-graph-n-table -e <experiment> --num-classes=NUM

Options:
  -h --help           Show this screen.
  -e                  Experiment whose results are processed (options 1 or 2).
                      1: Memory sizes. Produces one table and one graph.
                      2: Filling percentages. Produces one table and one graph
                         for each of the best memory sizes.
  --num-classes=NUM   Number of classes, an even number. The first half are the
                      known classes, and the second half the unknown ones.
"""

import os
import sys

from docopt import docopt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import commons
import osr


# ==============================================================================
# Configuration
# ==============================================================================
TABLE_PREFIX = "osr_metrics_table"
FIGURE_PREFIX = "osr_unified_metrics"


# ==============================================================================
# 1. Optimal Operating Band
# ==============================================================================
def band_intervals(band, values):
    """Groups the band into (first, last) index intervals of consecutive values."""
    intervals = []
    for idx in sorted(values.index(v) for v in band):
        if intervals and idx == intervals[-1][1] + 1:
            intervals[-1] = (intervals[-1][0], idx)
        else:
            intervals.append((idx, idx))
    return intervals


def value_limits(values):
    """Limits between consecutive values, halfway in the logarithmic scale.

    The value with index i is between limits i and i+1."""
    logs = np.log2(values)
    middles = (logs[:-1] + logs[1:]) / 2
    first = 2 * logs[0] - middles[0]
    last = 2 * logs[-1] - middles[-1]
    return 2 ** np.concatenate(([first], middles, [last]))


# ==============================================================================
# 2. Generate Publication Figure (PNG + Vector SVG)
# ==============================================================================
def plot_osr_results(df, band, symbol, unit, xlabel, title, png_file, svg_file):
    """Plots the metrics against the first column of df, the evaluated parameter."""
    values = df.iloc[:, 0].tolist()
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    # The band is extended halfway to the neighbour values, so it is visible
    # even when it includes only one value.
    limits = value_limits(values)
    intervals = band_intervals(band, values)
    names = ", ".join(
        f"{values[lo]:g}" if lo == hi else f"{values[lo]:g}$–${values[hi]:g}"
        for lo, hi in intervals
    )
    label = f"Optimal band (${symbol} = {names}${unit})"
    for lo, hi in intervals:
        ax.axvspan(limits[lo], limits[hi + 1], color="#e4f2f7", alpha=0.85, label=label)
        label = None

    ax.plot(values, df["Known_TPR"], "o--", color="#1f77b4", alpha=0.65,
            linewidth=1.6, markersize=5, label="Known Acceptance (TPR)")
    ax.plot(values, df["Known_CCR"], "o-", color="#1f77b4",
            linewidth=2.2, markersize=6, label="Known Exact-Class (CCR)")
    ax.plot(values, df["Unk_TNR"], "s-", color="#d62728",
            linewidth=2.2, markersize=6, label="Unknown Rejection (TNR)")
    ax.plot(values, df["OSR_Acc"], "D-", color="#2ca02c",
            linewidth=2.2, markersize=5.5, label="Unified OSR Accuracy")
    ax.plot(values, df["H_Score"], "^-", color="#9467bd",
            linewidth=2.0, markersize=5.5, label="H-Score (CCR & TNR)")

    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([f"{v:g}" for v in values], rotation=45)
    ax.set_xlim(limits[0], limits[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(-3, 105)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    # Outside the axes, as the free area changes with the number of classes
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)

    plt.tight_layout()
    plt.savefig(png_file, dpi=300, bbox_inches="tight")
    plt.savefig(svg_file, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 3. Main Execution
# ==============================================================================
def parse_experiment(value):
    if value not in ("1", "2"):
        commons.print_error(f"Invalid experiment number: {value}, must be 1 or 2")
        sys.exit(1)
    return int(value)


def parse_num_classes(value):
    """Validates the number of classes and sets it in commons."""
    try:
        num_classes = int(value)
        commons.set_memory_labels(num_classes)
    except ValueError as e:
        commons.print_error(e)
        sys.exit(1)
    if num_classes % 2 != 0:
        commons.print_error(
            f"Invalid number of classes: {num_classes}, must be an even number"
        )
        sys.exit(1)
    return num_classes


def process_results(es, values, column, suffix, **plot_args):
    """Produces the table and the graph for one stack of confusion matrices."""
    sub_dir = commons.n_labels_path
    table_name = TABLE_PREFIX + suffix
    figure_name = FIGURE_PREFIX + suffix
    input_file = commons.data_filename(
        commons.mean_confrixes_prefix + suffix, es, sub_dir=sub_dir
    )
    table_file = commons.csv_filename(table_name, es, sub_dir=sub_dir)
    png_file = commons.filename(figure_name, es, extension=".png", sub_dir=sub_dir)
    svg_file = commons.figure_filename(figure_name, es, sub_dir=sub_dir)
    if not os.path.isfile(input_file):
        commons.print_error(f"File {input_file} does not exist")
        sys.exit(1)

    records = osr.compute_osr_metrics(np.load(input_file), values, column)
    band = osr.optimal_band(records, column)
    df_osr = pd.DataFrame(records)

    print(df_osr.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    df_osr.to_csv(table_file, index=False, float_format="%.4f")
    print(
        f"\nOptimal band (H-Score within {commons.band_epsilon} "
        f"of the maximum), best first: {band}"
    )
    plot_osr_results(df_osr, band, png_file=png_file, svg_file=svg_file, **plot_args)
    print(f"\nSaved {table_file}, {png_file}, and {svg_file}\n")


def process_memory_sizes(es):
    process_results(
        es, commons.memory_sizes, "m", "",
        symbol="m", unit="",
        xlabel="Memory Rows ($m$)",
        title="Open-Set Recognition Performance vs. Memory Size",
    )


def process_memory_fills(es):
    for msize in commons.load_best_memory_sizes():
        print(f"Memory size: {msize}")
        process_results(
            es, commons.memory_fills, "fill", commons.mfills_suffix(msize),
            symbol="f", unit="%",
            xlabel="Percentage of Memory Corpus ($f$)",
            title=f"Open-Set Recognition Performance vs. Memory Filling ($m = {msize}$)",
        )


if __name__ == "__main__":
    args = docopt(__doc__)
    experiment = parse_experiment(args["<experiment>"])
    num_classes = parse_num_classes(args["--num-classes"])
    commons.n_labels_path = (
        commons.run_prefix + "_" + commons.int_suffix(num_classes)
    )
    # Checked here because commons.filename() creates missing directories
    runs_dir = os.path.join(commons.run_path, commons.n_labels_path)
    if not os.path.isdir(runs_dir):
        commons.print_error(f"Directory {runs_dir} does not exist")
        sys.exit(1)

    settings = commons.ExperimentSettings(exp_number=experiment)
    if experiment == 1:
        process_memory_sizes(settings)
    else:
        process_memory_fills(settings)

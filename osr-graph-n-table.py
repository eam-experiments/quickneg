"""Open-Set Recognition (OSR) Evaluation Script for EAM Confusion-Matrix Stacks

Usage:
  osr-graph-n-table -h | --help
  osr-graph-n-table --num-classes=NUM

Options:
  -h --help           Show this screen.
  --num-classes=NUM   Number of classes, an even number. The first half are the
                      known classes, and the second half the unknown ones.

Expects a 3D NumPy array of shape (M, C, P):
  - axis 0 (M): memory row sizes m (e.g., 2, 4, ..., 1024)
  - axis 1 (C): true classes (known classes followed by unknown classes)
  - axis 2 (P): predicted classes (0..P-2 = accepted classes, P-1 = rejected/unknown)
"""

import os
import sys

from docopt import docopt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import constants


# ==============================================================================
# Configuration
# ==============================================================================
EXPERIMENT = 2  # Negation experiment: only half of the classes are stored
INPUT_PREFIX = "mean_confrixes"
TABLE_PREFIX = "osr_metrics_table"
FIGURE_PREFIX = "osr_unified_metrics"
BAND_EPSILON = 0.25  # Max. distance to the best H-Score, in percentage points


# ==============================================================================
# 1. Compute OSR Metrics per Memory Size
# ==============================================================================
def compute_osr_metrics(cm_stack, memory_rows, known_idx, unknown_idx, reject_col):
    assert cm_stack.ndim == 3, f"Expected 3D array (M, C, P), got {cm_stack.shape}"
    assert cm_stack.shape[0] == len(memory_rows), (
        f"Axis 0 ({cm_stack.shape[0]}) must match len(memory_rows) ({len(memory_rows)})"
    )

    records = []
    for idx, m in enumerate(memory_rows):
        C = cm_stack[idx]
        N_tot = C.sum()
        N_k = C[known_idx, :].sum()
        N_u = C[unknown_idx, :].sum()

        # Binary Known vs. Unknown detection
        tp_bin = C[known_idx, :reject_col].sum()     # Known accepted
        fn_bin = C[known_idx, reject_col].sum()      # Known rejected
        fp_bin = C[unknown_idx, :reject_col].sum()   # Unknown falsely accepted
        tn_bin = C[unknown_idx, reject_col].sum()    # Unknown correctly rejected

        bin_prec = tp_bin / (tp_bin + fp_bin) if (tp_bin + fp_bin) > 0 else 0.0
        known_tpr = tp_bin / N_k
        unk_tnr = tn_bin / N_u
        unk_fpr = fp_bin / N_u
        bin_acc = (tp_bin + tn_bin) / N_tot
        bin_f1 = (
            2 * bin_prec * known_tpr / (bin_prec + known_tpr)
            if (bin_prec + known_tpr) > 0 else 0.0
        )

        # Full OSR: Known must be accepted AND assigned its exact class i
        exact_k = sum(C[i, i] for i in known_idx)
        known_ccr = exact_k / N_k
        cond_known_acc = exact_k / tp_bin if tp_bin > 0 else 0.0
        osr_acc = (exact_k + tn_bin) / N_tot
        h_score = (
            2 * known_ccr * unk_tnr / (known_ccr + unk_tnr)
            if (known_ccr + unk_tnr) > 0 else 0.0
        )

        # (|Known| + 1)-class Macro-F1: each known class + 1 unified Unknown class
        f1_per_class = []
        for c in known_idx:
            tp_c = C[c, c]
            fp_c = C[:, c].sum() - tp_c
            fn_c = C[c, :].sum() - tp_c
            denom = 2 * tp_c + fp_c + fn_c
            f1_per_class.append(2 * tp_c / denom if denom > 0 else 0.0)
        denom_u = 2 * tn_bin + fn_bin + fp_bin
        f1_u = 2 * tn_bin / denom_u if denom_u > 0 else 0.0
        macro_f1 = float(np.mean(f1_per_class + [f1_u]))

        records.append({
            "m": m,
            "Bin_Prec": bin_prec * 100,
            "Known_TPR": known_tpr * 100,
            "Unk_TNR": unk_tnr * 100,
            "Unk_FPR": unk_fpr * 100,
            "Bin_Acc": bin_acc * 100,
            "Bin_F1": bin_f1 * 100,
            "Known_CCR": known_ccr * 100,
            "Cond_Known_Acc": cond_known_acc * 100,
            "OSR_Acc": osr_acc * 100,
            "H_Score": h_score * 100,
            "Macro_F1": macro_f1 * 100,
        })

    return pd.DataFrame(records)


# ==============================================================================
# 2. Optimal Operating Band
# ==============================================================================
def optimal_band(df, epsilon):
    """Returns the memory sizes whose H-Score is within epsilon of the maximum."""
    return df.loc[df["H_Score"] >= df["H_Score"].max() - epsilon, "m"].tolist()


def band_intervals(band, memory_rows):
    """Groups the band into (first, last) intervals of consecutive memory sizes."""
    intervals = []
    previous = None
    for idx in (memory_rows.index(m) for m in band):
        if previous is not None and idx == previous + 1:
            intervals[-1] = (intervals[-1][0], memory_rows[idx])
        else:
            intervals.append((memory_rows[idx], memory_rows[idx]))
        previous = idx
    return intervals


# ==============================================================================
# 3. Generate Publication Figure (PNG + Vector SVG)
# ==============================================================================
def plot_osr_results(df, memory_rows, band, png_file, svg_file):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    # The band is extended half a step on each side (sizes are powers of two),
    # so it is visible even when it includes only one memory size.
    intervals = band_intervals(band, memory_rows)
    names = ", ".join(
        f"{lo}" if lo == hi else f"{lo}$–${hi}" for lo, hi in intervals
    )
    label = f"Optimal band ($m = {names}$)"
    for lo, hi in intervals:
        ax.axvspan(lo / 2**0.5, hi * 2**0.5, color="#e4f2f7", alpha=0.85, label=label)
        label = None

    ax.plot(df["m"], df["Known_TPR"], "o--", color="#1f77b4", alpha=0.65,
            linewidth=1.6, markersize=5, label="Known Acceptance (TPR)")
    ax.plot(df["m"], df["Known_CCR"], "o-", color="#1f77b4",
            linewidth=2.2, markersize=6, label="Known Exact-Class (CCR)")
    ax.plot(df["m"], df["Unk_TNR"], "s-", color="#d62728",
            linewidth=2.2, markersize=6, label="Unknown Rejection (TNR)")
    ax.plot(df["m"], df["OSR_Acc"], "D-", color="#2ca02c",
            linewidth=2.2, markersize=5.5, label="Unified OSR Accuracy")
    ax.plot(df["m"], df["H_Score"], "^-", color="#9467bd",
            linewidth=2.0, markersize=5.5, label="H-Score (CCR & TNR)")

    ax.set_xscale("log", base=2)
    ax.set_xticks(memory_rows)
    ax.set_xticklabels([str(m) for m in memory_rows], rotation=45)
    ax.set_xlim(memory_rows[0] / 2**0.5, memory_rows[-1] * 2**0.5)
    ax.set_xlabel("Memory Rows ($m$)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("Open-Set Recognition Performance vs. Memory Size")
    ax.grid(True, linestyle=":", alpha=0.6)
    # Outside the axes, as the free area changes with the number of classes
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)

    plt.tight_layout()
    plt.savefig(png_file, dpi=300, bbox_inches="tight")
    plt.savefig(svg_file, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 4. Main Execution
# ==============================================================================
def parse_num_classes(value):
    """Validates the number of classes and sets it in constants."""
    try:
        num_classes = int(value)
        constants.set_memory_labels(num_classes)
    except ValueError as e:
        constants.print_error(e)
        sys.exit(1)
    if num_classes % 2 != 0:
        constants.print_error(
            f"Invalid number of classes: {num_classes}, must be an even number"
        )
        sys.exit(1)
    return num_classes


if __name__ == "__main__":
    args = docopt(__doc__)
    num_classes = parse_num_classes(args["--num-classes"])
    constants.n_labels_path = (
        constants.run_prefix + "_" + constants.int_suffix(num_classes)
    )
    # Checked here because constants.filename() creates missing directories
    runs_dir = os.path.join(constants.run_path, constants.n_labels_path)
    if not os.path.isdir(runs_dir):
        constants.print_error(f"Directory {runs_dir} does not exist")
        sys.exit(1)

    es = constants.ExperimentSettings(exp_number=EXPERIMENT)
    sub_dir = constants.n_labels_path
    input_file = constants.data_filename(INPUT_PREFIX, es, sub_dir=sub_dir)
    table_file = constants.csv_filename(TABLE_PREFIX, es, sub_dir=sub_dir)
    png_file = constants.filename(FIGURE_PREFIX, es, extension=".png", sub_dir=sub_dir)
    svg_file = constants.figure_filename(FIGURE_PREFIX, es, sub_dir=sub_dir)
    if not os.path.isfile(input_file):
        constants.print_error(f"File {input_file} does not exist")
        sys.exit(1)

    known_classes = list(range(num_classes // 2))
    unknown_classes = list(range(num_classes // 2, num_classes))
    reject_col = constants.network_labels  # Last column: rejected / unknown cues

    cm_stack = np.load(input_file)
    df_osr = compute_osr_metrics(
        cm_stack, constants.memory_sizes, known_classes, unknown_classes, reject_col
    )

    print(df_osr.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    df_osr.to_csv(table_file, index=False, float_format="%.4f")
    band = optimal_band(df_osr, BAND_EPSILON)
    print(f"\nOptimal band (H-Score within {BAND_EPSILON} of the maximum): {band}")
    plot_osr_results(df_osr, constants.memory_sizes, band, png_file, svg_file)
    print(f"\nSaved {table_file}, {png_file}, and {svg_file}")

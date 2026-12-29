# Copyright [2026] Luis Alberto Pineda Cortés, Gibrán Fuentes Pineda,
# Rafael Morales Gamboa.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Open-Set Recognition (OSR) metrics, and selection of the best results.

Shared by eam.py, to choose the best memory sizes and filling percentages, and
by osr-graph-n-table.py, to produce tables and graphs, so both are coherent.
"""

import numpy as np
import commons


def compute_osr_metrics(cm_stack, values, column):
    """Computes the OSR metrics, as percentages, for a stack of confusion matrices.

    cm_stack is a 3D array of shape (V, C, P):
      - axis 0 (V): values of the parameter evaluated (e.g. memory sizes)
      - axis 1 (C): true classes, the first half known and the second half unknown
      - axis 2 (P): predicted classes (0..P-2 = accepted, P-1 = rejected/unknown)

    Returns a list of dictionaries, one per value, which is stored under column.
    """
    assert cm_stack.ndim == 3, f'Expected 3D array (V, C, P), got {cm_stack.shape}'
    assert cm_stack.shape[0] == len(values), (
        f'Axis 0 ({cm_stack.shape[0]}) must match the number of values ({len(values)})'
    )
    n_classes = cm_stack.shape[1]
    known_idx = list(range(n_classes // 2))
    unknown_idx = list(range(n_classes // 2, n_classes))
    reject_col = cm_stack.shape[2] - 1

    records = []
    for idx, value in enumerate(values):
        C = cm_stack[idx]
        N_tot = C.sum()
        N_k = C[known_idx, :].sum()
        N_u = C[unknown_idx, :].sum()

        # Binary Known vs. Unknown detection
        tp_bin = C[known_idx, :reject_col].sum()  # Known accepted
        fn_bin = C[known_idx, reject_col].sum()  # Known rejected
        fp_bin = C[unknown_idx, :reject_col].sum()  # Unknown falsely accepted
        tn_bin = C[unknown_idx, reject_col].sum()  # Unknown correctly rejected

        bin_prec = tp_bin / (tp_bin + fp_bin) if (tp_bin + fp_bin) > 0 else 0.0
        known_tpr = tp_bin / N_k
        unk_tnr = tn_bin / N_u
        unk_fpr = fp_bin / N_u
        bin_acc = (tp_bin + tn_bin) / N_tot
        bin_f1 = (
            2 * bin_prec * known_tpr / (bin_prec + known_tpr)
            if (bin_prec + known_tpr) > 0
            else 0.0
        )

        # Full OSR: Known must be accepted AND assigned its exact class i
        exact_k = sum(C[i, i] for i in known_idx)
        known_ccr = exact_k / N_k
        cond_known_acc = exact_k / tp_bin if tp_bin > 0 else 0.0
        osr_acc = (exact_k + tn_bin) / N_tot
        h_score = (
            2 * known_ccr * unk_tnr / (known_ccr + unk_tnr)
            if (known_ccr + unk_tnr) > 0
            else 0.0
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

        records.append(
            {
                column: value,
                'Bin_Prec': bin_prec * 100,
                'Known_TPR': known_tpr * 100,
                'Unk_TNR': unk_tnr * 100,
                'Unk_FPR': unk_fpr * 100,
                'Bin_Acc': bin_acc * 100,
                'Bin_F1': bin_f1 * 100,
                'Known_CCR': known_ccr * 100,
                'Cond_Known_Acc': cond_known_acc * 100,
                'OSR_Acc': osr_acc * 100,
                'H_Score': h_score * 100,
                'Macro_F1': macro_f1 * 100,
            }
        )

    return records


def optimal_band(records, column, epsilon=commons.band_epsilon):
    """Returns the values with H-Score within epsilon of the maximum, best first."""
    best = max(r['H_Score'] for r in records)
    band = [r for r in records if r['H_Score'] >= best - epsilon]
    band.sort(key=lambda r: r['H_Score'], reverse=True)
    return [r[column] for r in band]

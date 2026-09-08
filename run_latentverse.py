"""
Latentverse analysis of the latent space, over all cross-validation folds.

For each of the `constants.n_folds` folds, loads the testing features and
testing labels (named as in eam.py/neural_net.py) and runs the full
latentverse analysis on them. Reports minimum, maximum, median, mean, and
standard deviation across folds for every metric produced by latentverse.

Usage:
  run_latentverse.py -h | --help
  run_latentverse.py [--n_folds=<n_folds>] [--percent=<percent>]
  run_latentverse.py [--percent=<percent>] <data_file> <labels_file>

Options:
  -h        Show this screen.
  --help    Show this screen.
  --n_folds=<n_folds>  Number of folds to process. Default is `constants.n_folds`
  --percent=<percent>  Percent of data to use per fold [default: 2]
"""

from __future__ import annotations
from docopt import docopt
import sys
import time
from typing import Any

import numpy as np
from latentverse import (
    run_clustering,
    run_disentanglement,
    run_expressiveness,
    run_probing,
    run_robustness,
)

import constants


# ---------------------------------------------------------------------------
# Pretty-printer
# ---------------------------------------------------------------------------
def fmt_metric(v: Any) -> str:
    if v is None:
        return '—'
    if isinstance(v, dict):
        return '{' + ', '.join(f'{k}={fmt_metric(x)}' for k, x in v.items()) + '}'
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = np.asarray(v).ravel()
        if arr.dtype.kind in 'fiu':  # only summarise numeric arrays
            return f'[{arr.shape[0]}d, mean={float(arr.mean()):.4f}]'
        # non-numeric (e.g. model-complexity labels): show length + first 3 entries
        head = ', '.join(repr(x) for x in arr[:3].tolist())
        if arr.size > 3:
            head += ', ...'
        return f'[{arr.size}: {head}]'
    try:
        return f'{float(v):.4f}'
    except (TypeError, ValueError):
        return repr(v)


def section(title: str) -> None:
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60, flush=True)


def flatten_metrics(name: str, value: Any, out: dict[str, float]) -> None:
    """Recursively reduces a (possibly nested) metric value to named scalars."""
    if isinstance(value, dict):
        for k, v in value.items():
            flatten_metrics(f'{name}.{k}', v, out)
        return
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value).ravel()
        if arr.dtype.kind in 'fiu' and arr.size > 0:
            out[name] = float(arr.mean())
        return
    try:
        out[name] = float(value)
    except (TypeError, ValueError):
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def demo_clustering(X, y) -> dict[str, float]:
    section('1. Clusterability')
    out = run_clustering(X, y, random_state=42)
    metrics: dict[str, float] = {}
    print('  Metrics:')
    for name, value in out['results'].items():
        print(f'    {name:35s} {fmt_metric(value)}')
        flatten_metrics(f'clusterability.{name}', value, metrics)
    print(f'  PCA available     : {out["pca_available"]}')
    print(f'  KMeans assignments: shape={out["cluster_labels"].shape}')
    return metrics


def demo_disentanglement(X, y) -> dict[str, float]:
    section('2. Disentanglement')
    out = run_disentanglement(X, y, random_state=42)
    metrics_out = out['metrics']
    metrics: dict[str, float] = {}
    print(f'    DCI            : {fmt_metric(metrics_out.get("DCI"))}')
    print(f'    MIG            : {fmt_metric(metrics_out.get("MIG"))}')
    print(f'    SAP            : {fmt_metric(metrics_out.get("SAP"))}')
    print(f'    TC             : {fmt_metric(metrics_out.get("TC"))}')
    for key in ('DCI', 'MIG', 'SAP', 'TC'):
        flatten_metrics(f'disentanglement.{key}', metrics_out.get(key), metrics)
    return metrics


def demo_expressiveness(X, y) -> dict[str, float]:
    section('3. Expressiveness')
    out = run_expressiveness(
        X,
        y,
        percent_to_remove_list=[0, 10, 30, 60],
        plots=False,
        random_state=42,
    )
    print(f'    metrics keys: {list(out["metrics"].keys())[:6]}')
    metrics: dict[str, float] = {}
    for key, value in out['metrics'].items():
        flatten_metrics(f'expressiveness.{key}', value, metrics)
    return metrics


def demo_probing(X, y) -> dict[str, float]:
    section('4. Probing')
    out = run_probing(X, y, random_state=42)
    metrics_out = out[0] if isinstance(out, tuple) else out

    metrics: dict[str, float] = {}

    # Unpack model-specific probing scores if traces exist
    if 'plot_data' in metrics_out and 'traces' in metrics_out['plot_data']:
        models = metrics_out['metrics'].get(
            'Model Complexity', ['Linear Model', '1-layer MLP', '5-layer MLP']
        )
        for trace in metrics_out['plot_data']['traces']:
            metric_name = trace['metric_type']
            for model_label, val in zip(models, trace['y']):
                key = f'probing.{model_label.replace(" ", "_")}.{metric_name}'
                metrics[key] = float(val)
    else:
        flatten_metrics('probing', metrics_out, metrics)

    return metrics


def demo_robustness(X, y) -> dict[str, float]:
    section('5. Robustness')
    out = run_robustness(
        X,
        y,
        noise_levels=[0.0, 0.25, 0.5, 1.0],
        metric='clustering',
        plots=False,
        random_state=42,
    )
    print(f'    metric keys: {list(out["metrics"].keys())[:6]}')
    metrics: dict[str, float] = {}
    for key, value in out['metrics'].items():
        flatten_metrics(f'robustness.{key}', value, metrics)
    return metrics


# ---------------------------------------------------------------------------
# Per-fold driver
# ---------------------------------------------------------------------------
def run_fold(data, labels, fold) -> dict[str, float]:
    section(f'FOLD {fold}')

    demos = [
        ('clusterability', demo_clustering),
        ('disentanglement', demo_disentanglement),
        ('expressiveness', demo_expressiveness),
        ('probing', demo_probing),
        ('robustness', demo_robustness),
    ]

    fold_metrics: dict[str, float] = {}
    failures: list[tuple[str, Exception]] = []
    for name, fn in demos:
        try:
            fold_metrics.update(fn(data, labels))
        except Exception as e:  # pragma: no cover — surfaces in CLI output
            failures.append((name, e))
            print(f'\n  FAILED {name!r}: {e!r}')

    if failures:
        print(f'\n  {len(failures)} failure(s) in fold {fold}:')
        for name, e in failures:
            print(f'    - {name}: {e}')
    return fold_metrics


# ---------------------------------------------------------------------------
# Aggregate report
# ---------------------------------------------------------------------------
def report_aggregate(all_fold_metrics: list[dict[str, float]]) -> None:
    section('AGGREGATE OVER ALL FOLDS')
    metric_names = sorted({name for fm in all_fold_metrics for name in fm})
    print(
        f'  {"metric":45s} {"min":>10s} {"max":>10s} {"median":>10s} '
        f'{"mean":>10s} {"stdev":>10s}'
    )
    for name in metric_names:
        values = [fm[name] for fm in all_fold_metrics if name in fm]
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        print(
            f'  {name:45s} {arr.min():10.4f} {arr.max():10.4f} '
            f'{np.median(arr):10.4f} {arr.mean():10.4f} {arr.std():10.4f}'
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main(percent: float) -> int:
    t0 = time.time()
    print('Latentverse analysis of the latent space over all folds')
    print('-' * 60)

    es = constants.ExperimentSettings()
    features_prefix = constants.features_name(es) + constants.testing_suffix
    labels_prefix = constants.labels_name(es) + constants.testing_suffix

    all_fold_metrics: list[dict[str, float]] = []
    for fold in range(constants.n_folds):
        data_fname = constants.data_filename(features_prefix, es, fold)
        labels_fname = constants.data_filename(labels_prefix, es, fold)
        data = np.load(data_fname)
        labels = np.load(labels_fname)
        size = int(len(data) * percent / 100)
        data = data[:size]
        labels = labels[:size]

        fold_metrics = run_fold(data, labels, fold)
        all_fold_metrics.append(fold_metrics)

    report_aggregate(all_fold_metrics)

    print()
    print('=' * 60)
    print(f'Done in {time.time() - t0:.1f}s')
    return 0


if __name__ == '__main__':
    args = docopt(__doc__)
    if args['--n_folds'] is not None:
        constants.n_folds = int(args['--n_folds'])
    percent = float(args['--percent'])
    if not (0 < percent <= 100):
        raise ValueError(f'--percent must be in (0, 100], got {percent}')
    print(f'Using {percent:.1f}% of the data per fold')
    if args['<data_file>'] and args['<labels_file>']:
        data = np.load(args['<data_file>'])
        labels = np.load(args['<labels_file>'])
        size = int(len(labels) * percent / 100)
        data = data[:size]
        labels = labels[:size]
        run_fold(data, labels, fold=None)
    else:
        sys.exit(main(percent))

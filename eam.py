# Copyright [2020] Luis Alberto Pineda Cortés, Gibrán Fuentes Pineda,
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

"""Entropic Associative Memory Experiments

Usage:
  eam -h | --help
  eam (-n | -f) [--domain=DOMAIN] [--runpath=PATH ] [ -l (en | es) ]
  eam (-e <experiment> | -r) [--num-classes=NUM] [--domain=DOMAIN] [--runpath=PATH ] [ -l (en | es) ]

Options:
  -h    Show this screen.
  -n    Trains the neural network (classifier+autoencoder).
  -f    Generates Features for all data using the encoder.
  -e    Run the experiment (options 1 or 2). In both of them only the first half
        of the classes is stored in memory, and all of them are used for testing.
        1: Evaluates memory sizes, and saves the best ones (by H-Score).
        2: Evaluates filling percentages for the best memory sizes, as saved by
           experiment 1 for the same number of classes.
  -r    Generate images from testing data and memories of them.
  --num-classes=NUM   Number of classes to use. Defaults to value of commons.n_labels.
  --domain=DOMAIN   Size of memory (columns). Defaults to value of commons.domain
  --runpath=PATH   Path to directory where everything will be saved [default: runs]
  -l        Chooses Language for graphs.
"""

from associative import AssociativeMemory
import commons
import dataset
import neural_net
import osr
import typing
import seaborn
import json
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import tensorflow as tf

# GPU VRAM ALLOCATION (MUST BE BEFORE ANY TF OPERATIONS/MODELS)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f'Successfully enabled dynamic memory growth for {len(gpus)} GPU(s).')
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print('GPU memory growth error:', e)

import gettext
import gc
from docopt import docopt
import png
import sys
import os
import qudeq

sys.setrecursionlimit(10000)


# A trick to avoid getting a lot of errors at edition time because of
# undefined '_' gettext function.
if typing.TYPE_CHECKING:

    def _(message):
        pass


# Translation
gettext.install('eam', localedir=None, names=None)


# region Plotting functions -------------------------------------------------------------


def plot_metrics_graph(
    pre_mean,
    rec_mean,
    acc_mean,
    ent_mean,
    pre_std,
    rec_std,
    acc_std,
    xlabels,
    suffix,
    es,
    xtitle=None,
    ytitle=None,
    sub_dir=None,
):
    plt.clf()
    plt.figure(figsize=(6.4, 4.8))

    full_length = 100.0
    step = 0.1
    main_step = full_length / len(xlabels)
    x = np.arange(0, full_length, main_step)

    # One main step less because levels go on sticks, not
    # on intervals.
    xmax = full_length - main_step + step

    # Gives space to fully show markers in the top.
    ymax = full_length + 2

    # Replace undefined precision with 1.0.
    pre_mean = np.nan_to_num(pre_mean, copy=False, nan=100.0)

    plt.errorbar(x, acc_mean, fmt='b-s', yerr=acc_std, label=_('Accuracy'))
    plt.errorbar(x, pre_mean, fmt='r--o', yerr=pre_std, label=_('Precision'))
    plt.errorbar(x, rec_mean, fmt='g:^', yerr=rec_std, label=_('Recall'))
    plt.xlim(0, xmax)
    plt.ylim(0, ymax)
    plt.xticks(x, xlabels)

    if xtitle is None:
        xtitle = _('Range Quantization Levels')
    if ytitle is None:
        ytitle = _('Percentage')

    plt.xlabel(xtitle)
    plt.ylabel(ytitle)
    plt.legend(loc=4)
    plt.grid(True)

    entropy_labels = [str(e) for e in np.around(ent_mean, decimals=1)]

    cmap = mpl.colors.LinearSegmentedColormap.from_list('mycolors', ['cyan', 'purple'])
    Z = [[0, 0], [0, 0]]
    levels = np.arange(0.0, xmax, step)
    CS3 = plt.contourf(Z, levels, cmap=cmap)

    cbar = plt.colorbar(CS3, orientation='horizontal')
    cbar.set_ticks(x)
    cbar.ax.set_xticklabels(entropy_labels)
    cbar.set_label(_('Entropy'))

    graph_name = commons.graph_name(es) + suffix + '-metrics' + _('-english')
    graph_filename = commons.figure_filename(graph_name, es, sub_dir=sub_dir)
    plt.savefig(graph_filename, dpi=600)


def plot_responses_graph(
    mean_behaviours,
    stdv_behaviours,
    x_labels,
    suffix,
    es,
    xtitle=None,
    ytitle=None,
    sub_dir=None,
):
    response_idxs = [idx for idx in commons.response_behaviours]
    response_labels = [commons.response_behaviours[idx] for idx in response_idxs]
    response_colors = [commons.response_colors[idx] for idx in response_idxs]
    # Rows are memory sizes, and columns are behaviours. We select only the
    # response behaviors, and normalize them to percentage of responses.
    means = mean_behaviours[:, response_idxs]
    stdvs = stdv_behaviours[:, response_idxs]
    # We transpose behaviours, as we want to plot them as stacked bars.
    means = means.transpose()
    stdvs = stdvs.transpose()
    # Division along the columns, to get percentage of responses for each behavior.
    means = 100.0 * means / np.sum(means, axis=0)
    stdvs = 100.0 * stdvs / np.sum(means, axis=0)

    plt.clf()
    full_length = 100.0
    step = 0.1
    main_step = full_length / len(x_labels)
    x = np.arange(0.0, full_length, main_step)

    # One main step less because levels go on sticks, not
    # on intervals.
    xmax = full_length - main_step + step
    ymax = full_length
    width = 5  # the width of the bars: can also be len(x) sequence

    cum = np.zeros(len(commons.memory_sizes), dtype=float)
    for values, errors, color, label in zip(
        means, stdvs, response_colors, response_labels
    ):
        total = np.sum(values)
        if total > 0:
            plt.bar(
                x,
                values,
                width,
                bottom=cum,
                label=label,
                yerr=errors,
                color=color,
            )
            cum += values

    plt.xlim(-width, xmax + width)
    plt.ylim(0.0, ymax)
    plt.xticks(x, x_labels)

    if xtitle is None:
        xtitle = _('Memory size (rows)')
    if ytitle is None:
        ytitle = _('Percentage')
    plt.xlabel(xtitle)
    plt.ylabel(ytitle)

    plt.legend(loc=0)
    plt.grid(axis='y')

    graph_name = commons.graph_name(es) + '-responses' + suffix + _('-english')
    graph_filename = commons.figure_filename(graph_name, es, sub_dir=sub_dir)
    plt.savefig(graph_filename, dpi=600)


def plot_conf_matrix(matrix, xtags, ytags, name, es, sub_dir=None):
    plt.clf()
    plt.figure(figsize=(6.4, 4.8))
    seaborn.heatmap(
        matrix,
        xticklabels=xtags,
        yticklabels=ytags,
        vmin=0.0,
        vmax=1.0,
        annot=False,
        cmap='Blues',
    )
    plt.xlabel(_('Prediction'))
    plt.ylabel(_('Label'))
    filename = commons.figure_filename(name, es, sub_dir)
    plt.savefig(filename, dpi=600)


def plot_memory(memory: AssociativeMemory, name, es, fold, sub_dir=None):
    plt.clf()
    plt.figure(figsize=(6.4, 4.8))
    seaborn.heatmap(
        memory.relation / memory.max_value,
        vmin=0.0,
        vmax=1.0,
        annot=False,
        cmap='coolwarm',
    )
    plt.xlabel(_('Characteristics'))
    plt.ylabel(_('Values'))
    filename = commons.figure_filename(name, es, fold, sub_dir)
    plt.savefig(filename, dpi=600)


# endregion Plotting functions ----------------------------------------------------

# region Auxiliary functions -------------------------------------------------------------


def known_labels_threshold():
    """Only the first half of the labels is stored in memory (known classes)."""
    return commons.memory_labels // 2


def filter_by_labels(
    filling_features, filling_labels, testing_features, testing_labels, threshold, es
):
    """Filter labels to the valid range for the current experiment.

    filling_features is kept as a memmap; only valid row *indices* are returned
    so that no copy of the (potentially huge) filling array is ever made.
    testing_features is small enough to copy in full.
    """
    mask = testing_labels < commons.memory_labels
    testing_labels = testing_labels[mask]
    testing_features = testing_features[mask]  # small, copy is fine
    fill_mask = filling_labels < threshold
    filling_labels = filling_labels[fill_mask]
    filling_indices = np.where(fill_mask)[0]
    return (
        filling_features,
        filling_indices,
        filling_labels,
        testing_features,
        testing_labels,
    )


def load_features_and_labels(threshold, es, fold):
    """Load features and labels for the given fold.

    Returns
    -------
    filling_features : numpy.memmap
        Memory-mapped view of the filling features file.  Never fully loaded
        into RAM; slices are read on demand.
    filling_indices : ndarray of int
        Row indices into filling_features that survive the label threshold
        filter.  All downstream code works with these indices rather than
        copying the rows.
    filling_labels : ndarray
        Filtered filling labels (small, kept in RAM).
    testing_features : ndarray
        Filtered testing features (small, kept in RAM).
    testing_labels : ndarray
        Filtered testing labels (small, kept in RAM).
    """
    suffix = commons.filling_suffix
    filling_features_filename = commons.features_name(es) + suffix
    filling_features_filename = commons.shared_data_filename(
        filling_features_filename, fold
    )
    filling_labels_filename = commons.labels_name(es) + suffix
    filling_labels_filename = commons.shared_data_filename(
        filling_labels_filename, fold
    )

    suffix = commons.testing_suffix
    testing_features_filename = commons.features_name(es) + suffix
    testing_features_filename = commons.shared_data_filename(
        testing_features_filename, fold
    )
    testing_labels_filename = commons.labels_name(es) + suffix
    testing_labels_filename = commons.shared_data_filename(
        testing_labels_filename, fold
    )

    # filling_features is memory-mapped so that only the pages actually
    # accessed are loaded into RAM.
    filling_features = np.load(filling_features_filename, mmap_mode='r')
    filling_labels = np.load(filling_labels_filename)
    # testing data is much smaller — load it fully.
    testing_features = np.load(testing_features_filename)
    testing_labels = np.load(testing_labels_filename)

    return filter_by_labels(
        filling_features,
        filling_labels,
        testing_features,
        testing_labels,
        threshold,
        es,
    )


def iter_filling_chunks(filling_features, filling_indices, batch_size=None):
    """Yield successive batches of filling rows selected by filling_indices.

    Each yielded chunk is a freshly-read in-memory array of shape
    (batch_size, domain); only one chunk lives in RAM at a time.
    """
    if batch_size is None:
        batch_size = commons.batch_size
    for start in range(0, len(filling_indices), batch_size):
        chunk_idx = filling_indices[start : start + batch_size]
        yield filling_features[chunk_idx]


# endregion Auxiliary functions ----------------------------------------------------------

# region Neural network construction functions -------------------------------------------


def save_history(history, prefix, es):
    """Saves the stats of neural networks.

    History is a list of histories, one per fold. Each one is a dictionary.
    """
    with open(commons.json_filename(prefix, es), 'w') as outfile:
        json.dump(history, outfile, indent=4, default=convert_to_serializable)


def convert_to_serializable(obj):
    if isinstance(obj, np.float32):
        return float(obj)  # Convert np.float32 to regular float

    # Handle other types here if needed
    return obj


def save_conf_matrix(matrix, prefix, es):
    name = prefix + commons.matrix_suffix
    plot_conf_matrix(matrix, range(matrix.shape[0]), range(matrix.shape[1]), name, None)
    filename = commons.data_filename(name)
    np.save(filename, matrix)


# endregion Neural network results -------------------------------------------------------

# region Memory evaluation functions -----------------------------------------------------


def save_learned_params(mem_sizes, fill_percents, es):
    """Saves the best memory sizes and filling percentages found.

    The parameters are saved as a 2-row numpy array, where the first row
    contains the memory sizes, and the second row contains the filling
    percentages.
    """
    name = commons.learn_params_name(es)
    filename = commons.data_filename(name, es, sub_dir=commons.n_labels_path)
    np.save(filename, np.array([mem_sizes, fill_percents], dtype=int))


def load_learned_params(es):
    name = commons.learn_params_name(es)
    filename = commons.data_filename(name, es, sub_dir=commons.n_labels_path)
    params = np.load(filename)
    size_fill = [(params[0, j], params[1, j]) for j in range(params.shape[1])]
    return size_fill


def calculate_metrics(behaviour, es):
    print(f'Calculating metrics for experiment {es.experiment_number}...')
    TP = (
        behaviour[commons.correct_response_idx]
        + behaviour[commons.incorrect_response_idx]
    )
    FP = (
        behaviour[commons.correct_mis_response_idx]
        + behaviour[commons.incorrect_mis_response_idx]
    )
    FN = behaviour[commons.no_response_idx]
    TN = behaviour[commons.no_mis_response_idx]
    print(f'TP:{TP}, FN:{FN}')
    print(f'FP:{FP}, TN:{TN}')
    precision = 1.0 if TP + FP == 0 else TP / float(TP + FP)
    recall = TP / float(TP + FN)
    accuracy = (TN + TP) / float(TP + FP + TN + FN)
    return precision, recall, accuracy


def chunked_batch_recall(eam, cues, batch_size=commons.batch_size):
    """
    Processes large data in chunks to avoid memory errors.
    Returns concatenated memories, masks, and weights.
    """
    all_memories = []
    all_masks = []
    all_weights = []

    # Iterate through the data in chunks
    for i in range(0, len(cues), batch_size):
        chunk = cues[i : i + batch_size]

        # Call the optimized batch_recall from AssociativeMemory
        mems, masks, weights = eam.batch_recall(chunk)
        all_memories.append(mems)
        all_masks.append(masks)
        all_weights.append(weights)

    all_memories = np.vstack(all_memories)
    all_masks = np.concatenate(all_masks)
    all_weights = np.concatenate(all_weights)
    return all_memories, all_masks, all_weights


def recognize_by_memory(eam, tef_rounded, tel, msize, qd, classifier, threshold, es):
    """Recognizes the test data using the associative memory and updates the confusion matrix.

    It does so processing the data in batches (to avoid memory errors) rather than one by one."""
    unknown = commons.network_labels
    confrix = np.zeros(
        (commons.memory_labels, commons.network_labels + 1), dtype='int'
    )
    behaviour = np.zeros(commons.n_behaviours, dtype=np.float64)

    memories, recognized_mask, _ = chunked_batch_recall(eam, tef_rounded)
    # Increments 'unknown' column for all labels that failed recognition
    unrecognized_labels = tel[~recognized_mask]
    if unrecognized_labels.size > 0:
        counts = np.bincount(unrecognized_labels, minlength=commons.memory_labels)
        confrix[:, unknown] += counts

    # Handles Recognized Cues
    if np.any(recognized_mask):
        rec_memories = memories[recognized_mask]
        rec_labels = tel[recognized_mask]

        # Batch Dequantize and Predict
        data = qd.dequantize(rec_memories, msize)
        # Using a larger batch_size in predict() for GPU efficiency
        predictions = np.argmax(
            classifier.predict(data, batch_size=commons.batch_size, verbose=0), axis=1
        )

        # High-speed confusion matrix update using bincount
        # Maps (label, pred) pairs to a flat index
        flat_indices = rec_labels * (unknown + 1) + predictions
        counts = np.bincount(
            flat_indices, minlength=commons.memory_labels * (unknown + 1)
        )
        confrix += counts.reshape(confrix.shape)

    # Calculates metrics based on the confusion matrix
    behaviour[commons.no_response_idx] = np.sum(confrix[:threshold, unknown])
    behaviour[commons.no_mis_response_idx] = np.sum(confrix[threshold:, unknown])
    behaviour[commons.correct_response_idx] = np.trace(
        confrix[:threshold, :threshold]
    )
    behaviour[commons.correct_mis_response_idx] = np.trace(
        confrix[
            threshold : commons.memory_labels, threshold : commons.memory_labels
        ]
    )
    behaviour[commons.incorrect_response_idx] = (
        np.sum(confrix[:threshold, :unknown])
        - behaviour[commons.correct_response_idx]
    )
    behaviour[commons.incorrect_mis_response_idx] = (
        np.sum(confrix[threshold:, :unknown])
        - behaviour[commons.correct_mis_response_idx]
    )
    print('Confusion matrix:')
    commons.print_csv(confrix)
    print('Behaviour:')
    commons.print_csv(behaviour)

    return confrix, behaviour


def recognize_by_memory_one_by_one(
    eam, tef_rounded, tel, msize, qd, classifier, threshold, es
):
    data = []
    labels = []
    unknown = commons.network_labels
    confrix = np.zeros(
        (commons.memory_labels, commons.network_labels + 1), dtype='int'
    )
    behaviour = np.zeros(commons.n_behaviours, dtype=np.float64)
    for features, label in zip(tef_rounded, tel):
        memory, recognized, _ = eam.recall(features)
        if recognized:
            mem = qd.dequantize(memory, msize)
            data.append(mem)
            labels.append(label)
        else:
            confrix[label, unknown] += 1
    if len(labels) > 0:
        data = np.array(data)
        predictions = np.argmax(classifier.predict(data), axis=1)
        for correct, prediction in zip(labels, predictions):
            confrix[correct, prediction] += 1
    print(
        f'Calculating responses for experiment {es.experiment_number} and threshold {threshold}...'
    )
    behaviour[commons.no_response_idx] = np.sum(confrix[:threshold, unknown])
    behaviour[commons.no_mis_response_idx] = np.sum(confrix[threshold:, unknown])
    behaviour[commons.correct_response_idx] = np.sum(
        [confrix[i, i] for i in range(threshold)]
    )
    behaviour[commons.correct_mis_response_idx] = np.sum(
        [confrix[i, i] for i in range(threshold, commons.memory_labels)]
    )
    behaviour[commons.incorrect_response_idx] = (
        np.sum(confrix[:threshold, :unknown])
        - behaviour[commons.correct_response_idx]
    )
    behaviour[commons.incorrect_mis_response_idx] = (
        np.sum(confrix[threshold:, :unknown])
        - behaviour[commons.correct_mis_response_idx]
    )
    print('Confusion matrix:')
    commons.print_csv(confrix)
    print('Behaviour:')
    commons.print_csv(behaviour)
    return confrix, behaviour


def ams_size_results(
    midx,
    msize,
    domain,
    filling_features,
    filling_indices,
    testing_features,
    filling_labels,
    testing_labels,
    classifier,
    threshold,
    es,
):
    """Analyze the results of the AMS experiment for the given memory size."""

    behaviour = np.zeros(commons.n_behaviours, dtype=np.float64)

    # Create the memory.
    eam = AssociativeMemory(
        domain,
        msize,
        es,
    )
    # Compute quantization bounds incrementally — no full copy of filling_features.
    qd = qudeq.QuDeq.from_stream(
        iter_filling_chunks(filling_features, filling_indices),
        percentiles=commons.use_percentiles,
    )
    tf_rounded = qd.quantize(testing_features, msize)
    print(f'Features to register: {len(filling_indices)} x {filling_features.shape[1]}')
    print(f'Testing features shape = {tf_rounded.shape}')
    print('--------------------------------------------')
    print('Filling the memory...', end='', flush=True)
    # Quantize and register one chunk at a time to avoid materialising the full
    # quantized filling array.
    for chunk in iter_filling_chunks(filling_features, filling_indices):
        eam.batch_register(qd.quantize(chunk, msize))
    print('done.')

    # Recognize test data.
    confrix, behaviour = recognize_by_memory(
        eam,
        tf_rounded,
        testing_labels,
        msize,
        qd,
        classifier,
        threshold,
        es,
    )
    precision, recall, accuracy = calculate_metrics(behaviour, es)
    behaviour[commons.precision_idx] = precision
    behaviour[commons.accuracy_idx] = accuracy
    behaviour[commons.recall_idx] = recall
    return midx, eam.entropy, behaviour, confrix


def test_memory_sizes(domain, es):
    all_entropies = []
    all_confrixes = []
    all_behaviours = []

    print('Testing the memory')

    # Retrieve de classifier
    model_prefix = commons.model_name(es)

    for fold in range(commons.n_folds):
        gc.collect()
        print(f'Fold: {fold}')
        # Loads the classifier neural network.
        filename = commons.classifier_filename(model_prefix, fold)
        classifier = tf.keras.models.load_model(filename)

        # Loads the full set of features and labels.
        threshold = known_labels_threshold()
        (
            filling_features,
            filling_indices,
            filling_labels,
            testing_features,
            testing_labels,
        ) = load_features_and_labels(threshold, es, fold)
        print('Filtered data:')
        print(
            f'\tFilling data: {len(filling_indices)} rows x {filling_features.shape[1]} cols'
        )
        print(f'\tTesting data shape: {testing_features.shape}')
        print(f'\tTotal of labels = {len(np.unique(testing_labels))}')

        behaviours = np.zeros((len(commons.memory_sizes), commons.n_behaviours))
        measures = []
        confrixes = []
        entropies = []
        for midx, msize in enumerate(commons.memory_sizes):
            print(f'Memory size: {msize}')
            results = ams_size_results(
                midx,
                msize,
                domain,
                filling_features,
                filling_indices,
                testing_features,
                filling_labels,
                testing_labels,
                classifier,
                threshold,
                es,
            )
            measures.append(results)
        # Release the classifier and Keras global state before the next fold.
        del classifier
        tf.keras.backend.clear_session()
        gc.collect()
        for midx, entropy, behaviour, confrix in measures:
            entropies.append(entropy)
            behaviours[midx, :] = behaviour
            confrixes.append(confrix)

        ###################################################################3##
        # Measures by memory size

        # Average entropy among al digits.
        all_entropies.append(entropies)
        all_confrixes.append(confrixes)
        all_behaviours.append(behaviours)

    # Every "row" is training fold, and every column is a memory size.
    all_entropies = np.array(all_entropies)
    all_confrixes = np.array(all_confrixes)
    all_behaviours = np.array(all_behaviours)

    mean_entropy = np.mean(all_entropies, axis=0)
    mean_precision = np.mean(
        all_behaviours[:, :, commons.precision_idx] * 100, axis=0
    )
    stdev_precision = np.std(
        all_behaviours[:, :, commons.precision_idx] * 100, axis=0
    )
    mean_recall = np.mean(all_behaviours[:, :, commons.recall_idx] * 100, axis=0)
    stdev_recall = np.std(all_behaviours[:, :, commons.recall_idx] * 100, axis=0)
    mean_accuracy = np.mean(all_behaviours[:, :, commons.accuracy_idx] * 100, axis=0)
    stdev_accuracy = np.std(all_behaviours[:, :, commons.accuracy_idx] * 100, axis=0)

    mean_behaviours = np.mean(all_behaviours, axis=0)
    stdv_behaviours = np.std(all_behaviours, axis=0)
    mean_confrixes = np.mean(all_confrixes, axis=0)
    stdv_confrixes = np.std(all_confrixes, axis=0)

    osr_metrics = osr.compute_osr_metrics(mean_confrixes, commons.memory_sizes, 'm')
    best_memory_sizes = osr.optimal_band(osr_metrics, 'm')

    np.savetxt(
        commons.csv_filename('memory_entropy', es, sub_dir=commons.n_labels_path),
        all_entropies,
        delimiter=',',
    )
    np.savetxt(
        commons.csv_filename('mean_behaviours', es, sub_dir=commons.n_labels_path),
        mean_behaviours,
        delimiter=',',
    )
    np.savetxt(
        commons.csv_filename('stdv_behaviours', es, sub_dir=commons.n_labels_path),
        stdv_behaviours,
        delimiter=',',
    )
    np.save(
        commons.data_filename(
            commons.mean_confrixes_prefix, es, sub_dir=commons.n_labels_path
        ),
        mean_confrixes,
    )
    np.save(
        commons.data_filename(
            commons.stdv_confrixes_prefix, es, sub_dir=commons.n_labels_path
        ),
        stdv_confrixes,
    )
    plot_metrics_graph(
        mean_precision,
        mean_recall,
        mean_accuracy,
        mean_entropy,
        stdev_precision,
        stdev_recall,
        stdev_accuracy,
        commons.memory_sizes,
        '_msizes',
        es,
        sub_dir=commons.n_labels_path,
    )
    plot_responses_graph(
        mean_behaviours,
        stdv_behaviours,
        commons.memory_sizes,
        '_msizes',
        es,
        sub_dir=commons.n_labels_path,
    )
    print('Memory size evaluation completed!')
    return best_memory_sizes


def test_filling_percent(
    eam,
    msize,
    qd,
    filling_chunks,
    testing_features,
    testing_labels,
    percent,
    classifier,
    threshold,
    es,
):
    # Registrate filling data, one quantized chunk at a time.
    for chunk in filling_chunks:
        eam.batch_register(chunk)
    print(f'Filling of memories done at {percent}%')
    confrix, behaviour = recognize_by_memory(
        eam, testing_features, testing_labels, msize, qd, classifier, threshold, es
    )
    precision, recall, accuracy = calculate_metrics(behaviour, es)
    behaviour[commons.precision_idx] = precision
    behaviour[commons.accuracy_idx] = accuracy
    behaviour[commons.recall_idx] = recall
    return behaviour, eam.entropy, confrix


def test_filling_per_fold(mem_size, domain, es, fold):
    # Create the required associative memories.
    eam = AssociativeMemory(
        domain,
        mem_size,
        es,
    )
    model_prefix = commons.model_name(es)
    filename = commons.classifier_filename(model_prefix, fold)
    classifier = tf.keras.models.load_model(filename)

    threshold = known_labels_threshold()
    (
        filling_features,
        filling_indices,
        filling_labels,
        testing_features,
        testing_labels,
    ) = load_features_and_labels(threshold, es, fold)
    print('Filtered data:')
    print(
        f'Filling data: {len(filling_indices)} rows x {filling_features.shape[1]} cols'
    )
    print(f'Testing data shape: {testing_features.shape}')

    # Compute quantization bounds by streaming filling data in chunks.
    qd = qudeq.QuDeq.from_stream(
        iter_filling_chunks(filling_features, filling_indices),
        percentiles=commons.use_percentiles,
    )
    testing_features = qd.quantize(testing_features, mem_size)

    total = len(filling_labels)
    percents = np.array(commons.memory_fills)
    steps = np.round(total * percents / 100.0).astype(int)

    fold_entropies = []
    fold_precision = []
    fold_recall = []
    fold_accuracy = []
    fold_confrixes = []

    start = 0
    for percent, end in zip(percents, steps):
        # Stream this percent slice from the mmap in batches, quantizing each
        # batch on the fly, so the whole slice is never materialised in RAM.
        filling_chunks = (
            qd.quantize(chunk, mem_size)
            for chunk in iter_filling_chunks(
                filling_features, filling_indices[start:end]
            )
        )
        print(f'Filling from {start} to {end}.')
        behaviour, entropy, confrix = test_filling_percent(
            eam,
            mem_size,
            qd,
            filling_chunks,
            testing_features,
            testing_labels,
            percent,
            classifier,
            threshold,
            es,
        )
        fold_entropies.append(entropy)
        fold_precision.append(behaviour[commons.precision_idx])
        fold_recall.append(behaviour[commons.recall_idx])
        fold_accuracy.append(behaviour[commons.accuracy_idx])
        fold_confrixes.append(confrix)
        start = end
    fold_entropies = np.array(fold_entropies)
    fold_precision = np.array(fold_precision)
    fold_recall = np.array(fold_recall)
    fold_accuracy = np.array(fold_accuracy)
    fold_confrixes = np.array(fold_confrixes)
    # Release the classifier and Keras global state before the next fold.
    del classifier
    tf.keras.backend.clear_session()
    gc.collect()
    print(f'Filling test completed for fold {fold}')
    return (
        fold,
        fold_entropies,
        fold_precision,
        fold_recall,
        fold_accuracy,
        fold_confrixes,
    )


def test_memory_fills(domain, mem_sizes, es):
    memory_fills = commons.memory_fills
    testing_folds = commons.n_folds
    best_filling_percents = []
    for mem_size in mem_sizes:
        # All entropies, precision, and recall, per size, fold, and fill.
        total_entropies = np.zeros((testing_folds, len(memory_fills)))
        total_precisions = np.zeros((testing_folds, len(memory_fills)))
        total_recalls = np.zeros((testing_folds, len(memory_fills)))
        total_accuracies = np.zeros((testing_folds, len(memory_fills)))
        total_confrixes = []
        list_results = []

        for fold in range(testing_folds):
            results = test_filling_per_fold(mem_size, domain, es, fold)
            list_results.append(results)
        for fold, entropies, precisions, recalls, accuracies, confrixes in list_results:
            total_precisions[fold] = precisions
            total_recalls[fold] = recalls
            total_accuracies[fold] = accuracies
            total_entropies[fold] = entropies
            total_confrixes.append(confrixes)

        main_avrge_entropies = np.mean(total_entropies, axis=0)
        main_stdev_entropies = np.std(total_entropies, axis=0)
        main_avrge_precisions = np.mean(total_precisions, axis=0)
        main_stdev_precisions = np.std(total_precisions, axis=0)
        main_avrge_recalls = np.mean(total_recalls, axis=0)
        main_stdev_recalls = np.std(total_recalls, axis=0)
        main_avrge_accuracies = np.mean(total_accuracies, axis=0)
        main_stdev_accuracies = np.std(total_accuracies, axis=0)

        mean_confrixes = np.mean(total_confrixes, axis=0)
        stdv_confrixes = np.std(total_confrixes, axis=0)

        suffix = commons.mfills_suffix(mem_size)
        np.save(
            commons.data_filename(
                commons.mean_confrixes_prefix + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            mean_confrixes,
        )
        np.save(
            commons.data_filename(
                commons.stdv_confrixes_prefix + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            stdv_confrixes,
        )
        np.savetxt(
            commons.csv_filename(
                'main_average_precision' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_avrge_precisions,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_average_recall' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_avrge_recalls,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_average_accuracy' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_avrge_accuracies,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_average_entropy' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_avrge_entropies,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_stdev_precision' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_stdev_precisions,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_stdev_recall' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_stdev_recalls,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_stdev_accuracy' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_stdev_accuracies,
            delimiter=',',
        )
        np.savetxt(
            commons.csv_filename(
                'main_stdev_entropy' + suffix,
                es,
                sub_dir=commons.n_labels_path,
            ),
            main_stdev_entropies,
            delimiter=',',
        )

        plot_metrics_graph(
            main_avrge_precisions * 100,
            main_avrge_recalls * 100,
            main_avrge_accuracies * 100,
            main_avrge_entropies,
            main_stdev_precisions * 100,
            main_stdev_recalls * 100,
            main_stdev_accuracies * 100,
            commons.memory_fills,
            '_mfills' + suffix,
            es,
            xtitle=_('Percentage of memory corpus'),
            sub_dir=commons.n_labels_path,
        )

        osr_metrics = osr.compute_osr_metrics(mean_confrixes, memory_fills, 'fill')
        best_filling_percents.append(osr.optimal_band(osr_metrics, 'fill')[0])
        print(f'Testing fillings for memory size {mem_size} done.')
    return best_filling_percents


# endregion Memory evaluation functions ---------------------------------------------------

# region Remembering functions ----------------------------------------------------------


def store_image(filename, array):
    pixels = array.reshape(dataset.rows, dataset.columns)
    pixels = pixels.round().astype(np.uint8)
    png.from_array(pixels, 'L;8').save(filename)


def store_original_and_test(testing, prod_test, directory, idx, label, es, fold):
    testing_filename = commons.testing_image_filename(directory, idx, label, es, fold)
    prod_test_filename = commons.prod_testing_image_filename(
        directory, idx, label, es, fold
    )
    for file in [
        testing_filename,
        prod_test_filename,
    ]:
        dirname = os.path.dirname(file)
        if not os.path.exists(dirname):
            os.makedirs(dirname)
    store_image(testing_filename, testing)
    store_image(prod_test_filename, prod_test)


def store_memory(memory, directory, idx, label, es, fold):
    filename = commons.memory_image_filename(directory, idx, label, es, fold)
    full_directory = commons.dirname(filename)
    if full_directory not in store_memory.created_dirs:
        commons.create_directory(full_directory)
        store_memory.created_dirs.append(full_directory)
    store_image(filename, memory)


store_memory.created_dirs = []


def decode_test_features(es):
    """Creates images directly from test features, completing an autoencoder.

    Uses the decoder part of the neural networks to (re)create images from features
    generated by the encoder.
    """
    model_prefix = commons.model_name(es)
    testing_features_prefix = commons.features_prefix + commons.testing_suffix

    for fold in range(commons.n_folds):
        # Load test features and labels
        testing_features_filename = commons.data_filename(
            testing_features_prefix, es, fold
        )
        testing_features = np.load(testing_features_filename)
        testing_data, testing_labels = dataset.get_testing(fold)

        # Loads the decoder.
        model_filename = commons.decoder_filename(model_prefix, es, fold)
        model = tf.keras.models.load_model(model_filename)
        model.summary()

        prod_test_images = model.predict(testing_features) * 255
        testing_data *= 255
        n = len(testing_labels)

        for i, testing, prod_test, label in zip(
            range(n),
            testing_data,
            prod_test_images,
            testing_labels,
        ):
            store_original_and_test(
                testing,
                prod_test,
                commons.testing_path,
                i,
                label,
                es,
                fold,
            )


def decode_memories(msize, es):
    msize_suffix = commons.msize_suffix(msize)
    model_prefix = commons.model_name(es)
    testing_labels_prefix = commons.labels_prefix + commons.testing_suffix
    print(f'Running remembering for sigma = {es.mem_params[commons.sigma_idx]:.2f}')
    suffix = msize_suffix
    memories_prefix = commons.memories_name(es) + suffix
    for fold in range(commons.n_folds):
        # Load test features and labels
        memories_features_filename = commons.data_filename(memories_prefix, es, fold)
        testing_labels_filename = commons.data_filename(
            testing_labels_prefix, es, fold
        )
        memories_features = np.load(memories_features_filename)
        testing_labels = np.load(testing_labels_filename)
        # Loads the decoder.
        model_filename = commons.decoder_filename(model_prefix, es, fold)
        model = tf.keras.models.load_model(model_filename)
        model.summary()

        memories_images = model.predict(memories_features)
        n = len(testing_labels)
        memories_path = commons.memories_path + suffix
        for i, memory, label in zip(range(n), memories_images, testing_labels):
            store_memory(memory, memories_path, i, label, es, fold)


def remember_with_sigma(eam, features, prefixes, msize, qd, es, fold):
    memories_prefix = prefixes[0]
    recognition_prefix = prefixes[1]
    weights_prefix = prefixes[2]
    classif_prefix = prefixes[3]

    memories_features = []
    memories_recognition = []
    memories_weights = []
    for fs in features:
        memory, recognized, weight = eam.recall(fs)
        memories_features.append(memory)
        memories_recognition.append(recognized)
        memories_weights.append(weight)
    memories_features = np.array(memories_features, dtype=float)
    memories_features = qd.dequantize(memories_features, msize)
    memories_recognition = np.array(memories_recognition, dtype=int)
    memories_weights = np.array(memories_weights, dtype=float)

    model_prefix = commons.model_name(es)
    filename = commons.classifier_filename(model_prefix, fold)
    classifier = tf.keras.models.load_model(filename)
    classification = np.argmax(classifier.predict(memories_features), axis=1)
    for i in range(len(classification)):
        # If the memory does not recognize it, it should not be classified.
        if not memories_recognition[i]:
            classification[i] = commons.memory_labels

    features_filename = commons.data_filename(memories_prefix, es, fold)
    recognition_filename = commons.data_filename(recognition_prefix, es, fold)
    weights_filename = commons.data_filename(weights_prefix, es, fold)
    classification_filename = commons.data_filename(classif_prefix, es, fold)
    np.save(features_filename, memories_features)
    np.save(recognition_filename, memories_recognition)
    np.save(weights_filename, memories_weights)
    np.save(classification_filename, classification)


def remember(msize, mfill, es):
    msize_suffix = commons.msize_suffix(msize)
    print(f'Running remembering for sigma = {es.mem_params[commons.sigma_idx]}')
    suffix = msize_suffix
    memories_prefix = commons.memories_name(es) + suffix
    recognition_prefix = commons.recognition_name(es) + suffix
    weights_prefix = commons.weights_name(es) + suffix
    classif_prefix = commons.classification_name(es) + suffix
    prefixes_list = [
        [memories_prefix, recognition_prefix, weights_prefix, classif_prefix],
    ]

    threshold = known_labels_threshold()
    for fold in range(commons.n_folds):
        print(f'Running remembering for fold: {fold}')
        # Load filling and testing features and labels
        filling_features, filling_indices, _, testing_features, _ = (
            load_features_and_labels(threshold, es, fold)
        )

        # Compute quantization bounds by streaming filling data in chunks.
        qd = qudeq.QuDeq.from_stream(
            iter_filling_chunks(filling_features, filling_indices),
            percentiles=commons.use_percentiles,
        )
        testing_rounded = qd.quantize(testing_features, msize)

        # Create the memory and fill it incrementally.
        eam = AssociativeMemory(
            commons.domain,
            msize,
            es,
        )
        fill_count = round(len(filling_indices) * mfill / 100.0)
        for chunk in iter_filling_chunks(
            filling_features, filling_indices[:fill_count]
        ):
            eam.batch_register(qd.quantize(chunk, msize))
        print(
            f'Memory of size {msize} filled with {fill_count} elements for fold {fold}'
        )

        for features, prefixes in zip([testing_rounded], prefixes_list):
            remember_with_sigma(eam, features, prefixes, msize, qd, es, fold)
    print('Remembering done!')


# endregion Remembering functions --------------------------------------------------------

# region Main functionality functions ----------------------------------------------------


def create_and_train_network(es):
    model_prefix = commons.model_name()
    stats_prefix = model_prefix + commons.classifier_suffix
    history, conf_matrix = neural_net.train_network(model_prefix)
    save_history(history, stats_prefix, es)
    save_conf_matrix(conf_matrix, stats_prefix, es)


def produce_features_from_data(_):
    model_prefix = commons.model_name()
    features_prefix = commons.features_name()
    labels_prefix = commons.labels_name()
    neural_net.obtain_features(model_prefix, features_prefix, labels_prefix)


def evaluate_memory_sizes(es):
    """Experiment 1: tests different memory sizes, and saves the best ones."""
    best_memory_sizes = test_memory_sizes(commons.domain, es)
    print(f'Best memory sizes: {best_memory_sizes}')
    commons.save_best_memory_sizes(best_memory_sizes)


def evaluate_memory_fills(es):
    """Experiment 2: tests filling percentages for the best memory sizes.

    The best memory sizes are those saved by experiment 1. They are saved again
    together with the best filling percentage for each one.
    """
    best_memory_sizes = commons.load_best_memory_sizes()
    print(f'Best memory sizes: {best_memory_sizes}')
    best_filling_percents = test_memory_fills(commons.domain, best_memory_sizes, es)
    print(f'Best filling percents: {best_filling_percents}')
    save_learned_params(best_memory_sizes, best_filling_percents, es)


def generate_memories(es):
    decode_test_features(es)
    learned = load_learned_params(es)
    for msize, mfill in learned:
        remember(msize, mfill, es)
        decode_memories(msize, es)


# endregion Main functionality functions -------------------------------------------------

# region Command-line interface -----------------------------------------------------------

if __name__ == '__main__':
    args = docopt(__doc__)

    # Processing language.
    lang = 'en'
    if args['es']:
        lang = 'es'
        es = gettext.translation('eam', localedir='locale', languages=['es'])
        es.install()

    # Processing memory size (columns)
    if args['--domain']:
        commons.domain = int(args['--domain'])
        assert 0 < commons.domain

    # Processing runpath.
    if args['--runpath']:
        commons.run_path = args['--runpath']

    # Processing number of classes.
    num_classes = commons.memory_labels
    if args['--num-classes']:
        try:
            num_classes = int(args['--num-classes'])
            commons.set_memory_labels(num_classes)
            commons.n_labels_path = (
                commons.run_prefix + '_' + commons.int_suffix(num_classes)
            )
        except ValueError as e:
            print(e)
            sys.exit(1)

    prefix = commons.memory_parameters_prefix
    filename = commons.csv_filename(prefix)
    parameters = np.genfromtxt(filename, dtype=float, delimiter=',', skip_header=1)
    exp_settings = commons.ExperimentSettings(params=parameters)
    print(f'Working directory: {commons.run_path}')
    print(f'Subworking directory: {commons.n_labels_path}')
    print(f'Experimental settings: {exp_settings}')
    print(f'Memory size (columns): {commons.domain}')
    print(f'Number of classes: {num_classes}')

    # PROCESSING OF MAIN OPTIONS.

    if args['-n']:
        create_and_train_network(exp_settings)
    elif args['-f']:
        produce_features_from_data(exp_settings)
    elif args['-e']:
        experiment = int(args['<experiment>'])
        if (experiment < 1) or (experiment > 2):
            print(f'Experiment number not valid: {experiment}')
            sys.exit(1)

        if (num_classes % 2) != 0:
            print(f'Invalid classes number: {num_classes}, must be an even number')
            sys.exit(1)

        exp_settings.experiment_number = experiment
        print(f'Running experiment {experiment} with {num_classes} classes.')
        if experiment == 1:
            evaluate_memory_sizes(exp_settings)
        else:
            evaluate_memory_fills(exp_settings)
    elif args['-r']:
        generate_memories(exp_settings)


# endregion Command-line interface ---------------------------------------------------------

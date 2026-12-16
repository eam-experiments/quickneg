import os
import re
import csv
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import constants

runs_dir = constants.run_path
behaviours_filename = 'mean_behaviours-exp_001.csv'
output_filename = 'metrics_behaviour.csv'
graph_filename = 'metrics_behaviour.svg'

column_names = [
    'precision',
    'recall',
    'accuracy',
    'entropy',
    'no_response',
    'no_mis_response',
    'correct_response',
    'incorrect_response',
    'correct_mis_response',
    'incorrect_mis_response',
]

run_dir_pattern = re.compile(r'^runs_(\d+)$')


def find_run_dirs(directory):
    dirs = []
    for entry in os.listdir(directory):
        match = run_dir_pattern.match(entry)
        if match and os.path.isdir(os.path.join(directory, entry)):
            dirs.append((int(match.group(1)), entry))
    dirs.sort()
    return dirs


def compare_means_and_medians(means, medians):
    print('\nPaired comparison of means and medians per column:')
    for j, column_name in enumerate(column_names):
        means_col = means[:, j]
        medians_col = medians[:, j]
        if not np.any(means_col) and not np.any(medians_col):
            continue
        print(f'  {column_name}:')
        t_stat, t_pvalue = stats.ttest_rel(means_col, medians_col)
        print(f'    Paired t-test: statistic={t_stat:.6f}, p-value={t_pvalue:.6g}')
        try:
            w_stat, w_pvalue = stats.wilcoxon(means_col, medians_col)
            print(
                f'    Wilcoxon signed-rank test: statistic={w_stat:.6f}, p-value={w_pvalue:.6g}'
            )
        except ValueError as error:
            print(f'    Wilcoxon signed-rank test: not computable ({error})')


def plot_means_graph(i_values, means):
    accuracy_idx = column_names.index('accuracy')
    precision_idx = column_names.index('precision')
    recall_idx = column_names.index('recall')

    plt.clf()
    plt.figure(figsize=(6.4, 4.8))
    plt.plot(i_values, means[:, accuracy_idx] * 100, 'b-s', label='Accuracy')
    plt.plot(i_values, means[:, precision_idx] * 100, 'r--o', label='Precision')
    plt.plot(i_values, means[:, recall_idx] * 100, 'g:^', label='Recall')
    plt.xlabel('Number of classes')
    plt.ylabel('Percentage')
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)

    output_path = os.path.join(runs_dir, graph_filename)
    plt.savefig(output_path, dpi=600)
    plt.close()


def main():
    run_dirs = find_run_dirs(runs_dir)
    output_path = os.path.join(runs_dir, output_filename)
    i_values = []
    means_rows = []
    medians_rows = []
    with open(output_path, 'w', newline='') as output_file:
        writer = csv.writer(output_file)
        writer.writerow(['i', 'metric'] + column_names)
        for i, dirname in run_dirs:
            csv_path = os.path.join(runs_dir, dirname, behaviours_filename)
            data = np.genfromtxt(csv_path, delimiter=',')
            means = np.mean(data, axis=0)
            medians = np.median(data, axis=0)
            writer.writerow([i, 'mean'] + means.tolist())
            writer.writerow([i, 'median'] + medians.tolist())
            i_values.append(i)
            means_rows.append(means)
            medians_rows.append(medians)

    means_rows = np.array(means_rows)
    medians_rows = np.array(medians_rows)
    plot_means_graph(i_values, means_rows)
    compare_means_and_medians(means_rows, medians_rows)


if __name__ == '__main__':
    main()

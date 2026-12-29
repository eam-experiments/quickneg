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

"""Migrates Results to the New Numbering of Experiments

Usage:
  migrate_runs -h | --help
  migrate_runs [--runpath=PATH] [--dry-run]

Options:
  -h --help        Show this screen.
  --runpath=PATH   Path to directory where everything is saved [default: runs]
  --dry-run        Only shows what would be done, without changing anything.

The old experiment 2 (half of the classes stored in memory) has been divided: its
evaluation of memory sizes is now experiment 1, and its evaluation of filling
percentages is now experiment 2. For each runs_NNN directory, this script:

  1. Moves to PATH/old_experiments/runs_NNN the results of the old experiment 1,
     and the filling results of the old experiment 2, which must be run again.
  2. Renames the memory size results of the old experiment 2 to experiment 1.
  3. Creates best_memory_sizes.csv, required to run the new experiment 2.

Nothing is deleted. Directories already migrated are skipped.
"""

import os
import re
import sys

from docopt import docopt
import numpy as np

import commons
import osr

BACKUP_DIR = 'old_experiments'
OLD_SUFFIX = '-exp_002'
NEW_SUFFIX = '-exp_001'
FILLS_MARK = '_mfills'
run_dir_pattern = re.compile(r'^runs_\d+$')


def plan_moves(run_dir, backup_dir):
    """Returns two lists of (source, target): files to back up, and to rename."""
    backups = []
    renames = []
    for name in sorted(os.listdir(run_dir)):
        source = os.path.join(run_dir, name)
        if not os.path.isfile(source):
            continue
        if NEW_SUFFIX in name or (OLD_SUFFIX in name and FILLS_MARK in name):
            backups.append((source, os.path.join(backup_dir, name)))
        elif OLD_SUFFIX in name:
            target = os.path.join(run_dir, name.replace(OLD_SUFFIX, NEW_SUFFIX))
            renames.append((source, target))
    return backups, renames


def same_run(confrixes, behaviours_file):
    """Checks whether behaviours were calculated from the same confusion matrices.

    The mean number of rejected cues must be the same in both of them."""
    behaviours = np.loadtxt(behaviours_file, delimiter=',', ndmin=2)
    threshold = confrixes.shape[1] // 2
    known = confrixes[:, :threshold, -1].sum(axis=1)
    unknown = confrixes[:, threshold:, -1].sum(axis=1)
    return np.allclose(
        behaviours[:, commons.no_response_idx], known
    ) and np.allclose(behaviours[:, commons.no_mis_response_idx], unknown)


def migrate(run_name, dry_run):
    """Migrates one directory. Returns False if there was a problem."""
    run_dir = os.path.join(commons.run_path, run_name)
    backup_dir = os.path.join(commons.run_path, BACKUP_DIR, run_name)
    confrixes_name = commons.mean_confrixes_prefix + OLD_SUFFIX + '.npy'
    confrixes_file = os.path.join(run_dir, confrixes_name)
    best_file = os.path.join(run_dir, commons.best_msizes_prefix + '.csv')

    if os.path.exists(best_file):
        print(f'{run_name}: skipped, it already has {os.path.basename(best_file)}')
        return True
    if not os.path.isfile(confrixes_file):
        commons.print_warning(f'{run_name}: skipped, {confrixes_name} not found')
        return False
    if os.path.exists(backup_dir):
        # Either interrupted or unknown state: files might be mistaken.
        commons.print_error(f'{run_name}: skipped, {backup_dir} already exists')
        return False

    # Everything that may fail because of the data is done before moving files.
    confrixes = np.load(confrixes_file)
    metrics = osr.compute_osr_metrics(confrixes, commons.memory_sizes, 'm')
    best_memory_sizes = osr.optimal_band(metrics, 'm')
    behaviours_file = os.path.join(run_dir, 'mean_behaviours' + OLD_SUFFIX + '.csv')
    coherent = os.path.isfile(behaviours_file) and same_run(confrixes, behaviours_file)

    backups, renames = plan_moves(run_dir, backup_dir)
    print(
        f'{run_name}: {len(backups)} files to back up, {len(renames)} to rename, '
        f'best memory sizes: {best_memory_sizes}'
    )
    if not coherent:
        commons.print_warning(
            f'{run_name}: mean_behaviours is missing or comes from a different run '
            'than mean_confrixes. The best memory sizes are based on the latter.'
        )
    if dry_run:
        for source, target in backups + renames:
            print(f'    {source} -> {target}')
        return coherent

    os.makedirs(backup_dir)
    for source, target in backups + renames:
        os.rename(source, target)
    commons.n_labels_path = run_name
    commons.save_best_memory_sizes(best_memory_sizes)
    return coherent


if __name__ == '__main__':
    args = docopt(__doc__)
    commons.run_path = args['--runpath']
    if not os.path.isdir(commons.run_path):
        commons.print_error(f'Directory {commons.run_path} does not exist')
        sys.exit(1)
    run_names = sorted(n for n in os.listdir(commons.run_path) if run_dir_pattern.match(n))
    results = [migrate(name, args['--dry-run']) for name in run_names]
    if not all(results):
        commons.print_warning('There were problems, check the messages above.')
        sys.exit(1)

import numpy as np
import commons


es = commons.ExperimentSettings()
fname = commons.csv_filename(commons.chosen_prefix, es)
chosen = np.genfromtxt(fname, dtype=int, delimiter=',')
msize = 4

for fold in range(commons.n_folds):
    label = chosen[fold, 0]
    idx = chosen[fold, 1]
    # Uncomment for regular input
    prefix = commons.classification_name(es)
    fname = commons.data_filename(prefix, es, fold)
    classif = np.load(fname)
    print(f'{label}, {classif[idx]}', end='')
    sigmas = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
    prefix += commons.int_suffix(msize, 'msz')
    for s in sigmas:
        suffix = commons.float_suffix(s, 'sgm')
        fname = prefix + suffix
        fname = commons.data_filename(fname, es, fold)
        classif = np.load(fname)
        print(f', {classif[idx]}', end='')
    print('')

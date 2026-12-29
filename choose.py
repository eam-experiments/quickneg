import numpy as np
import commons
import random

es = commons.ExperimentSettings()
# We can do this because in fashion there are the same
# number of labels as folds.
chosen = np.zeros((commons.n_folds, 2), dtype=int)
classes = [*range(commons.memory_labels)]
random.shuffle(classes)
print(classes)
for fold in range(commons.n_folds):
    prefix = commons.labels_name(es) + commons.testing_suffix
    fname = commons.data_filename(prefix, es, fold)
    labels = np.load(fname)
    prefix = commons.classification_name(es)
    fname = commons.data_filename(prefix, es, fold)
    classif = np.load(fname)

    label = classes[fold]
    n = 0
    for l, c in zip(labels, classif):
        if (random.randrange(10) == 0) and (l == label) and (l == c):
            chosen[fold, 0] = label
            chosen[fold, 1] = n
            break
        n += 1
prefix = commons.chosen_prefix
fname = commons.csv_filename(prefix, es)
np.savetxt(fname, chosen, fmt='%d', delimiter=',')

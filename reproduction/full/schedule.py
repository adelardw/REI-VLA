"""One deterministic joint permutation per traversal of the training windows."""

import numpy as np

from study import suites


def order(data, dataset, epoch, seed):
    if dataset != 'libero-joint':
        raise ValueError(dataset)
    rows = [(suite, i) for suite in suites for i in range(len(data[suite]['ix']))]
    np.random.default_rng(seed if epoch == 0 else [seed, epoch]).shuffle(rows)
    return rows

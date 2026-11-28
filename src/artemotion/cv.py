"""Repeated grouped cross-validation by painting."""
import numpy as np

from .data import SEEDS


def painting_folds(paintings, seed, k=5):
    """Yield (train_paintings, test_paintings) sets. Folds are disjoint by painting, shuffled by seed."""
    uniq = np.array(sorted(set(paintings)))
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = np.empty(len(uniq), int)
    fold_of[order] = np.arange(len(uniq)) % k
    for f in range(k):
        yield set(uniq[fold_of != f]), set(uniq[fold_of == f])


def mean_sd(values):
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0

"""Correlated components analysis (Parra, Haufe and Dmochowski, 2019)."""

import numpy as np
from scipy.linalg import eigh


def covariances(first, second):
    """Return the covariance between two repetitions and the covariance within them."""
    first = first - first.mean(axis=0)
    second = second - second.mean(axis=0)
    n = len(first) - 1
    cross = first.T @ second / n
    between = (cross + cross.T) / 2
    within = (first.T @ first + second.T @ second) / (2 * n)
    return between, within


def components(between, within, n_components, shrinkage):
    """Return the weights that repeat best, one column for each component."""
    size = len(within)
    within = (1 - shrinkage) * within + shrinkage * np.trace(within) / size * np.eye(size)
    values, weights = eigh(between, within)
    order = np.argsort(values)[::-1][:n_components]
    return weights[:, order], values[order]


def corrca(first, second, n_components, shrinkage):
    """Fit the components to two repetitions with shape (samples, variables)."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    return components(*covariances(first, second), n_components, shrinkage)[0]

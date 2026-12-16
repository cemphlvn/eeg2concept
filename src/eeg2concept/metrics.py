"""Scores for many yes/no questions."""

import numpy as np
from scipy.stats import rankdata


def has_both_answers(labels):
    """Mark the categories that have positive and negative examples."""
    positives = labels.sum(axis=0)
    return (positives > 0) & (positives < len(labels))


def auc_by_category(scores, labels):
    """Return the ROC-AUC of each category, or NaN if it has only one answer."""
    ranks = rankdata(scores, axis=0)
    positives = labels.sum(axis=0)
    negatives = len(labels) - positives
    wins = (ranks * labels).sum(axis=0) - positives * (positives + 1) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return wins / (positives * negatives)


def median_auc(scores, labels):
    """Return the median ROC-AUC over the categories."""
    return float(np.nanmedian(auc_by_category(scores, labels)))


def bootstrap_median_auc(scores, labels, n_draws=10000, seed=0):
    """Draw the responses again with replacement and return the median AUC of each draw."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        rows = rng.integers(0, len(labels), len(labels))
        draws.append(median_auc(scores[rows], labels[rows]))
    return np.array(draws)


def shuffled_aucs(scores, labels, n_draws=1000, seed=0):
    """Return the AUC of each category for shuffled answers, one row for each draw."""
    rng = np.random.default_rng(seed)
    order = [rng.permutation(len(labels)) for _ in range(n_draws)]
    return np.array([auc_by_category(scores, labels[rows]) for rows in order])


def top_k_accuracy(scores, labels, k):
    """Return how often a correct category is among the k highest scores."""
    labelled = labels.sum(axis=1) > 0
    best = np.argsort(-scores[labelled], axis=1)[:, :k]
    return float(np.take_along_axis(labels[labelled], best, axis=1).any(axis=1).mean())

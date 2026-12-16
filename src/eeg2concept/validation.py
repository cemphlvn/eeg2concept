"""Validation draws inside the training data. The test participants are not used."""

from dataclasses import dataclass

import numpy as np

from . import config
from .decoder import FeatureReducer

FIT_PARTICIPANTS = tuple(range(1, 7))
VALIDATION_PARTICIPANTS = (7, 8)
MIN_TEST_CONCEPTS = 3


@dataclass(frozen=True)
class Draw:
    """Reduced features and labels of one random choice of held-out concepts."""

    train_features: np.ndarray
    train_labels: np.ndarray
    train_concepts: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray
    categories: list


def validation_draw(data, seed):
    """Learn from participants 1 to 6 and test participants 7 and 8 on new concepts."""
    learning = np.isin(data.participant, config.TRAIN_PARTICIPANTS) & ~data.held_out
    concepts = np.unique(data.concept[learning])
    rng = np.random.default_rng(seed)
    chosen = rng.choice(concepts, config.N_HELD_OUT_CONCEPTS, replace=False)
    held_out = np.isin(data.concept, chosen)
    train = learning & np.isin(data.participant, FIT_PARTICIPANTS) & ~held_out
    test = learning & np.isin(data.participant, VALIDATION_PARTICIPANTS) & held_out

    responses = data.features[train]
    by_participant = responses.reshape(len(FIT_PARTICIPANTS), -1, responses.shape[1])
    first, second = by_participant[0::2].mean(axis=0), by_participant[1::2].mean(axis=0)
    reducer = FeatureReducer.fit(responses, first, second)
    used = data.labels[test].sum(axis=0) >= MIN_TEST_CONCEPTS * rows_per_concept()
    return Draw(
        reducer.transform(responses),
        data.labels[train][:, used],
        data.concept[train],
        reducer.transform(data.features[test]),
        data.labels[test][:, used],
        list(data.categories[used]),
    )


def rows_per_concept():
    """Return the number of test rows of one concept."""
    return len(VALIDATION_PARTICIPANTS) * config.IMAGES_PER_CONCEPT

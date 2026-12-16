"""Compare four encodings of the same 14 features with the same kernel classifier."""

from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import SVC

from eeg2concept import config, dataset, encodings
from eeg2concept.validation import validation_draw

N_DRAWS = 5
N_EXAMPLES = 200
MIN_CONCEPTS = 10
COSTS = [0.01, 0.1, 1, 10, 100]
ROTATIONS, CONSTANTS = (0.05, 0.1, 0.25, 0.5, 1.0), (0.5, 1.0, 2.0, 4.0, 8.0)
KERNELS = {
    "angle, 14 qubits": (encodings.angle_kernel, ROTATIONS),
    "dense angle, 7 qubits": (encodings.dense_angle_kernel, ROTATIONS),
    "amplitude, 4 qubits": (encodings.amplitude_kernel, CONSTANTS),
    "amplitude and phase, 3 qubits": (encodings.amplitude_phase_kernel, CONSTANTS),
    "classical RBF kernel": (encodings.rbf_kernel, (0.003, 0.01, 0.03, 0.1, 0.3)),
}


def balanced_rows(answers, rng):
    """Draw the same number of positive and negative examples."""
    sides = [rng.permutation(np.flatnonzero(answers == value)) for value in (1, 0)]
    return np.concatenate([side[: N_EXAMPLES // 2] for side in sides])


def group_folds(features, answers, concepts, seed):
    """Return folds that keep each concept on one side."""
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = splitter.split(features, answers, concepts)
    return [(a, b) for a, b in folds if len(set(answers[a])) == len(set(answers[b])) == 2]


def score_question(draw, seed, number, category):
    """Return the AUC of each encoding for one category."""
    column = draw.categories.index(category)
    answers, test_answers = draw.train_labels[:, column], draw.test_labels[:, column]
    rng = np.random.default_rng([seed, number])
    rows = balanced_rows(answers, rng)
    features, answers = draw.train_features[rows], answers[rows]
    folds = group_folds(features, answers, draw.train_concepts[rows], seed)
    results = []
    for name, (kernel, settings) in KERNELS.items():
        quantum = "qubits" in name
        read = (
            partial(encodings.sample_shots, shots=config.SHOTS, rng=rng) if quantum else np.asarray
        )
        searches = []
        for setting in settings:
            upper = np.triu(read(kernel(features, features, setting)), 1)
            gram = upper + upper.T + np.eye(len(upper))
            search = GridSearchCV(
                SVC(kernel="precomputed"), {"C": COSTS}, scoring="roc_auc", cv=folds
            )
            searches.append(search.fit(gram, answers))
        best = max(range(len(settings)), key=lambda k: searches[k].best_score_)
        scores = [
            searches[best].decision_function(read(kernel(part, features, settings[best])))
            for part in np.array_split(draw.test_features, 6)
        ]
        auc = roc_auc_score(test_answers, np.concatenate(scores))
        results.append({"draw": seed, "category": category, "encoding": name, "auc": auc})
    return results


def common_categories(draws):
    """Return the categories with enough examples in every draw."""
    sets = []
    for draw in draws:
        labels, concepts = draw.train_labels, draw.train_concepts
        sets.append(
            {
                name
                for name, answers in zip(draw.categories, labels.T, strict=True)
                if answers.sum() >= N_EXAMPLES // 2
                and len(np.unique(concepts[answers == 1])) >= MIN_CONCEPTS
            }
        )
    return sorted(set.intersection(*sets))


def main():
    """Write results/encodings.csv."""
    data = dataset.Responses.load()
    draws = [validation_draw(data, seed) for seed in range(N_DRAWS)]
    categories = common_categories(draws)
    tasks = (
        delayed(score_question)(draw, seed, number, category)
        for seed, draw in enumerate(draws)
        for number, category in enumerate(categories)
    )
    rows = [row for result in Parallel(n_jobs=-2, mmap_mode="r")(tasks) for row in result]
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "encodings.csv", index=False)
    print(f"{len(categories)} categories")
    print(table.groupby("encoding", sort=False)["auc"].mean().round(3).to_string())


if __name__ == "__main__":
    main()

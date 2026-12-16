"""Compare a quantum kernel classifier (QSVC) with a variational classifier (VQC)."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from eeg2concept import config, dataset, encodings, variational
from eeg2concept.validation import validation_draw

N_DRAWS = 5
N_EACH = 100
CATEGORIES = ("mammal", "animal", "food", "clothing")
COSTS = [0.01, 0.1, 1, 10, 100]
WIDTHS = [0.003, 0.01, 0.03, 0.1]
LEARNING_RATES = (0.2, 0.6, 2.0, 5.0, 12.0)


def fit_svc(search, train, answers, test):
    """Choose the settings with 5-fold cross-validation and score the test responses."""
    return search.fit(train, answers).decision_function(test)


def score_question(draw, seed, category, rng):
    """Return the AUC of each algorithm for one category."""
    column = draw.categories.index(category)
    labels, test_answers = draw.train_labels[:, column], draw.test_labels[:, column]
    sides = [rng.choice(np.flatnonzero(labels == v), N_EACH, replace=False) for v in (1, 0)]
    rows = np.concatenate(sides)
    answers = labels[rows]
    constant = np.sqrt(draw.train_features.shape[1])
    states = encodings.amplitude_states(draw.train_features, constant)[rows]
    test_states = encodings.amplitude_states(draw.test_features, constant)

    def read(probabilities):
        return encodings.sample_shots(probabilities, config.SHOTS, rng)

    upper = np.triu(read(encodings.similarity(states, states)), 1)
    gram = upper + upper.T + np.eye(len(upper))
    search = GridSearchCV(SVC(kernel="precomputed"), {"C": COSTS}, scoring="roc_auc", cv=5)
    test_gram = read(encodings.similarity(test_states, states))
    scores = {"QSVC": fit_svc(search, gram, answers, test_gram)}

    train, test = (torch.tensor(s, dtype=torch.complex64) for s in (states, test_states))
    targets = torch.tensor(answers, dtype=torch.float32)
    for rate in LEARNING_RATES:
        angles = variational.train(train, targets, rate, config.SHOTS, seed)
        exact = variational.probability_of_yes(test, angles).double().numpy()
        scores[f"VQC, learning rate {rate}"] = read(exact)

    grid = {"C": COSTS, "gamma": WIDTHS}
    search = GridSearchCV(SVC(), grid, scoring="roc_auc", cv=5)
    scores["classical SVM"] = fit_svc(
        search, draw.train_features[rows], answers, draw.test_features
    )
    return [
        {
            "draw": seed,
            "category": category,
            "algorithm": name,
            "auc": roc_auc_score(test_answers, s),
        }
        for name, s in scores.items()
    ]


def main():
    """Write results/algorithms.csv."""
    data = dataset.Responses.load()
    rows = []
    for seed in range(N_DRAWS):
        draw, rng = validation_draw(data, seed), np.random.default_rng(100 + seed)
        for category in CATEGORIES:
            rows += score_question(draw, seed, category, rng)
        print(f"draw {seed + 1} of {N_DRAWS}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "algorithms.csv", index=False)
    summary = table.pivot_table(index="algorithm", columns="category", values="auc", sort=False)
    print(summary.assign(mean=summary.mean(axis=1)).round(3).to_string())


if __name__ == "__main__":
    main()

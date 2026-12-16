"""Make the result tables from the stored scores. This step needs no EEG data."""

import numpy as np
import pandas as pd

from eeg2concept import config, metrics
from eeg2concept.decoder import score
from eeg2concept.runs import FOLDER, REFERENCES, RUNS

HARDWARE = "Quantum, IBM processor"
MIN_EXAMPLES = 10


def load_scores(name):
    """Return the labels, the categories and the scores of each model."""
    reference = np.load(REFERENCES / f"{name}.npz")
    scores = {
        "Logistic regression, 368 features": reference["logistic_368"],
        "Logistic regression, 14 features": reference["logistic_14"],
        "Quantum, simulator": score(reference["exact"].astype(float)),
        HARDWARE: score(np.load(FOLDER / f"{name}.npz")["measured"]),
    }
    return reference["labels"].astype(int), reference["categories"], scores


def summarize(name):
    """Return the rows of the main table for one test."""
    labels, _, scores = load_scores(name)
    shuffled = np.nanmedian(metrics.shuffled_aucs(scores[HARDWARE], labels), axis=1)
    rows = []
    for model, values in scores.items():
        low, high = np.percentile(metrics.bootstrap_median_auc(values, labels), [2.5, 97.5])
        row = {"test": RUNS[name].test, "model": model, "responses": len(labels)}
        row |= {"auc": metrics.median_auc(values, labels), "low": low, "high": high}
        rows.append(row | {"highest shuffled auc": shuffled.max() if model == HARDWARE else None})
    return rows


def rank_categories():
    """Return the AUC of each category on the quantum processor for new people and concepts."""
    labels, categories, scores = load_scores("new_concepts")
    aucs = metrics.auc_by_category(scores[HARDWARE], labels)
    table = pd.DataFrame({"category": categories, "examples": labels.sum(axis=0), "auc": aucs})
    shuffled = (metrics.shuffled_aucs(scores[HARDWARE], labels) > 0.5).sum(axis=1)
    print(f"above chance: {(aucs > 0.5).sum()} of {len(aucs)} categories")
    print(f"shuffled answers: mean {shuffled.mean():.0f}, highest {shuffled.max()}")
    return table.sort_values("auc", ascending=False)


def main():
    """Write results/three_tests.csv and results/categories.csv."""
    table = pd.DataFrame([row for name in RUNS for row in summarize(name)])
    table.round(3).to_csv(config.RESULTS / "three_tests.csv", index=False)
    print(table.round(3).to_string(index=False))
    ranking = rank_categories()
    ranking.round(3).to_csv(config.RESULTS / "categories.csv", index=False)
    print(ranking[ranking["examples"] >= MIN_EXAMPLES].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

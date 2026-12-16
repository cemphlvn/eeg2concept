"""Train six classical models on the 368 features and score them in the three tests."""

import numpy as np
import pandas as pd

from eeg2concept import classical, config, dataset
from eeg2concept.metrics import median_auc


def evaluate(data, name, train, tests):
    """Train once and return the median AUC for each set of test rows."""
    used = data.labels[train].sum(axis=0) > 1
    rows = np.concatenate([np.flatnonzero(test) for test in tests])
    scores = classical.predict_scores(
        name, data.features[train], data.labels[train][:, used], data.features[rows]
    )
    ends = np.cumsum([test.sum() for test in tests])[:-1]
    parts = zip(np.split(scores, ends), np.split(data.labels[rows][:, used], ends), strict=True)
    return [median_auc(part, labels) for part, labels in parts]


def main():
    """Write results/classical.csv."""
    data, rows = dataset.Responses.load(), []
    for name in classical.MODELS:
        tests = (dataset.NEW_PEOPLE_NEW_CONCEPTS, dataset.NEW_PEOPLE_SAME_CONCEPTS)
        splits = [data.split(test) for test in tests]
        aucs = evaluate(data, name, splits[0].train, [split.test for split in splits])
        rows += [(name, test, "9, 10", auc) for test, auc in zip(tests, aucs, strict=True)]
        for participant in config.PARTICIPANTS:
            split = data.split(dataset.SAME_PERSON_NEW_CONCEPTS, participant)
            auc = evaluate(data, name, split.train, [split.test])[0]
            rows.append((name, dataset.SAME_PERSON_NEW_CONCEPTS, participant, auc))
        print(f"{name}: done", flush=True)
    table = pd.DataFrame(rows, columns=["model", "test", "participant", "auc"])
    table.to_csv(config.RESULTS / "classical.csv", index=False)
    summary = table.pivot_table(index="model", columns="test", values="auc", sort=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

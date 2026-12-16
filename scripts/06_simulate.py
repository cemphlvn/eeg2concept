"""Score the trained decoders on a simulator in the three tests."""

import numpy as np
import pandas as pd

from eeg2concept import classical, config, dataset, encodings
from eeg2concept.decoder import Decoder, score
from eeg2concept.metrics import median_auc
from eeg2concept.runs import REFERENCES, RUNS

N_SHOT_DRAWS = 5
LOGISTIC = "Logistic regression"


def evaluate(data, model, split, rng):
    """Return the median AUC of the decoder and of logistic regression."""
    used = np.isin(data.categories, model.categories)
    labels = data.labels[split.test][:, used]
    similarities = model.similarities(data.features[split.test])
    sampled = [
        median_auc(score(encodings.sample_shots(similarities, config.SHOTS, rng)), labels)
        for _ in range(N_SHOT_DRAWS)
    ]
    train, test = (
        model.reducer.transform(data.features[rows]) for rows in (split.train, split.test)
    )
    logistic = classical.predict_scores(LOGISTIC, train, data.labels[split.train][:, used], test)
    return {
        "quantum, exact": median_auc(score(similarities), labels),
        f"quantum, {config.SHOTS} shots": np.mean(sampled),
        "logistic regression, 14 features": median_auc(logistic, labels),
    }


def save_references(data, run):
    """Store what the other models answer for the responses of a hardware run."""
    model, split = Decoder.load(run.model_path), data.split(run.test, run.participant)
    used, rows = np.isin(data.categories, model.categories), run.selected_rows()
    labels = data.labels[split.train][:, used]
    train, test = data.features[split.train], data.features[rows]
    reduced = model.reducer.transform(train), model.reducer.transform(test)
    np.savez_compressed(
        REFERENCES / f"{run.name}.npz",
        categories=model.categories,
        concepts=data.concept_name[rows],
        labels=data.labels[rows][:, used].astype(np.int8),
        exact=model.similarities(test).astype(np.float32),
        logistic_14=classical.predict_scores(LOGISTIC, reduced[0], labels, reduced[1]),
        logistic_368=classical.predict_scores(LOGISTIC, train, labels, test),
    )


def main():
    """Write results/simulation.csv and results/same_responses/."""
    data, rng, rows = dataset.Responses.load(), np.random.default_rng(0), []
    across_people = Decoder.load(config.MODELS / "across_people.npz")
    for test in (dataset.NEW_PEOPLE_NEW_CONCEPTS, dataset.NEW_PEOPLE_SAME_CONCEPTS):
        results = evaluate(data, across_people, data.split(test), rng)
        rows.append({"test": test, "participant": "9, 10", **results})
    for participant in config.PARTICIPANTS:
        model = Decoder.load(config.MODELS / f"participant_{participant:02d}.npz")
        split = data.split(dataset.SAME_PERSON_NEW_CONCEPTS, participant)
        results = evaluate(data, model, split, rng)
        test = dataset.SAME_PERSON_NEW_CONCEPTS
        rows.append({"test": test, "participant": participant, **results})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "simulation.csv", index=False)
    print(
        table.drop(columns="participant").groupby("test", sort=False).mean().round(3).T.to_string()
    )
    for run in RUNS.values():
        save_references(data, run)


if __name__ == "__main__":
    main()

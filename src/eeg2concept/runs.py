"""The three runs on the quantum processor: model, responses and file names."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, dataset

FOLDER = config.RESULTS / "hardware"
REFERENCES = config.RESULTS / "same_responses"
SELECTION = FOLDER / "selection.csv"
LINES = FOLDER / "lines.csv"


@dataclass(frozen=True)
class Run:
    """One run on the quantum processor."""

    test: str
    model: str
    participant: int | None = None

    @property
    def model_path(self):
        """Return the file of the trained decoder."""
        return config.MODELS / f"{self.model}.npz"

    def selected_rows(self):
        """Return the dataset rows that went to the quantum processor."""
        table = pd.read_csv(SELECTION)
        return table.loc[table["run"] == self.name, "row"].to_numpy()

    @property
    def name(self):
        """Return the short name of the run."""
        return next(name for name, run in RUNS.items() if run == self)


RUNS = {
    "same_person": Run(
        dataset.SAME_PERSON_NEW_CONCEPTS,
        f"participant_{config.OWN_MODEL_PARTICIPANT:02d}",
        config.OWN_MODEL_PARTICIPANT,
    ),
    "same_concepts": Run(dataset.NEW_PEOPLE_SAME_CONCEPTS, "across_people"),
    "new_concepts": Run(dataset.NEW_PEOPLE_NEW_CONCEPTS, "across_people"),
}


def load_lines():
    """Return the qubit lines of the stored runs."""
    return [tuple(line) for line in np.loadtxt(LINES, delimiter=",", skiprows=1, dtype=int)]

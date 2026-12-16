"""Prepared responses, labels and data splits."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

FEATURES = config.DATA / "prepared" / "features.npy"
LABELS = config.DATA / "prepared" / "labels.parquet"
CHANNEL_WEIGHTS = config.DATA / "prepared" / "channel_weights.npy"
INFO_COLUMNS = ("participant", "image", "concept", "concept_name", "held_out")

NEW_PEOPLE_NEW_CONCEPTS = "new people, new concepts"
NEW_PEOPLE_SAME_CONCEPTS = "new people, same concepts"
SAME_PERSON_NEW_CONCEPTS = "same person, new concepts"
TESTS = (SAME_PERSON_NEW_CONCEPTS, NEW_PEOPLE_SAME_CONCEPTS, NEW_PEOPLE_NEW_CONCEPTS)


def held_out_concepts():
    """Mark the concepts that no model sees in training."""
    rng = np.random.default_rng(config.SPLIT_SEED)
    held_out = np.zeros(config.N_CONCEPTS, dtype=bool)
    held_out[rng.choice(config.N_CONCEPTS, config.N_HELD_OUT_CONCEPTS, replace=False)] = True
    return held_out


def concept_names():
    """Return the 1,654 training concepts in image order."""
    metadata = np.load(config.DATA / "image_metadata.npy", allow_pickle=True).item()
    names = [name.split("_", 1)[1] for name in metadata["train_img_concepts"]]
    return names[:: config.IMAGES_PER_CONCEPT]


def concept_categories(names):
    """Return the THINGSplus categories of each concept as a boolean table."""
    table = pd.read_csv(config.DATA / "category53_wide-format.tsv", sep="\t")
    table = table.set_index("uniqueID").drop(columns="Word")
    return table.reindex(names).fillna(0).gt(0).reset_index(drop=True)


@dataclass(frozen=True)
class Split:
    """Training rows and test rows of one test."""

    train: np.ndarray
    test: np.ndarray


class Responses:
    """The responses of all participants: one row for each participant and image."""

    def __init__(self, features, labels):
        self.presentations = features
        self.features = np.asarray(features).mean(axis=1)
        self.participant = labels["participant"].to_numpy()
        self.image = labels["image"].to_numpy()
        self.concept = labels["concept"].to_numpy()
        self.concept_name = labels["concept_name"].to_numpy(dtype=str)
        self.held_out = labels["held_out"].to_numpy()
        categories = labels.drop(columns=list(INFO_COLUMNS))
        self.categories = categories.columns.to_numpy(dtype=str)
        self.labels = categories.to_numpy().astype(int)

    @classmethod
    def load(cls):
        """Load the files that scripts/01_prepare.py writes."""
        return cls(np.load(FEATURES, mmap_mode="r"), pd.read_parquet(LABELS))

    def split(self, test, participant=None):
        """Return the rows of one of the three tests."""
        if test == SAME_PERSON_NEW_CONCEPTS:
            person = self.participant == participant
            return Split(person & ~self.held_out, person & self.held_out)
        train = np.isin(self.participant, config.TRAIN_PARTICIPANTS) & ~self.held_out
        new_people = np.isin(self.participant, config.TEST_PARTICIPANTS)
        known = ~self.held_out if test == NEW_PEOPLE_SAME_CONCEPTS else self.held_out
        return Split(train, new_people & known)

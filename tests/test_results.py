import importlib.util

import numpy as np
import pandas as pd
import pytest

from eeg2concept import config, dataset, runs
from eeg2concept.decoder import Decoder

SPEC = importlib.util.spec_from_file_location("report", config.ROOT / "scripts/08_report.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


@pytest.mark.parametrize("name", runs.RUNS)
def test_stored_table_matches_the_stored_scores(name):
    table = pd.read_csv(config.RESULTS / "three_tests.csv")
    stored = table[table["test"] == runs.RUNS[name].test].set_index("model")["auc"]
    labels, _, scores = report.load_scores(name)
    for model, values in scores.items():
        assert report.metrics.median_auc(values, labels) == pytest.approx(stored[model], abs=1e-3)


def test_one_response_for_each_concept():
    table = pd.read_csv(runs.SELECTION)
    assert table.groupby("run").size().to_dict() == {
        "new_concepts": 300,
        "same_concepts": 150,
        "same_person": 150,
    }
    assert not table.duplicated(["run", "concept"]).any()


def test_test_concepts_and_participants_are_new():
    table = pd.read_csv(runs.SELECTION)
    concept = table["image"] // config.IMAGES_PER_CONCEPT
    held_out = pd.Series(dataset.held_out_concepts()[concept], index=table.index)
    assert held_out[table["run"] != "same_concepts"].all()
    assert not held_out[table["run"] == "same_concepts"].any()
    people = table.loc[table["run"] != "same_person", "participant"]
    assert set(people) == set(config.TEST_PARTICIPANTS)


def test_saved_decoder_has_unit_prototypes():
    model = Decoder.load(config.MODELS / "across_people.npz")
    lengths = np.linalg.norm(model.classifier.prototypes, axis=1)
    np.testing.assert_allclose(lengths, 1, rtol=1e-5)
    assert len(model.categories) == len(lengths) == 52


def test_lines_do_not_share_qubits():
    qubits = [qubit for line in runs.load_lines() for qubit in line]
    assert len(qubits) == len(set(qubits)) == 3 * config.N_COPIES

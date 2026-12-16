import numpy as np
import pytest

from eeg2concept import config, recordings


def make_recording(onsets, codes, n_samples=4000):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(4, n_samples)) * 1e-6
    signal[-1] = 0
    signal[-1, onsets] = codes
    return {"raw_eeg_data": signal, "sfreq": 1000, "ch_names": ["Oz", "O1", "O2", "stim"]}


def test_cuts_the_window_and_removes_the_baseline():
    recording = make_recording([1000], [7])
    images, responses = recordings.cut_session(recording)
    microvolts = recording["raw_eeg_data"][:-1] * 1e6
    expected = microvolts[:, 1050:1060].mean(axis=1) - microvolts[:, 800:1000].mean(axis=1)
    assert images.tolist() == [6]
    assert responses.shape == (1, 3, 46)
    np.testing.assert_allclose(responses[0, :, 0], expected, rtol=1e-5)


def test_skips_targets_and_incomplete_epochs():
    recording = make_recording([100, 1000, 2000, 3900], [1, 99999, 2, 3])
    assert recordings.cut_session(recording)[0].tolist() == [1]


def test_keeps_the_first_presentations(monkeypatch):
    monkeypatch.setattr(config, "N_IMAGES", 2)
    monkeypatch.setattr(config, "N_PRESENTATIONS", 2)
    values = np.arange(5, dtype=np.float32).reshape(-1, 1, 1)
    output = recordings.collect_presentations([(np.array([0, 1, 0, 0, 1]), values)])
    assert output[:, :, 0, 0].tolist() == [[0, 2], [1, 4]]
    with pytest.raises(ValueError, match="too few"):
        recordings.collect_presentations([(np.array([0, 1]), values[:2])])


def test_silences_noisy_channels():
    responses = np.random.default_rng(0).normal(size=(5, 4, 2, 10))
    output = recordings.standardize(responses, ["Oz", "P7"], ("P7",))
    assert (output[:, :, 1] == 0).all()
    np.testing.assert_allclose(output[:, :, 0].std(), 1)

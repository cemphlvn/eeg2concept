import numpy as np
from sklearn.metrics import roc_auc_score

from eeg2concept import metrics
from eeg2concept.decoder import Decoder, FeatureReducer, PrototypeClassifier, score


def make_data(n=600):
    rng = np.random.default_rng(0)
    labels = np.column_stack([np.arange(n) % 2, np.arange(n) % 3 == 0]).astype(int)
    centres = rng.normal(size=(2, 40))
    responses = labels @ centres + rng.normal(size=(n, 40))
    return responses, labels, np.arange(n) // 10


def test_decoder_learns_and_survives_saving(tmp_path):
    responses, labels, concepts = make_data()
    noise = np.random.default_rng(1).normal(size=(2, *responses.shape))
    reducer = FeatureReducer.fit(responses, responses + noise[0], responses + noise[1])
    features = reducer.transform(responses)
    classifier = PrototypeClassifier.fit(features, labels, concepts, epochs=5)
    decoder = Decoder(reducer, classifier, np.array(["a", "b"]))
    assert metrics.median_auc(decoder.scores(responses), labels) > 0.8
    decoder.save(tmp_path / "model.npz")
    loaded = Decoder.load(tmp_path / "model.npz")
    np.testing.assert_allclose(loaded.scores(responses), decoder.scores(responses))


def test_score_is_prototype_minus_anti_prototype():
    np.testing.assert_allclose(score(np.array([[0.6, 0.43]])), [0.17])


def test_auc_is_the_auc_of_scikit_learn():
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=(50, 3)).round(1), rng.integers(0, 2, (50, 3))
    labels[:, 2] = 0
    aucs = metrics.auc_by_category(scores, labels)
    expected = [roc_auc_score(labels[:, k], scores[:, k]) for k in range(2)]
    np.testing.assert_allclose(aucs[:2], expected)
    assert np.isnan(aucs[2])

import numpy as np

from eeg2concept.corrca import corrca


def test_finds_the_mixture_that_repeats():
    rng = np.random.default_rng(0)
    signal, pattern = rng.normal(size=(2000, 1)), rng.normal(size=(1, 6))
    first, second = (signal @ pattern + rng.normal(size=(2000, 6)) for _ in range(2))
    weights = corrca(first, second, n_components=2, shrinkage=0.0)
    recovered = (first @ weights)[:, 0]
    assert abs(np.corrcoef(recovered, signal[:, 0])[0, 1]) > 0.8
    best, other = (np.corrcoef(first @ w, second @ w)[0, 1] for w in weights.T)
    assert best > other

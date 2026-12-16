"""The hybrid decoder: feature reduction and quantum prototypes."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from . import config
from .corrca import corrca
from .encodings import amplitude_states, similarity
from .metrics import median_auc

CONSTANTS = (0.5, 1, 2, 4)
EPOCHS_ACROSS_PEOPLE = 15
EPOCHS_OWN_MODEL = 40
BATCH_SIZE = 512
LEARNING_RATE = 0.01
INITIAL_SLOPE = 20.0


@dataclass
class FeatureReducer:
    """Reduce a response to the features that repeat best."""

    input_mean: np.ndarray
    input_scale: np.ndarray
    weights: np.ndarray
    output_mean: np.ndarray
    output_scale: np.ndarray

    @classmethod
    def fit(cls, responses, first, second, n_features=config.N_FEATURES):
        """Fit to all responses and to two repetitions of the same images."""
        mean, scale = responses.mean(axis=0, dtype=float), responses.std(axis=0, dtype=float)
        first, second = (first - mean) / scale, (second - mean) / scale
        weights = corrca(first, second, n_features, config.SHRINKAGE)
        output = ((responses - mean) / scale) @ weights
        return cls(mean, scale, weights, output.mean(axis=0), output.std(axis=0))

    def transform(self, responses):
        """Return the standardized features of each response."""
        output = ((responses - self.input_mean) / self.input_scale) @ self.weights
        return (output - self.output_mean) / self.output_scale


@dataclass
class PrototypeClassifier:
    """Compare each response with a prototype and an anti-prototype of each category."""

    prototypes: np.ndarray
    anti_prototypes: np.ndarray
    constant: float

    @classmethod
    def fit(cls, features, labels, concepts, epochs, seed=0):
        """Start from the class means and move them with gradient descent."""
        constant = choose_constant(features, labels, concepts)
        states = amplitude_states(features, constant)
        positive = amplitude_states(class_means(features, labels, 1), constant)
        negative = amplitude_states(class_means(features, labels, 0), constant)
        trained = train_prototypes(states, labels, positive, negative, epochs, seed)
        return cls(*trained, constant)

    def encode(self, features):
        """Return the 3-qubit state of each response."""
        return amplitude_states(features, self.constant)

    def similarities(self, features):
        """Return an array (responses, categories, 2): prototype and anti-prototype."""
        states = self.encode(features)
        sides = (self.prototypes, self.anti_prototypes)
        return np.stack([similarity(states, side) for side in sides], axis=2)


@dataclass
class Decoder:
    """Map a response to one score for each category."""

    reducer: FeatureReducer
    classifier: PrototypeClassifier
    categories: np.ndarray

    def similarities(self, responses):
        """Return the exact similarities of each response."""
        return self.classifier.similarities(self.reducer.transform(responses))

    def scores(self, responses):
        """Return the score of each category."""
        return score(self.similarities(responses))

    def save(self, path):
        """Write all learned values to one file."""
        np.savez(path, **vars(self.reducer), **vars(self.classifier), categories=self.categories)

    @classmethod
    def load(cls, path):
        """Read a saved decoder."""
        with np.load(path) as file:
            values = {name: file[name] for name in file.files}
        categories = values.pop("categories")
        constant = float(values.pop("constant"))
        sides = values.pop("prototypes"), values.pop("anti_prototypes")
        return cls(FeatureReducer(**values), PrototypeClassifier(*sides, constant), categories)


def score(similarities):
    """Return the similarity to the prototype minus the similarity to the anti-prototype."""
    return similarities[..., 0] - similarities[..., 1]


def class_means(features, labels, answer):
    """Return the mean feature vector for one answer of each category."""
    return np.stack([features[column == answer].mean(axis=0) for column in labels.T])


def choose_constant(features, labels, concepts):
    """Choose the constant amplitude on one fifth of the training concepts."""
    names = np.unique(concepts)
    chosen = np.random.default_rng(0).choice(names, len(names) // 5, replace=False)
    validation = np.isin(concepts, chosen)
    means = [class_means(features[~validation], labels[~validation], a) for a in (1, 0)]

    def validation_auc(constant):
        sides = [amplitude_states(m, constant) for m in means]
        classifier = PrototypeClassifier(*sides, constant)
        return median_auc(score(classifier.similarities(features[validation])), labels[validation])

    options = [factor * np.sqrt(features.shape[1]) for factor in CONSTANTS]
    return float(max(options, key=validation_auc))


def train_prototypes(states, labels, positive, negative, epochs, seed):
    """Minimize the cross-entropy of all yes/no questions together."""

    def real_tensor(array):
        return torch.tensor(np.hstack([array.real, array.imag]), dtype=torch.float32)

    def overlap(a, b):
        (a_real, a_imag), (b_real, b_imag) = a.chunk(2, dim=1), b.chunk(2, dim=1)
        real = a_real @ b_real.T + a_imag @ b_imag.T
        imag = a_real @ b_imag.T - a_imag @ b_real.T
        return real**2 + imag**2

    def normalized(tensor):
        return torch.nn.functional.normalize(tensor, dim=1)

    def complex_array(tensor):
        real, imag = (
            normalized(tensor.detach()).double().numpy().reshape(len(tensor), 2, -1).swapaxes(0, 1)
        )
        return real + 1j * imag

    torch.manual_seed(seed)
    states, targets = real_tensor(states), torch.tensor(labels, dtype=torch.float32)
    positive, negative = (torch.nn.Parameter(real_tensor(p)) for p in (positive, negative))
    slope = torch.nn.Parameter(torch.full((labels.shape[1],), INITIAL_SLOPE))
    offset = torch.nn.Parameter(torch.logit(targets.mean(0).clamp(1e-3, 0.5)))
    optimizer = torch.optim.Adam([positive, negative, slope, offset], lr=LEARNING_RATE)
    for _ in range(epochs):
        for rows in torch.randperm(len(states)).split(BATCH_SIZE):
            similar = overlap(states[rows], normalized(positive))
            different = overlap(states[rows], normalized(negative))
            logits = slope * (similar - different) + offset
            loss = binary_cross_entropy_with_logits(logits, targets[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return complex_array(positive), complex_array(negative)


def train_across_people(data, split):
    """Train one decoder on the training participants."""
    responses, labels = data.features[split.train], data.labels[split.train]
    used = data.labels[split.test].any(axis=0)
    by_participant = responses.reshape(len(config.TRAIN_PARTICIPANTS), -1, responses.shape[1])
    first, second = by_participant[0::2].mean(axis=0), by_participant[1::2].mean(axis=0)
    reducer = FeatureReducer.fit(responses, first, second)
    classifier = PrototypeClassifier.fit(
        reducer.transform(responses),
        labels[:, used],
        data.concept[split.train],
        EPOCHS_ACROSS_PEOPLE,
    )
    return Decoder(reducer, classifier, data.categories[used])


def train_own_model(data, split):
    """Train a decoder on one participant only."""
    responses, labels = data.features[split.train], data.labels[split.train]
    used = data.labels[split.test].any(axis=0) & (labels.sum(axis=0) > 1)
    presentations = np.asarray(data.presentations[split.train])
    first, second = presentations[:, :2].mean(axis=1), presentations[:, 2:].mean(axis=1)
    reducer = FeatureReducer.fit(responses, first, second)
    classifier = PrototypeClassifier.fit(
        reducer.transform(responses),
        labels[:, used],
        data.concept_name[split.train],
        EPOCHS_OWN_MODEL,
    )
    return Decoder(reducer, classifier, data.categories[used])

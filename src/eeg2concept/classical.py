"""Classical models for the same yes/no questions."""

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

MODELS = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Ridge classifier": RidgeClassifier(),
    "Linear discriminant analysis": LinearDiscriminantAnalysis(),
    "Gaussian naive Bayes": GaussianNB(),
    "Nearest centroid": NearestCentroid(),
    "Neural network (MLP)": MLPClassifier((128,), max_iter=30, early_stopping=True, random_state=0),
}
MULTI_LABEL_MODELS = ("Neural network (MLP)",)


def fit_one(model, features, answers, test_features):
    """Fit one yes/no question and score the test responses."""
    model = clone(model).fit(features, answers)
    if hasattr(model, "decision_function"):
        return model.decision_function(test_features)
    return model.predict_proba(test_features)[:, 1]


def predict_scores(name, features, labels, test_features, n_jobs=4):
    """Train a model and return the scores (responses, categories)."""
    scaler = StandardScaler().fit(features)
    features, test_features = scaler.transform(features), scaler.transform(test_features)
    if name in MULTI_LABEL_MODELS:
        return clone(MODELS[name]).fit(features, labels).predict_proba(test_features)
    tasks = (delayed(fit_one)(MODELS[name], features, y, test_features) for y in labels.T)
    return np.column_stack(Parallel(n_jobs=n_jobs, mmap_mode="r")(tasks))

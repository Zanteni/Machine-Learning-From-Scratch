"""
Data loading, scaling, splitting and pipelines.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .base import BaseEstimator, Classifier, Transformer

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "breast_cancer.csv"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class Dataset(NamedTuple):
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_names: list[str]


def load_breast_cancer(path: str | Path = DATA_PATH) -> Dataset:
    """Wisconsin Diagnostic Breast Cancer data (569 x 30).

    Drops the ``id`` column and the empty trailing column; encodes the
    diagnosis as 1 = malignant (M), 0 = benign (B).
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    header, body = rows[0], rows[1:]
    keep = [j for j, name in enumerate(header) if name not in ("", "id", "diagnosis")]
    X = np.array([[float(r[j]) for j in keep] for r in body])
    y = np.array([1 if r[header.index("diagnosis")] == "M" else 0 for r in body])
    return Dataset(X, y, [header[j] for j in keep], ["benign", "malignant"])


# --------------------------------------------------------------------------
# Scalers
# --------------------------------------------------------------------------
class StandardScaler(Transformer):
    """x -> (x - mean) / std, statistics learnt on the training data only."""

    def __init__(self):
        self.mean_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_, self.scale_ = X.mean(0), X.std(0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        self._check_fitted("mean_")
        return (np.asarray(X, float) - self.mean_) / self.scale_


class MinMaxScaler(Transformer):
    """x -> (x - min) / (max - min)."""

    def __init__(self):
        self.min_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.min_, self.range_ = X.min(0), np.ptp(X, axis=0)
        self.range_[self.range_ == 0] = 1.0
        return self

    def transform(self, X):
        self._check_fitted("min_")
        return (np.asarray(X, float) - self.min_) / self.range_


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def stratified_indices(y: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Shuffle each class separately and deal its samples round-robin into folds."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    offset = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i, sample in enumerate(idx):
            folds[(i + offset) % n_folds].append(sample)
        offset += len(idx)
    return [np.sort(np.array(f)) for f in folds]


def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
                     seed: int = 42) -> tuple[np.ndarray, ...]:
    """Stratified split: class proportions are preserved in both parts."""
    y = np.asarray(y).ravel()
    rng = np.random.default_rng(seed)
    test = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        test.extend(idx[: int(round(test_size * len(idx)))])
    test = np.sort(np.array(test))
    train = np.setdiff1d(np.arange(len(y)), test)
    return X[train], X[test], y[train], y[test]


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class Pipeline(Classifier):
    """Chain of transformers followed by a final estimator.

    ``fit`` fits each transformer on the output of the previous one, so in
    cross-validation the scaler/PCA are re-learnt on every training fold
    (no information leaks from the validation fold). ``predict_proba`` and
    ``decision_function`` are forwarded only when the final step has them.
    """

    _FORWARDED = ("predict_proba", "decision_function")

    def __init__(self, steps: list[tuple[str, BaseEstimator]]):
        self.steps = steps

    @property
    def named_steps(self) -> dict:
        return dict(self.steps)

    @property
    def final_estimator(self) -> BaseEstimator:
        return self.steps[-1][1]

    def fit(self, X, y=None):
        for _, step in self.steps[:-1]:
            X = step.fit_transform(X, y)
        self.final_estimator.fit(X, y)
        return self

    def transform(self, X):
        for _, step in self.steps[:-1]:
            X = step.transform(X)
        return X

    def predict(self, X):
        return self.final_estimator.predict(self.transform(X))

    def __getattr__(self, name):
        if name in Pipeline._FORWARDED and "steps" in self.__dict__:
            method = getattr(self.final_estimator, name)   # AttributeError if absent
            return lambda X: method(self.transform(X))
        raise AttributeError(name)

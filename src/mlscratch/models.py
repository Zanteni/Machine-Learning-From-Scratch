"""
Models: linear models, k-nearest neighbours, PCA, and an adapter for
scikit-learn baselines. All of them follow the interfaces in ``base.py``.

Linear models do not choose their training algorithm with strings: they take
an ``Optimizer`` object. KNN does not choose its metric with strings: it takes
a ``Distance`` object.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .base import Classifier, Configurable, Predictor, Transformer
from .linalg import svd
from .objectives import LeastSquares, Logistic, Objective, sigmoid
from .optim import LeastSquaresQR, Newton, Optimizer, OptimizeResult


# ==========================================================================
# Linear models
# ==========================================================================
class LinearModel(Predictor, ABC):
    """Shared machinery: intercept column, objective construction, optimisation.

    Sub-classes provide the objective (which loss) and a default optimizer;
    ``fit`` is written once here.
    """

    def __init__(self, optimizer: Optimizer | None = None, l2: float = 0.0,
                 fit_intercept: bool = True):
        self.optimizer = optimizer
        self.l2 = l2
        self.fit_intercept = fit_intercept
        self.theta_: np.ndarray | None = None
        self.result_: OptimizeResult | None = None

    # -- hooks for sub-classes ---------------------------------------------
    @abstractmethod
    def _make_objective(self, Xb: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Objective:
        ...

    @abstractmethod
    def _default_optimizer(self) -> Optimizer:
        ...

    # -- common implementation ---------------------------------------------
    def _design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.hstack([np.ones((X.shape[0], 1)), X]) if self.fit_intercept else X

    def objective(self, X: np.ndarray, y: np.ndarray) -> Objective:
        """The objective this model minimises on ``(X, y)``."""
        Xb = self._design(X)
        mask = np.ones(Xb.shape[1])
        if self.fit_intercept:
            mask[0] = 0.0                      # never penalise the intercept
        return self._make_objective(Xb, y, mask)

    def fit(self, X, y):
        obj = self.objective(X, y)
        optimizer = self.optimizer or self._default_optimizer()
        self.result_ = optimizer.minimize(obj, np.zeros((obj.n_params, 1)))
        self.theta_ = self.result_.theta
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted("theta_")
        return (self._design(X) @ self.theta_).ravel()

    @property
    def history_(self) -> dict:
        self._check_fitted("result_")
        return self.result_.history


class LinearRegression(LinearModel):
    """Ridge-regularised least squares. Default solver: closed-form QR."""

    def _make_objective(self, Xb, y, mask):
        return LeastSquares(Xb, y, self.l2, mask)

    def _default_optimizer(self):
        return LeastSquaresQR()

    def predict(self, X):
        return self.decision_function(X)


class LeastSquaresClassifier(LinearRegression, Classifier):
    """Linear regression on 0/1 targets, thresholded at ``threshold``."""

    def __init__(self, optimizer: Optimizer | None = None, l2: float = 0.0,
                 fit_intercept: bool = True, threshold: float = 0.5):
        super().__init__(optimizer, l2, fit_intercept)
        self.threshold = threshold

    def predict(self, X):
        return (self.decision_function(X) >= self.threshold).astype(int)


class LogisticRegression(LinearModel, Classifier):
    """Binary logistic regression. Default solver: damped Newton (Armijo)."""

    def __init__(self, optimizer: Optimizer | None = None, l2: float = 0.0,
                 fit_intercept: bool = True, threshold: float = 0.5):
        super().__init__(optimizer, l2, fit_intercept)
        self.threshold = threshold

    def _make_objective(self, Xb, y, mask):
        return Logistic(Xb, y, self.l2, mask)

    def _default_optimizer(self):
        return Newton()

    def predict_proba(self, X):
        """Probability of the positive class, shape (n,)."""
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)


# ==========================================================================
# k-nearest neighbours
# ==========================================================================
class Distance(Configurable, ABC):
    """Pairwise distance between the rows of A (m, d) and B (n, d) -> (m, n)."""

    @abstractmethod
    def pairwise(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        ...


class Euclidean(Distance):
    def pairwise(self, A, B):
        sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(sq, 0.0))


class Manhattan(Distance):
    def pairwise(self, A, B):
        return np.abs(A[:, None, :] - B[None, :, :]).sum(-1)


class Chebyshev(Distance):
    def pairwise(self, A, B):
        return np.abs(A[:, None, :] - B[None, :, :]).max(-1)


class Minkowski(Distance):
    def __init__(self, p: float = 3.0):
        self.p = p

    def pairwise(self, A, B):
        return (np.abs(A[:, None, :] - B[None, :, :]) ** self.p).sum(-1) ** (1.0 / self.p)


class KNN(Classifier):
    """k-nearest-neighbour classifier with uniform or inverse-distance votes."""

    def __init__(self, k: int = 5, distance: Distance | None = None, weighted: bool = False):
        self.k = k
        self.distance = distance
        self.weighted = weighted
        self.X_: np.ndarray | None = None

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.classes_, self.y_ = np.unique(np.asarray(y).ravel(), return_inverse=True)
        return self

    def predict_proba_all(self, X: np.ndarray) -> np.ndarray:
        """Vote share of each class, shape (n, n_classes)."""
        self._check_fitted("X_")
        dist = (self.distance or Euclidean()).pairwise(np.asarray(X, float), self.X_)
        nn = np.argsort(dist, axis=1, kind="stable")[:, : self.k]
        votes = 1.0 / (np.take_along_axis(dist, nn, 1) + 1e-12) if self.weighted \
            else np.ones(nn.shape)
        scores = np.zeros((len(dist), len(self.classes_)))
        np.add.at(scores, (np.arange(len(dist))[:, None], self.y_[nn]), votes)
        return scores / scores.sum(1, keepdims=True)

    def predict_proba(self, X):
        """Vote share of the positive (last) class, shape (n,)."""
        return self.predict_proba_all(X)[:, -1]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba_all(X), axis=1)]


# ==========================================================================
# PCA
# ==========================================================================
class PCA(Transformer):
    """Principal component analysis via our SVD of the centred data."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        self.components_: np.ndarray | None = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        _, s, Vt, rank = svd(X - self.mean_)
        k = min(self.n_components, rank)
        # deterministic signs: largest loading of each component is positive
        signs = np.sign(Vt[np.arange(rank), np.argmax(np.abs(Vt), axis=1)])
        Vt = Vt * signs[:, None]
        variance = s**2 / (X.shape[0] - 1)
        self.components_ = Vt[:k]                                  # (k, d)
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = variance[:k] / variance.sum()
        return self

    def transform(self, X):
        self._check_fitted("components_")
        return (np.asarray(X, float) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


# ==========================================================================
# scikit-learn baselines
# ==========================================================================
class SklearnClassifier(Classifier):
    """Adapter giving any scikit-learn classifier our interface."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.estimator_ = None

    def fit(self, X, y):
        from sklearn.base import clone
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y).ravel())
        return self

    def predict(self, X):
        self._check_fitted("estimator_")
        return self.estimator_.predict(X)

    def decision_function(self, X):
        self._check_fitted("estimator_")
        if hasattr(self.estimator_, "decision_function"):
            return self.estimator_.decision_function(X)
        return self.estimator_.predict_proba(X)[:, -1]

"""
Abstract base classes shared by every component of the library.

The whole library is organised around a handful of small interfaces:

* ``Configurable``  - anything with constructor hyper-parameters (estimators,
                      optimizers, step rules, distances). Gives ``get_params``,
                      ``clone`` and a readable ``repr`` for free.
* ``BaseEstimator`` - something that can be ``fit`` on data.
* ``Transformer``   - an estimator that also ``transform``s data (scalers, PCA).
* ``Predictor``     - an estimator that ``predict``s targets.
* ``Classifier``    - a predictor whose output is a class label; adds ``score``.

Code that consumes these objects (pipelines, cross-validation, the experiment
runner) only relies on the interface, never on the concrete class. That is the
polymorphism the project is built on: a ``Pipeline`` does not care whether its
last step is a KNN, a logistic regression or a scikit-learn SVM.
"""
from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod

import numpy as np


class NotFittedError(RuntimeError):
    """Raised when ``predict``/``transform`` is called before ``fit``."""


class Configurable:
    """Introspects ``__init__`` to expose hyper-parameters.

    Convention (same as scikit-learn): every ``__init__`` argument is stored
    unchanged on ``self`` under the same name, and fitted state uses a trailing
    underscore (``theta_``, ``mean_``...).
    """

    @classmethod
    def _param_names(cls) -> list[str]:
        sig = inspect.signature(cls.__init__)
        return [
            name
            for name, p in sig.parameters.items()
            if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]

    def get_params(self) -> dict:
        return {name: getattr(self, name) for name in self._param_names()}

    def clone(self):
        """Return a new, *unfitted* object with the same hyper-parameters."""
        return type(self)(**copy.deepcopy(self.get_params()))

    def __repr__(self) -> str:
        defaults = {
            name: p.default
            for name, p in inspect.signature(type(self).__init__).parameters.items()
        }
        shown = []
        for name, value in self.get_params().items():
            default = defaults.get(name, inspect.Parameter.empty)
            try:
                is_default = default is not inspect.Parameter.empty and value == default
            except Exception:  # numpy arrays, estimators...
                is_default = False
            if not is_default:
                shown.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(shown)})"


class BaseEstimator(Configurable, ABC):
    """Anything that learns from data."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "BaseEstimator":
        ...

    def _check_fitted(self, *attributes: str) -> None:
        for attr in attributes:
            if getattr(self, attr, None) is None:
                raise NotFittedError(
                    f"{type(self).__name__} is not fitted yet: call fit() first."
                )


class Transformer(BaseEstimator):
    """An estimator that maps an input matrix to a new representation."""

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        ...

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class Predictor(BaseEstimator):
    """An estimator that predicts a target for each sample."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...


class Classifier(Predictor):
    """A predictor of discrete labels.

    Sub-classes may also implement ``predict_proba`` (probability of the
    positive class) and/or ``decision_function`` (a real-valued score). The
    evaluation code uses whichever is available to compute ROC-AUC.
    """

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on ``(X, y)``."""
        return float(np.mean(self.predict(X).ravel() == np.asarray(y).ravel()))

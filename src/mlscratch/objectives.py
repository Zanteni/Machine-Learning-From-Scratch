"""
Objective functions minimised by the optimizers.

An ``Objective`` is a smooth function of the parameter vector ``theta``
(shape ``(d, 1)``) that knows its value, gradient and Hessian. Optimizers only
talk to this interface, so the *same* ``GradientDescent`` or ``Newton`` object
can train a linear regression or a logistic regression.

Both objectives carry an optional Tikhonov (L2 / ridge) penalty

    R(theta) = (lambda / 2) * sum_j  m_j * theta_j^2

where ``m`` is a 0/1 mask. Models pass ``m_0 = 0`` so that the intercept is
not shrunk towards zero.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class Objective(ABC):
    """Empirical risk  f(theta) = (1/n) sum_i loss_i(theta) + R(theta)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0,
                 penalty_mask: np.ndarray | None = None):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float).reshape(-1, 1)
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y have a different number of samples.")
        self.l2 = float(l2)
        d = self.X.shape[1]
        mask = np.ones(d) if penalty_mask is None else np.asarray(penalty_mask, float)
        self.penalty_mask = mask.reshape(-1, 1)

    # -- shape helpers ------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_params(self) -> int:
        return self.X.shape[1]

    # -- regularisation (shared by every sub-class) ------------------------
    def _penalty_value(self, theta: np.ndarray) -> float:
        return 0.5 * self.l2 * float(np.sum(self.penalty_mask * theta**2))

    def _penalty_gradient(self, theta: np.ndarray) -> np.ndarray:
        return self.l2 * self.penalty_mask * theta

    def _penalty_hessian(self) -> np.ndarray:
        return self.l2 * np.diag(self.penalty_mask.ravel())

    # -- interface ----------------------------------------------------------
    @abstractmethod
    def value(self, theta: np.ndarray) -> float:
        ...

    @abstractmethod
    def gradient(self, theta: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def hessian(self, theta: np.ndarray) -> np.ndarray:
        ...

    def subset(self, idx: np.ndarray) -> "Objective":
        """Same objective restricted to the samples ``idx`` (used by SGD)."""
        mask = self.penalty_mask.ravel()
        return type(self)(self.X[idx], self.y[idx], self.l2, mask)


class QuadraticObjective(Objective):
    """Objective of the form  f(theta) = 1/2 theta^T Q theta - b^T theta + c.

    Some algorithms (exact line search, linear conjugate gradient, the closed
    form solver) only make sense for quadratics; they check for this type.
    """

    @property
    @abstractmethod
    def Q(self) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def b(self) -> np.ndarray:
        ...

    def hessian(self, theta: np.ndarray | None = None) -> np.ndarray:
        return self.Q


class LeastSquares(QuadraticObjective):
    """Mean squared error  f = 1/(2n) ||X theta - y||^2 + R(theta).

    Gradient  : (1/n) X^T (X theta - y) + lambda M theta
    Hessian   : Q = (1/n) X^T X + lambda M      (constant)
    Linear term: b = (1/n) X^T y
    """

    @property
    def Q(self) -> np.ndarray:
        if not hasattr(self, "_Q"):
            self._Q = self.X.T @ self.X / self.n_samples + self._penalty_hessian()
        return self._Q

    @property
    def b(self) -> np.ndarray:
        return self.X.T @ self.y / self.n_samples

    def value(self, theta: np.ndarray) -> float:
        r = self.X @ theta - self.y
        return float(np.vdot(r, r)) / (2 * self.n_samples) + self._penalty_value(theta)

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        r = self.X @ theta - self.y
        return self.X.T @ r / self.n_samples + self._penalty_gradient(theta)


class Logistic(Objective):
    """Binary cross-entropy  f = -(1/n) sum [y log p + (1-y) log(1-p)] + R(theta).

    with p = sigmoid(X theta). The value is computed as
    mean(log(1 + e^z) - y z), which never takes log(0).

    Gradient : (1/n) X^T (p - y) + lambda M theta
    Hessian  : (1/n) X^T diag(p (1-p)) X + lambda M
    """

    def value(self, theta: np.ndarray) -> float:
        z = self.X @ theta
        return float(np.mean(np.logaddexp(0.0, z) - self.y * z)) + self._penalty_value(theta)

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        p = sigmoid(self.X @ theta)
        return self.X.T @ (p - self.y) / self.n_samples + self._penalty_gradient(theta)

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        p = sigmoid(self.X @ theta).ravel()
        w = p * (1.0 - p)
        return (self.X.T * w) @ self.X / self.n_samples + self._penalty_hessian()

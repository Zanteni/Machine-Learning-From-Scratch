"""
Optimizers and step-size rules.

Two strategy hierarchies replace the old ``method="..."`` string dispatch:

``StepRule``  - how far to move along a direction
    FixedStep, Armijo, Goldstein, ExactQuadratic

``Optimizer`` - which direction to move in
    GradientDescent, ConjugateGradient, Newton      (line-search methods)
    ProjectedGradientDescent                        (constraints via projection)
    SGD                                             (mini-batches)
    LeastSquaresQR                                  (closed form, one shot)

Line-search methods share one loop (``Optimizer.minimize``); a subclass only
says how to compute its search direction. Classic algorithms then become
combinations instead of new code:

    steepest descent  = GradientDescent(step=ExactQuadratic())
    linear CG         = ConjugateGradient(step=ExactQuadratic())
    damped Newton     = Newton(step=Armijo())
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .base import Configurable
from .linalg import back_substitution, pseudo_inverse, qr_decomposition
from .objectives import LeastSquares, Objective, QuadraticObjective


def _require(objective: Objective, kind: type, who: str) -> None:
    if not isinstance(objective, kind):
        raise TypeError(f"{who} needs a {kind.__name__} objective, got {type(objective).__name__}.")


# ==========================================================================
# Step-size rules
# ==========================================================================
class StepRule(Configurable, ABC):
    """Chooses alpha for the update  theta <- theta + alpha * d."""

    @abstractmethod
    def __call__(self, objective: Objective, theta: np.ndarray,
                 d: np.ndarray, g: np.ndarray) -> float:
        ...

    @staticmethod
    def _slope(d: np.ndarray, g: np.ndarray) -> float:
        slope = float(np.vdot(d, g))
        if slope >= 0:
            warnings.warn(f"Not a descent direction (g.d = {slope:.3e}).", RuntimeWarning)
        return slope


class FixedStep(StepRule):
    """Constant learning rate."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def __call__(self, objective, theta, d, g):
        return self.alpha


class Armijo(StepRule):
    """Backtracking until  f(theta + a d) <= f(theta) + c a g.d  (sufficient decrease)."""

    def __init__(self, alpha0: float = 1.0, rho: float = 0.5, c: float = 1e-4,
                 min_alpha: float = 1e-12):
        self.alpha0, self.rho, self.c, self.min_alpha = alpha0, rho, c, min_alpha

    def __call__(self, objective, theta, d, g):
        slope = self._slope(d, g)
        f0, alpha = objective.value(theta), self.alpha0
        while objective.value(theta + alpha * d) > f0 + self.c * alpha * slope:
            alpha *= self.rho
            if alpha < self.min_alpha:
                break
        return alpha


class Goldstein(StepRule):
    """Bracketing until  f0 + (1-c) a g.d <= f(theta + a d) <= f0 + c a g.d,  0 < c < 1/2."""

    def __init__(self, alpha0: float = 1.0, c: float = 0.25, max_iter: int = 60):
        self.alpha0, self.c, self.max_iter = alpha0, c, max_iter

    def __call__(self, objective, theta, d, g):
        slope = self._slope(d, g)
        f0 = objective.value(theta)
        lo, hi, alpha = 0.0, np.inf, self.alpha0
        for _ in range(self.max_iter):
            f = objective.value(theta + alpha * d)
            if f > f0 + self.c * alpha * slope:            # step too long
                hi = alpha
            elif f < f0 + (1 - self.c) * alpha * slope:    # step too short
                lo = alpha
            else:
                break
            alpha = 2 * lo if np.isinf(hi) else 0.5 * (lo + hi)
        return alpha


class ExactQuadratic(StepRule):
    """Exact minimiser along d of a quadratic:  alpha = -(g.d) / (d^T Q d)."""

    def __call__(self, objective, theta, d, g):
        _require(objective, QuadraticObjective, "ExactQuadratic")
        return -float(np.vdot(g, d)) / float(np.vdot(d, objective.Q @ d))


# ==========================================================================
# Optimizer interface
# ==========================================================================
@dataclass
class OptimizeResult:
    theta: np.ndarray
    n_iter: int
    converged: bool
    history: dict = field(default_factory=lambda: {"loss": [], "grad_norm": []})


class Optimizer(Configurable, ABC):
    """Base class: ``minimize(objective, theta0) -> OptimizeResult``."""

    def __init__(self, tol: float = 1e-6, max_iter: int = 1000):
        self.tol, self.max_iter = tol, max_iter

    @abstractmethod
    def minimize(self, objective: Objective, theta0: np.ndarray) -> OptimizeResult:
        ...


class LineSearchOptimizer(Optimizer):
    """Template for  theta_{k+1} = theta_k + alpha_k d_k.

    Sub-classes implement ``_direction``; the step rule is a strategy object.
    ``_update`` and ``_converged`` are hooks overridden by projected methods.
    """

    def __init__(self, step: StepRule | None = None, tol: float = 1e-6, max_iter: int = 1000):
        super().__init__(tol, max_iter)
        self.step = step

    def _default_step(self) -> StepRule:
        return Armijo()

    def _start(self, objective: Objective) -> None:
        """Reset per-run state (used by methods with memory, e.g. CG)."""

    @abstractmethod
    def _direction(self, objective: Objective, theta: np.ndarray, g: np.ndarray) -> np.ndarray:
        ...

    def _update(self, theta: np.ndarray, alpha: float, d: np.ndarray) -> np.ndarray:
        return theta + alpha * d

    def _converged(self, g: np.ndarray, theta_old: np.ndarray, theta_new: np.ndarray) -> bool:
        return np.linalg.norm(g) < self.tol

    def minimize(self, objective, theta0):
        step = self.step or self._default_step()
        self._start(objective)
        theta = np.array(theta0, dtype=float)
        hist = {"loss": [objective.value(theta)], "grad_norm": []}
        g = objective.gradient(theta)
        hist["grad_norm"].append(float(np.linalg.norm(g)))
        converged, k = np.linalg.norm(g) < self.tol, 0
        while not converged and k < self.max_iter:
            d = self._direction(objective, theta, g)
            new_theta = self._update(theta, step(objective, theta, d, g), d)
            g_new = objective.gradient(new_theta)
            converged = self._converged(g_new, theta, new_theta)
            theta, g, k = new_theta, g_new, k + 1
            hist["loss"].append(objective.value(theta))
            hist["grad_norm"].append(float(np.linalg.norm(g)))
        return OptimizeResult(theta, k, bool(converged), hist)


# ==========================================================================
# Concrete optimizers
# ==========================================================================
class GradientDescent(LineSearchOptimizer):
    """d = -grad f. Default step: fixed learning rate 0.1."""

    def _default_step(self):
        return FixedStep(0.1)

    def _direction(self, objective, theta, g):
        return -g


class ConjugateGradient(LineSearchOptimizer):
    """Fletcher-Reeves conjugate gradient.

    d_k = -g_k + beta_k d_{k-1},  beta_k = ||g_k||^2 / ||g_{k-1}||^2,
    restarted (beta = 0) whenever d is not a descent direction and, optionally,
    every ``restart`` iterations. With ``step=ExactQuadratic()`` on a quadratic
    this is exactly the linear CG method: at most ``n_params`` steps in exact
    arithmetic (a few more in floating point on ill-conditioned problems).
    """

    def __init__(self, step: StepRule | None = None, restart: int = 0,
                 tol: float = 1e-6, max_iter: int = 1000):
        super().__init__(step, tol, max_iter)
        self.restart = restart

    def _start(self, objective):
        self._d, self._g, self._k = None, None, 0
        self._every = self.restart or np.inf

    def _direction(self, objective, theta, g):
        d = -g
        if self._d is not None and self._k % self._every != 0:
            d = -g + float(np.vdot(g, g)) / float(np.vdot(self._g, self._g)) * self._d
            if float(np.vdot(d, g)) >= 0:          # lost descent: restart
                d = -g
        self._d, self._g, self._k = d, g, self._k + 1
        return d


class Newton(LineSearchOptimizer):
    """d solves  H d = -g. Default step: Armijo (damped Newton, globally convergent)."""

    def __init__(self, step: StepRule | None = None, tol: float = 1e-8, max_iter: int = 100):
        super().__init__(step, tol, max_iter)

    def _direction(self, objective, theta, g):
        H = objective.hessian(theta)
        try:
            return np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            return -pseudo_inverse(H) @ g


class ProjectedGradientDescent(GradientDescent):
    """Gradient step followed by a projection onto the feasible set.

    The gradient does not vanish at a constrained optimum, so convergence is
    tested on the size of the update instead.
    """

    def __init__(self, projection: Callable[[np.ndarray], np.ndarray],
                 step: StepRule | None = None, tol: float = 1e-8, max_iter: int = 1000):
        super().__init__(step, tol, max_iter)
        self.projection = projection

    def _update(self, theta, alpha, d):
        return self.projection(theta + alpha * d)

    def _converged(self, g, theta_old, theta_new):
        return np.linalg.norm(theta_new - theta_old) < self.tol


class SGD(Optimizer):
    """Mini-batch stochastic gradient descent with 1/(1 + decay*epoch) learning-rate decay.

    History is recorded once per epoch, on the full objective.
    """

    def __init__(self, lr: float = 0.01, batch_size: int = 32, epochs: int = 100,
                 decay: float = 0.1, seed: int = 0, tol: float = 1e-6):
        super().__init__(tol, epochs)
        self.lr, self.batch_size, self.epochs, self.decay, self.seed = lr, batch_size, epochs, decay, seed

    def minimize(self, objective, theta0):
        rng = np.random.default_rng(self.seed)
        theta = np.array(theta0, dtype=float)
        n = objective.n_samples
        hist = {"loss": [objective.value(theta)],
                "grad_norm": [float(np.linalg.norm(objective.gradient(theta)))]}
        for epoch in range(self.epochs):
            lr = self.lr / (1 + self.decay * epoch)
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = objective.subset(perm[start:start + self.batch_size])
                theta -= lr * batch.gradient(theta)
            hist["loss"].append(objective.value(theta))
            hist["grad_norm"].append(float(np.linalg.norm(objective.gradient(theta))))
        return OptimizeResult(theta, self.epochs, hist["grad_norm"][-1] < self.tol, hist)


class LeastSquaresQR(Optimizer):
    """Closed-form ridge least squares via our QR factorisation.

    min 1/(2n)||X t - y||^2 + lambda/2 ||M t||^2  is the ordinary least-squares
    problem on the augmented system

        [ X / sqrt(n)        ]  t  ~  [ y / sqrt(n) ]
        [ sqrt(lambda) M^1/2 ]        [      0      ]

    which is solved with A = QR, R t = Q^T b. Working on A (not on A^T A)
    keeps the condition number unsquared. Falls back to the pseudo-inverse
    when A is rank deficient.
    """

    def __init__(self):
        super().__init__(tol=0.0, max_iter=1)

    def minimize(self, objective, theta0):
        _require(objective, LeastSquares, "LeastSquaresQR")
        n, d = objective.X.shape
        penalty_rows = np.sqrt(objective.l2) * np.diag(np.sqrt(objective.penalty_mask.ravel()))
        A = np.vstack([objective.X / np.sqrt(n), penalty_rows])
        b = np.vstack([objective.y / np.sqrt(n), np.zeros((d, 1))])
        try:
            Q, R = qr_decomposition(A)
            theta = back_substitution(R, Q.T @ b)
        except np.linalg.LinAlgError:
            theta = pseudo_inverse(A) @ b
        g = objective.gradient(theta)
        hist = {"loss": [objective.value(theta0), objective.value(theta)],
                "grad_norm": [float(np.linalg.norm(objective.gradient(theta0))),
                              float(np.linalg.norm(g))]}
        return OptimizeResult(theta, 1, True, hist)


# ==========================================================================
# Equality-constrained quadratic programming
# ==========================================================================
def uzawa(Q: np.ndarray, b: np.ndarray, C: np.ndarray, d: np.ndarray,
          rho: float, mu0: np.ndarray | None = None, tol: float = 1e-8,
          max_iter: int = 1000) -> tuple[np.ndarray, np.ndarray, OptimizeResult]:
    """Uzawa's algorithm for  min 1/2 t^T Q t - b^T t  s.t.  C t = d.

    Alternates an exact primal minimisation of the Lagrangian with a gradient
    ascent step on the multipliers mu. Returns (theta, mu, result).
    """
    mu = np.zeros((C.shape[0], 1)) if mu0 is None else np.array(mu0, dtype=float)
    hist = {"loss": [], "grad_norm": []}
    for k in range(1, max_iter + 1):
        theta = np.linalg.solve(Q, b - C.T @ mu)
        residual = C @ theta - d
        hist["loss"].append(float(0.5 * np.vdot(theta, Q @ theta) - np.vdot(b, theta)))
        hist["grad_norm"].append(float(np.linalg.norm(residual)))
        if np.linalg.norm(residual) < tol:
            return theta, mu, OptimizeResult(theta, k, True, hist)
        mu = mu + rho * residual
    return theta, mu, OptimizeResult(theta, max_iter, False, hist)

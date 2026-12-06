"""
Benchmark of the optimizers, step-size rules and the SGD learning-rate schedule:

    python scripts/benchmark.py

Every method is asked the same question: how much work does it take to reduce the
suboptimality f(theta) - f* by a factor 10^8 (from theta = 0)? Work is measured in
iterations, oracle calls (gradients, line-search function evaluations, Hessians)
and wall-clock time.

1. Conditioning - synthetic least squares, Hessian condition number 10 ... 10^5.
2. Real problem - logistic regression on the breast-cancer training set.
3. SGD schedules - constant vs. 1/(1 + decay * epoch), several learning rates, 5 seeds.

Outputs: results/benchmark.csv, results/benchmark_sgd.csv and three figures.
Iteration and call counts are deterministic; times depend on the machine.
"""
from __future__ import annotations

import csv
import time
import warnings
from pathlib import Path

import numpy as np

from mlscratch import visualization as viz
from mlscratch.models import LogisticRegression
from mlscratch.objectives import LeastSquares, Objective
from mlscratch.optim import (SGD, Armijo, ConjugateGradient, ExactQuadratic, FixedStep, Goldstein,
                             GradientDescent, LeastSquaresQR, Newton, Optimizer, StepRule)
from mlscratch.preprocessing import StandardScaler, load_breast_cancer, train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = 1e-8               # reach f - f* <= TARGET * (f(theta_0) - f*)
CAP = 20_000                # iteration budget
TOL = 1e-12                 # gradient-norm stop; runs normally end on the target instead
REPEATS = 7                 # timing repeats on the real problem (best of 7 is reported)
KAPPAS = [1e1, 1e2, 1e3, 1e4, 1e5]
SGD_EPOCHS, SGD_SEEDS = 100, 5


# --------------------------------------------------------------------------
# Instrumentation: count oracle calls without touching the library
# --------------------------------------------------------------------------
class TargetReached(Exception):
    """Raised by the instrumented objective to stop a run as soon as the target is met."""


def counted(objective: Objective, threshold: float) -> Objective:
    """Same objective and same class (type checks such as ExactQuadratic's still pass),
    plus call counters. Line-search methods call ``gradient`` exactly once per iterate,
    so each gradient call closes an iteration: the counters, the clock and the loss are
    recorded there, and the run is stopped once  f(theta) <= threshold."""
    base = type(objective)

    class Counted(base):
        def value(self, theta):
            self.calls["value"] += 1
            return base.value(self, theta)

        def gradient(self, theta):
            g = base.gradient(self, theta)
            self.timeline.append((self.calls["line_search"], self.calls["hessian"],
                                  time.perf_counter() - self.t0))
            self.losses.append(base.value(self, theta))       # monitoring, not counted
            if self.losses[-1] <= threshold:
                raise TargetReached
            return g

        def hessian(self, theta):
            self.calls["hessian"] += 1
            return base.hessian(self, theta)

    obj = Counted.__new__(Counted)
    obj.__dict__.update(objective.__dict__)
    obj.calls = {"value": 0, "line_search": 0, "hessian": 0}
    obj.timeline, obj.losses = [], []
    obj.t0 = time.perf_counter()
    return obj


class CountedStep(StepRule):
    """Decorator: attributes the function evaluations made inside a step rule to the line search
    (the optimizer loop also evaluates f once per iterate, only to record the history)."""

    def __init__(self, inner: StepRule):
        self.inner = inner

    def __call__(self, objective, theta, d, g):
        before = objective.calls["value"]
        alpha = self.inner(objective, theta, d, g)
        objective.calls["line_search"] += objective.calls["value"] - before
        return alpha


def run(optimizer: Optimizer, objective: Objective, f_star: float) -> tuple[np.ndarray, np.ndarray]:
    """Runs until the target (or the cap). Returns (loss per iterate, timeline rows
    [line-search f evals, Hessian evals, seconds])."""
    theta0 = np.zeros((objective.n_params, 1))
    threshold = f_star + TARGET * (objective.value(theta0) - f_star)
    obj = counted(objective, threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            optimizer.minimize(obj, theta0)
        except TargetReached:
            pass
    return np.array(obj.losses), np.array(obj.timeline)


def summarize(problem: str, method: str, losses, timeline, f_star) -> dict:
    gap = losses - f_star
    reached = bool(gap[-1] <= TARGET * gap[0])
    k, (ls, hess, sec) = len(gap) - 1, timeline[-1]
    return {
        "problem": problem, "method": method, "reached_target": reached,
        "iterations": k, "gradient_evals": k + 1,
        "line_search_f_evals": int(ls), "hessian_evals": int(hess),
        "time_ms": round(1e3 * sec, 3), "final_gap": f"{max(gap[-1], 0.0):.3e}",
    }


# --------------------------------------------------------------------------
# Problems and methods
# --------------------------------------------------------------------------
def synthetic_least_squares(kappa: float, n: int = 1000, d: int = 100) -> LeastSquares:
    """X^T X / n has eigenvalues spread geometrically from 1 down to 1/kappa (so L = 1)."""
    rng = np.random.default_rng(SEED)
    U, _ = np.linalg.qr(rng.normal(size=(n, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    s = kappa ** (-np.linspace(0, 1, d) / 2)
    X = np.sqrt(n) * (U * s) @ V.T
    return LeastSquares(X, X @ rng.normal(size=d) + 0.5 * rng.normal(size=n))


def quadratic_methods(L: float) -> dict:
    return {
        "GD fixed step 1/L": lambda: GradientDescent(CountedStep(FixedStep(1 / L)), TOL, CAP),
        "GD + Armijo": lambda: GradientDescent(CountedStep(Armijo()), TOL, CAP),
        "GD + Goldstein": lambda: GradientDescent(CountedStep(Goldstein()), TOL, CAP),
        "Steepest descent (exact step)": lambda: GradientDescent(CountedStep(ExactQuadratic()), TOL, CAP),
        "Linear CG (exact step)": lambda: ConjugateGradient(CountedStep(ExactQuadratic()), tol=TOL, max_iter=CAP),
        "Nonlinear CG + Armijo": lambda: ConjugateGradient(CountedStep(Armijo()), tol=TOL, max_iter=CAP),
        "Newton": lambda: Newton(CountedStep(FixedStep(1.0)), TOL, CAP),
    }


def logistic_methods(L: float) -> dict:
    return {
        "GD fixed step 1/L": lambda: GradientDescent(CountedStep(FixedStep(1 / L)), TOL, CAP),
        "GD + Armijo": lambda: GradientDescent(CountedStep(Armijo()), TOL, CAP),
        "GD + Goldstein": lambda: GradientDescent(CountedStep(Goldstein()), TOL, CAP),
        "Nonlinear CG + Armijo": lambda: ConjugateGradient(CountedStep(Armijo()), tol=TOL, max_iter=CAP),
        "Newton + Armijo": lambda: Newton(CountedStep(Armijo()), TOL, CAP),
        "Newton pure (step 1)": lambda: Newton(CountedStep(FixedStep(1.0)), TOL, CAP),
    }


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
def conditioning_benchmark(rows: list) -> None:
    iters, evals = {}, {}
    for kappa in KAPPAS:
        objective = synthetic_least_squares(kappa)
        f_star = LeastSquaresQR().minimize(objective, np.zeros((objective.n_params, 1))).history["loss"][-1]
        for name, make in quadratic_methods(L=1.0).items():
            losses, timeline = run(make(), objective, f_star)
            row = summarize(f"least squares kappa=1e{int(np.log10(kappa))}", name, losses, timeline, f_star)
            rows.append(row)
            ok = row["reached_target"]
            iters.setdefault(name, []).append(row["iterations"] if ok else None)
            evals.setdefault(name, []).append(row["gradient_evals"] + row["line_search_f_evals"] if ok else None)
        print(f"  kappa = {kappa:8.0e}: " + ", ".join(f"{n.split(' (')[0]}={v[-1]}" for n, v in iters.items()))
    theory = np.array(KAPPAS) * np.log(1 / TARGET)
    viz.benchmark_conditioning(KAPPAS, iters, evals, CAP, theory, ROOT / "figures" / "benchmark_conditioning.png")


def logistic_problem():
    data = load_breast_cancer()
    X_tr, _, y_tr, _ = train_test_split(data.X, data.y, test_size=0.2, seed=SEED)
    objective = LogisticRegression(l2=0.01).objective(StandardScaler().fit_transform(X_tr), y_tr)
    # gradient Lipschitz constant: lambda_max(X^T X / n) / 4 + lambda
    L = np.linalg.eigvalsh(objective.X.T @ objective.X / objective.n_samples).max() / 4 + objective.l2
    return objective, L


def reference_minimum(objective: Objective) -> float:
    """f* for the logistic problem: damped Newton run to machine precision."""
    theta0 = np.zeros((objective.n_params, 1))
    return Newton(Armijo(), tol=1e-14, max_iter=200).minimize(objective, theta0).history["loss"][-1]


def logistic_benchmark(rows: list) -> None:
    objective, L = logistic_problem()
    f_star = reference_minimum(objective)
    methods = logistic_methods(L)
    # repeats interleaved across methods, so a slow spell on the machine hits all methods alike;
    # best of the repeats is kept, since noise only ever adds time
    repeats = {name: [] for name in methods}
    for _ in range(REPEATS):
        for name, make in methods.items():
            repeats[name].append(run(make(), objective, f_star))
    curves = {}
    for name, runs in repeats.items():
        losses, timeline = runs[0][0], runs[0][1].copy()
        timeline[:, 2] = np.min([t[:, 2] for _, t in runs], axis=0)
        row = summarize("logistic regression (breast cancer)", name, losses, timeline, f_star)
        rows.append(row)
        curves[name] = (losses - f_star, 1e3 * timeline[:, 2])
        print(f"  {name:26s} iterations={row['iterations']:>6}  "
              f"line-search f={row['line_search_f_evals']!s:>6}  time={row['time_ms']!s:>8} ms")
    viz.work_precision(curves, ROOT / "figures" / "benchmark_logistic.png")


def sgd_benchmark() -> list:
    objective, L = logistic_problem()
    f_star = reference_minimum(objective)
    theta0 = np.zeros((objective.n_params, 1))
    labels = {0.0: "constant", 0.1: "1/(1 + 0.1·epoch)  [default]", 1.0: "1/(1 + epoch)"}
    rows, curves = [], {}
    for lr in (0.1, 0.5, 2.0):
        for decay, label in labels.items():
            gaps = np.array([
                np.array(SGD(lr=lr, batch_size=32, epochs=SGD_EPOCHS, decay=decay, seed=s)
                         .minimize(objective, theta0).history["loss"]) - f_star
                for s in range(SGD_SEEDS)])
            final = gaps[:, -1]
            rows.append({"learning_rate": lr, "schedule": label.replace("  [default]", ""),
                         "decay": decay, "gap_epoch_10_mean": f"{gaps[:, 10].mean():.3e}",
                         "final_gap_mean": f"{final.mean():.3e}", "final_gap_std": f"{final.std():.3e}"})
            if lr == 0.5:
                curves[f"lr 0.5, {label}"] = gaps
            print(f"  lr={lr:<4} {label:30s} gap after {SGD_EPOCHS} epochs = {final.mean():.2e} ± {final.std():.1e}")
    gd = GradientDescent(FixedStep(1 / L), tol=0, max_iter=SGD_EPOCHS).minimize(objective, theta0)
    viz.sgd_schedules(curves, ("full-batch GD, step 1/L", np.array(gd.history["loss"]) - f_star),
                      ROOT / "figures" / "benchmark_sgd.png")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows: list[dict] = []
    print("1. conditioning (synthetic least squares, n=1000, d=100)")
    conditioning_benchmark(rows)
    print("2. logistic regression, breast cancer training set")
    logistic_benchmark(rows)
    write_csv(rows, ROOT / "results" / "benchmark.csv")
    print("3. SGD learning-rate schedules")
    write_csv(sgd_benchmark(), ROOT / "results" / "benchmark_sgd.csv")


if __name__ == "__main__":
    main()

"""
Reproduce every number and figure of the project:

    python scripts/train.py

1. Stratified 80/20 train/test split (seed 42).
2. Hyper-parameters (KNN k, ridge strengths) chosen by 5-fold CV on the
   training set only.
3. Every model in ``build_experiments`` is cross-validated on the training set,
   refitted on the whole training set and evaluated once on the test set.
4. Results go to ``results/``, figures to ``figures/``.

Each model is a ``Pipeline`` (scaler -> [PCA] -> estimator), so the loop below
treats a from-scratch Newton logistic regression and a scikit-learn SVM the
same way.
"""
from __future__ import annotations

import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mlscratch
from mlscratch import visualization as viz
from mlscratch.base import Predictor
from mlscratch.evaluation import cross_validate, evaluate
from mlscratch.models import (KNN, PCA, Chebyshev, Euclidean, LeastSquaresClassifier,
                              LogisticRegression, Manhattan, Minkowski, SklearnClassifier)
from mlscratch.optim import (SGD, Armijo, ConjugateGradient, ExactQuadratic, FixedStep,
                             Goldstein, GradientDescent, LeastSquaresQR, Newton)
from mlscratch.preprocessing import (Pipeline, StandardScaler, load_breast_cancer,
                                     train_test_split)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_FOLDS = 5
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
KNN_KS = list(range(1, 32, 2))
L2_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


@dataclass
class Experiment:
    family: str
    name: str
    model: Predictor
    convergence_panel: str | None = None     # which convergence plot it belongs to


def scaled(model: Predictor, *extra_steps) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), *extra_steps, ("model", model)])


# --------------------------------------------------------------------------
# Hyper-parameter selection (training set only)
# --------------------------------------------------------------------------
def select(make, grid, X, y):
    """CV accuracy for each value in ``grid``; best = highest mean (first on ties)."""
    scores = [cross_validate(scaled(make(v)), X, y, N_FOLDS, SEED)["accuracy"] for v in grid]
    mean = np.array([s.mean() for s in scores])
    std = np.array([s.std() for s in scores])
    return grid[int(np.argmax(mean))], mean, std


# --------------------------------------------------------------------------
# The experiment registry
# --------------------------------------------------------------------------
def build_experiments(k: int, l2_lsq: float, l2_log: float) -> list[Experiment]:
    LSQ = "Least squares"
    LOG = "Logistic regression"
    lsq = lambda opt: LeastSquaresClassifier(opt, l2=l2_lsq)          # noqa: E731
    log = lambda opt: LogisticRegression(opt, l2=l2_log)              # noqa: E731
    # fixed steps ~ 1/L with L the largest Hessian eigenvalue (13.2 for MSE, 3.3 for BCE)
    lsq_solvers = {
        "QR (closed form)": LeastSquaresQR(),
        "GD fixed step": GradientDescent(FixedStep(0.05), max_iter=5000),
        "GD + Armijo": GradientDescent(Armijo(), max_iter=5000),
        "GD + Goldstein": GradientDescent(Goldstein(), max_iter=5000),
        "Steepest descent (exact step)": GradientDescent(ExactQuadratic(), max_iter=5000),
        "Linear CG": ConjugateGradient(ExactQuadratic()),
        "Newton": Newton(FixedStep(1.0)),
        "SGD": SGD(lr=0.05, batch_size=32, epochs=200, seed=SEED),
    }
    log_solvers = {
        "GD fixed step": GradientDescent(FixedStep(0.25), max_iter=5000),
        "GD + Armijo": GradientDescent(Armijo(), max_iter=5000),
        "Nonlinear CG (Fletcher-Reeves)": ConjugateGradient(Armijo(), max_iter=5000),
        "Newton (damped)": Newton(Armijo()),
        "SGD": SGD(lr=0.5, batch_size=32, epochs=200, seed=SEED),
    }
    experiments = [Experiment(LSQ, f"LSQ: {n}", scaled(lsq(o)), LSQ) for n, o in lsq_solvers.items()]
    experiments += [Experiment(LOG, f"LogReg: {n}", scaled(log(o)), LOG) for n, o in log_solvers.items()]
    experiments.append(Experiment(LOG, "LogReg: PCA(10) + Newton",
                                  scaled(log(Newton(Armijo())), ("pca", PCA(10)))))
    distances = {"Euclidean": Euclidean(), "Manhattan": Manhattan(),
                 "Chebyshev": Chebyshev(), "Minkowski p=3": Minkowski(3.0)}
    experiments += [Experiment("KNN", f"KNN k={k}: {n}", scaled(KNN(k, d))) for n, d in distances.items()]
    experiments.append(Experiment("KNN", f"KNN k={k}: Euclidean (distance-weighted)",
                                  scaled(KNN(k, Euclidean(), weighted=True))))

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    experiments += [
        Experiment("scikit-learn baseline", "SVM (RBF kernel)", scaled(SklearnClassifier(SVC(C=1.0)))),
        Experiment("scikit-learn baseline", "Random forest",
                   scaled(SklearnClassifier(RandomForestClassifier(n_estimators=200, random_state=SEED)))),
    ]
    return experiments


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(data.X, data.y, test_size=0.2, seed=SEED)
    print(f"train {X_tr.shape}, test {X_te.shape}, malignant share {y_tr.mean():.3f} / {y_te.mean():.3f}")

    # -- exploratory figures ------------------------------------------------
    viz.class_distribution(data.y, data.target_names, FIGURES / "class_distribution.png")
    viz.correlation_matrix(data.X, data.feature_names, FIGURES / "correlation_matrix.png")
    pca = PCA(n_components=X_tr.shape[1]).fit(StandardScaler().fit_transform(X_tr))
    viz.pca_overview(pca.transform(StandardScaler().fit_transform(X_tr)), y_tr,
                     pca.explained_variance_ratio_, data.target_names, FIGURES / "pca.png")

    # -- hyper-parameters ------------------------------------------------------
    k, knn_mean, knn_std = select(lambda v: KNN(v), KNN_KS, X_tr, y_tr)
    l2_lsq, lsq_mean, lsq_std = select(lambda v: LeastSquaresClassifier(l2=v), L2_GRID, X_tr, y_tr)
    l2_log, log_mean, log_std = select(lambda v: LogisticRegression(l2=v), L2_GRID, X_tr, y_tr)
    print(f"selected: k={k}, ridge lambda (LSQ)={l2_lsq:g}, ridge lambda (LogReg)={l2_log:g}")
    viz.hyperparameter_search({
        "KNN (Euclidean): k": (KNN_KS, knn_mean, knn_std, k),
        "Least squares: ridge λ": (L2_GRID, lsq_mean, lsq_std, l2_lsq),
        "Logistic regression: ridge λ": (L2_GRID, log_mean, log_std, l2_log),
    }, FIGURES / "hyperparameter_search.png")

    # -- experiments -------------------------------------------------------------
    rows, panels = [], {}
    for exp in build_experiments(k, l2_lsq, l2_log):
        cv = cross_validate(exp.model, X_tr, y_tr, N_FOLDS, SEED)
        model = exp.model.clone().fit(X_tr, y_tr)
        test = evaluate(model, X_te, y_te)
        result = getattr(model.final_estimator, "result_", None)
        rows.append({
            "family": exp.family, "model": exp.name,
            "cv_accuracy": round(cv["accuracy"].mean(), 4), "cv_accuracy_std": round(cv["accuracy"].std(), 4),
            "cv_f1": round(cv["f1"].mean(), 4), "cv_roc_auc": round(cv["roc_auc"].mean(), 4),
            **{f"test_{m}": round(test[m], 4) for m in
               ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")},
            **{m: test[m] for m in ("tn", "fp", "fn", "tp")},
            "iterations": result.n_iter if result else "",
            "converged": result.converged if result else "",
            "final_loss": f"{result.history['loss'][-1]:.8f}" if result else "",
        })
        if exp.convergence_panel:
            panels.setdefault(exp.convergence_panel, {})[exp.name.split(": ", 1)[1]] = result.history["loss"]
        print(f"  {exp.name:45s} cv={cv['accuracy'].mean():.4f}+/-{cv['accuracy'].std():.4f}  "
              f"test={test['accuracy']:.4f}  auc={test['roc_auc']:.4f}")
    write_csv(rows, RESULTS / "metrics.csv")

    # -- summary figures -------------------------------------------------------
    f_star = {title: min(min(c) for c in curves.values()) for title, curves in panels.items()}
    viz.convergence(panels, f_star, FIGURES / "convergence.png")
    viz.model_comparison([r["model"] for r in rows],
                         np.array([r["cv_accuracy"] for r in rows]),
                         np.array([r["cv_accuracy_std"] for r in rows]),
                         np.array([r["test_accuracy"] for r in rows]), FIGURES / "model_comparison.png")
    # best model chosen on CV (accuracy, then AUC), never on the test set
    best = max(rows, key=lambda r: (r["cv_accuracy"], r["cv_roc_auc"]))
    cm = np.array([[best["tn"], best["fp"]], [best["fn"], best["tp"]]])
    viz.confusion(cm, data.target_names, f"Test set: {best['model']}", FIGURES / "confusion_matrix.png")

    import matplotlib
    import sklearn
    run_info = {
        "seed": SEED, "cv_folds": N_FOLDS, "n_train": len(y_tr), "n_test": len(y_te),
        "selected_hyperparameters": {"knn_k": k, "ridge_lambda_least_squares": l2_lsq,
                                     "ridge_lambda_logistic": l2_log},
        "best_model_by_cv": best["model"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "scikit-learn": sklearn.__version__,
                     "mlscratch": mlscratch.__version__},
    }
    (RESULTS / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"best by CV: {best['model']}  (test accuracy {best['test_accuracy']:.4f})")


if __name__ == "__main__":
    main()

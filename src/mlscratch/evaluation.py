"""
Classification metrics and cross-validation.
"""
from __future__ import annotations

import time

import numpy as np

from .base import Predictor
from .preprocessing import stratified_indices


# --------------------------------------------------------------------------
# Metrics (binary, positive class = 1)
# --------------------------------------------------------------------------
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """[[TN, FP], [FN, TP]]"""
    t, p = np.asarray(y_true).ravel().astype(int), np.asarray(y_pred).ravel().astype(int)
    cm = np.zeros((2, 2), dtype=int)
    np.add.at(cm, (t, p), 1)
    return cm


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve = P(score of a positive > score of a negative).

    Computed with the Mann-Whitney rank statistic (ties count 1/2).
    """
    y = np.asarray(y_true).ravel().astype(bool)
    s = np.asarray(scores, dtype=float).ravel()
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):                         # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return _ratio(ranks[y].sum() - n_pos * (n_pos + 1) / 2, n_pos * n_neg)


def classification_report(y_true, y_pred, scores=None) -> dict:
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    report = {
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "specificity": _ratio(tn, tn + fp),
        "f1": _ratio(2 * precision * recall, precision + recall),
        "roc_auc": roc_auc(y_true, scores) if scores is not None else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return report


# --------------------------------------------------------------------------
# Evaluating any estimator through its interface
# --------------------------------------------------------------------------
def continuous_scores(model: Predictor, X: np.ndarray) -> np.ndarray | None:
    """Probability or decision score of the positive class, whichever the model offers."""
    for method in ("predict_proba", "decision_function"):
        if hasattr(model, method):
            return getattr(model, method)(X)
    return None


def evaluate(model: Predictor, X: np.ndarray, y: np.ndarray) -> dict:
    return classification_report(y, model.predict(X), continuous_scores(model, X))


def cross_validate(model: Predictor, X: np.ndarray, y: np.ndarray,
                   n_folds: int = 5, seed: int = 0) -> dict[str, np.ndarray]:
    """Stratified k-fold CV. Each fold trains a fresh ``model.clone()``.

    Returns one array (length ``n_folds``) per metric.
    """
    folds = stratified_indices(np.asarray(y).ravel(), n_folds, seed)
    per_fold = []
    for k, val in enumerate(folds):
        train = np.concatenate([f for i, f in enumerate(folds) if i != k])
        fold_model = model.clone().fit(X[train], y[train])
        per_fold.append(evaluate(fold_model, X[val], y[val]))
    return {key: np.array([r[key] for r in per_fold]) for key in per_fold[0]}


def fit_timed(model: Predictor, X: np.ndarray, y: np.ndarray) -> float:
    """Fit ``model`` in place and return the wall-clock time in seconds."""
    start = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - start

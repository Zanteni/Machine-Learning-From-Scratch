"""
Figures for the README. Every function draws one figure and saves it to ``path``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Palette (categorical slots in fixed order, text inks, recessive grid)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42d2e"])
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}          # benign, malignant

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def class_distribution(y: np.ndarray, names: list[str], path) -> None:
    counts = np.bincount(y)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(names, counts, color=[CLASS_COLORS[i] for i in range(len(counts))], width=0.55)
    ax.bar_label(bars, labels=[f"{c} ({c / counts.sum():.0%})" for c in counts], padding=3, color=TEXT)
    ax.set_title("Class balance")
    ax.set_ylabel("Patients")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def correlation_matrix(X: np.ndarray, feature_names: list[str], path) -> None:
    C = np.corrcoef(X.T)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), feature_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(C)), feature_names, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Feature correlations (many pairs have |r| > 0.9)")
    _save(fig, path)


def pca_overview(Z: np.ndarray, y: np.ndarray, ratio: np.ndarray, names: list[str], path) -> None:
    """Left: data on the first two components. Right: explained variance."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    for c in (0, 1):
        m = y == c
        a.scatter(Z[m, 0], Z[m, 1], s=22, color=CLASS_COLORS[c], alpha=0.75,
                  edgecolors="white", linewidths=0.5, label=names[c])
    a.set_xlabel(f"PC1 ({ratio[0]:.0%} of variance)")
    a.set_ylabel(f"PC2 ({ratio[1]:.0%} of variance)")
    a.set_title("Training set, first two components")
    a.legend()
    k = np.arange(1, len(ratio) + 1)
    b.bar(k, ratio, color=SERIES[0], width=0.7, label="per component")
    b.plot(k, np.cumsum(ratio), color=SERIES[1], marker="o", ms=4, label="cumulative")
    b.axhline(0.95, color=TEXT_2, lw=1, ls="--")
    b.text(len(k), 0.93, "95%", ha="right", va="top", color=TEXT_2, fontsize=9)
    b.set_ylim(0, 1.02)
    b.set_xlabel("Number of components")
    b.set_ylabel("Explained variance ratio")
    b.set_title("Explained variance")
    b.legend(loc="center right")
    _save(fig, path)


def convergence(panels: dict[str, dict[str, list[float]]], f_star: dict[str, float], path) -> None:
    """One panel per objective: suboptimality f(theta_k) - f* (log scale) per optimizer."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.3))
    for ax, (title, curves) in zip(np.atleast_1d(axes), panels.items()):
        n_short = 0          # one-step solvers share their points: draw them as nested rings
        for i, (name, losses) in enumerate(curves.items()):
            gap = np.maximum(np.asarray(losses) - f_star[title], 1e-16)
            color = SERIES[i % len(SERIES)]
            marker = {}
            if len(gap) <= 3:
                marker = dict(marker="o", ms=12 - 5 * n_short, mew=2,
                              mfc="none" if n_short == 0 else color)
                n_short += 1
            ax.semilogy(gap, color=color, label=name, **marker)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("Iteration (epoch for SGD)")
        ax.set_ylabel("f(θ) − f*")
        ax.set_title(title)
        ax.legend(fontsize=8)
    _save(fig, path)


def model_comparison(names: list[str], cv_mean: np.ndarray, cv_std: np.ndarray,
                     test: np.ndarray, path) -> None:
    """Dot plot: CV mean with +/- 1 std whisker, and the held-out test accuracy."""
    order = np.argsort(cv_mean, kind="stable")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.4))
    y = np.arange(len(names))
    ax.errorbar(cv_mean[order], y, xerr=cv_std[order], fmt="o", color=SERIES[0], ms=7,
                ecolor=SERIES[0], elinewidth=1.5, capsize=0, label="5-fold CV (mean ± std)")
    ax.scatter(test[order], y, marker="D", s=30, color=SERIES[1], zorder=3, label="Held-out test")
    ax.set_yticks(y, [names[i] for i in order], fontsize=8)
    ax.set_xlabel("Accuracy")
    ax.grid(axis="y", visible=False)
    ax.set_title("All models: cross-validation vs. test accuracy", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    _save(fig, path)


def confusion(cm: np.ndarray, names: list[str], title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap=SEQUENTIAL)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if v > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    ax.set_title(title, fontsize=11)
    _save(fig, path)


def hyperparameter_search(curves: dict[str, tuple[list, np.ndarray, np.ndarray, object]], path) -> None:
    """One panel per hyper-parameter: CV accuracy (mean ± std) and the chosen value."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.6))
    for ax, (title, (values, mean, std, best)) in zip(np.atleast_1d(axes), curves.items()):
        x = np.arange(len(values))
        ax.fill_between(x, mean - std, mean + std, color=SERIES[0], alpha=0.15, lw=0)
        ax.plot(x, mean, color=SERIES[0], marker="o", ms=4)
        b = values.index(best)
        ax.scatter([b], [mean[b]], s=90, facecolors="none", edgecolors=SERIES[1], lw=2, zorder=3)
        step = max(1, len(values) // 8)
        ax.set_xticks(x[::step], [f"{v:g}" for v in values[::step]])
        ax.set_ylabel("CV accuracy")
        ax.set_title(f"{title} (chosen: {best:g})", fontsize=11)
    _save(fig, path)


# --------------------------------------------------------------------------
# Optimizer benchmark (scripts/benchmark.py)
# --------------------------------------------------------------------------
def benchmark_conditioning(kappas: list[float], iters: dict[str, list], evals: dict[str, list],
                           cap: int, theory: np.ndarray, path) -> None:
    """Iterations (left) and oracle calls (right) needed to reach the target vs. condition number.

    ``None`` = target not reached within ``cap`` iterations: drawn as a cross on the cap line
    (left, spread horizontally so overlapping methods stay visible) and omitted on the right.
    """
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    n_miss = {}
    for i, name in enumerate(iters):
        color = SERIES[i % len(SERIES)]
        for ax, values in ((a, iters[name]), (b, evals[name])):
            ok = [(k, v) for k, v in zip(kappas, values) if v is not None]
            if ok:
                ax.loglog(*zip(*ok), color=color, marker="o", ms=5, label=name if ax is a else None)
        for k, v in zip(kappas, iters[name]):
            if v is None:
                j = n_miss[k] = n_miss.get(k, -1) + 1
                a.scatter([k * 1.25 ** j], [cap], marker="x", s=55, lw=2, color=color, zorder=3)
    a.loglog(kappas, theory, color=TEXT_2, ls="--", lw=1, label="worst-case bound, GD 1/L: κ·ln(10⁸)")
    a.axhline(cap, color=TEXT_2, lw=0.8, ls=":")
    a.text(kappas[0], cap * 1.25, f"cap {cap:,} iterations (× = target not reached)", color=TEXT_2, fontsize=8)
    for ax in (a, b):
        ax.set_xlabel("Condition number κ of the Hessian")
    a.set_ylabel("Iterations")
    b.set_ylabel("Gradient + line-search function evaluations")
    a.set_title("Least squares: work to reduce f − f* by 10⁸")
    b.set_title("Same work, in oracle calls")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9)
    _save(fig, path)


def work_precision(curves: dict[str, tuple[np.ndarray, np.ndarray]], path) -> None:
    """Suboptimality against iterations (left) and wall-clock time (right)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, (name, (gap, ms)) in enumerate(curves.items()):
        color = SERIES[i % len(SERIES)]
        gap = np.maximum(gap, 1e-16)
        a.semilogy(np.arange(len(gap)), gap, color=color, label=name)
        b.loglog(np.maximum(ms, 1e-3), gap, color=color, label=name)
    a.set_xscale("symlog", linthresh=10)
    a.set_xlabel("Iteration")
    b.set_xlabel("Wall-clock time (ms, best of 7 runs)")
    for ax in (a, b):
        ax.set_ylabel("f(θ) − f*")
    a.set_title("Logistic regression: progress per iteration")
    b.set_title("Progress per unit of time")
    a.legend(fontsize=8)
    _save(fig, path)


def sgd_schedules(curves: dict[str, np.ndarray], reference: tuple[str, np.ndarray], path) -> None:
    """SGD suboptimality per epoch: mean over seeds (line) and min-max band."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    epochs = None
    for i, (name, gaps) in enumerate(curves.items()):
        gaps = np.maximum(gaps, 1e-16)
        epochs = np.arange(gaps.shape[1])
        ax.fill_between(epochs, gaps.min(0), gaps.max(0), color=SERIES[i], alpha=0.15, lw=0)
        ax.semilogy(epochs, gaps.mean(0), color=SERIES[i], label=name)
    ref_name, ref = reference
    ax.semilogy(np.arange(len(ref)), np.maximum(ref, 1e-16), color=TEXT_2, ls="--", lw=1.5, label=ref_name)
    ax.set_xlabel("Epoch (one pass over the training set = one full gradient)")
    ax.set_ylabel("f(θ) − f*")
    ax.set_title("SGD learning-rate schedules (logistic regression, 5 seeds)")
    ax.legend(fontsize=8)
    _save(fig, path)

"""Checks every from-scratch component against NumPy / scikit-learn.  Run: pytest -q"""
import numpy as np
import pytest

from mlscratch import linalg
from mlscratch.evaluation import classification_report, cross_validate, roc_auc
from mlscratch.models import (KNN, PCA, Chebyshev, Euclidean, LeastSquaresClassifier,
                              LinearRegression, LogisticRegression, Manhattan, Minkowski)
from mlscratch.objectives import LeastSquares, Logistic
from mlscratch.optim import (SGD, Armijo, ConjugateGradient, ExactQuadratic, FixedStep,
                             Goldstein, GradientDescent, Newton, ProjectedGradientDescent, uzawa)
from mlscratch.preprocessing import (Pipeline, StandardScaler, load_breast_cancer,
                                     train_test_split)

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def regression():
    X = rng.normal(size=(80, 5))
    y = X @ rng.normal(size=5) + 0.1 * rng.normal(size=80)
    return X, y


@pytest.fixture(scope="module")
def classification():
    X = rng.normal(size=(150, 4))
    y = (X @ np.array([1.5, -2.0, 0.5, 0.0]) + 0.5 * rng.normal(size=150) > 0).astype(int)
    return X, y


# ---------------------------------------------------------------- linalg
def test_qr_and_back_substitution():
    A = rng.normal(size=(9, 4))
    Q, R = linalg.qr_decomposition(A)
    assert np.allclose(Q.T @ Q, np.eye(4)) and np.allclose(Q @ R, A) and np.allclose(R, np.triu(R))
    b = rng.normal(size=(4, 1))
    assert np.allclose(linalg.back_substitution(R, b), np.linalg.solve(R, b))


def test_gram_schmidt_handles_rank_deficiency():
    A = rng.normal(size=(6, 3))
    A[:, 2] = A[:, 0] + A[:, 1]
    for gs in (linalg.classical_gram_schmidt, linalg.modified_gram_schmidt):
        Q = gs(A)
        assert np.allclose(Q.T @ Q, np.eye(3))


def test_svd_and_pseudo_inverse():
    X = rng.normal(size=(10, 4)) @ rng.normal(size=(4, 6))           # rank 4
    U, s, Vt, rank = linalg.svd(X)
    assert rank == 4
    assert np.allclose(s, np.linalg.svd(X, compute_uv=False)[:4])
    assert np.allclose((U * s) @ Vt, X)
    assert np.allclose(linalg.pseudo_inverse(X), np.linalg.pinv(X))
    full = linalg.svd(X, full_matrices=True)
    assert np.allclose(full.U.T @ full.U, np.eye(10))
    assert linalg.eckart_young_error(X, 2) == pytest.approx(np.sqrt(np.sum(s[2:] ** 2)))


# ---------------------------------------------------------------- objectives
@pytest.mark.parametrize("Obj", [LeastSquares, Logistic])
def test_gradient_and_hessian_match_finite_differences(Obj, classification):
    X, y = classification
    obj = Obj(X, y, l2=0.1, penalty_mask=np.array([0, 1, 1, 1]))
    theta, eps = rng.normal(size=(4, 1)), 1e-6
    E = np.eye(4) * eps
    num_grad = np.array([[(obj.value(theta + e[:, None]) - obj.value(theta - e[:, None])) / (2 * eps)]
                         for e in E])
    num_hess = np.hstack([(obj.gradient(theta + e[:, None]) - obj.gradient(theta - e[:, None])) / (2 * eps)
                          for e in E])
    assert np.allclose(obj.gradient(theta), num_grad, atol=1e-6)
    assert np.allclose(obj.hessian(theta), num_hess, atol=1e-5)


# ---------------------------------------------------------------- optimizers
@pytest.mark.parametrize("optimizer", [
    GradientDescent(FixedStep(0.1), max_iter=5000),
    GradientDescent(Armijo(), max_iter=5000),
    GradientDescent(Goldstein(), max_iter=5000),
    GradientDescent(ExactQuadratic(), max_iter=5000),
    ConjugateGradient(ExactQuadratic()),
    ConjugateGradient(Armijo()),
    Newton(FixedStep(1.0)),
])
def test_every_optimizer_reaches_the_ridge_solution(optimizer, regression):
    X, y = regression
    exact = LinearRegression(l2=0.1).fit(X, y)                      # closed-form QR
    model = LinearRegression(optimizer, l2=0.1).fit(X, y)
    assert model.result_.converged
    assert np.allclose(model.theta_, exact.theta_, atol=1e-5)


def test_ridge_qr_matches_sklearn(regression):
    from sklearn.linear_model import Ridge
    X, y = regression
    ours = LinearRegression(l2=0.5).fit(X, y)
    ref = Ridge(alpha=0.5 * len(y)).fit(X, y)                       # sklearn uses sum, we use mean
    assert np.allclose(ours.theta_.ravel(), np.r_[ref.intercept_, ref.coef_])


def test_linear_cg_converges_in_at_most_n_steps(regression):
    X, y = regression
    model = LinearRegression(ConjugateGradient(ExactQuadratic(), tol=1e-10)).fit(X, y)
    assert model.result_.n_iter <= X.shape[1] + 1


def test_logistic_matches_sklearn(classification):
    from sklearn.linear_model import LogisticRegression as SkLR
    X, y = classification
    lam = 0.05
    ours = LogisticRegression(l2=lam).fit(X, y)
    ref = SkLR(C=1 / (lam * len(y)), tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(ours.theta_.ravel(), np.r_[ref.intercept_, ref.coef_.ravel()], atol=1e-4)
    for opt in (GradientDescent(Armijo(), max_iter=5000), ConjugateGradient(Armijo())):
        assert np.allclose(LogisticRegression(opt, l2=lam).fit(X, y).theta_, ours.theta_, atol=1e-4)


def test_sgd_gets_close(classification):
    X, y = classification
    exact = LogisticRegression(l2=0.05).fit(X, y)
    sgd = LogisticRegression(SGD(lr=0.5, epochs=300, seed=1), l2=0.05).fit(X, y)
    assert sgd.history_["loss"][-1] - exact.history_["loss"][-1] < 1e-3


def test_constrained_methods():
    # f(t) = 1/2 t^T Q t - b^T t, written as least squares 1/(2n)||A t - y||^2 with n = 2:
    # A = sqrt(2) L^T, y = sqrt(2) L^-1 b, where Q = L L^T. Unconstrained optimum (2, -2).
    Q, b = np.diag([2.0, 4.0]), np.array([[4.0], [-8.0]])
    L = np.linalg.cholesky(Q)
    f = LeastSquares(np.sqrt(2) * L.T, np.sqrt(2) * np.linalg.solve(L, b).ravel())
    box = ProjectedGradientDescent(lambda t: np.clip(t, -1, 1), FixedStep(0.2))
    assert np.allclose(box.minimize(f, np.zeros((2, 1))).theta.ravel(), [1.0, -1.0])
    C, d = np.array([[1.0, 1.0]]), np.array([[1.0]])                   # t1 + t2 = 1
    theta, mu, res = uzawa(Q, b, C, d, rho=1.0)
    assert res.converged and np.allclose(C @ theta, d, atol=1e-6)


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("dist, sk_metric, kw", [
    (Euclidean(), "euclidean", {}), (Manhattan(), "manhattan", {}),
    (Chebyshev(), "chebyshev", {}), (Minkowski(3.0), "minkowski", {"p": 3}),
])
@pytest.mark.parametrize("weighted", [False, True])
def test_knn_matches_sklearn(dist, sk_metric, kw, weighted, classification):
    from sklearn.neighbors import KNeighborsClassifier
    X, y = classification
    ours = KNN(5, dist, weighted).fit(X[:100], y[:100]).predict(X[100:])
    ref = KNeighborsClassifier(5, metric=sk_metric, weights="distance" if weighted else "uniform",
                               algorithm="brute", **kw).fit(X[:100], y[:100]).predict(X[100:])
    assert np.array_equal(ours, ref)


def test_pca_matches_sklearn(classification):
    from sklearn.decomposition import PCA as SkPCA
    X, _ = classification
    ours, ref = PCA(3).fit(X), SkPCA(3).fit(X)
    assert np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_)
    assert np.allclose(np.abs(ours.transform(X)), np.abs(ref.transform(X)))
    full = PCA(4).fit(X)
    assert np.allclose(full.inverse_transform(full.transform(X)), X)


# ---------------------------------------------------------------- data & evaluation
def test_metrics_match_sklearn(classification):
    from sklearn import metrics as m
    X, y = classification
    model = LogisticRegression().fit(X, y)
    pred, score = model.predict(X), model.predict_proba(X)
    r = classification_report(y, pred, score)
    assert r["accuracy"] == pytest.approx(m.accuracy_score(y, pred))
    assert r["precision"] == pytest.approx(m.precision_score(y, pred))
    assert r["recall"] == pytest.approx(m.recall_score(y, pred))
    assert r["f1"] == pytest.approx(m.f1_score(y, pred))
    assert r["roc_auc"] == pytest.approx(m.roc_auc_score(y, score))
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5           # ties


def test_dataset_and_stratified_split():
    data = load_breast_cancer()
    assert data.X.shape == (569, 30) and data.y.sum() == 212
    X_tr, X_te, y_tr, y_te = train_test_split(data.X, data.y, 0.2, seed=42)
    assert len(y_te) == round(0.2 * 357) + round(0.2 * 212) and abs(y_tr.mean() - y_te.mean()) < 0.01
    again = train_test_split(data.X, data.y, 0.2, seed=42)
    assert np.array_equal(again[3], y_te)


def test_pipeline_and_cross_validation_are_deterministic(classification):
    X, y = classification
    pipe = Pipeline([("scale", StandardScaler()), ("model", LeastSquaresClassifier())])
    a = cross_validate(pipe, X, y, n_folds=5, seed=3)
    b = cross_validate(pipe, X, y, n_folds=5, seed=3)
    assert np.array_equal(a["accuracy"], b["accuracy"])
    assert hasattr(pipe, "decision_function") and not hasattr(pipe, "predict_proba")

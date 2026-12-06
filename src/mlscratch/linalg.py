"""
Linear algebra from scratch: Gram-Schmidt, QR, back-substitution, SVD and the
Moore-Penrose pseudo-inverse. Only ``np.linalg.eigh`` (symmetric eigenproblem)
and basic array operations are borrowed from NumPy.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


# --------------------------------------------------------------------------
# Gram-Schmidt
# --------------------------------------------------------------------------
def _complete_direction(Q: np.ndarray, j: int, tol: float) -> np.ndarray:
    """Unit vector orthogonal to Q[:, :j], taken from the canonical basis.

    Used when the j-th column is linearly dependent on the previous ones
    (rank deficiency): the factorisation still returns an orthonormal Q.
    """
    m = Q.shape[0]
    for k in range(m):
        e = np.zeros(m)
        e[k] = 1.0
        e -= Q[:, :j] @ (Q[:, :j].T @ e)
        norm = np.linalg.norm(e)
        if norm > tol:
            return e / norm
    raise ValueError("Cannot complete the basis: more columns than rows.")


def classical_gram_schmidt(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Orthonormalise the columns of A (m >= n), projecting on all previous q's at once."""
    A = np.asarray(A, dtype=float)
    Q = np.zeros_like(A)
    for j in range(A.shape[1]):
        v = A[:, j] - Q[:, :j] @ (Q[:, :j].T @ A[:, j])
        norm = np.linalg.norm(v)
        Q[:, j] = v / norm if norm > tol else _complete_direction(Q, j, tol)
    return Q


def modified_gram_schmidt(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Numerically stabler variant: each new q is removed from the remaining columns immediately."""
    V = np.array(A, dtype=float)
    Q = np.zeros_like(V)
    for i in range(V.shape[1]):
        norm = np.linalg.norm(V[:, i])
        Q[:, i] = V[:, i] / norm if norm > tol else _complete_direction(Q, i, tol)
        V[:, i + 1:] -= np.outer(Q[:, i], Q[:, i] @ V[:, i + 1:])
    return Q


# --------------------------------------------------------------------------
# QR and triangular solve
# --------------------------------------------------------------------------
def qr_decomposition(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thin QR factorisation A = Q R via modified Gram-Schmidt."""
    A = np.asarray(A, dtype=float)
    Q = modified_gram_schmidt(A)
    return Q, np.triu(Q.T @ A)


def back_substitution(R: np.ndarray, c: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Solve the upper-triangular system R x = c.

    Raises ``np.linalg.LinAlgError`` if a diagonal entry is (relatively) zero,
    i.e. if the system is singular.
    """
    R = np.asarray(R, dtype=float)
    c = np.asarray(c, dtype=float).reshape(R.shape[0], -1)
    diag = np.diag(R)
    if np.any(np.abs(diag) <= tol * np.max(np.abs(diag))):
        raise np.linalg.LinAlgError("R is singular (zero on the diagonal).")
    x = np.zeros_like(c)
    for i in range(R.shape[0] - 1, -1, -1):
        x[i] = (c[i] - R[i, i + 1:] @ x[i + 1:]) / diag[i]
    return x


# --------------------------------------------------------------------------
# SVD
# --------------------------------------------------------------------------
class SVD(NamedTuple):
    U: np.ndarray        # (m, r)  or (m, m) when full_matrices=True
    s: np.ndarray        # (r,)    singular values, descending
    Vt: np.ndarray       # (r, n)  or (n, n) when full_matrices=True
    rank: int


def svd(X: np.ndarray, full_matrices: bool = False, tol: float = 1e-12) -> SVD:
    """Singular value decomposition from the eigen-decomposition of X^T X.

    1. X^T X = V diag(sigma^2) V^T           (symmetric eigenproblem)
    2. keep the r eigenvalues > tol * max     (numerical rank)
    3. U_r = X V_r / sigma                    (left singular vectors)
    4. optionally complete U and V to orthonormal bases with Gram-Schmidt

    Forming X^T X squares the condition number, so very small singular values
    lose precision. This is fine for teaching and for the well-scaled data
    used here; LAPACK uses bidiagonalisation instead.
    """
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    eigvals, V = np.linalg.eigh(X.T @ X)
    order = np.argsort(eigvals)[::-1]
    eigvals, V = eigvals[order], V[:, order]

    rank = int(np.sum(eigvals > tol * max(eigvals[0], 0.0))) if n else 0
    s = np.sqrt(eigvals[:rank])
    U = X @ V[:, :rank] / s
    Vt = V[:, :rank].T

    if full_matrices:
        U = np.hstack([U, np.zeros((m, m - rank))])
        for j in range(rank, m):
            U[:, j] = _complete_direction(U, j, 1e-10)
        Vt = V.T
    return SVD(U, s, Vt, rank)


def truncated_svd(X: np.ndarray, k: int) -> SVD:
    """Best rank-k approximation factors (Eckart-Young)."""
    U, s, Vt, rank = svd(X)
    k = min(k, rank)
    return SVD(U[:, :k], s[:k], Vt[:k], k)


def eckart_young_error(X: np.ndarray, k: int) -> float:
    """Frobenius error ||X - X_k||_F of the rank-k truncation."""
    U, s, Vt, _ = truncated_svd(X, k)
    return float(np.linalg.norm(X - (U * s) @ Vt, "fro"))


def pseudo_inverse(X: np.ndarray) -> np.ndarray:
    """Moore-Penrose pseudo-inverse  X^+ = V diag(1/sigma) U^T  (rank-deficient safe)."""
    U, s, Vt, _ = svd(X)
    return (Vt.T / s) @ U.T

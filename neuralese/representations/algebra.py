"""Deterministic vector and matrix operations for latent-state algebra.

All operations reject non-finite values by default, refuse silent dtype
changes, and never mutate caller-owned arrays.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .types import Matrix, Vector
from .validation import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    RepresentationError,
    assert_matrix,
    assert_vector,
    check_compatible_vectors,
    check_matmul_compatible,
    is_zero_vector,
)


def _vec(x: Union[Vector, np.ndarray], *, name: str = "vector") -> np.ndarray:
    if isinstance(x, Vector):
        arr = x.numpy(copy=True)
    else:
        arr = np.array(x, copy=True)
    assert_vector(arr, name=name)
    return arr


def _mat(x: Union[Matrix, np.ndarray], *, name: str = "matrix") -> np.ndarray:
    if isinstance(x, Matrix):
        arr = x.numpy(copy=True)
    else:
        arr = np.array(x, copy=True)
    assert_matrix(arr, name=name)
    return arr


def add(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
) -> np.ndarray:
    va = _vec(a, name="a")
    vb = _vec(b, name="b")
    check_compatible_vectors(va, vb).raise_if_failed()
    return va + vb


def subtract(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
) -> np.ndarray:
    va = _vec(a, name="a")
    vb = _vec(b, name="b")
    check_compatible_vectors(va, vb).raise_if_failed()
    return va - vb


def scale(
    v: Union[Vector, np.ndarray],
    scalar: float,
) -> np.ndarray:
    arr = _vec(v, name="v")
    if not np.isfinite(scalar):
        raise RepresentationError(f"scalar must be finite, got {scalar}")
    return arr * scalar


def dot(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
) -> float:
    va = _vec(a, name="a")
    vb = _vec(b, name="b")
    check_compatible_vectors(va, vb).raise_if_failed()
    return float(np.dot(va, vb))


def cosine_similarity(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
    *,
    zero_policy: str = "nan",
) -> float:
    """Cosine similarity. zero_policy: 'nan' | 'zero' | 'error' for zero-norm cases."""
    va = _vec(a, name="a")
    vb = _vec(b, name="b")
    check_compatible_vectors(va, vb).raise_if_failed()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= DEFAULT_ATOL or nb <= DEFAULT_ATOL:
        if zero_policy == "nan":
            return float("nan")
        if zero_policy == "zero":
            return 0.0
        raise RepresentationError("cosine_similarity undefined for zero vector")
    return float(np.dot(va, vb) / (na * nb))


def normalize(
    v: Union[Vector, np.ndarray],
    *,
    ord: Union[int, float] = 2,
    zero_policy: str = "error",
) -> np.ndarray:
    """L-ord normalize. zero_policy: 'error' | 'zeros' | 'unchanged'."""
    arr = _vec(v, name="v")
    n = float(np.linalg.norm(arr, ord=ord))
    if n <= DEFAULT_ATOL:
        if zero_policy == "error":
            raise RepresentationError("cannot normalize near-zero vector")
        if zero_policy == "zeros":
            return np.zeros_like(arr)
        if zero_policy == "unchanged":
            return arr.copy()
        raise RepresentationError(f"unknown zero_policy: {zero_policy}")
    return arr / n


def interpolate(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
    t: float,
) -> np.ndarray:
    """Linear interpolation: (1-t)*a + t*b. t may be outside [0,1]."""
    va = _vec(a, name="a")
    vb = _vec(b, name="b")
    check_compatible_vectors(va, vb).raise_if_failed()
    if not np.isfinite(t):
        raise RepresentationError(f"t must be finite, got {t}")
    return (1.0 - t) * va + t * vb


def project(
    v: Union[Vector, np.ndarray],
    direction: Union[Vector, np.ndarray],
    *,
    zero_policy: str = "error",
) -> np.ndarray:
    """Orthogonal projection of v onto direction."""
    vv = _vec(v, name="v")
    d = _vec(direction, name="direction")
    check_compatible_vectors(vv, d).raise_if_failed()
    dd = float(np.dot(d, d))
    if dd <= DEFAULT_ATOL:
        if zero_policy == "error":
            raise RepresentationError("cannot project onto near-zero direction")
        if zero_policy == "zeros":
            return np.zeros_like(vv)
        raise RepresentationError(f"unknown zero_policy: {zero_policy}")
    return (float(np.dot(vv, d)) / dd) * d


def remove_projection(
    v: Union[Vector, np.ndarray],
    direction: Union[Vector, np.ndarray],
    *,
    zero_policy: str = "error",
) -> np.ndarray:
    """Remove component of v along direction (orthogonal complement)."""
    vv = _vec(v, name="v")
    proj = project(vv, direction, zero_policy=zero_policy)
    return vv - proj


def transpose(m: Union[Matrix, np.ndarray]) -> np.ndarray:
    arr = _mat(m, name="m")
    return arr.T.copy()


def matmul(
    a: Union[Matrix, np.ndarray],
    b: Union[Matrix, np.ndarray],
) -> np.ndarray:
    A = _mat(a, name="A")
    B = _mat(b, name="B")
    check_matmul_compatible(A, B).raise_if_failed()
    return A @ B


def gram_matrix(m: Union[Matrix, np.ndarray], *, rowvar: bool = True) -> np.ndarray:
    """Gram matrix. If rowvar, rows are observations \u2192 X @ X.T; else X.T @ X."""
    X = _mat(m, name="m")
    if rowvar:
        return X @ X.T
    return X.T @ X


def covariance(
    m: Union[Matrix, np.ndarray],
    *,
    rowvar: bool = True,
    bias: bool = False,
) -> np.ndarray:
    """Sample (or population if bias) covariance matrix.

    Degenerate sample counts:
    - 0 observations: raises RepresentationError
    - 1 observation with bias=False (sample cov): returns zeros of the right shape
      (undefined sample covariance; explicit zero rather than NaN)
    - otherwise: np.cov semantics
    """
    X = _mat(m, name="m")
    n_obs = X.shape[0] if rowvar else X.shape[1]
    n_feat = X.shape[1] if rowvar else X.shape[0]
    if n_obs == 0:
        raise RepresentationError("covariance requires at least one observation")
    if n_obs == 1 and not bias:
        return np.zeros((n_feat, n_feat), dtype=X.dtype)
    return np.cov(X, rowvar=rowvar, bias=bias)


def is_orthogonal(
    a: Union[Vector, np.ndarray],
    b: Union[Vector, np.ndarray],
    *,
    atol: float = DEFAULT_ATOL,
) -> bool:
    return abs(dot(a, b)) <= atol


def reconstruction_error(
    original: np.ndarray,
    reconstructed: np.ndarray,
    *,
    relative: bool = True,
) -> float:
    """Frobenius (or vector) L2 error; relative divides by ||original||."""
    o = np.asarray(original, dtype=np.float64)
    r = np.asarray(reconstructed, dtype=np.float64)
    if o.shape != r.shape:
        raise RepresentationError(
            f"reconstruction shape mismatch: {o.shape} vs {r.shape}"
        )
    err = float(np.linalg.norm(o - r))
    if relative:
        denom = float(np.linalg.norm(o))
        if denom <= DEFAULT_ATOL:
            return 0.0 if err <= DEFAULT_ATOL else float("inf")
        return err / denom
    return err

"""SVD, PCA, projection, rank estimation, and low-rank reconstruction.

Failures are reported explicitly; successful decomposition is never claimed
when validation or numerical checks fail.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from .algebra import reconstruction_error
from .types import DecompositionResult, Matrix
from .validation import (
    DEFAULT_ATOL,
    DEFAULT_RANK_TOL_REL,
    DEFAULT_RTOL,
    RepresentationError,
    assert_matrix,
    check_finite,
)


def _mat(x: Union[Matrix, np.ndarray], *, name: str = "matrix") -> np.ndarray:
    if isinstance(x, Matrix):
        arr = x.numpy(copy=True)
    else:
        arr = np.array(x, copy=True)
    assert_matrix(arr, name=name)
    return arr


def estimate_rank(
    singular_values: np.ndarray,
    *,
    tol: Optional[float] = None,
    relative: bool = True,
) -> int:
    """Numerical rank from singular values.

    Rejects NaN, infinity, and negative tolerances.
    """
    from .validation import check_tolerance

    s = np.asarray(singular_values, dtype=np.float64).ravel()
    if s.size == 0:
        return 0
    if not np.all(np.isfinite(s)):
        raise RepresentationError("singular values must be finite")
    s = np.abs(s)
    if tol is None:
        tol = DEFAULT_RANK_TOL_REL * (float(s.max()) if s.max() > 0 else 1.0)
    else:
        check_tolerance(float(tol), name="tol", allow_zero=True).raise_if_failed()
        if relative and s.max() > 0:
            tol = float(tol) * float(s.max())
    return int(np.sum(s > tol))


def svd(
    m: Union[Matrix, np.ndarray],
    *,
    full_matrices: bool = False,
    compute_uv: bool = True,
) -> DecompositionResult:
    """Thin SVD by default. Returns DecompositionResult; ok=False on failure."""
    try:
        A = _mat(m, name="m")
        check_finite(A, name="m").raise_if_failed()
        if compute_uv:
            U, S, Vt = np.linalg.svd(A, full_matrices=full_matrices, compute_uv=True)
            check_finite(U, name="U").raise_if_failed()
            check_finite(S, name="S").raise_if_failed()
            check_finite(Vt, name="Vt").raise_if_failed()
            rank = estimate_rank(S)
            return DecompositionResult(
                ok=True,
                message="ok",
                U=U,
                S=S,
                Vt=Vt,
                rank=rank,
                params={"full_matrices": full_matrices, "compute_uv": True},
            )
        S = np.linalg.svd(A, full_matrices=full_matrices, compute_uv=False)
        check_finite(S, name="S").raise_if_failed()
        rank = estimate_rank(S)
        return DecompositionResult(
            ok=True,
            message="ok",
            S=S,
            rank=rank,
            params={"full_matrices": full_matrices, "compute_uv": False},
        )
    except RepresentationError as exc:
        return DecompositionResult(ok=False, message=str(exc))
    except np.linalg.LinAlgError as exc:
        return DecompositionResult(ok=False, message=f"SVD failed: {exc}")


def low_rank_reconstruct(
    m: Union[Matrix, np.ndarray],
    *,
    rank: int,
    full_matrices: bool = False,
) -> DecompositionResult:
    """Best rank-k approximation via truncated SVD (Eckart\u2013Young)."""
    if rank < 0:
        return DecompositionResult(ok=False, message=f"rank must be >= 0, got {rank}")
    try:
        A = _mat(m, name="m")
        max_rank = min(A.shape)
        k = min(rank, max_rank)
        res = svd(A, full_matrices=full_matrices, compute_uv=True)
        if not res.ok:
            return res
        assert res.U is not None and res.S is not None and res.Vt is not None
        Uk = res.U[:, :k]
        Sk = res.S[:k]
        Vtk = res.Vt[:k, :]
        recon = (Uk * Sk) @ Vtk
        check_finite(recon, name="reconstruction").raise_if_failed()
        err = reconstruction_error(A, recon, relative=True)
        return DecompositionResult(
            ok=True,
            message="ok",
            U=Uk,
            S=Sk,
            Vt=Vtk,
            rank=k,
            params={
                "requested_rank": rank,
                "effective_rank": k,
                "relative_reconstruction_error": err,
                "full_matrices": full_matrices,
            },
        )
    except RepresentationError as exc:
        return DecompositionResult(ok=False, message=str(exc))
    except np.linalg.LinAlgError as exc:
        return DecompositionResult(ok=False, message=f"low-rank reconstruction failed: {exc}")


def pca(
    m: Union[Matrix, np.ndarray],
    *,
    n_components: Optional[int] = None,
    center: bool = True,
) -> DecompositionResult:
    """PCA via SVD of (optionally centered) data matrix.

    Rows are observations, columns are features.
    components are principal axes (shape n_components x n_features).
    """
    try:
        X = _mat(m, name="m")
        n_samples, n_features = X.shape
        mean = None
        if center:
            mean = X.mean(axis=0)
            Xc = X - mean
        else:
            Xc = X

        res = svd(Xc, full_matrices=False, compute_uv=True)
        if not res.ok:
            return res
        assert res.U is not None and res.S is not None and res.Vt is not None

        denom = max(1, n_samples - 1) if center else max(1, n_samples)
        eigvals = (res.S ** 2) / denom
        total = float(eigvals.sum())
        if total > DEFAULT_ATOL:
            evr = eigvals / total
        else:
            evr = np.zeros_like(eigvals)

        max_comp = min(n_samples, n_features, res.S.shape[0])
        if n_components is not None and n_components < 0:
            return DecompositionResult(
                ok=False,
                message=f"n_components must be >= 0, got {n_components}",
            )
        requested = max_comp if n_components is None else int(n_components)
        k = min(requested, max_comp)
        achieved_requested = n_components is None or requested <= max_comp

        components = res.Vt[:k, :].copy()
        return DecompositionResult(
            ok=True,
            message="ok" if achieved_requested else (
                f"requested n_components={requested} exceeds max feasible {max_comp}; "
                f"returning {k}"
            ),
            U=res.U[:, :k],
            S=res.S[:k],
            Vt=res.Vt[:k, :],
            rank=estimate_rank(res.S[:k]),
            explained_variance_ratio=evr[:k],
            mean=mean,
            components=components,
            params={
                "n_components": k,
                "n_components_requested": requested,
                "n_components_achieved": k,
                "requested_achieved": achieved_requested,
                "center": center,
                "n_samples": n_samples,
                "n_features": n_features,
            },
        )
    except RepresentationError as exc:
        return DecompositionResult(ok=False, message=str(exc))
    except np.linalg.LinAlgError as exc:
        return DecompositionResult(ok=False, message=f"PCA failed: {exc}")


def project_onto_subspace(
    v: np.ndarray,
    basis: np.ndarray,
    *,
    rows_are_basis: bool = True,
) -> np.ndarray:
    """Orthogonal projection of vector v onto column (or row) space of basis.

    basis: if rows_are_basis, shape (k, d); else (d, k).
    """
    v = np.asarray(v, dtype=np.float64).ravel()
    B = np.asarray(basis, dtype=np.float64)
    if B.ndim != 2:
        raise RepresentationError(f"basis must be 2-D, got {B.ndim}")
    if rows_are_basis:
        if B.shape[1] != v.shape[0]:
            raise RepresentationError(
                f"basis feature dim {B.shape[1]} != vector dim {v.shape[0]}"
            )
        coeffs, *_ = np.linalg.lstsq(B.T, v, rcond=None)
        return B.T @ coeffs
    else:
        if B.shape[0] != v.shape[0]:
            raise RepresentationError(
                f"basis feature dim {B.shape[0]} != vector dim {v.shape[0]}"
            )
        coeffs, *_ = np.linalg.lstsq(B, v, rcond=None)
        return B @ coeffs

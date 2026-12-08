"""Shape, dtype, finite-value, compatibility, and numerical-tolerance checks.

These checks are local to Neuralese numerical operations. TensorGate remains
the authority for latent-state identity, serialization, and cross-model
compatibility when present.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]


# Explicit, testable defaults
DEFAULT_RTOL = 1e-5
DEFAULT_ATOL = 1e-8
DEFAULT_RANK_TOL_REL = 1e-6


class RepresentationError(ValueError):
    """Raised for invalid representation inputs or incompatible operations."""


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    message: str = "ok"

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise RepresentationError(self.message)


def as_array(
    x: ArrayLike,
    *,
    dtype: Optional[np.dtype] = None,
    copy: bool = False,
    name: str = "array",
) -> np.ndarray:
    """Convert to ndarray without silently changing precision when dtype is given."""
    try:
        arr = np.asarray(x, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise RepresentationError(f"{name}: cannot convert to array ({exc})") from exc
    if copy and not arr.flags.writeable:
        arr = np.array(arr, copy=True)
    elif copy:
        arr = np.array(arr, copy=True)
    return arr


def check_finite(arr: np.ndarray, *, name: str = "array") -> ValidationResult:
    if not np.all(np.isfinite(arr)):
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        return ValidationResult(
            False,
            f"{name}: non-finite values present (nan={n_nan}, inf={n_inf})",
        )
    return ValidationResult(True)


def check_shape(
    arr: np.ndarray,
    expected: Tuple[int, ...],
    *,
    name: str = "array",
) -> ValidationResult:
    if arr.shape != expected:
        return ValidationResult(
            False,
            f"{name}: shape {arr.shape} != expected {expected}",
        )
    return ValidationResult(True)


def check_vector(arr: np.ndarray, *, name: str = "vector") -> ValidationResult:
    if arr.ndim != 1:
        return ValidationResult(False, f"{name}: expected 1-D vector, got ndim={arr.ndim}")
    if arr.size == 0:
        return ValidationResult(False, f"{name}: empty vector")
    return check_finite(arr, name=name)


def check_matrix(arr: np.ndarray, *, name: str = "matrix") -> ValidationResult:
    if arr.ndim != 2:
        return ValidationResult(False, f"{name}: expected 2-D matrix, got ndim={arr.ndim}")
    if arr.size == 0 or 0 in arr.shape:
        return ValidationResult(False, f"{name}: empty or zero-dimension matrix {arr.shape}")
    return check_finite(arr, name=name)


def check_compatible_vectors(
    a: np.ndarray,
    b: np.ndarray,
    *,
    names: Tuple[str, str] = ("a", "b"),
) -> ValidationResult:
    va = check_vector(a, name=names[0])
    if not va.ok:
        return va
    vb = check_vector(b, name=names[1])
    if not vb.ok:
        return vb
    if a.shape != b.shape:
        return ValidationResult(
            False,
            f"incompatible vector dimensions: {names[0]}{a.shape} vs {names[1]}{b.shape}",
        )
    if a.dtype != b.dtype:
        # Explicit policy: do not silently promote; callers may cast deliberately.
        return ValidationResult(
            False,
            f"dtype mismatch: {names[0]}={a.dtype} vs {names[1]}={b.dtype}",
        )
    return ValidationResult(True)


def check_matmul_compatible(
    a: np.ndarray,
    b: np.ndarray,
    *,
    names: Tuple[str, str] = ("A", "B"),
) -> ValidationResult:
    ma = check_matrix(a, name=names[0])
    if not ma.ok:
        return ma
    mb = check_matrix(b, name=names[1])
    if not mb.ok:
        return mb
    if a.shape[1] != b.shape[0]:
        return ValidationResult(
            False,
            f"matmul incompatible: {names[0]}{a.shape} @ {names[1]}{b.shape}",
        )
    if a.dtype != b.dtype:
        return ValidationResult(
            False,
            f"dtype mismatch: {names[0]}={a.dtype} vs {names[1]}={b.dtype}",
        )
    return ValidationResult(True)


def check_tolerance(
    value: float,
    *,
    name: str = "tol",
    allow_zero: bool = True,
) -> ValidationResult:
    """Reject NaN, infinity, and negative tolerances."""
    if not np.isfinite(value):
        return ValidationResult(False, f"{name} must be finite, got {value}")
    if value < 0 or (not allow_zero and value == 0):
        return ValidationResult(
            False,
            f"{name} must be {'>=' if allow_zero else '>'} 0, got {value}",
        )
    return ValidationResult(True)


def is_zero_vector(v: np.ndarray, *, atol: float = DEFAULT_ATOL) -> bool:
    return bool(np.all(np.abs(v) <= atol))


def is_close(
    a: np.ndarray,
    b: np.ndarray,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> bool:
    return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=False))


def assert_finite(arr: np.ndarray, *, name: str = "array") -> None:
    check_finite(arr, name=name).raise_if_failed()


def assert_vector(arr: np.ndarray, *, name: str = "vector") -> None:
    check_vector(arr, name=name).raise_if_failed()


def assert_matrix(arr: np.ndarray, *, name: str = "matrix") -> None:
    check_matrix(arr, name=name).raise_if_failed()

"""Typed representation metadata and validated vector/matrix containers.

These containers are numerical only. They do not replace TensorGate LatentBundle
identity or serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .validation import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    RepresentationError,
    as_array,
    assert_finite,
    assert_matrix,
    assert_vector,
    check_finite,
)


@dataclass(frozen=True)
class RepresentationMeta:
    """Lightweight metadata for a numerical representation."""

    name: str = ""
    role: str = ""  # e.g. "activation", "direction", "basis"
    source: str = ""
    notes: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "source": self.source,
            "notes": self.notes,
            "extras": dict(self.extras),
        }


@dataclass
class Vector:
    """Validated 1-D numerical vector. Does not mutate source arrays."""

    data: np.ndarray
    meta: RepresentationMeta = field(default_factory=RepresentationMeta)

    def __post_init__(self) -> None:
        arr = as_array(self.data, copy=True, name="Vector.data")
        assert_vector(arr, name="Vector.data")
        object.__setattr__(self, "data", arr)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def dim(self) -> int:
        return int(self.data.shape[0])

    def copy(self) -> "Vector":
        return Vector(np.array(self.data, copy=True), meta=self.meta)

    def numpy(self, *, copy: bool = True) -> np.ndarray:
        return np.array(self.data, copy=copy)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "meta": self.meta.to_dict(),
        }


@dataclass
class Matrix:
    """Validated 2-D numerical matrix. Does not mutate source arrays."""

    data: np.ndarray
    meta: RepresentationMeta = field(default_factory=RepresentationMeta)

    def __post_init__(self) -> None:
        arr = as_array(self.data, copy=True, name="Matrix.data")
        assert_matrix(arr, name="Matrix.data")
        object.__setattr__(self, "data", arr)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def nrows(self) -> int:
        return int(self.data.shape[0])

    @property
    def ncols(self) -> int:
        return int(self.data.shape[1])

    def copy(self) -> "Matrix":
        return Matrix(np.array(self.data, copy=True), meta=self.meta)

    def numpy(self, *, copy: bool = True) -> np.ndarray:
        return np.array(self.data, copy=copy)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "meta": self.meta.to_dict(),
        }


@dataclass(frozen=True)
class DecompositionResult:
    """Result of SVD / PCA style decomposition with explicit validation status."""

    ok: bool
    message: str
    U: Optional[np.ndarray] = None
    S: Optional[np.ndarray] = None
    Vt: Optional[np.ndarray] = None
    rank: Optional[int] = None
    explained_variance_ratio: Optional[np.ndarray] = None
    mean: Optional[np.ndarray] = None  # for PCA centering
    components: Optional[np.ndarray] = None  # principal axes (rows)
    params: Dict[str, Any] = field(default_factory=dict)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise RepresentationError(self.message)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "message": self.message,
            "rank": self.rank,
            "singular_values": None if self.S is None else self.S.tolist(),
            "explained_variance_ratio": (
                None
                if self.explained_variance_ratio is None
                else self.explained_variance_ratio.tolist()
            ),
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class InterventionRecord:
    """Audit trail for a single intervention on a representation."""

    op: str
    params: Dict[str, Any]
    input_identity: Optional[str]
    output_identity: Optional[str]
    seed: Optional[int]
    validation_ok: bool
    validation_message: str
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "params": dict(self.params),
            "input_identity": self.input_identity,
            "output_identity": self.output_identity,
            "seed": self.seed,
            "validation_ok": self.validation_ok,
            "validation_message": self.validation_message,
            "extras": dict(self.extras),
        }


def identity_of(x: Any) -> Optional[str]:
    """Best-effort identity for audit trails (TensorGate latent_id or None)."""
    return getattr(x, "latent_id", None)


def ensure_float_array(
    x: Any,
    *,
    name: str = "array",
    prefer_dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """Convert to finite float array without silent precision loss when possible."""
    if hasattr(x, "data") and isinstance(getattr(x, "data"), np.ndarray):
        arr = np.array(x.data, copy=True)
    elif hasattr(x, "array") and isinstance(getattr(x, "array"), np.ndarray):
        arr = np.array(x.array, copy=True)
    else:
        arr = as_array(x, copy=True, name=name)

    if not np.issubdtype(arr.dtype, np.floating):
        target = prefer_dtype if prefer_dtype is not None else np.float64
        arr = arr.astype(target, copy=False)

    result = check_finite(arr, name=name)
    result.raise_if_failed()
    return arr

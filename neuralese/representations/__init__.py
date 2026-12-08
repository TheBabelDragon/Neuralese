"""Numerical foundation for latent-state representations and interventions.

This module provides validated vector/matrix containers, deterministic algebra,
decomposition utilities, and shared validation helpers.

TensorGate remains the authority for latent identity, serialization, and
cross-representation compatibility. Neuralese does not duplicate those duties.
"""

from __future__ import annotations

from .algebra import (
    add,
    cosine_similarity,
    covariance,
    dot,
    gram_matrix,
    interpolate,
    is_orthogonal,
    matmul,
    normalize,
    project,
    reconstruction_error,
    remove_projection,
    scale,
    subtract,
    transpose,
)
from .decomposition import (
    estimate_rank,
    low_rank_reconstruct,
    pca,
    project_onto_subspace,
    svd,
)
from .types import (
    DecompositionResult,
    InterventionRecord,
    Matrix,
    RepresentationMeta,
    Vector,
    ensure_float_array,
    identity_of,
)
from .validation import (
    DEFAULT_ATOL,
    DEFAULT_RANK_TOL_REL,
    DEFAULT_RTOL,
    RepresentationError,
    ValidationResult,
    as_array,
    assert_finite,
    assert_matrix,
    assert_vector,
    check_compatible_vectors,
    check_finite,
    check_matmul_compatible,
    check_matrix,
    check_shape,
    check_tolerance,
    check_vector,
    is_close,
    is_zero_vector,
)

__all__ = [
    # types
    "RepresentationMeta",
    "Vector",
    "Matrix",
    "DecompositionResult",
    "InterventionRecord",
    "identity_of",
    "ensure_float_array",
    # validation
    "RepresentationError",
    "ValidationResult",
    "DEFAULT_RTOL",
    "DEFAULT_ATOL",
    "DEFAULT_RANK_TOL_REL",
    "as_array",
    "check_finite",
    "check_shape",
    "check_vector",
    "check_matrix",
    "check_compatible_vectors",
    "check_matmul_compatible",
    "check_tolerance",
    "is_zero_vector",
    "is_close",
    "assert_finite",
    "assert_vector",
    "assert_matrix",
    # algebra
    "add",
    "subtract",
    "scale",
    "dot",
    "cosine_similarity",
    "normalize",
    "interpolate",
    "project",
    "remove_projection",
    "transpose",
    "matmul",
    "gram_matrix",
    "covariance",
    "is_orthogonal",
    "reconstruction_error",
    # decomposition
    "svd",
    "pca",
    "estimate_rank",
    "low_rank_reconstruct",
    "project_onto_subspace",
]

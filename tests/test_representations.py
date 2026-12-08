"""Tests for neuralese.representations and algebraic interventions."""

from __future__ import annotations

import numpy as np
import pytest

from neuralese.representations import (
    DEFAULT_ATOL,
    Matrix,
    RepresentationError,
    Vector,
    add,
    check_tolerance,
    cosine_similarity,
    covariance,
    dot,
    estimate_rank,
    gram_matrix,
    interpolate,
    is_orthogonal,
    low_rank_reconstruct,
    matmul,
    normalize,
    pca,
    project,
    reconstruction_error,
    remove_projection,
    scale,
    subtract,
    svd,
    transpose,
)
from neuralese.interventions.ops import (
    activation_replacement,
    controlled_perturbation,
    directional_ablate,
    low_rank_approximation,
    projection_removal,
)
from neuralese.tensorgate_adapter.bridge import (
    make_latent_bundle,
    tensorgate_available,
    validate_bundle,
)


def test_vector_rejects_non_finite():
    with pytest.raises(RepresentationError):
        Vector([1.0, np.nan, 2.0])
    with pytest.raises(RepresentationError):
        Vector([1.0, np.inf, 2.0])


def test_vector_rejects_2d():
    with pytest.raises(RepresentationError):
        Vector([[1.0, 2.0], [3.0, 4.0]])


def test_matrix_rejects_1d():
    with pytest.raises(RepresentationError):
        Matrix([1.0, 2.0, 3.0])


def test_vector_does_not_mutate_source():
    src = np.array([1.0, 2.0, 3.0])
    v = Vector(src)
    v.data[0] = 99.0
    assert src[0] == 1.0


def test_tolerance_rejects_invalid():
    assert check_tolerance(1e-6).ok
    assert not check_tolerance(float("nan")).ok
    assert not check_tolerance(float("inf")).ok
    assert not check_tolerance(-1.0).ok
    with pytest.raises(RepresentationError):
        estimate_rank(np.array([1.0, 0.5]), tol=-1.0)


def test_add_subtract_scale_known():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 5.0, 6.0])
    assert np.allclose(add(a, b), [5.0, 7.0, 9.0])
    assert np.allclose(subtract(b, a), [3.0, 3.0, 3.0])
    assert np.allclose(scale(a, 2.0), [2.0, 4.0, 6.0])


def test_dot_and_cosine():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert abs(dot(a, b)) <= DEFAULT_ATOL
    assert abs(cosine_similarity(a, b) - 0.0) <= DEFAULT_ATOL
    assert abs(cosine_similarity(a, a) - 1.0) <= 1e-6


def test_cosine_zero_vector_policy():
    z = np.zeros(3)
    a = np.array([1.0, 0.0, 0.0])
    assert np.isnan(cosine_similarity(z, a, zero_policy="nan"))
    assert cosine_similarity(z, a, zero_policy="zero") == 0.0
    with pytest.raises(RepresentationError):
        cosine_similarity(z, a, zero_policy="error")


def test_normalize_and_zero_policy():
    v = np.array([3.0, 0.0, 4.0])
    n = normalize(v)
    assert abs(np.linalg.norm(n) - 1.0) <= 1e-6
    with pytest.raises(RepresentationError):
        normalize(np.zeros(3), zero_policy="error")
    assert np.allclose(normalize(np.zeros(3), zero_policy="zeros"), 0.0)


def test_interpolate():
    a = np.array([0.0, 0.0])
    b = np.array([10.0, 10.0])
    mid = interpolate(a, b, 0.5)
    assert np.allclose(mid, [5.0, 5.0])


def test_project_and_remove_invariants():
    v = np.array([3.0, 4.0, 0.0])
    d = np.array([1.0, 0.0, 0.0])
    p = project(v, d)
    r = remove_projection(v, d)
    assert np.allclose(p, [3.0, 0.0, 0.0])
    assert np.allclose(r, [0.0, 4.0, 0.0])
    assert is_orthogonal(p, r)
    assert np.allclose(p + r, v)


def test_incompatible_dimensions_rejected():
    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.0, 3.0])
    with pytest.raises(RepresentationError):
        add(a, b)
    with pytest.raises(RepresentationError):
        dot(a, b)


def test_dtype_mismatch_rejected():
    a = np.array([1.0, 2.0], dtype=np.float32)
    b = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(RepresentationError):
        add(a, b)
    A = np.array([[1.0, 2.0]], dtype=np.float32)
    B = np.array([[1.0], [2.0]], dtype=np.float64)
    with pytest.raises(RepresentationError):
        matmul(A, B)


def test_transpose_matmul_gram():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    At = transpose(A)
    assert np.allclose(At, [[1.0, 3.0], [2.0, 4.0]])
    G = gram_matrix(A, rowvar=True)
    assert G.shape == (2, 2)
    assert np.allclose(G, A @ A.T)


def test_svd_known_rank():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    res = svd(A)
    assert res.ok
    assert res.rank == 1
    recon = (res.U * res.S) @ res.Vt
    assert reconstruction_error(A, recon, relative=True) < 1e-6


def test_low_rank_reconstruction_error_bounds():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(8, 6))
    full = low_rank_reconstruct(A, rank=6)
    assert full.ok
    assert full.params["relative_reconstruction_error"] < 1e-6
    low = low_rank_reconstruct(A, rank=2)
    assert low.ok
    assert low.params["relative_reconstruction_error"] >= 0.0


def test_pca_explained_variance_sums():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 5))
    res = pca(X, n_components=3, center=True)
    assert res.ok
    assert res.explained_variance_ratio is not None
    assert res.explained_variance_ratio.shape[0] == 3
    assert float(res.explained_variance_ratio.sum()) <= 1.0 + 1e-6


def test_pca_one_observation_and_constant():
    X1 = np.array([[1.0, 2.0, 3.0]])
    res = pca(X1, n_components=1, center=True)
    assert res.ok
    Xc = np.ones((5, 3))
    res2 = pca(Xc, n_components=2, center=True)
    assert res2.ok


def test_pca_requested_components_honest():
    X = np.random.default_rng(0).normal(size=(3, 2))
    res = pca(X, n_components=10, center=True)
    assert res.ok
    assert res.params["n_components_achieved"] <= 2
    assert res.params["requested_achieved"] is False


def test_rank_deficient_and_singular():
    A = np.zeros((4, 4))
    res = svd(A)
    assert res.ok
    assert res.rank == 0
    B = np.array([[1.0, 1.0], [1.0, 1.0]])
    res2 = svd(B)
    assert res2.ok
    assert res2.rank == 1


def test_covariance_degenerate_samples():
    X = np.array([[1.0, 2.0, 3.0]])
    C = covariance(X, rowvar=True, bias=False)
    assert C.shape == (3, 3)
    assert np.allclose(C, 0.0)
    with pytest.raises(RepresentationError):
        covariance(np.zeros((0, 3)))


def test_decomposition_failure_reported():
    with pytest.raises(RepresentationError):
        Matrix(np.zeros((0, 3)))


def test_svd_rejects_non_finite():
    A = np.array([[1.0, np.nan], [0.0, 1.0]])
    res = svd(A)
    assert not res.ok


def test_deterministic_repeatability():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(5, 5))
    r1 = svd(A)
    r2 = svd(A)
    assert r1.ok and r2.ok
    assert np.allclose(r1.S, r2.S)


def test_directional_ablate_removes_component():
    v = np.array([3.0, 4.0, 0.0], dtype=np.float64)
    d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    out, rec = directional_ablate(v, d, strength=1.0)
    assert rec["op"] == "directional_ablate"
    assert rec["validation_ok"] is True
    assert abs(float(out[0])) <= 1e-8
    assert abs(float(out[1]) - 4.0) <= 1e-8


def test_projection_removal_reversibility_structure():
    v = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    out, _ = projection_removal(v, d)
    p = project(v, d)
    recovered = out + p
    assert np.allclose(recovered, v)


def test_controlled_perturbation_deterministic_and_immutable():
    v = np.ones(4, dtype=np.float64)
    src = v.copy()
    a, ra = controlled_perturbation(v, seed=7, scale=0.5)
    b, rb = controlled_perturbation(v, seed=7, scale=0.5)
    assert np.allclose(a, b)
    assert ra["seed"] == 7
    assert rb["op"] == "controlled_perturbation"
    assert np.allclose(v, src)


def test_activation_replacement_blend():
    a = np.array([0.0, 0.0], dtype=np.float64)
    b = np.array([10.0, 10.0], dtype=np.float64)
    out, rec = activation_replacement(a, b, blend=0.5)
    assert np.allclose(out, [5.0, 5.0])
    assert rec["params"]["blend"] == 0.5


def test_low_rank_approximation_on_matrix():
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]], dtype=np.float64)
    out, rec = low_rank_approximation(A, rank=1)
    assert rec["validation_ok"] is True
    assert rec["params"]["effective_rank"] == 1
    assert reconstruction_error(A, out, relative=True) < 1e-6


def test_intervention_rejects_bad_shapes():
    v = np.array([1.0, 2.0, 3.0])
    with pytest.raises(RepresentationError):
        directional_ablate(v, np.array([1.0, 2.0]))


def test_non_finite_rejected_in_intervention():
    v = np.array([1.0, np.inf, 3.0])
    with pytest.raises(RepresentationError):
        controlled_perturbation(v, seed=0, scale=0.1)


@pytest.mark.skipif(not tensorgate_available(), reason="TensorGate not installed")
def test_intervention_preserves_bundle_roundtrip():
    arr = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    bundle = make_latent_bundle(
        arr,
        model_id="test",
        layer_id="L0",
        representation_semantics="toy-test",
    )
    ok, msg = validate_bundle(bundle)
    assert ok, msg
    direction = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    new, rec = directional_ablate(bundle, direction)
    assert rec["validation_ok"] is True
    assert getattr(new, "latent_id", None) is not None
    assert getattr(new, "latent_id", None) != bundle.latent_id

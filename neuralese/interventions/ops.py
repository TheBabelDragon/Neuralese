"""Controlled latent-state interventions with audit trail.

Basic ops (shuffle, ablate, replace, corrupt) remain for the synthetic pipeline.
Algebraic interventions (directional ablation, projection removal, controlled
perturbation, activation replacement, low-rank approximation) build on
neuralese.representations and always emit a structured InterventionRecord.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np

from neuralese.representations import (
    InterventionRecord,
    RepresentationError,
    ensure_float_array,
    identity_of,
    low_rank_reconstruct,
    project,
    remove_projection,
    scale as vec_scale,
)
from neuralese.tensorgate_adapter.bridge import LatentBundle, make_latent_bundle, tensorgate_available


def _as_array(latent: Any) -> np.ndarray:
    if isinstance(latent, LatentBundle):
        return np.array(latent.array, copy=True)
    return np.array(latent, copy=True)


def _rewrap(arr: np.ndarray, original: Any, *, tag: str) -> Any:
    if isinstance(original, LatentBundle) and tensorgate_available():
        spec = original.spec
        return make_latent_bundle(
            arr,
            model_id=getattr(spec, "model_id", "") + f"/intervened:{tag}",
            model_revision=getattr(spec, "model_revision", ""),
            layer_id=getattr(spec, "layer_id", "") + f".{tag}",
            representation_semantics=getattr(spec, "representation_semantics", ""),
            architecture_id=getattr(spec, "architecture_id", ""),
        )
    return arr


def _record(
    *,
    op: str,
    params: Dict[str, Any],
    original: Any,
    result: Any,
    seed: Optional[int] = None,
    validation_ok: bool = True,
    validation_message: str = "ok",
    extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a dict-compatible intervention record (pipeline + algebra)."""
    rec = InterventionRecord(
        op=op,
        params=params,
        input_identity=identity_of(original),
        output_identity=identity_of(result),
        seed=seed,
        validation_ok=validation_ok,
        validation_message=validation_message,
        extras=extras or {},
    )
    d = rec.to_dict()
    # Back-compat keys used by existing synthetic pipeline tests
    d["original_id"] = d["input_identity"]
    if d["output_identity"] is not None:
        d["result_id"] = d["output_identity"]
    if "shape" not in d["params"] and hasattr(result, "shape"):
        d["shape"] = list(getattr(result, "shape", []))
    elif "shape" not in d:
        arr = _as_array(result) if result is not None else _as_array(original)
        d["shape"] = list(arr.shape)
    return d


def shuffle_latent(latent: Any, *, seed: int) -> tuple:
    arr = _as_array(latent)
    rng = np.random.default_rng(seed)
    flat = arr.ravel().copy()
    rng.shuffle(flat)
    out = flat.reshape(arr.shape)
    record = {
        "op": "shuffle",
        "seed": seed,
        "shape": list(arr.shape),
        "original_id": getattr(latent, "latent_id", None),
    }
    new = _rewrap(out, latent, tag="shuffle")
    if isinstance(new, LatentBundle):
        record["result_id"] = new.latent_id
    return new, record


def ablate_latent(latent: Any, *, mode: str = "zero") -> tuple:
    arr = _as_array(latent)
    if mode == "zero":
        out = np.zeros_like(arr)
    elif mode == "mean":
        out = np.full_like(arr, float(np.mean(arr)))
    else:
        raise ValueError(f"unknown ablation mode: {mode}")
    record = {
        "op": "ablate",
        "mode": mode,
        "shape": list(arr.shape),
        "original_id": getattr(latent, "latent_id", None),
    }
    new = _rewrap(out, latent, tag=f"ablate_{mode}")
    if isinstance(new, LatentBundle):
        record["result_id"] = new.latent_id
    return new, record


def replace_latent(latent: Any, replacement: np.ndarray) -> tuple:
    arr = _as_array(latent)
    rep = np.asarray(replacement, dtype=arr.dtype)
    if rep.shape != arr.shape:
        raise ValueError(f"replacement shape {rep.shape} != latent shape {arr.shape}")
    record = {
        "op": "replace",
        "shape": list(arr.shape),
        "original_id": getattr(latent, "latent_id", None),
    }
    new = _rewrap(rep, latent, tag="replace")
    if isinstance(new, LatentBundle):
        record["result_id"] = new.latent_id
    return new, record


def corrupt_latent(latent: Any, *, seed: int, scale: float = 1.0) -> tuple:
    arr = _as_array(latent)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, scale, size=arr.shape).astype(arr.dtype)
    out = arr + noise
    record = {
        "op": "corrupt",
        "seed": seed,
        "scale": scale,
        "shape": list(arr.shape),
        "original_id": getattr(latent, "latent_id", None),
    }
    new = _rewrap(out, latent, tag="corrupt")
    if isinstance(new, LatentBundle):
        record["result_id"] = new.latent_id
    return new, record


def assert_ids_differ(original: Any, modified: Any) -> None:
    oid = getattr(original, "latent_id", None)
    mid = getattr(modified, "latent_id", None)
    if oid and mid and oid == mid:
        raise RuntimeError("intervention did not change latent identity")


# ---------------------------------------------------------------------------
# Algebraic interventions (representations foundation)
# ---------------------------------------------------------------------------


def directional_ablate(
    latent: Any,
    direction: np.ndarray,
    *,
    strength: float = 1.0,
) -> tuple:
    """Remove (or partially remove) the component along `direction`.

    strength=1.0 fully removes the projection; strength=0 leaves latent unchanged.
    """
    arr = ensure_float_array(latent, name="latent")
    direction = ensure_float_array(direction, name="direction")
    if direction.shape != arr.shape and not (
        arr.ndim > 1 and direction.shape == (arr.shape[-1],)
    ):
        if arr.ndim == 1 and direction.ndim == 1 and direction.shape != arr.shape:
            raise RepresentationError(
                f"direction shape {direction.shape} incompatible with latent {arr.shape}"
            )
    try:
        flat = arr.ravel()
        dflat = direction.ravel()
        if dflat.shape != flat.shape:
            raise RepresentationError(
                f"direction size {dflat.size} != latent size {flat.size}"
            )
        removed = remove_projection(flat, dflat)
        if strength != 1.0:
            if not np.isfinite(strength):
                raise RepresentationError(f"strength must be finite, got {strength}")
            proj = project(flat, dflat)
            removed = flat - strength * proj
        out = removed.reshape(arr.shape).astype(arr.dtype, copy=False)
        new = _rewrap(out, latent, tag="dir_ablate")
        record = _record(
            op="directional_ablate",
            params={"strength": float(strength), "direction_norm": float(np.linalg.norm(dflat))},
            original=latent,
            result=new,
        )
        return new, record
    except RepresentationError as exc:
        record = _record(
            op="directional_ablate",
            params={"strength": float(strength)},
            original=latent,
            result=None,
            validation_ok=False,
            validation_message=str(exc),
        )
        raise RepresentationError(str(exc)) from exc


def projection_removal(
    latent: Any,
    direction: np.ndarray,
) -> tuple:
    """Fully remove the orthogonal projection onto `direction`."""
    return directional_ablate(latent, direction, strength=1.0)


def controlled_perturbation(
    latent: Any,
    *,
    seed: int,
    scale: float = 0.1,
    direction: Optional[np.ndarray] = None,
) -> tuple:
    """Add controlled noise; optionally only along a given direction."""
    arr = ensure_float_array(latent, name="latent")
    if not np.isfinite(scale):
        raise RepresentationError(f"scale must be finite, got {scale}")
    rng = np.random.default_rng(seed)
    if direction is None:
        noise = rng.normal(0.0, scale, size=arr.shape).astype(arr.dtype)
        out = arr + noise
        params: Dict[str, Any] = {"scale": float(scale), "mode": "isotropic"}
    else:
        d = ensure_float_array(direction, name="direction").ravel()
        flat = arr.ravel()
        if d.shape != flat.shape:
            raise RepresentationError(
                f"direction size {d.size} != latent size {flat.size}"
            )
        d_unit = d / (np.linalg.norm(d) + 1e-12)
        amp = float(rng.normal(0.0, scale))
        noise_flat = amp * d_unit
        out = (flat + noise_flat).reshape(arr.shape).astype(arr.dtype, copy=False)
        params = {"scale": float(scale), "mode": "directional", "amplitude": amp}
    new = _rewrap(out, latent, tag="perturb")
    record = _record(
        op="controlled_perturbation",
        params=params,
        original=latent,
        result=new,
        seed=seed,
    )
    return new, record


def activation_replacement(
    latent: Any,
    replacement: np.ndarray,
    *,
    blend: float = 1.0,
) -> tuple:
    """Replace latent with `replacement` (or blend: out = (1-blend)*lat + blend*rep)."""
    arr = ensure_float_array(latent, name="latent")
    rep = ensure_float_array(replacement, name="replacement")
    if rep.shape != arr.shape:
        raise RepresentationError(
            f"replacement shape {rep.shape} != latent shape {arr.shape}"
        )
    if not np.isfinite(blend):
        raise RepresentationError(f"blend must be finite, got {blend}")
    if blend == 1.0:
        out = rep.astype(arr.dtype, copy=False)
    else:
        out = ((1.0 - blend) * arr + blend * rep).astype(arr.dtype, copy=False)
    new = _rewrap(out, latent, tag="act_replace")
    record = _record(
        op="activation_replacement",
        params={"blend": float(blend)},
        original=latent,
        result=new,
    )
    return new, record


def low_rank_approximation(
    latent: Any,
    *,
    rank: int,
) -> tuple:
    """Replace latent matrix with its rank-k SVD approximation.

    For 1-D latents, reshapes to (1, n) then flattens back.
    """
    arr = ensure_float_array(latent, name="latent")
    original_shape = arr.shape
    if arr.ndim == 1:
        mat = arr.reshape(1, -1)
    elif arr.ndim == 2:
        mat = arr
    else:
        raise RepresentationError(
            f"low_rank_approximation expects 1-D or 2-D, got shape {arr.shape}"
        )
    res = low_rank_reconstruct(mat, rank=rank)
    if not res.ok:
        record = _record(
            op="low_rank_approximation",
            params={"rank": rank},
            original=latent,
            result=None,
            validation_ok=False,
            validation_message=res.message,
        )
        raise RepresentationError(res.message)
    assert res.U is not None and res.S is not None and res.Vt is not None
    recon = (res.U * res.S) @ res.Vt
    out = recon.reshape(original_shape).astype(arr.dtype, copy=False)
    new = _rewrap(out, latent, tag=f"lowrank_{rank}")
    record = _record(
        op="low_rank_approximation",
        params={
            "rank": rank,
            "effective_rank": res.rank,
            "relative_reconstruction_error": res.params.get(
                "relative_reconstruction_error"
            ),
        },
        original=latent,
        result=new,
        extras={"decomposition_ok": True},
    )
    return new, record

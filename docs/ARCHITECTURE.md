# Architecture

## Ownership boundary

| Concern | Owner |
|---------|--------|
| Latent identity, serialization, cross-model compatibility | **TensorGate** |
| Experiment orchestration, adapters, budgets, manifests | **Neuralese** |
| Numerical vector/matrix algebra & local validation | **Neuralese `representations`** |
| Causal intervention ops + audit trail | **Neuralese `interventions`** |

Neuralese does **not** duplicate TensorGate’s representation-validation responsibilities. When TensorGate is installed, interventions re-wrap results through `make_latent_bundle` so identity hashes change under intervention.

## Package layout

```
neuralese/
  core/                 # task/run types, seeding
  adapters/             # ModelAdapter protocol + toy adapter
  tensorgate_adapter/   # thin bridge to TensorGate public API
  representations/      # numerical foundation (this milestone)
    types.py
    algebra.py
    decomposition.py
    validation.py
  interventions/        # shuffle/ablate + algebraic interventions
  experiments/          # synthetic pipeline smoke test
  metrics/
  results/
  compute/
  cli/
```

## Data flow (synthetic pipeline)

```
tasks → adapter.produce_latent → (optional intervention) → predict_from_latent → metrics → manifest
```

Interventions always emit a record. Algebraic interventions additionally carry `validation_ok` / `validation_message`.

## Representations design principles

1. Reject incompatible dimensions and non-finite values explicitly.
2. Never mutate source arrays (containers copy on ingest).
3. Do not silently change dtype or precision across binary ops.
4. Numerical tolerances (`DEFAULT_RTOL`, `DEFAULT_ATOL`, rank tolerance) are named constants and testable.
5. Decomposition APIs return `DecompositionResult` with `ok=False` on failure — never claim success when SVD/validation fails.
6. Deterministic given the same inputs and seeds.

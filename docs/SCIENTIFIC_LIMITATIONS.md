# Scientific limitations

## What this repository is

- A **pipeline and causal-intervention harness** for latent-state experiments.
- A **numerical algebra** for vectors/matrices used as stand-ins for activations or directions.
- A place to record intervention provenance (op, parameters, identities, seeds, validation).

## What this repository is not

- Evidence that real language models benefit from latent-state reasoning.
- A claim that directional ablation, projection removal, or low-rank approximation in this library equals mechanistic interpretability results on frontier models.
- A substitute for TensorGate’s identity and compatibility guarantees.

## Distinctions

| Layer | Meaning |
|-------|---------|
| Numerical representation operations | Algebra on arrays (project, SVD, etc.) with explicit validation |
| Causal intervention evidence | Recorded ops applied inside a controlled experiment; supports *within-harness* causal claims only |
| Latent reasoning performance | Requires real models, tasks, and evaluation protocols beyond the synthetic smoke test |

The synthetic experiment uses a toy symbol encoder. Positive or negative outcomes on that pipeline validate **harness mechanics**, not scientific hypotheses about neural network internals.

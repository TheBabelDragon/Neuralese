# Neuralese

**Experimental infrastructure for reproducible evaluation of latent-state reasoning, representation interventions, and adaptive computation.**

[TensorGate](https://github.com/TheBabelDragon/TensorGate) is the representation identity, serialization, and validation layer.  
**Neuralese** is the experiment runner, model-adapter layer, benchmark suite, and **latent-state algebra**.

> This repository does **not** claim that real language models benefit from latent-state reasoning. The included synthetic experiment is a **pipeline and causal-intervention smoke test only**.

## Install

```bash
pip install -e ".[dev]"
pip install tensorgate  # optional but recommended
```

## Quick start

```bash
neuralese list-experiments
neuralese tensorgate-status
neuralese run synthetic --seed 42 --out artifacts/synthetic_run
neuralese summarize artifacts/synthetic_run/manifest.json
```

## Latent-state algebra (`neuralese.representations`)

Numerical foundation for vector/matrix operations and causal interventions:

| Module | Role |
|--------|------|
| `types` | `Vector`, `Matrix`, `DecompositionResult`, `InterventionRecord` |
| `algebra` | add/sub/scale, dot, cosine, normalize, interpolate, project, Gram, covariance |
| `decomposition` | SVD, PCA, rank estimation, low-rank reconstruction |
| `validation` | shape/dtype/finite checks with explicit tolerances |

Intervention ops (see `neuralese.interventions`): directional ablation, projection removal, controlled perturbation, activation replacement, low-rank approximation. Every algebraic intervention records operation, parameters, input/output identity, seed, and validation result.

**NumPy only** — no mandatory GPU, PyTorch, or paid API dependencies.

## License

MIT

# Examples

These examples introduce the package in layers: first the generic linear-system
and MLMC components, then the NGSolve integration, and finally a spatially
correlated Darcy-flow problem driven by an SPDE.

## Recommended learning path

| Step | Example | What it teaches |
|---:|---|---|
| 1 | [`synthetic_linear_model.ipynb`](synthetic_linear_model.ipynb) | Builds a small manufactured multilevel linear-system model. Introduces `LinearSystem`, the model protocol, coupled fine/coarse inputs, direct and conjugate-gradient solves, and quantities of interest. |
| 2 | [`mlmc_correction.md`](mlmc_correction.md) | Explains one correction sample, $Y_0=Q_0$ or $Y_\ell=Q_\ell-Q_{\ell-1}$, and the responsibilities of `compute_sample_correction()` and `SampleCorrection`. |
| 3 | [`mlmc_statistics_and_results.md`](mlmc_statistics_and_results.md) | Explains `RunningStatistics`, `LevelStatistics`, `LevelResult`, and `MLMCResult`, including how correction means, estimator variance, standard error, and measured sample cost are calculated. |
| 4 | [`synthetic_mlmc_runner.ipynb`](synthetic_mlmc_runner.ipynb) | Uses the complete fixed-sample `MLMCRunner`. Covers deterministic per-sample RNG streams, initial runs, adding samples, lower-finest-level runs, per-level results, and the combined MLMC estimate. |
| 5 | [`ngsolve_solver_adaptor.ipynb`](ngsolve_solver_adaptor.ipynb) | Connects an NGSolve finite-element problem to the package-independent linear solvers. Explains free and fixed DOFs, Dirichlet lifting, reduced linear systems, and restoring a solved free-DOF vector. |
| 6 | [`ngsolve_constant_lognormal_darcy_mlmc.ipynb`](ngsolve_constant_lognormal_darcy_mlmc.ipynb) | Builds an NGSolve Darcy hierarchy with a spatially constant lognormal conductivity. Demonstrates how an NGSolve model implements the MLMC protocol and updates mesh-specific conductivity fields. |
| 7 | [`ngsolve_fixed_reference_spde_sampler.ipynb`](ngsolve_fixed_reference_spde_sampler.ipynb) | Opens up `FixedReferenceSPDESampler`. Derives the mixed `HDiv`–`L2` SPDE, its block matrix, the mass-scaled white-noise load, the cached inverse, and the transformation from a Gaussian field to a positive, sample-owned P0 conductivity field. |
| 8 | [`ngsolve_darcy_spde_model.ipynb`](ngsolve_darcy_spde_model.ipynb) | Detailed class-by-class reference for the SPDE-driven Darcy model. Maps every attribute and method to the paper's mathematics, finite-element objects, matrix and array shapes, NGSolve state, and MLMC responsibilities. |
| 9 | [`ngsolve_SPDE_mlmc_runner.ipynb`](ngsolve_SPDE_mlmc_runner.ipynb) | Combines the fixed-reference SPDE sampler, the Darcy hierarchy, and `MLMCRunner` into the complete spatially varying example. Shows how one conductivity realization is shared by the fine and coarse solves of each correction. |

## What each sequence answers

### Generic MLMC sequence

```text
synthetic linear model
        ↓
one coupled correction
        ↓
online statistics and result objects
        ↓
fixed-sample MLMC runner
```

Use the generic sequence to understand the package without requiring a
finite-element library.

### NGSolve sequence

```text
NGSolve problem
        ↓
free-DOF solver adaptor
        ↓
constant-conductivity Darcy model
        ↓
spatially correlated SPDE sampler
        ↓
detailed SPDE-Darcy model reference
        ↓
complete SPDE-driven MLMC run
```

Use the NGSolve sequence after the generic runner workflow is familiar. These
examples require the optional NGSolve dependencies:

```bash
uv sync --extra ngsolve
```

## How the three SPDE notebooks differ

The SPDE notebooks intentionally examine different layers of the same example.

| Notebook | Primary question | Main output or endpoint |
|---|---|---|
| [`ngsolve_fixed_reference_spde_sampler.ipynb`](ngsolve_fixed_reference_spde_sampler.ipynb) | How does one vector of independent normals become a spatially correlated, positive conductivity field? | One `SPDEDarcyInput` containing $\kappa(\mathbf{x},\omega)$ |
| [`ngsolve_darcy_spde_model.ipynb`](ngsolve_darcy_spde_model.ipynb) | How does every class, attribute, and method in the complete model correspond to the SPDE, finite-element mathematics, NGSolve objects, array shapes, and MLMC protocol? | A detailed implementation reference spanning $\boldsymbol\xi\rightarrow\theta_h\rightarrow\kappa\rightarrow(Q_\ell,Q_{\ell-1})$ |
| [`ngsolve_SPDE_mlmc_runner.ipynb`](ngsolve_SPDE_mlmc_runner.ipynb) | How is the completed model used inside a fixed-sample MLMC calculation? | Coupled corrections, per-level statistics, and an `MLMCResult` |

In abbreviated form:

```text
sampler notebook:  xi -> kappa(x, omega)
model notebook:    explain every object and method in that complete mapping
runner notebook:   repeated coupled samples -> MLMC estimate
```

## Conductivity representation

The mixed SPDE uses `HDiv` and piecewise-constant `L2` spaces on a fixed
reference mesh. Its scalar solution is exponentiated into a new P0
`GridFunction` whose coefficient vector belongs to that sample. Fine and
coarse Darcy solves receive the same reference field, then use `Set()` to
project it into their own mesh-specific P0 conductivity spaces. Their
coefficient vectors need not be identical. The physical Darcy pressure uses
`H1`; there is no intermediate `H1` random field or Cartesian voxel grid.

Both Darcy models prescribe physical pressure 1 on the left and 0 on the
right, with no flow through the top and bottom. Their QoI is equation (30)'s
boundary-average outward flux, using `q = -kappa * grad(pressure)` and the
right boundary's length for normalization. Flux is recovered from the
primal `H1` solution using `BoundaryFromVolumeCF`; the physical solve is
not the paper's mixed Darcy discretization. In the constant model, each
sample gives `Q = kappa`, with exact expectation `exp(mu + sigma**2 / 2)`.

## Supporting model files


The files under [`models/`](models/) are importable implementations used by the
notebooks rather than separate tutorials.

| File | Role |
|---|---|
| [`models/ngsolve_darcy_level.py`](models/ngsolve_darcy_level.py) | Shared `DarcyLevel` wrapper that owns one physical level's conductivity field, performs reassembly, converts to a free-DOF `LinearSystem`, and evaluates the boundary-average outward Darcy flux on the right. |
| [`models/ngsolve_darcy_constant_model.py`](models/ngsolve_darcy_constant_model.py) | Teaching model with one spatially constant lognormal conductivity shared across adjacent MLMC levels. |
| [`models/ngsolve_darcy_SPDE_model.py`](models/ngsolve_darcy_SPDE_model.py) | Spatially varying model containing `SPDEConfig`, `FixedReferenceSPDESampler`, `SPDEDarcyInput`, and `SPDEDarcyModel`. |

## Design-development notebook

[`mlmc_runner_development.ipynb`](mlmc_runner_development.ipynb) records the
runner's architecture and the design decisions made before implementation. It
is useful when studying or changing the runner itself, but it is not required
to follow the user-facing tutorial sequence.

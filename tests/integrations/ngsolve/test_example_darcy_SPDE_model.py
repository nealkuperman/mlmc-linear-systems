"""Tests for the fixed-reference SPDE Darcy teaching model."""

import sys
from pathlib import Path

import numpy as np
import pytest


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from examples.models.ngsolve_darcy_SPDE_model import (  # noqa: E402
    SPDEConfig,
    SPDEDarcyModel,
)
from mlmc_linear_systems.mlmc_correction import (  # noqa: E402
    compute_sample_correction,
)
from mlmc_linear_systems.mlmc_runner import MLMCRunner  # noqa: E402


def _build_model(*, spde_extra_refinements: int = 0) -> SPDEDarcyModel:
    """Build a small two-level physical hierarchy and SPDE sampler."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.6))
    return SPDEDarcyModel(
        coarse_mesh,
        n_refines=1,
        spde_config=SPDEConfig(
            inverse_correlation_scale=3.0,
            standard_deviation=0.2,
        ),
        spde_extra_refinements=spde_extra_refinements,
    )


@pytest.mark.parametrize("extra_refinements", [0, 1])
def test_spde_reference_mesh_is_at_least_as_fine_as_darcy_mesh(extra_refinements):
    """Build the fixed sampler from the finest physical mesh."""
    model = _build_model(spde_extra_refinements=extra_refinements)

    assert model.spde_sampler.mesh.ne >= model.hierarchy.finest.mesh.ne
    assert model.spde_sampler.number_of_white_noise_dofs > 0


def test_spde_sample_is_positive_reproducible_and_shared():
    """Create one reference-field realization and share it between levels."""
    model = _build_model()
    first_randomness = model.sample_randomness(
        1,
        np.random.default_rng(2026),
    )
    second_randomness = model.sample_randomness(
        1,
        np.random.default_rng(2026),
    )

    assert np.array_equal(first_randomness, second_randomness)

    first_inputs = model.couple_inputs(1, first_randomness)
    second_inputs = model.couple_inputs(1, second_randomness)

    assert first_inputs.coarse is first_inputs.fine
    assert isinstance(first_inputs.fine.conductivity, ng.GridFunction)
    first_values = first_inputs.fine.conductivity.vec.FV().NumPy().copy()
    second_values = second_inputs.fine.conductivity.vec.FV().NumPy().copy()
    assert first_values.shape == (model.spde_sampler.field_space.ndof,)
    assert np.all(np.isfinite(first_values))
    assert np.all(first_values > 0.0)
    assert np.ptp(first_values) > 0.0
    assert np.allclose(
        first_values,
        second_values,
    )


def test_spde_sample_matches_exponential_and_survives_later_solves():
    """Returned conductivity owns its vector rather than aliasing theta."""
    model = _build_model()
    rng = np.random.default_rng(2026)
    inputs = model.couple_inputs(1, model.sample_randomness(1, rng))
    field = inputs.fine.conductivity
    values = field.vec.FV().NumPy().copy()
    theta = model.spde_sampler.solution.components[1].vec.FV().NumPy().copy()
    config = model.spde_sampler.config
    assert np.allclose(
        values,
        np.exp(config.mean_log_conductivity + config.standard_deviation * theta),
    )

    later_inputs = model.couple_inputs(1, model.sample_randomness(1, rng))
    assert later_inputs.fine.conductivity is not field
    assert not np.allclose(later_inputs.fine.conductivity.vec.FV().NumPy(), values)
    assert np.array_equal(field.vec.FV().NumPy(), values)


@pytest.mark.parametrize("extra_refinements", [0, 1])
def test_reference_conductivity_transfers_to_both_darcy_meshes(extra_refinements):
    """Project the same positive sample without changing its source vector."""
    model = _build_model(spde_extra_refinements=extra_refinements)
    rng = np.random.default_rng(2026)
    inputs = model.couple_inputs(1, model.sample_randomness(1, rng))
    original_values = inputs.fine.conductivity.vec.FV().NumPy().copy()
    for level_index in (0, 1):
        system = model.build_linear_system(level_index, inputs.fine)
        darcy_level = model.levels[level_index]
        values = darcy_level.conductivity.vec.FV().NumPy()
        assert values.shape == (darcy_level.conductivity.space.ndof,)
        assert np.all(np.isfinite(values))
        assert np.all(values > 0.0)
        assert system.A.shape == (len(darcy_level.level.free_ids),) * 2
    assert np.array_equal(inputs.fine.conductivity.vec.FV().NumPy(), original_values)


@pytest.mark.parametrize("extra_refinements", [0, 1])
def test_spde_model_computes_a_nontrivial_correction(extra_refinements):
    """Run one complete SPDE sample and coupled Darcy correction."""
    model = _build_model(spde_extra_refinements=extra_refinements)
    correction = compute_sample_correction(
        model,
        fine_level=1,
        rng=np.random.default_rng(1234),
    )

    assert correction.fine_solve_result.success
    assert correction.coarse_solve_result is not None
    assert correction.coarse_solve_result.success
    assert correction.coarse_qoi is not None
    assert correction.fine_qoi > 0.0
    assert correction.coarse_qoi > 0.0
    assert np.isfinite(correction.value)
    assert not np.isclose(correction.value, 0.0, atol=1.0e-8)


def test_zero_log_field_scale_gives_unit_conductivity_and_unit_outflow():
    """The SPDE-to-Darcy workflow recovers Q=1 with deterministic kappa=1."""
    model = SPDEDarcyModel(
        ng.Mesh(unit_square.GenerateMesh(maxh=0.6)),
        n_refines=1,
        spde_config=SPDEConfig(
            inverse_correlation_scale=3.0,
            standard_deviation=0.0,
        ),
    )
    correction = compute_sample_correction(
        model, fine_level=1, rng=np.random.default_rng(1234),
    )
    assert correction.fine_qoi == pytest.approx(1.0)
    assert correction.coarse_qoi == pytest.approx(1.0)
    assert correction.value == pytest.approx(0.0, abs=1.0e-12)


def test_spde_model_reproduces_runner_estimates():
    """Rebuild mutable NGSolve state and reproduce correction values."""
    first_result = MLMCRunner(
        _build_model(),
        base_seed=42,
    ).run_fixed([2, 2])
    second_result = MLMCRunner(
        _build_model(),
        base_seed=42,
    ).run_fixed([2, 2])

    assert first_result.estimate == pytest.approx(second_result.estimate)
    for first_level, second_level in zip(
        first_result.level_results,
        second_result.level_results,
        strict=True,
    ):
        assert first_level.mean_correction == pytest.approx(
            second_level.mean_correction
        )
        assert first_level.sample_variance == pytest.approx(
            second_level.sample_variance
        )

"""Tests for the first example NGSolve multilevel Darcy model."""

import sys
from math import exp
from pathlib import Path

import numpy as np
import pytest


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from examples.models.ngsolve_darcy_constant_model import (  # noqa: E402
    ConstantLognormalDarcyInput,
    ConstantLognormalDarcyModel,
)
from mlmc_linear_systems.linear_solver import (  # noqa: E402
    solve_linear_system,
)
from mlmc_linear_systems.mlmc_correction import (  # noqa: E402
    compute_sample_correction,
)
from mlmc_linear_systems.mlmc_runner import MLMCRunner  # noqa: E402


@pytest.fixture
def darcy_model():
    """Build a small two-level Darcy hierarchy."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    return ConstantLognormalDarcyModel(
        coarse_mesh,
        n_refines=1,
        log_conductivity_mean=0.1,
        log_conductivity_standard_deviation=0.4,
    )


def _evaluate_qoi(
    model: ConstantLognormalDarcyModel,
    level: int,
    model_input: ConstantLognormalDarcyInput,
) -> float:
    """Build, solve, restore, and evaluate one model input."""
    system = model.build_linear_system(level, model_input)
    solve_result = solve_linear_system(system, method="direct")
    assert solve_result.success
    return model.quantity_of_interest(
        level,
        solve_result.solution,
        model_input,
    )


def test_model_pairs_each_physical_level_with_its_own_field(darcy_model):
    """Keep each NGSolve level and its mutable coefficient together."""
    assert len(darcy_model.levels) == darcy_model.hierarchy.nlevels
    assert len(
        {
            id(darcy_level.conductivity)
            for darcy_level in darcy_model.levels
        }
    ) == darcy_model.number_of_levels

    for darcy_level, level in zip(
        darcy_model.levels,
        darcy_model.hierarchy.levels,
        strict=True,
    ):
        assert darcy_level.level is level


def test_model_couples_one_input_across_adjacent_levels(darcy_model):
    """Use exactly one scalar conductivity for a correction pair."""
    randomness = 0.75
    inputs = darcy_model.couple_inputs(1, randomness)

    assert inputs.coarse is inputs.fine
    assert inputs.fine.standard_normal == randomness
    assert inputs.fine.conductivity == pytest.approx(
        exp(0.1 + 0.4 * randomness)
    )

    level_zero_inputs = darcy_model.couple_inputs(0, randomness)
    assert level_zero_inputs.coarse is None


@pytest.mark.parametrize("level_index", [0, 1])
def test_constant_conductivity_gives_exact_outward_flux(darcy_model, level_index):
    """Recover p=1-x and Q=kappa for either mesh and different samples."""
    first_input = darcy_model.couple_inputs(1, 0.0).fine
    second_input = darcy_model.couple_inputs(1, 1.0).fine

    first_qoi = _evaluate_qoi(darcy_model, level_index, first_input)
    second_qoi = _evaluate_qoi(darcy_model, level_index, second_input)

    assert first_qoi == pytest.approx(
        first_input.conductivity,
        rel=1.0e-11,
        abs=1.0e-13,
    )
    assert second_qoi == pytest.approx(
        second_input.conductivity,
        rel=1.0e-11,
        abs=1.0e-13,
    )
    conductivity_values = (
        darcy_model.levels[level_index].conductivity.vec.FV().NumPy()
    )
    assert np.allclose(
        conductivity_values,
        second_input.conductivity,
    )
    level = darcy_model.levels[level_index].level
    assert ng.Integrate((level.gfu - (1.0 - ng.x))**2, level.mesh) < 1.0e-20
    coefficients = level.gfu.vec.FV().NumPy()
    assert np.allclose(coefficients[level.dirichlet_ids("left")], 1.0)
    assert np.allclose(coefficients[level.dirichlet_ids("right")], 0.0)


def test_model_computes_a_coupled_sample_correction(darcy_model):
    """Run the complete one-sample correction workflow."""
    correction = compute_sample_correction(
        darcy_model,
        fine_level=1,
        rng=np.random.default_rng(1234),
    )

    assert correction.fine_solve_result.success
    assert correction.coarse_solve_result is not None
    assert correction.coarse_solve_result.success
    assert correction.coarse_qoi is not None
    assert correction.value == pytest.approx(
        correction.fine_qoi - correction.coarse_qoi
    )
    assert correction.fine_qoi > 0.0
    assert correction.value == pytest.approx(0.0, abs=1.0e-12)


def test_outflow_is_normalized_by_boundary_length():
    """A height-two rectangle has total flux 2*kappa but mean flux kappa."""
    from netgen.geom2d import SplineGeometry

    geometry = SplineGeometry()
    geometry.AddRectangle(
        (0.0, 0.0), (1.0, 2.0),
        bcs=["bottom", "right", "top", "left"],
    )
    model = ConstantLognormalDarcyModel(
        ng.Mesh(geometry.GenerateMesh(maxh=0.5)),
        n_refines=0,
    )
    model_input = model.couple_inputs(0, 0.75).fine
    assert model.levels[0].outflow_measure == pytest.approx(2.0)
    assert _evaluate_qoi(model, 0, model_input) == pytest.approx(
        model_input.conductivity
    )


def test_model_runs_through_the_mlmc_runner(darcy_model):
    """Accumulate correction statistics through the public runner."""
    runner = MLMCRunner(
        darcy_model,
        base_seed=2026,
    )

    result = runner.run_fixed([2, 2])

    assert result.finest_level == 1
    assert tuple(
        level_result.sample_count
        for level_result in result.level_results
    ) == (2, 2)
    assert np.isfinite(result.estimate)
    assert np.isfinite(result.estimator_variance)

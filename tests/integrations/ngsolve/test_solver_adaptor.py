"""Tests for adapting NGSolve levels to the core solver interface."""

import numpy as np
import pytest
from scipy import sparse


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

from mlmc_linear_systems.integrations.ngsolve.level import Level  # noqa: E402
from mlmc_linear_systems.integrations.ngsolve.solver_adaptor import (  # noqa: E402
    build_free_dof_linear_system,
    restore_free_dof_solution,
)
from mlmc_linear_systems.linear_solver import (  # noqa: E402
    solve_linear_system,
)


@pytest.fixture
def dirichlet_level():
    """Assemble a level with nonhomogeneous left and right boundaries."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    space = ng.H1(
        mesh,
        order=1,
        dirichlet="left|right",
    )
    trial, test = space.TnT()

    form = ng.BilinearForm(space)
    form += (
        ng.InnerProduct(ng.grad(trial), ng.grad(test))
        + trial * test
    ) * ng.dx
    form.Assemble()

    right_hand_side = ng.LinearForm(space)
    right_hand_side += test * ng.dx
    right_hand_side.Assemble()

    return Level.from_forms(
        mesh,
        space,
        form,
        right_hand_side,
        dirichlet="left|right",
        dirichlet_value={
            "left": 1.0,
            "right": 2.0,
        },
    )


def test_build_free_dof_linear_system_reduces_matrix_and_rhs(
    dirichlet_level,
):
    """Extract free equations with boundary lifting and a zero start."""
    level = dirichlet_level
    coefficients = level.gfu.vec.FV().NumPy()
    coefficients[level.free_ids] = 0.25

    system = build_free_dof_linear_system(level)

    boundary_lift = np.zeros(level.ndof)
    level.enforce_dirichlet(boundary_lift)
    expected_right_hand_side = (
        level.f.vec.FV().NumPy() - level.A_csr @ boundary_lift
    )[level.free_ids]
    expected_matrix = level.A_csr[level.free_ids][:, level.free_ids]

    assert sparse.isspmatrix_csr(system.A)
    assert np.allclose(system.A.toarray(), expected_matrix.toarray())
    assert np.allclose(system.b, expected_right_hand_side)
    assert np.allclose(system.x0, 0.0)
    assert np.allclose(coefficients[level.free_ids], 0.25)


def test_build_free_dof_linear_system_can_use_current_warm_start(
    dirichlet_level,
):
    """Copy the current free coefficients only when explicitly requested."""
    level = dirichlet_level
    coefficients = level.gfu.vec.FV().NumPy()
    coefficients[level.free_ids] = 0.25

    system = build_free_dof_linear_system(
        level,
        initial_guess_policy="current",
    )

    assert np.allclose(system.x0, 0.25)

    coefficients[level.free_ids] = 0.75
    assert np.allclose(system.x0, 0.25)


def test_build_free_dof_linear_system_rejects_unknown_guess_policy(
    dirichlet_level,
):
    """Reject policies whose initial-guess behavior is undefined."""
    with pytest.raises(ValueError, match="must be 'zero' or 'current'"):
        build_free_dof_linear_system(
            dirichlet_level,
            initial_guess_policy="previous",  # type: ignore[arg-type]
        )


def test_restore_free_dof_solution_populates_full_grid_function(
    dirichlet_level,
):
    """Restore free values while enforcing configured boundary values."""
    level = dirichlet_level
    solution = np.linspace(0.25, 0.75, level.free_ids.size)

    restored = restore_free_dof_solution(level, solution)
    coefficients = restored.vec.FV().NumPy()

    assert restored is level.gfu
    assert np.allclose(coefficients[level.free_ids], solution)
    assert np.allclose(coefficients[level.dirichlet_ids("left")], 1.0)
    assert np.allclose(coefficients[level.dirichlet_ids("right")], 2.0)


def test_restore_free_dof_solution_validates_reduced_shape(
    dirichlet_level,
):
    """Require one solution value for every free degree of freedom."""
    level = dirichlet_level

    with pytest.raises(ValueError, match="one entry per free DOF"):
        restore_free_dof_solution(
            level,
            np.zeros(level.free_ids.size + 1),
        )


@pytest.mark.parametrize("method", ["direct", "cg"])
def test_core_solver_round_trip_matches_native_ngsolve_solution(
    dirichlet_level,
    method,
):
    """Solve through the adaptor and match a native NGSolve solve."""
    level = dirichlet_level

    expected = ng.GridFunction(level.fes)
    level.enforce_dirichlet(expected.vec)
    native_residual = level.f.vec.CreateVector()
    native_residual.data = level.f.vec - level.a.mat * expected.vec
    expected.vec.data += (
        level.a.mat.Inverse(freedofs=level.fes.FreeDofs())
        * native_residual
    )

    system = build_free_dof_linear_system(level)
    result = solve_linear_system(
        system,
        method=method,
        relative_tolerance=1.0e-12,
        maximum_iterations=5 * level.free_ids.size,
    )
    restored = restore_free_dof_solution(level, result.solution)

    full_residual = level.f.vec.FV().NumPy() - (
        level.A_csr @ restored.vec.FV().NumPy()
    )

    assert result.success
    assert np.allclose(
        restored.vec.FV().NumPy(),
        expected.vec.FV().NumPy(),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert np.linalg.norm(full_residual[level.free_ids]) < 1.0e-10

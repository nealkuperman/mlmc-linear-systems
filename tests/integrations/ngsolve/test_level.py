"""Tests for the initial NGSolve finite element level abstraction."""

import numpy as np
import pytest
from scipy import sparse


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

from mlmc_linear_systems.integrations.ngsolve.level import (  # noqa: E402
    Level,
    apply_dirichlet,
)


def _assemble_forms(mesh, *, dirichlet="left|right"):
    """Create one finite element space and its assembled forms."""
    fes = ng.H1(
        mesh,
        order=1,
        dirichlet=dirichlet,
    )
    trial, test = fes.TnT()

    a = ng.BilinearForm(fes)
    a += (
        ng.InnerProduct(ng.grad(trial), ng.grad(test))
        + trial * test
    ) * ng.dx
    a.Assemble()

    f = ng.LinearForm(fes)
    f += test * ng.dx
    f.Assemble()
    return fes, a, f


def test_from_forms_constructs_coarsest_level_state():
    """Create solution storage and a complete free/fixed DOF partition."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(mesh)

    level = Level.from_forms(mesh, fes, a, f)

    assert level.mesh is mesh
    assert level.fes is fes
    assert level.a is a
    assert level.f is f
    assert level.ndof == fes.ndof
    assert level.gfu.space is fes
    assert level.P is None
    assert level.PT is None

    all_ids = np.sort(
        np.concatenate((level.free_ids, level.fixed_ids))
    )
    assert np.array_equal(all_ids, np.arange(fes.ndof))
    assert np.intersect1d(level.free_ids, level.fixed_ids).size == 0


def test_refined_mesh_history_does_not_imply_stored_transfers():
    """Distinguish mesh refinement history from stored transfer operators."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)

    assert Level.has_coarser_mesh_level(fes)

    level = Level.from_forms(mesh, fes, a, f)

    assert not level.has_transfer
    assert level.P is None
    assert level.PT is None


def test_from_forms_rejects_unimplemented_automatic_prolongation():
    """Keep the future option explicit without building an unsafe transfer."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)

    with pytest.raises(
        NotImplementedError,
        match="not yet implemented",
    ):
        Level.from_forms(
            mesh,
            fes,
            a,
            f,
            build_prolongation=True,
        )


def test_from_forms_stores_explicit_transfer_and_builds_transpose():
    """Accept a caller-supplied prolongation and construct its transpose."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)
    prolongation = fes.Prolongation().CreateMatrix(mesh.levels - 1)

    level = Level.from_forms(mesh, fes, a, f, P=prolongation)

    assert level.has_transfer
    assert level.P is prolongation
    assert level.PT is not None
    assert level.PT.shape == level.P.shape[::-1]


def test_from_forms_rejects_transfer_with_wrong_fine_dimension():
    """Require prolongation rows to match the current level's DOFs."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)
    prolongation = fes.Prolongation().CreateMatrix(mesh.levels - 1)
    wrong_prolongation = prolongation.CreateTranspose()

    with pytest.raises(ValueError, match="one row per DOF"):
        Level.from_forms(mesh, fes, a, f, P=wrong_prolongation)


def test_from_forms_rejects_restriction_without_prolongation():
    """Keep transfer operators as a complete P and PT pair."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)
    prolongation = fes.Prolongation().CreateMatrix(mesh.levels - 1)

    with pytest.raises(ValueError, match="both be provided"):
        Level.from_forms(
            mesh,
            fes,
            a,
            f,
            PT=prolongation.CreateTranspose(),
        )


def test_from_forms_rejects_restriction_with_wrong_shape():
    """Require restriction dimensions to be the transpose of prolongation."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    mesh.Refine()
    fes, a, f = _assemble_forms(mesh)
    prolongation = fes.Prolongation().CreateMatrix(mesh.levels - 1)

    with pytest.raises(ValueError, match="transposed shape"):
        Level.from_forms(
            mesh,
            fes,
            a,
            f,
            P=prolongation,
            PT=prolongation,
        )


def test_csr_matrix_is_cached_until_level_is_refreshed():
    """Reuse a conversion and rebuild it only after cache invalidation."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(mesh)
    level = Level.from_forms(mesh, fes, a, f)

    first_matrix = level.A_csr
    cached_matrix = level.A_csr

    assert sparse.isspmatrix_csr(first_matrix)
    assert cached_matrix is first_matrix

    level.refresh()
    rebuilt_matrix = level.A_csr

    assert rebuilt_matrix is not first_matrix
    assert np.allclose(
        rebuilt_matrix.toarray(),
        first_matrix.toarray(),
    )


def test_reassemble_operator_updates_matrix_without_changing_rhs():
    """Update a sampled operator without overwriting a discrete RHS."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes = ng.H1(mesh, order=1, dirichlet="left|right")
    trial, test = fes.TnT()
    coefficient = ng.Parameter(1.0)

    a = ng.BilinearForm(fes)
    a += (
        ng.InnerProduct(ng.grad(trial), ng.grad(test))
        + coefficient * trial * test
    ) * ng.dx
    f = ng.LinearForm(fes)
    f += coefficient * test * ng.dx
    a.Assemble()
    f.Assemble()

    level = Level.from_forms(mesh, fes, a, f)
    first_matrix = level.A_csr
    sampled_right_hand_side = np.linspace(1.0, 2.0, fes.ndof)
    level.f.vec.FV().NumPy()[:] = sampled_right_hand_side

    coefficient.Set(2.0)
    level.reassemble_operator()

    second_matrix = level.A_csr
    assert second_matrix is not first_matrix
    assert not np.allclose(
        second_matrix.toarray(),
        first_matrix.toarray(),
    )
    assert np.allclose(
        level.f.vec.FV().NumPy(),
        sampled_right_hand_side,
    )


def test_reassemble_right_hand_side_uses_updated_coefficient_data():
    """Rebuild the RHS intentionally from a mutated form coefficient."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes = ng.H1(mesh, order=1, dirichlet="left|right")
    trial, test = fes.TnT()
    coefficient = ng.Parameter(1.0)

    a = ng.BilinearForm(fes)
    a += (
        ng.InnerProduct(ng.grad(trial), ng.grad(test))
        + trial * test
    ) * ng.dx
    f = ng.LinearForm(fes)
    f += coefficient * test * ng.dx
    a.Assemble()
    f.Assemble()

    level = Level.from_forms(mesh, fes, a, f)
    first_right_hand_side = level.f.vec.FV().NumPy().copy()

    coefficient.Set(2.0)
    level.reassemble_right_hand_side()

    assert not np.allclose(
        level.f.vec.FV().NumPy(),
        first_right_hand_side,
    )


def test_scalar_dirichlet_value_changes_only_fixed_dofs():
    """Apply one boundary value without changing interior coefficients."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(mesh)
    level = Level.from_forms(
        mesh,
        fes,
        a,
        f,
        dirichlet_value=3.0,
        dirichlet="left|right",
    )
    coefficients = level.gfu.vec.FV().NumPy()
    coefficients[:] = -2.0

    level.enforce_dirichlet()

    assert np.all(coefficients[level.fixed_ids] == 3.0)
    assert np.all(coefficients[level.free_ids] == -2.0)


def test_named_dirichlet_values_are_applied_to_matching_boundaries():
    """Assign distinct values to the left and right fixed boundaries."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(mesh)
    level = Level.from_forms(
        mesh,
        fes,
        a,
        f,
        dirichlet_value={
            "left": 1.0,
            "right": 0.0,
        },
        dirichlet="left|right",
    )

    left_ids = level.dirichlet_ids("left")
    right_ids = level.dirichlet_ids("right")
    assert left_ids.size > 0
    assert right_ids.size > 0

    level.set_initial_guess(2.0)
    coefficients = level.gfu.vec.FV().NumPy()

    assert np.all(coefficients[left_ids] == 1.0)
    assert np.all(coefficients[right_ids] == 0.0)
    assert np.all(coefficients[level.free_ids] == 2.0)


def test_apply_dirichlet_accepts_one_value_per_selected_dof():
    """Assign an ordered array to selected entries of a NumPy vector."""
    vector = np.full(5, -1.0)
    fixed_ids = np.array([0, 2, 4])
    boundary_values = np.array([1.0, 1.5, 2.0])

    returned_vector = apply_dirichlet(
        vector,
        fixed_ids,
        boundary_values,
    )

    assert returned_vector is vector
    assert np.array_equal(vector, [1.0, -1.0, 1.5, -1.0, 2.0])


def test_apply_dirichlet_rejects_array_with_wrong_shape():
    """Require exactly one array entry per selected fixed DOF."""
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        apply_dirichlet(
            np.zeros(4),
            np.array([0, 3]),
            np.array([1.0, 2.0, 3.0]),
        )


def test_apply_dirichlet_rejects_list_target():
    """Reject targets that cannot guarantee in-place NumPy assignment."""
    with pytest.raises(TypeError, match="BaseVector or NumPy array"):
        apply_dirichlet(  # type: ignore[arg-type]
            [0.0, 0.0],
            np.array([0]),
            1.0,
        )


def test_named_boundary_accepts_spatial_coefficient_function():
    """Evaluate varying physical-coordinate data on one boundary."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(mesh)
    level = Level.from_forms(
        mesh,
        fes,
        a,
        f,
        dirichlet_value={
            "left": 1.0,
            "right": ng.y,
        },
        dirichlet="left|right",
    )
    right_ids = level.dirichlet_ids("right")

    expected = ng.GridFunction(fes)
    expected.Set(
        ng.y,
        definedon=mesh.Boundaries("right"),
    )

    level.set_initial_guess(2.0)
    coefficients = level.gfu.vec.FV().NumPy()

    assert np.allclose(
        coefficients[right_ids],
        expected.vec.FV().NumPy()[right_ids],
    )
    assert np.ptp(coefficients[right_ids]) > 0.0
    assert np.all(coefficients[level.free_ids] == 2.0)


def test_conflicting_values_on_shared_boundary_dof_are_rejected():
    """Reject incompatible conditions where named boundaries intersect."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    fes, a, f = _assemble_forms(
        mesh,
        dirichlet="left|top",
    )
    level = Level.from_forms(
        mesh,
        fes,
        a,
        f,
        dirichlet="left|top",
    )

    with pytest.raises(ValueError, match="conflicting"):
        level.enforce_dirichlet(
            values={
                "left": 0.0,
                "top": 1.0,
            }
        )

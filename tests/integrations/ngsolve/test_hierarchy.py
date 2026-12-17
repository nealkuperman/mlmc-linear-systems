"""Tests for reusable NGSolve finite-element hierarchies."""

import numpy as np
import pytest


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

from mlmc_linear_systems.integrations.ngsolve.hierarchy import (  # noqa: E402
    H1FESpaceFactory,
    MultigridHierarchy,
    build_form_setup,
    build_hierarchy,
)


def _reaction_diffusion_setup():
    """Return unassembled scalar reaction-diffusion forms."""

    def bilinear(a, trial, test):
        a += (
            ng.grad(trial) * ng.grad(test)
            + trial * test
        ) * ng.dx

    def linear(f, trial, test):
        f += test * ng.dx

    return build_form_setup(
        bilinear=bilinear,
        linear=linear,
    )


def test_h1_fespace_factory_validates_polynomial_order():
    """Reject nonpositive and nonintegral H1 orders."""
    with pytest.raises(ValueError, match="at least one"):
        H1FESpaceFactory(order=0)

    with pytest.raises(TypeError, match="integer"):
        H1FESpaceFactory(order=1.5)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="integer"):
        H1FESpaceFactory(order=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_refines", [True, 1.5])
def test_hierarchy_requires_an_integral_refinement_count(n_refines):
    """Reject booleans and nonintegral refinement counts."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))

    with pytest.raises(TypeError, match="integer"):
        build_hierarchy(
            coarse_mesh,
            _reaction_diffusion_setup(),
            H1FESpaceFactory(),
            n_refines=n_refines,
        )


def test_hierarchy_rejects_negative_refinement_count():
    """Require a nonnegative number of refinements."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))

    with pytest.raises(ValueError, match="nonnegative"):
        build_hierarchy(
            coarse_mesh,
            _reaction_diffusion_setup(),
            H1FESpaceFactory(),
            n_refines=-1,
        )


def test_hierarchy_without_transfers_preserves_input_and_stored_levels():
    """Build independent all-Neumann H1 levels without transfer storage."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    original_state = (
        coarse_mesh.ne,
        coarse_mesh.nv,
        coarse_mesh.levels,
    )

    hierarchy = build_hierarchy(
        coarse_mesh,
        _reaction_diffusion_setup(),
        H1FESpaceFactory(),
        n_refines=2,
        build_transfers=False,
    )

    assert isinstance(hierarchy.levels, tuple)
    assert hierarchy.nlevels == 3
    assert (
        coarse_mesh.ne,
        coarse_mesh.nv,
        coarse_mesh.levels,
    ) == original_state
    assert len({id(level.mesh) for level in hierarchy.levels}) == 3

    for level in hierarchy.levels:
        assert level.P is None
        assert level.PT is None
        assert level.fixed_ids.size == 0
        assert level.a.mat.shape == (level.fes.ndof, level.fes.ndof)


@pytest.mark.parametrize("order", [1, 2])
def test_hierarchy_builds_full_adjacent_transfer_matrices(order):
    """Build compatible first- and higher-order H1 transfers."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    hierarchy = build_hierarchy(
        coarse_mesh,
        _reaction_diffusion_setup(),
        H1FESpaceFactory(order=order),
        n_refines=2,
        build_transfers=True,
    )

    assert hierarchy.coarsest.P is None
    assert hierarchy.coarsest.PT is None

    coefficient = (
        ng.x + 2 * ng.y
        if order == 1
        else ng.x * ng.x + 2 * ng.y
    )

    for level_index in range(1, hierarchy.nlevels):
        coarse_level = hierarchy.levels[level_index - 1]
        fine_level = hierarchy.levels[level_index]
        prolongation = fine_level.P
        restriction = fine_level.PT

        assert prolongation is not None
        assert restriction is not None
        assert prolongation.shape == (
            fine_level.fes.ndof,
            coarse_level.fes.ndof,
        )
        assert restriction.shape == prolongation.shape[::-1]

        coarse_function = ng.GridFunction(coarse_level.fes)
        fine_function = ng.GridFunction(fine_level.fes)
        coarse_function.Set(coefficient)
        fine_function.Set(coefficient)

        prolonged = fine_function.vec.CreateVector()
        prolonged.data = prolongation * coarse_function.vec

        assert np.allclose(
            prolonged.FV().NumPy(),
            fine_function.vec.FV().NumPy(),
            atol=1.0e-11,
        )


def test_hierarchy_rejects_transfer_between_wrong_adjacent_levels():
    """Validate transfer dimensions against both neighboring levels."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    hierarchy = build_hierarchy(
        coarse_mesh,
        _reaction_diffusion_setup(),
        H1FESpaceFactory(),
        n_refines=1,
        build_transfers=True,
    )
    fine_level = hierarchy.finest
    prolongation = fine_level.P
    restriction = fine_level.PT
    assert prolongation is not None
    assert restriction is not None

    fine_level.P = restriction
    fine_level.PT = prolongation

    with pytest.raises(ValueError, match="must map level 0 to level 1"):
        MultigridHierarchy(hierarchy.levels)


def test_custom_space_factory_removes_h1_requirement():
    """Use the generic hierarchy builder with discontinuous L2 spaces."""

    class L2SpaceFactory:
        dirichlet = ""

        def __init__(self):
            self.transfer_requests: list[bool] = []

        def __call__(self, mesh, *, for_transfer=False):
            self.transfer_requests.append(for_transfer)
            return ng.L2(mesh, order=0)

    def bilinear(a, trial, test):
        a += trial * test * ng.dx

    factory = L2SpaceFactory()
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    hierarchy = build_hierarchy(
        coarse_mesh,
        build_form_setup(bilinear=bilinear),
        factory,
        n_refines=1,
    )

    assert hierarchy.nlevels == 2
    assert factory.transfer_requests == [False, False]
    assert all(level.fixed_ids.size == 0 for level in hierarchy.levels)
    assert all(level.P is None for level in hierarchy.levels)


def test_hierarchy_rejects_shared_array_dirichlet_values():
    """Keep per-DOF arrays restricted to individual Level objects."""
    coarse_mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))

    with pytest.raises(TypeError, match="Per-DOF arrays"):
        build_hierarchy(
            coarse_mesh,
            _reaction_diffusion_setup(),
            H1FESpaceFactory(),
            n_refines=1,
            dirichlet_value=np.array([0.0, 1.0]),  # type: ignore[arg-type]
        )

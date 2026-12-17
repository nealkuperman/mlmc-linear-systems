"""Tests for conversion between NGSolve and SciPy matrix formats."""

import numpy as np
import pytest
from scipy import sparse


ng = pytest.importorskip("ngsolve")
unit_square = pytest.importorskip("netgen.geom2d").unit_square

from mlmc_linear_systems.integrations.ngsolve.conversion import (  # noqa: E402
    bilinear_form_to_csr,
    ng_matrix_to_csr,
)


@pytest.fixture
def assembled_form():
    """Assemble a small positive-definite NGSolve bilinear form."""
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.5))
    space = ng.H1(mesh, order=1)
    trial, test = space.TnT()

    form = ng.BilinearForm(space)
    form += (
        ng.InnerProduct(ng.grad(trial), ng.grad(test))
        + trial * test
    ) * ng.dx
    form.Assemble()
    return form, space


def test_ng_matrix_to_csr_preserves_shape_and_matrix_action(
    assembled_form,
):
    """Preserve matrix dimensions and matrix-vector products."""
    form, space = assembled_form
    converted = ng_matrix_to_csr(form.mat)

    assert sparse.isspmatrix_csr(converted)
    assert converted.shape == form.mat.shape

    values = np.linspace(1.0, 2.0, space.ndof)
    ng_input = ng.GridFunction(space).vec
    ng_input.FV().NumPy()[:] = values
    ng_output = ng_input.CreateVector()
    ng_output.data = form.mat * ng_input

    assert np.allclose(
        converted @ values,
        ng_output.FV().NumPy(),
    )


def test_bilinear_form_conversion_matches_matrix_conversion(
    assembled_form,
):
    """Delegate bilinear-form conversion to its assembled matrix."""
    form, _ = assembled_form

    from_form = bilinear_form_to_csr(form)
    from_matrix = ng_matrix_to_csr(form.mat)

    assert sparse.isspmatrix_csr(from_form)
    assert np.allclose(
        from_form.toarray(),
        from_matrix.toarray(),
    )

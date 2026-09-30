"""Shared NGSolve Darcy-level state for the teaching models."""

from dataclasses import dataclass

import ngsolve as ng
import numpy as np

from mlmc_linear_systems.integrations.ngsolve.level import Level
from mlmc_linear_systems.integrations.ngsolve.solver_adaptor import (
    build_free_dof_linear_system,
    restore_free_dof_solution,
)
from mlmc_linear_systems.linear_solver import LinearSystem


@dataclass
class DarcyLevel:
    """NGSolve state and operations for one physical Darcy level.

    The generic MLMC code never uses this class directly. It gives the Darcy
    teaching models one shared place to update a mesh-specific conductivity,
    reassemble the corresponding form, translate the NGSolve problem to the
    package-independent solver representation, and evaluate the boundary-average
    outward Darcy flux on the right boundary (the paper's equation (30)).

    Attributes
    ----------
    level_index
        Coarse-to-fine index of this physical Darcy discretization.
    level
        Package ``Level`` containing the pressure finite-element space,
        assembled forms, boundary data, and pressure ``GridFunction``.
    conductivity
        Mutable, mesh-specific conductivity ``GridFunction`` retained by the
        level's Darcy bilinear form.
    outflow_measure
        Length of the right boundary, used to normalize its flux integral.
    """

    level_index: int
    level: Level
    conductivity: ng.GridFunction
    outflow_measure: float

    def update_conductivity(
        self,
        coefficient: ng.CoefficientFunction,
    ) -> None:
        """Represent one physical conductivity and reassemble the operator."""
        self.conductivity.Set(coefficient)
        self.level.reassemble_operator()

    def build_linear_system(self) -> LinearSystem:
        """Convert this assembled NGSolve level to a free-DOF system."""
        return build_free_dof_linear_system(self.level)

    def evaluate_qoi(self, solution: np.ndarray) -> float:
        """Restore pressure and return boundary-average right-side outflow.

        For physical pressure ``p``, Darcy velocity is ``q = -kappa * grad(p)``.
        The QoI is ``integral_right(q dot n) / measure(right)``, with outward
        normal ``n``. Left pressure 1 and right pressure 0 drive positive
        right-side outflow. On the unit square, a constant conductivity gives
        ``p = 1 - x`` and ``Q = kappa``.

        ``BoundaryFromVolumeCF`` evaluates the volume conductivity and pressure
        gradient from the element adjacent to the exterior boundary. A plain
        boundary evaluation does not provide these volume-only values.
        This is a flux recovered from the primal H1 solution, not a separately
        solved, locally conservative HDiv Darcy velocity.
        """
        grid_function = restore_free_dof_solution(
            self.level,
            solution,
        )
        mesh = self.level.mesh
        boundary_flux = ng.BoundaryFromVolumeCF(
            -self.conductivity * ng.grad(grid_function)
        )
        normal = ng.specialcf.normal(mesh.dim)
        integral = float(
            ng.Integrate(
                ng.InnerProduct(boundary_flux, normal),
                mesh,
                ng.BND,
                definedon=mesh.Boundaries("right"),
            )
        )
        return integral / self.outflow_measure

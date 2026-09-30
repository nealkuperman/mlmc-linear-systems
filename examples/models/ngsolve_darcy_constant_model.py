"""A small NGSolve Darcy model for demonstrating the MLMC interface.

The model solves

    -div(kappa(omega) grad(u)) = 0

on the unit square with ``u = 1`` on the left, ``u = 0`` on the right, and
homogeneous Neumann conditions on the top and bottom. One standard-normal
value ``Z`` defines the spatially constant lognormal conductivity

    kappa(omega) = exp(mu + sigma Z).

For a positive MLMC correction level, the fine and coarse systems use the
same sampled value of ``Z`` and therefore the same conductivity. This is a
deliberately simple first step before replacing the scalar conductivity with
a spatially varying field sampled through an SPDE.

For this boundary-driven problem, a spatially constant conductivity gives the
exact pressure ``u(x, y) = 1 - x``. The boundary-average outward Darcy flux
on the right is therefore ``kappa(omega)`` for every discretization level.
The QoI is random, but positive-level corrections vanish up to roundoff.
Its expectation is ``exp(mu + sigma**2 / 2)``. Spatially varying conductivity
will also make the positive-level corrections nontrivial.

During hierarchy construction, ``form_setup()`` creates one conductivity
``GridFunction`` for each physical level and appends it to a temporary list.
The corresponding bilinear form retains that ``GridFunction`` as one of its
coefficient objects. After the hierarchy is complete, the model pairs each
stored package ``Level`` with the matching conductivity field in a
``DarcyLevel``. This pairing does not copy the ``GridFunction``: the temporary
list, the ``DarcyLevel``, and the bilinear form all refer to the same mutable
NGSolve object.

Consequently, ``DarcyLevel.update_conductivity()`` can call ``Set()`` on its
conductivity field and change that object in place. The model does not need to
replace an entry in a separate list, and the bilinear form does not need to be
reconstructed. Reassembling the form causes it to read the updated values from
the same retained ``GridFunction``. The temporary list is only needed to
preserve the creation order long enough to pair each field with its physical
level; afterward, ``ConstantLognormalDarcyModel.levels`` owns the persistent
``DarcyLevel`` wrappers and their field references.
"""

from dataclasses import dataclass
from math import exp

import ngsolve as ng
import numpy as np

from mlmc_linear_systems.integrations.ngsolve.hierarchy import (
    H1FESpaceFactory,
    build_hierarchy,
)
from mlmc_linear_systems.linear_solver import LinearSystem
from mlmc_linear_systems.mlmc_model import CoupledInputs

from .ngsolve_darcy_level import DarcyLevel


@dataclass(frozen=True)
class ConstantLognormalDarcyInput:
    """One level-independent realization of the Darcy conductivity.

    Attributes
    ----------
    standard_normal
        Sampled value ``Z`` from the standard-normal distribution.
    conductivity
        Positive conductivity ``exp(mu + sigma Z)`` used by both adjacent
        levels of one MLMC correction.
    """

    standard_normal: float
    conductivity: float


class ConstantLognormalDarcyModel:
    """Reusable NGSolve hierarchy with a scalar lognormal conductivity.

    Parameters
    ----------
    coarse_mesh
        Coarsest NGSolve mesh. ``build_hierarchy()`` copies it, so constructing
        the model does not refine the supplied mesh in place.
    n_refines
        Number of uniform refinements beyond the coarse mesh. The model has
        ``n_refines + 1`` levels.
    order
        Polynomial order of the scalar H1 finite-element spaces.
    log_conductivity_mean
        Mean ``mu`` of the normal random variable underlying the lognormal
        conductivity.
    log_conductivity_standard_deviation
        Standard deviation ``sigma`` of the underlying normal variable.

    Notes
    -----
    Every physical level owns a conductivity ``ng.GridFunction`` referenced
    by that level's bilinear form. The example-specific ``DarcyLevel`` wrapper
    groups that field with the corresponding package ``Level``.

    The model and its hierarchy contain mutable NGSolve state. A future
    process-parallel runner should construct one model instance per worker
    instead of sharing one instance across simultaneous samples.
    """

    def __init__(
        self,
        coarse_mesh: ng.Mesh,
        *,
        n_refines: int,
        order: int = 1,
        log_conductivity_mean: float = 0.0,
        log_conductivity_standard_deviation: float = 0.5,
    ) -> None:
        self.log_conductivity_mean = float(log_conductivity_mean)
        self.log_conductivity_standard_deviation = float(
            log_conductivity_standard_deviation
        )
        if self.log_conductivity_standard_deviation < 0.0:
            raise ValueError(
                "log_conductivity_standard_deviation must be nonnegative."
            )

        conductivity_fields: list[ng.GridFunction] = []

        def form_setup(fes):
            # This GridFunction belongs to this physical level. The bilinear
            # form retains it, so changing its coefficients changes the
            # conductivity used the next time the form is assembled.
            coefficient_space = ng.L2(fes.mesh, order=0)
            conductivity = ng.GridFunction(coefficient_space)
            conductivity.Set(ng.CoefficientFunction(1.0))
            conductivity_fields.append(conductivity)

            trial, test = fes.TnT()
            a = ng.BilinearForm(fes, symmetric=True)
            a += conductivity * ng.InnerProduct(
                ng.grad(trial),
                ng.grad(test),
            ) * ng.dx

            f = ng.LinearForm(fes)
            return a, f

        self.hierarchy = build_hierarchy(
            coarse_mesh,
            form_setup,
            H1FESpaceFactory(
                order=order,
                dirichlet="left|right",
            ),
            n_refines=n_refines,
            dirichlet_value={
                "left": 1.0,
                "right": 0.0,
            },
        )

        if len(conductivity_fields) != self.hierarchy.nlevels:
            raise RuntimeError(
                "Expected one conductivity field per physical level."
            )

        darcy_levels: list[DarcyLevel] = []

        for level_index, level in enumerate(self.hierarchy.levels):
            conductivity = conductivity_fields[level_index]
            outflow_measure = float(
                ng.Integrate(
                    1.0, level.mesh, ng.BND,
                    definedon=level.mesh.Boundaries("right"),
                )
            )
            darcy_level = DarcyLevel(
                level_index=level_index,
                level=level,
                conductivity=conductivity,
                outflow_measure=outflow_measure,
            )
            darcy_levels.append(darcy_level)

        self.levels = tuple(darcy_levels)

    def _validate_level(self, level: int) -> None:
        """Validate one level index."""
        if level < 0 or level >= self.number_of_levels:
            raise ValueError(
                f"level must be between 0 and "
                f"{self.number_of_levels - 1}."
            )

    def _get_level(self, level: int) -> DarcyLevel:
        """Return one level from the stored coarse-to-fine hierarchy."""
        self._validate_level(level)
        return self.levels[level]

    @property
    def number_of_levels(self) -> int:
        """Return the number of available physical discretization levels."""
        return len(self.levels)

    def sample_randomness(
        self,
        fine_level: int,
        rng: np.random.Generator,
    ) -> float:
        """Draw the standard-normal value shared by one level pair."""
        self._validate_level(fine_level)
        return float(rng.normal())

    def couple_inputs(
        self,
        fine_level: int,
        randomness: float,
    ) -> CoupledInputs[ConstantLognormalDarcyInput]:
        """Give adjacent levels the same lognormal conductivity."""
        self._validate_level(fine_level)
        standard_normal = float(randomness)
        conductivity = exp(
            self.log_conductivity_mean
            + self.log_conductivity_standard_deviation * standard_normal
        )
        model_input = ConstantLognormalDarcyInput(
            standard_normal=standard_normal,
            conductivity=conductivity,
        )

        if fine_level == 0:
            return CoupledInputs(fine=model_input, coarse=None)

        return CoupledInputs(
            fine=model_input,
            coarse=model_input,
        )

    def build_linear_system(
        self,
        level: int,
        model_input: ConstantLognormalDarcyInput,
    ) -> LinearSystem:
        """Reassemble and adapt one sampled Darcy system."""
        darcy_level = self._get_level(level)
        constant_conductivity = ng.CoefficientFunction(
            model_input.conductivity
        )
        darcy_level.update_conductivity(constant_conductivity)
        return darcy_level.build_linear_system()

    def quantity_of_interest(
        self,
        level: int,
        solution: np.ndarray,
        model_input: ConstantLognormalDarcyInput,
    ) -> float:
        """Restore pressure and return the boundary-average outward flux."""
        darcy_level = self._get_level(level)
        return darcy_level.evaluate_qoi(solution)

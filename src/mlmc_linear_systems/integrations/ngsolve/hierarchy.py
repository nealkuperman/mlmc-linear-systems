"""Build reusable NGSolve finite-element hierarchies."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, Protocol

import ngsolve as ng
from ngsolve import BilinearForm, FESpace, H1, LinearForm

from .level import Level


FormSetupFn = Callable[[FESpace], tuple[BilinearForm, LinearForm]]
HierarchyBoundaryValue = float | ng.CoefficientFunction
HierarchyDirichletValue = (
    HierarchyBoundaryValue
    | dict[str, HierarchyBoundaryValue]
)


class FESpaceFactory(Protocol):
    """Construct compatible finite-element spaces on hierarchy meshes.

    Implementations own the finite-element family, order, component layout,
    and essential-boundary configuration. The hierarchy requests an ordinary
    stored space with ``for_transfer=False`` and one persistent
    transfer-building space with ``for_transfer=True``.

    The ``dirichlet`` attribute records the boundary pattern used by
    ``Level`` when it applies a shared coefficient function as boundary data.
    The current boundary-value support is primarily intended for scalar H1
    spaces.
    """

    @property
    def dirichlet(self) -> str:
        """Boundary pattern used for essential conditions."""
        ...

    def __call__(
        self,
        mesh: ng.Mesh,
        *,
        for_transfer: bool = False,
    ) -> FESpace:
        """Construct one finite-element space on ``mesh``."""
        ...


@dataclass(frozen=True)
class H1FESpaceFactory:
    """Construct scalar H1 spaces for stored levels and transfers.

    High-order polynomial-preserving prolongation is enabled only for the
    persistent transfer-building space. NGSolve currently requires a
    compatible simplicial mesh, bisection refinement, and uniform polynomial
    order for this high-order transfer.
    """

    order: int = 1
    dirichlet: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.order, bool) or not isinstance(self.order, int):
            raise TypeError("order must be an integer.")
        if self.order < 1:
            raise ValueError("order must be at least one.")

    def __call__(
        self,
        mesh: ng.Mesh,
        *,
        for_transfer: bool = False,
    ) -> FESpace:
        """Construct an H1 space with the configured order and boundaries."""
        return H1(
            mesh,
            order=self.order,
            dirichlet=self.dirichlet,
            hoprolongation=for_transfer and self.order > 1,
        )


def build_form_setup(
    *,
    bilinear: Callable[[BilinearForm, object, object], None] | None = None,
    linear: Callable[[LinearForm, object, object], None] | None = None,
) -> FormSetupFn:
    """Build a form factory from bilinear and linear integrator callbacks.

    Parameters
    ----------
    bilinear : callable(a, u, v), optional
        Receives an empty ``BilinearForm`` and the trial/test functions from
        ``u, v = fes.TnT()``.
    linear : callable(f, u, v), optional
        Receives an empty LinearForm and the same ``u, v``.

    Returns
    -------
    setup
        Callable ``setup(fes) -> (a, f)`` (unassembled).

    Notes
    -----
    ``build_hierarchy`` assembles both returned forms. A caller passing them
    directly to ``Level.from_forms`` must assemble them first.
    """

    def setup(fes: FESpace) -> tuple[BilinearForm, LinearForm]:
        u, v = fes.TnT()
        a = BilinearForm(fes)
        if bilinear is not None:
            bilinear(a, u, v)
        f = LinearForm(fes)
        if linear is not None:
            linear(f, u, v)
        return a, f

    return setup


def _validate_hierarchy_dirichlet_value(
    value: HierarchyDirichletValue,
) -> None:
    """Reject level-specific boundary arrays in a shared hierarchy spec."""
    boundary_values = value.values() if isinstance(value, dict) else (value,)

    for boundary_value in boundary_values:
        if not isinstance(
            boundary_value,
            (Real, ng.CoefficientFunction),
        ):
            raise TypeError(
                "Hierarchy Dirichlet values must be scalars or NGSolve "
                "CoefficientFunctions. Per-DOF arrays are supported by "
                "individual Level objects but not by build_hierarchy()."
            )


@dataclass(frozen=True)
class MultigridHierarchy:
    """Coarse-to-fine stack of multigrid levels.

    Attributes
    ----------
    levels
        Immutable sequence of ``Level`` instances ordered coarse
        (index 0) to fine (index -1). The sequence cannot be reordered or
        extended after construction, but the individual levels retain their
        mutable finite-element state.
    """

    levels: tuple[Level, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "levels", tuple(self.levels))

        if len(self.levels) < 1:
            raise ValueError("A multigrid hierarchy needs at least one level.")
        if self.levels[0].P is not None or self.levels[0].PT is not None:
            raise ValueError("Coarsest level (index 0) must have P = PT = None.")
        for i, lvl in enumerate(self.levels[1:], start=1):
            if (lvl.P is None) != (lvl.PT is None):
                raise ValueError(
                    f"Level {i} must provide both P and PT or neither."
                )
            if lvl.P is None or lvl.PT is None:
                continue

            coarse_level = self.levels[i - 1]
            expected_shape = (lvl.ndof, coarse_level.ndof)
            if lvl.P.shape != expected_shape:
                raise ValueError(
                    f"Level {i} P must map level {i - 1} to level {i}; "
                    f"expected shape {expected_shape}, but received "
                    f"{lvl.P.shape}."
                )
            if lvl.PT.shape != expected_shape[::-1]:
                raise ValueError(
                    f"Level {i} PT must map level {i} to level {i - 1}; "
                    f"expected shape {expected_shape[::-1]}, but received "
                    f"{lvl.PT.shape}."
                )

    @property
    def nlevels(self) -> int:
        return len(self.levels)

    @property
    def coarsest_idx(self) -> int:
        return 0

    @property
    def finest_idx(self) -> int:
        return self.nlevels - 1

    @property
    def finest(self) -> Level:
        return self.levels[-1]

    @property
    def coarsest(self) -> Level:
        return self.levels[0]

    def info(self) -> None:
        """Print ndof, matrix shapes, and transfer sizes per level."""
        print(
            f"  {'lev':>3}  {'ndof':>7}  {'A':>13}  "
            f"{'P(c->f)':>12}  {'nfree':>7}  {'nfixed':>6}"
        )
        print(
            f"  {'---':>3}  {'-------':>7}  {'-------------':>13}  "
            f"{'------------':>12}  {'-------':>7}  {'------':>6}"
        )
        for lev, level in enumerate(self.levels):
            a_shape = f"{level.a.mat.height}x{level.a.mat.width}"
            p_shape = (
                f"{level.P.height}x{level.P.width}"
                if level.P is not None
                else "-"
            )
            if lev == self.coarsest_idx:
                tag = "  (coarse)"
            elif lev == self.finest_idx:
                tag = "  (fine)"
            else:
                tag = ""
            print(
                f"  {lev:>3}  {level.fes.ndof:>7}  {a_shape:>13}  "
                f"{p_shape:>12}  {len(level.free_ids):>7}  "
                f"{len(level.fixed_ids):>6}{tag}"
            )


def build_hierarchy(
    coarse_mesh: ng.Mesh,
    form_setup: FormSetupFn,
    space_factory: FESpaceFactory,
    *,
    n_refines: int,
    dirichlet_value: HierarchyDirichletValue = 0.0,
    build_transfers: bool = False,
    verbose: bool = False,
) -> MultigridHierarchy:
    """Uniform refinement hierarchy with per-level forms and transfers.

    Parameters
    ----------
    coarse_mesh
        Starting mesh (copied; original unchanged).
    form_setup
        ``setup(fes) -> (a, f)`` from ``build_form_setup``.
    space_factory
        Callable that constructs compatible finite-element spaces on each
        mesh. It is called with ``for_transfer=False`` for stored levels and
        once with ``for_transfer=True`` for the persistent transfer-building
        space. ``H1FESpaceFactory`` provides the scalar H1 implementation.
    n_refines
        Number of refinements (>= 0); produces ``n_refines + 1`` levels.
    dirichlet_value
        Shared scalar, coefficient function, or named mapping stored on every
        level for boundary-condition enforcement. Per-DOF arrays are not
        accepted because their required lengths generally differ by level.
    build_transfers
        If ``True``, construct and store adjacent-level prolongation and
        restriction matrices. If ``False``, every level stores
        ``P = PT = None``.
    verbose
        Print ``info()`` after construction.

    Returns
    -------
    MultigridHierarchy

    Notes
    -----
    Each level assembles the same PDE on its mesh. The coarsest level always
    has no ``P`` or ``PT``. Finer levels store transfers only when
    ``build_transfers=True``.

    A pure diffusion problem with the default all-Neumann boundary treatment
    has a constant nullspace. Such a problem requires a compatible right-hand
    side and an explicit nullspace or mean-value treatment, or an additional
    coercive term such as a positive reaction term.

    ``n_refines=0`` produces one level containing only the initial
    coarse discretization. Each additional refinement adds one level.

    The default ``H1FESpaceFactory`` boundary pattern is empty. That leaves all
    boundary DOFs unconstrained, so homogeneous Neumann conditions arise
    naturally unless boundary terms are added to the linear form.
    """
    if isinstance(n_refines, bool) or not isinstance(n_refines, Integral):
        raise TypeError("n_refines must be an integer.")

    n_refines = int(n_refines)
    if n_refines < 0:
        raise ValueError("n_refines must be nonnegative.")

    _validate_hierarchy_dirichlet_value(dirichlet_value)

    working_mesh = ng.Mesh(coarse_mesh.ngmesh.Copy())
    levels: list[Level] = []
    transfer_fes = (
        space_factory(working_mesh, for_transfer=True)
        if build_transfers and n_refines > 0
        else None
    )
    current_P: ng.BaseMatrix | None = None

    for level_index in range(n_refines + 1):
        level_mesh = ng.Mesh(working_mesh.ngmesh.Copy())
        level_fes = space_factory(
            level_mesh,
            for_transfer=False,
        )
        a, f = form_setup(level_fes)
        a.Assemble()
        f.Assemble()

        if current_P is not None:
            previous_level = levels[-1]
            expected_shape = (
                level_fes.ndof,
                previous_level.fes.ndof,
            )
            actual_shape = (
                current_P.height,
                current_P.width,
            )
            if actual_shape != expected_shape:
                raise RuntimeError(
                    "The prolongation matrix is incompatible with the "
                    "adjacent stored spaces: expected shape "
                    f"{expected_shape}, but received {actual_shape}."
                )

        level = Level.from_forms(
            level_mesh,
            level_fes,
            a,
            f,
            P=current_P,
            PT=(
                current_P.CreateTranspose()
                if current_P is not None
                else None
            ),
            build_prolongation=False,
            dirichlet_value=dirichlet_value,
            dirichlet=space_factory.dirichlet,
        )
        levels.append(level)

        if level_index < n_refines:
            working_mesh.Refine()
            if transfer_fes is not None:
                transfer_fes.Update()
                current_P = (
                    transfer_fes
                    .Prolongation()
                    .CreateMatrix(working_mesh.levels - 1)
                )

    hierarchy = MultigridHierarchy(tuple(levels))
    if verbose:
        hierarchy.info()
    return hierarchy

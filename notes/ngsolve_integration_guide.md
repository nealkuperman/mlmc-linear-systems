# NGSolve concepts used by `mlmc-linear-systems`

This note introduces the NGSolve objects and data-access patterns used by the
optional NGSolve integration in this package. It is intended for users who
understand the finite-element method at a basic level but are not yet familiar
with NGSolve's Python interface.

The goal is not to document all of NGSolve. It is to explain enough NGSolve to
understand how this package constructs a finite-element level, converts it to a
generic linear system, solves it, and restores the solution.

## 1. The main objects

The following objects appear throughout the integration:

| Object | Purpose | Important stored data |
|---|---|---|
| `ng.Mesh` | NGSolve mesh on which the problem is discretized | elements, vertices, material labels, boundary labels |
| `ng.FESpace` | Finite-element space defined on a mesh | basis functions, DOF numbering, free/fixed DOF information |
| trial/test functions | Symbolic objects used to define variational forms | no solution coefficients |
| `ng.BilinearForm` | Discrete left-hand-side form | assembled matrix in `.mat` |
| `ng.LinearForm` | Discrete right-hand-side functional | assembled vector in `.vec` |
| `ng.GridFunction` | A finite-element function with stored coefficients | coefficient vector in `.vec` |
| `ng.BaseVector` | NGSolve vector storage | values accessible through NGSolve or a NumPy view |
| `Level` | Package representation of one assembled NGSolve level | mesh, space, forms, grid function, DOF indices, boundary data |
| `LinearSystem` | Package-independent algebraic problem | matrix `A`, right-hand side `b`, optional initial guess `x0` |

The usual flow is

```text
Mesh
  ↓
Finite-element space
  ↓
Assembled bilinear and linear forms
  ↓
Level
  ↓ build_free_dof_linear_system()
LinearSystem containing only free DOFs
  ↓ generic direct or iterative solver
NumPy solution array
  ↓ restore_free_dof_solution()
NGSolve GridFunction
```

## 2. Meshes and named boundaries

An NGSolve mesh contains both geometric information and region labels. For
example, the Netgen unit square has boundary names such as `left`, `right`,
`top`, and `bottom`.

```python
import ngsolve as ng
from netgen.geom2d import unit_square

mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.2))
print(mesh.GetBoundaries())
```

Named regions are selected with expressions such as

```python
mesh.Boundaries("left")
mesh.Boundaries("left|right")
```

The string is a regular-expression pattern, so `"left|right"` means left or
right.

Boundary names matter in two different places:

1. The finite-element space uses them to decide which DOFs are fixed.
2. Boundary values or boundary integrals use them to decide where data apply.

These operations are related, but they are not the same operation.

## 3. Finite-element spaces and degrees of freedom

A finite-element space defines the approximation space and its global DOF
numbering:

```python
fes = ng.H1(
    mesh,
    order=1,
    dirichlet="left|right",
)
```

Here:

- `H1` selects a continuous $H^1$-conforming space.
- `order=1` selects continuous piecewise-linear functions.
- `dirichlet="left|right"` marks DOFs on the left and right boundaries as
  constrained.

The total number of DOFs is

```python
fes.ndof
```

Importantly, `fes.ndof` includes both free and fixed DOFs. Declaring a
Dirichlet boundary does not remove its DOFs from the coefficient vector.

### Free and fixed DOFs

NGSolve provides a bit array:

```python
free_dofs = fes.FreeDofs()
```

For a global DOF index `i`:

```python
bool(free_dofs[i])
```

is `True` when the DOF is free and `False` when it is constrained.

The package converts this bit array into integer index arrays:

```python
level.free_ids
level.fixed_ids
```

The two arrays partition the global coefficient vector.

Free DOFs include:

- interior unknowns;
- unknowns on Neumann boundaries; and
- any other unconstrained finite-element coefficients.

Fixed DOFs contain the coefficients constrained by essential Dirichlet
conditions.

## 4. Trial functions, test functions, and grid functions

Trial and test functions are symbolic objects:

```python
trial, test = fes.TnT()
```

They are used to describe a variational form, for example

$$
a(u,v)
=
\int_\Omega k\nabla u\cdot\nabla v+cuv\,dx.
$$

They do not store a numerical solution.

A grid function does store finite-element coefficients:

```python
gfu = ng.GridFunction(fes)
```

Conceptually,

$$
u_h(x)=\sum_{j=1}^{n}U_j\phi_j(x),
$$

and `gfu.vec` stores the coefficient vector

$$
\mathbf{U}=(U_1,\ldots,U_n)^T.
$$

This is why the package stores a `GridFunction` in each `Level`: it provides
NGSolve-compatible storage for an initial guess and the reconstructed solution.

## 5. Bilinear and linear forms

A bilinear form defines the matrix-producing part of the weak problem:

```python
a = ng.BilinearForm(fes)
a += (
    k * ng.InnerProduct(ng.grad(trial), ng.grad(test))
    + reaction * trial * test
) * ng.dx
a.Assemble()
```

After assembly,

```python
a.mat
```

is the NGSolve matrix.

A linear form defines the right-hand side:

```python
f = ng.LinearForm(fes)
f += source * test * ng.dx
f.Assemble()
```

After assembly,

```python
f.vec
```

is the NGSolve right-hand-side vector.

The forms must be assembled after their integrators are defined and before
their matrix or vector data are used by `Level`.

## 6. Understanding `gfu.vec.FV().NumPy()`

Consider

```python
values = level.gfu.vec.FV().NumPy()
```

Each part has a role:

- `level.gfu` is the `GridFunction`.
- `.vec` accesses its NGSolve `BaseVector` of coefficients.
- `.FV()` exposes the vector as an NGSolve flat vector.
- `.NumPy()` returns a NumPy array that views the same underlying data.

The final array is normally a writable **view**, not an independent copy.
Therefore,

```python
values[:] = 0.0
```

changes the coefficients stored in `level.gfu`.

Likewise,

```python
values[level.free_ids] = 2.0
```

writes directly into the free entries of the grid function.

### Choosing the initial guess

By default, the solver adaptor creates a deterministic zero initial guess:

```python
system = build_free_dof_linear_system(level)
```

This avoids accidentally reusing a previous sample's solution when the same
`Level` is reassembled and solved repeatedly. To deliberately warm start from
the current grid function, request the `"current"` policy:

```python
system = build_free_dof_linear_system(
    level,
    initial_guess_policy="current",
)
```

For this policy, the adaptor:

1. Access the current coefficient vector stored by `level.gfu`.
2. Select the entries whose global indices are in `level.free_ids`.
3. Store a detached NumPy array in `LinearSystem.x0`.

The current free entries may instead contain:

- an initial guess set through `level.set_initial_guess()`;
- a previously restored solution; or
- values written directly through the NumPy view.

Because `level.free_ids` is an integer NumPy array, selecting
`values[level.free_ids]` already uses NumPy advanced indexing and returns a
copy. The additional `.copy()` is therefore defensive and makes the ownership
requirement explicit: `LinearSystem.x0` must not share writable storage with
the NGSolve grid function.

### A subtle NumPy indexing distinction

Basic slicing usually produces a view:

```python
all_values = level.gfu.vec.FV().NumPy()
slice_view = all_values[2:6]
slice_view[:] = 1.0  # modifies level.gfu
```

Integer-array indexing produces a copy:

```python
free_values = all_values[level.free_ids]
free_values[:] = 1.0  # does not modify level.gfu
```

To modify selected entries in the original vector, assign through the original
view:

```python
all_values[level.free_ids] = 1.0
```

## 7. Copies, views, and in-place mutation

This distinction is important when data move between NGSolve and the generic
solver.

### Four different ownership relationships

It is useful to distinguish four ideas that can otherwise all look like
"references."

1. **The same Python object**

   ```python
   alias = level.gfu
   ```

   `alias` and `level.gfu` refer to the same `GridFunction` object. Mutating
   the object through either name is visible through the other. Reassigning
   the local name `alias` does not modify `level.gfu`.

2. **A different Python object sharing the same data buffer**

   ```python
   values = level.gfu.vec.FV().NumPy()
   ```

   `values` is a NumPy array object, not a `GridFunction`, but its memory is
   backed by the NGSolve vector. Writing into `values` writes into
   NGSolve-owned coefficient storage.

3. **An independent copy**

   ```python
   values_copy = level.gfu.vec.FV().NumPy().copy()
   ```

   `values_copy` owns separate memory. Writing into it does not change the
   NGSolve vector.

4. **A converted object with separate storage**

   ```python
   scipy_matrix = level.A_csr
   ```

   The SciPy matrix was constructed from NGSolve matrix entries. It is not a
   view of `level.a.mat`. Mutating one matrix does not update the other.

### Mutation and ownership table

| Expression or operation | Relationship | Does writing affect NGSolve-owned data? |
|---|---|---|
| `alias = level.gfu` | same `GridFunction` object | Yes, when the object is mutated through `alias` |
| `level.gfu.vec.FV().NumPy()` | writable NumPy view of the NGSolve vector | Yes |
| `values[2:6]` | basic-slice view of `values` | Yes |
| `values[level.free_ids]` | detached advanced-indexing result | No |
| `values.copy()` | independent NumPy array | No |
| `np.zeros(level.ndof)` | new NumPy-owned array | No |
| `np.asarray(solution)` | may be `solution` itself or a view; copying is not guaranteed | No, unless `solution` already aliases NGSolve storage |
| `level.A_csr` | separately stored SciPy matrix | No |
| `restored = level.gfu` | another name for the same `GridFunction` | Yes, when mutated |

The safest question is not only "is this a reference?" but:

> If I assign into this object's entries, which memory buffer will be changed?

### Explicitly labeled examples

```python
view = level.gfu.vec.FV().NumPy()  # writable shared-memory view
```

`view` shares storage with NGSolve.

```python
independent = level.gfu.vec.FV().NumPy().copy()  # detached copy
```

`independent` owns separate storage.

The package intentionally copies data when constructing a `LinearSystem`:

- the reduced right-hand side should not change when `level.f.vec` changes;
- the initial guess should not change when `level.gfu` changes; and
- a solver should work with ordinary NumPy arrays independent of NGSolve
  object lifetimes.

In contrast, restoration intentionally writes into the NGSolve-owned array:

```python
coefficients = level.gfu.vec.FV().NumPy()  # shared writable view
coefficients[level.free_ids] = solution    # modifies level.gfu
```

This is an in-place update of `level.gfu`.

The boundary-lift construction behaves differently:

```python
boundary_lift = np.zeros(level.ndof)       # independent NumPy array
level.enforce_dirichlet(boundary_lift)     # modifies boundary_lift only
```

Because an explicit target was passed, this does not modify `level.gfu`. In
contrast,

```python
level.enforce_dirichlet()
```

uses `level.gfu.vec` as the default target and therefore modifies NGSolve-owned
storage.

## 8. NGSolve vector assignment with `.data`

NGSolve frequently uses syntax such as

```python
residual.data = f.vec - a.mat * gfu.vec
```

or

```python
gfu.vec.data += correction
```

The `.data` assignment copies the evaluated vector expression into an existing
NGSolve vector. It is different from rebinding an ordinary Python variable.

For example,

```python
residual = f.vec.CreateVector()
residual.data = f.vec - a.mat * gfu.vec
```

first creates compatible vector storage and then fills that storage with the
computed residual.

## 9. Dirichlet conditions in NGSolve and in `Level`

The finite-element space determines which DOFs are fixed:

```python
fes = ng.H1(
    mesh,
    order=1,
    dirichlet="left|right",
)
```

The actual values are stored separately. In native NGSolve code, a grid
function can be assigned on a boundary:

```python
gfu.Set(
    boundary_value,
    definedon=mesh.Boundaries("left"),
)
```

In this package, the `Level` stores the intended boundary specification in
`level.dirichlet_value`. It can be:

- one scalar for every fixed DOF;
- one array value per fixed DOF;
- an NGSolve `CoefficientFunction`; or
- a dictionary mapping boundary names to any of those value types.

For example:

```python
dirichlet_value = {
    "left": 1.0,
    "right": ng.y,
}
```

Calling

```python
level.enforce_dirichlet(vector)
```

writes the configured values only at fixed DOFs. Free DOFs are not changed.

If no vector is passed,

```python
level.enforce_dirichlet()
```

modifies `level.gfu.vec`.

## 10. The `Level` object

The package's [`Level`](../src/mlmc_linear_systems/integrations/ngsolve/level.py)
groups the NGSolve state needed for one discretization level:

```text
mesh                         NGSolve mesh
fes                          finite-element space
a                            assembled bilinear form
f                            assembled linear form
gfu                          solution and initial-guess storage
free_ids                     global indices of free DOFs
fixed_ids                    global indices of fixed DOFs
dirichlet_value              prescribed boundary values
P and PT                     optional adjacent-level transfers
```

The cached property

```python
level.A_csr
```

converts `level.a.mat` to SciPy CSR format on first access and reuses that
matrix on later accesses.

After mutating a sample-dependent coefficient object referenced by the
bilinear form, use

```python
level.reassemble_operator()
```

This reassembles only the bilinear form and invalidates the cached SciPy matrix.
It deliberately leaves `f.vec` unchanged. If the bilinear form is assembled
directly for some reason, call `level.refresh()` before using `level.A_csr`
again. `refresh()` only invalidates the cache; it does not assemble either form.

After mutating a coefficient object referenced by the linear form, use

```python
level.reassemble_right_hand_side()
```

This reconstructs `f.vec` from the linear form's integrators. It therefore
replaces any values that were written directly into `f.vec`. A discrete sampled
load written directly into `f.vec` must be assigned after the final linear-form
assembly.

NGSolve forms retain the coefficient objects used to create their integrators.
Mutate the retained dummy or placeholder coefficient in place before
reassembly. Merely rebinding a Python variable to a new coefficient object does
not replace the object already stored in an existing integrator.

## 11. Building hierarchies with a finite-element-space factory

A hierarchy needs to construct the same kind of finite-element space on
several related meshes. Hard-coding

```python
fes = ng.H1(mesh, order=1, dirichlet="")
```

inside `build_hierarchy()` would make the hierarchy builder responsible for
the finite-element family, polynomial order, component layout, and essential
boundary configuration. It would also prevent the same builder from being
used with spaces such as `L2`, `VectorH1`, `HDiv`, `HCurl`, or a user-defined
space.

The hierarchy therefore receives a finite-element-space factory. A factory is
a callable object satisfying the `FESpaceFactory` protocol:

```python
class FESpaceFactory(Protocol):
    @property
    def dirichlet(self) -> str:
        ...

    def __call__(
        self,
        mesh: ng.Mesh,
        *,
        for_transfer: bool = False,
    ) -> ng.FESpace:
        ...
```

The factory owns the choices that define the approximation space. The
hierarchy owns mesh refinement, form assembly, level ordering, and optional
transfer construction.

### The provided H1 factory

For scalar $H^1$ problems, the package provides `H1FESpaceFactory`:

```python
space_factory = H1FESpaceFactory(
    order=2,
    dirichlet="",
)

hierarchy = build_hierarchy(
    coarse_mesh,
    form_setup,
    space_factory,
    n_refines=3,
    build_transfers=True,
)
```

The default empty `dirichlet` pattern leaves every boundary DOF free. This is
the natural all-Neumann treatment. A pure diffusion problem then has a
constant nullspace unless it includes a constraint, a nullspace treatment, or
a coercive term such as a positive reaction term.

Using a class instead of an anonymous closure also makes the configuration
explicit and easier to reconstruct when each future parallel worker creates
its own model and hierarchy.

### Stored spaces and the transfer-building space

The factory is called in two modes:

```text
for_transfer=False   construct an independently stored Level space
for_transfer=True    construct the persistent transfer-building space
```

Every stored `Level` must retain an independent mesh and finite-element space.
Refining a mesh that is still referenced by an older stored space can update
that space's reported DOF count while its already assembled matrix retains its
old dimensions. The hierarchy avoids that inconsistency by never refining a
stored level mesh.

When transfers are requested, the builder creates one additional working
space. Its mesh and space remain together while the working mesh is refined:

```python
working_mesh.Refine()
transfer_fes.Update()

P = (
    transfer_fes
    .Prolongation()
    .CreateMatrix(working_mesh.levels - 1)
)
```

The working space retains the refinement history NGSolve needs to construct
the transfer between adjacent levels. The resulting explicit matrix is then
stored on the independently constructed fine `Level`.

For $L$ stored levels, the hierarchy therefore constructs:

- $L$ spaces when transfers are disabled; or
- $L$ stored spaces plus one persistent transfer-building space when
  transfers are enabled.

Only the $L$ stored spaces receive bilinear forms, linear forms, solution grid
functions, and sample-dependent state. The transfer-building space has no PDE
forms and is used only during hierarchy construction.

### Meaning and dimensions of P and PT

For a fine level $\ell>0$, prolongation maps coarse coefficients to fine
coefficients:

$$
P_\ell:
\mathbb{R}^{n_{\ell-1}}
\longrightarrow
\mathbb{R}^{n_\ell}.
$$

Consequently,

$$
P_\ell
\in
\mathbb{R}^{n_\ell\times n_{\ell-1}}.
$$

The package stores its transpose as

$$
P_\ell^T
\in
\mathbb{R}^{n_{\ell-1}\times n_\ell}.
$$

In code, a fine level stores

```python
level.P = P
level.PT = P.CreateTranspose()
```

The coarsest level has no adjacent coarser space, so it always stores
`P = PT = None`. `build_hierarchy()` verifies every transfer matrix against
the DOF counts of the two independently stored adjacent spaces.

### First-order and higher-order H1 prolongation

For an order-one H1 space, NGSolve's ordinary prolongation is the full
finite-element transfer because every H1 coefficient belongs to the
piecewise-linear space:

```python
ng.H1(mesh, order=1)
```

The default prolongation therefore has the expected shape

$$
n_\ell\times n_{\ell-1}.
$$

This is why the earlier first-order multigrid examples worked even though H1
and its polynomial order were hard-coded in the old hierarchy builder.

For `order > 1`, an H1 space also contains higher-order edge, face, and
interior coefficients. Without an additional flag, `fes.Prolongation()` uses
the underlying linear prolongation rather than a full polynomial-preserving
transfer for all higher-order coefficients. For example, a tested order-two
pair had

```text
stored coarse ndof = 21
stored fine ndof   = 65
default P shape    = (21, 8)
```

That matrix describes the underlying first-order spaces and is incompatible
with the complete order-two coefficient vectors.

NGSolve provides a high-order prolongation through

```python
ng.H1(
    mesh,
    order=2,
    hoprolongation=True,
)
```

With the flag enabled on a persistent space that is updated along with its
refined mesh, the same order-two hierarchy produces the full adjacent transfer:

```text
stored coarse ndof = 21
stored fine ndof   = 65
high-order P shape = (65, 21)
```

`H1FESpaceFactory` handles this distinction automatically:

- stored spaces are created normally;
- the persistent transfer space uses `hoprolongation=True` when `order > 1`.

NGSolve currently documents high-order prolongation for compatible simplicial
meshes, bisection refinement, and uniform polynomial order. A custom factory
for another space must configure whatever prolongation mechanism that space
requires. Having a `Prolongation()` method is not by itself proof that its
matrix acts on every DOF in the stored space; the adjacent shape check remains
necessary.

### Custom factories and current boundary limitations

A different finite-element family can implement the same callable interface:

```python
@dataclass(frozen=True)
class L2SpaceFactory:
    order: int = 0
    dirichlet: str = ""

    def __call__(
        self,
        mesh: ng.Mesh,
        *,
        for_transfer: bool = False,
    ) -> ng.FESpace:
        return ng.L2(mesh, order=self.order)
```

This removes the H1 dependency from hierarchy construction. It does not imply
that every other space already supports all `Level` operations. In particular,
the current array-valued boundary enforcement and boundary-lifting adaptor are
primarily designed for scalar H1 problems. Vector, mixed, H(div), and H(curl)
essential conditions require separate design and tests.

## 12. Building the reduced linear system

The package adaptor starts with the full assembled matrix and vector:

```python
bilinear = level.A_csr
right_hand_side = level.f.vec.FV().NumPy().copy()
```

Here, `bilinear` refers to the cached SciPy matrix, which has storage separate
from `level.a.mat`. `right_hand_side` is an explicit copy and therefore does
not share storage with `level.f.vec`.

It creates a full-length boundary lift:

```python
boundary_lift = np.zeros(
    level.ndof,
    dtype=right_hand_side.dtype,
)
level.enforce_dirichlet(boundary_lift)
```

The result has the form

$$
\mathbf{g}
=
\begin{bmatrix}
\mathbf{0}_F\\
\mathbf{g}_D
\end{bmatrix}.
$$

It then computes

```python
corrected_right_hand_side = (
    right_hand_side - bilinear @ boundary_lift
)
```

and extracts the free equations:

```python
free_bilinear = bilinear[free_ids][:, free_ids]
free_right_hand_side = corrected_right_hand_side[free_ids]
```

The resulting `LinearSystem` represents

$$
A_{FF}u_F=f_F-A_{FD}g_D.
$$

The generic solver never needs to know about NGSolve boundaries, forms, or
grid functions.

## 13. Initial guesses and repeated solves

`build_free_dof_linear_system()` uses a zero initial guess by default. This is
the reproducible choice for independent MLMC samples because it prevents the
solution from one sample from silently influencing the next sample's solver
work.

A nonzero guess can be introduced with

```python
level.set_initial_guess(value)
```

or by directly modifying `level.gfu`. To copy that current state into
`LinearSystem.x0`, explicitly select the warm-start policy:

```python
system = build_free_dof_linear_system(
    level,
    initial_guess_policy="current",
)
```

The generic direct solver does not use `x0`. Iterative solvers such as
conjugate gradient do use it.

After `restore_free_dof_solution()` has been called, `level.gfu` contains the
most recent solution. The default zero policy ignores those free values when
constructing `x0`; the `"current"` policy deliberately reuses them.

Warm starting can be intentional and useful. Accidental warm starting can make
iteration counts and measured costs depend on sample execution order, which is
important for MLMC reproducibility and later parallel execution.

## 14. Restoring a solver result

The generic solver returns only the free coefficients. The adaptor restores
them with

```python
coefficients = level.gfu.vec.FV().NumPy()  # writable NGSolve view
coefficients[level.free_ids] = solution    # writes into level.gfu
level.enforce_dirichlet(coefficients)      # also writes into level.gfu
```

The second line places the solver result into the correct global DOF positions.
The final call restores every prescribed Dirichlet value. Both operations
modify the coefficient storage owned by `level.gfu`.

The returned object is the same grid function:

```python
restored is level.gfu
```

No second grid function is created. `restored` is another Python reference to
the same mutable NGSolve object.

After restoration, the model can evaluate an NGSolve quantity of interest from
the complete finite-element function.

## 15. Matrix conversion to SciPy

NGSolve exposes explicit sparse-matrix entries through

```python
rows, columns, values = matrix.COO()
```

The package constructs a SciPy CSR matrix from those coordinate arrays in
[`conversion.py`](../src/mlmc_linear_systems/integrations/ngsolve/conversion.py).

An important NGSolve detail is that a bilinear form created with
`symmetric=True` may expose only one triangular half through `COO()`. The
current package converter does not mirror that half. Until symmetric-storage
handling is added explicitly, forms passed through this converter should store
the complete matrix rather than relying on triangular symmetric storage.

The conversion creates a SciPy matrix. It is not a writable view into the
NGSolve matrix. This is why the cached CSR matrix must be refreshed after the
NGSolve form changes.

Mutating `level.A_csr` will not mutate `level.a.mat`, but it will mutate the
cached SciPy object that later adaptor calls reuse. The cached matrix should
therefore be treated as read-only unless deliberately replacing the algebraic
operator used by the package.

## 16. Common mistakes

### Assuming `fes.ndof` counts only unknown free values

It counts the full global coefficient vector, including fixed Dirichlet DOFs.

### Assuming Neumann-boundary DOFs are fixed

Neumann data prescribe flux, not solution values. Those solution DOFs usually
remain free. Nonzero Neumann data contribute to the assembled linear form.

### Assuming `FV().NumPy()` returns a copy

It returns a writable view. Direct assignments through that array modify the
NGSolve vector.

### Expecting the current grid function to warm start automatically

The adaptor uses a zero initial guess by default. Pass
`initial_guess_policy="current"` when a previous solution or an explicitly set
grid function should be copied into `LinearSystem.x0`.

### Forgetting that integer-array indexing returns a copy

Reading `values[free_ids]` produces a detached array. To modify the original
NGSolve vector, assign with `values[free_ids] = new_values`.

### Forgetting to assemble forms

The integration expects `a.mat` and `f.vec` to represent assembled forms.

### Reassembling a form without clearing `level.A_csr`

Prefer `level.reassemble_operator()` after mutating coefficient data represented
by the bilinear form. If the form is assembled directly, call `level.refresh()`
before accessing the cached CSR conversion again.

### Reassembling a linear form after writing directly into `f.vec`

`level.reassemble_right_hand_side()` reconstructs `f.vec` from the form's
integrators. Assign a discrete sampled load after the final assembly, or store
the sample in a retained coefficient object and let assembly construct the load.

### Overwriting nonzero Dirichlet data

When solving natively in NGSolve using a boundary lift, add the homogeneous
correction to the lift. In this package, use `restore_free_dof_solution()` so
the configured fixed values are reapplied.

## 17. Related package notes

- [Dirichlet boundary conditions and reduced finite-element systems](dirichlet_boundary_conditions.md)
- [Variable-coefficient reaction-diffusion example](variable_coefficient_reaction_diffusion_ngsolve.ipynb)

## 18. Further reading

- [NGSolve: First example](https://docu.ngsolve.org/latest/i-tutorials/unit-1.1-poisson/poisson.html)
- [NGSolve: Dirichlet boundary conditions](https://docu.ngsolve.org/latest/i-tutorials/unit-1.3-dirichlet/dirichlet.html)
- [NGSolve: Setting inhomogeneous Dirichlet boundary conditions](https://docu.ngsolve.org/latest/how_to/howto_dirichlet.html)
- [NGSolve: Interfacing to NumPy and SciPy](https://docu.ngsolve.org/latest/how_to/howto_numpy.html)
- [NGSolve: Multigrid for high-order finite-element spaces](https://docu.ngsolve.org/latest/i-tutorials/unit-2.1.6-highorder-mg/highorder-multigrid.html)
- [NGSolve interactive tutorials](https://docu.ngsolve.org/latest/i-tutorials/)

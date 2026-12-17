# Dirichlet boundary conditions and reduced finite-element systems

## 1. The original boundary-value problem

Consider a Poisson-type problem:

$$
-\nabla\cdot\left(k\nabla u\right)=f
\qquad\text{in }\Omega,
$$

with a prescribed Dirichlet boundary condition

$$
u=g
\qquad\text{on }\Gamma_D.
$$

The function $u$ is unknown inside the domain, but its value is already known
on $\Gamma_D$.

For example, we might prescribe

$$
u=1 \quad\text{on the left boundary},
$$

and

$$
u=2 \quad\text{on the right boundary}.
$$

These boundary values are constraints, not equations that the linear solver
needs to determine.

## 2. The weak formulation

For simplicity, consider the bilinear form

$$
a(u,v)
=
\int_\Omega
k\nabla u\cdot\nabla v
+
uv
\,dx,
$$

and the linear functional

$$
F(v)
=
\int_\Omega fv\,dx.
$$

The weak problem is to find $u$ satisfying the prescribed boundary values such
that

$$
a(u,v)=F(v)
$$

for every test function $v$ that vanishes on the Dirichlet boundary:

$$
v=0
\qquad\text{on }\Gamma_D.
$$

The important distinction is:

- $u$ must equal $g$ on $\Gamma_D$.
- Test functions must equal zero on $\Gamma_D$.

Consequently, the equations associated with Dirichlet degrees of freedom do
not need to be solved. The corresponding values of $u$ are already known.

## 3. Free and Dirichlet degrees of freedom

After finite-element discretization, the approximate solution is represented
using basis functions:

$$
u_h(x)=\sum_{j=1}^{n}u_j\phi_j(x).
$$

The coefficient vector is

$$
\mathbf{u}
=
\begin{bmatrix}
u_1\\
u_2\\
\vdots\\
u_n
\end{bmatrix}.
$$

We divide the coefficients into two groups:

- $F$: free degrees of freedom
- $D$: fixed or Dirichlet degrees of freedom

The free coefficients are unknown:

$$
\mathbf{u}_F.
$$

The Dirichlet coefficients are prescribed:

$$
\mathbf{u}_D=\mathbf{g}_D.
$$

NGSolve still includes both groups in `fes.ndof`. Declaring a boundary as
Dirichlet does not remove its degrees of freedom; it marks them as constrained.
`fes.FreeDofs()` identifies which entries may be solved for. This behavior is
demonstrated in the
[official NGSolve Dirichlet tutorial](https://docu.ngsolve.org/latest/how_to/howto_dirichlet.html).

In our `Level` class, these two groups are stored as:

```python
level.free_ids
level.fixed_ids
```

## 4. Partitioning the matrix

The assembled finite-element system initially has the form

$$
A\mathbf{u}=\mathbf{f}.
$$

If the free and Dirichlet degrees of freedom were grouped together, the system
could be written as

$$
\begin{bmatrix}
A_{FF} & A_{FD}\\
A_{DF} & A_{DD}
\end{bmatrix}
\begin{bmatrix}
\mathbf{u}_F\\
\mathbf{u}_D
\end{bmatrix}
=
\begin{bmatrix}
\mathbf{f}_F\\
\mathbf{f}_D
\end{bmatrix}.
$$

The subscripts indicate which rows and columns are selected:

- $A_{FF}$: free rows and free columns
- $A_{FD}$: free rows and Dirichlet columns
- $A_{DF}$: Dirichlet rows and free columns
- $A_{DD}$: Dirichlet rows and Dirichlet columns

### How the blocks are selected

The blocks are selections from the full assembled matrix. They are not
separately assembled matrices, and the global DOFs do not need to be physically
reordered.

Let

$$
F=\{i_1,i_2,\ldots,i_{n_F}\}
$$

be the global indices of the free DOFs, and let

$$
D=\{j_1,j_2,\ldots,j_{n_D}\}
$$

be the global indices of the fixed Dirichlet DOFs. Then

$$
A_{FF}=A[F,F],
\qquad
A_{FD}=A[F,D],
$$

and

$$
A_{DF}=A[D,F],
\qquad
A_{DD}=A[D,D].
$$

The first index set selects rows and the second index set selects columns. The
corresponding vectors are

$$
\mathbf{u}_F=\mathbf{u}[F],
\qquad
\mathbf{g}_D=\mathbf{u}[D],
$$

and

$$
\mathbf{f}_F=\mathbf{f}[F],
\qquad
\mathbf{f}_D=\mathbf{f}[D].
$$

Their dimensions are

$$
A_{FF}\in\mathbb{R}^{n_F\times n_F},
\qquad
A_{FD}\in\mathbb{R}^{n_F\times n_D},
$$

so the product $A_{FD}\mathbf{g}_D$ has $n_F$ entries and can be subtracted
from $\mathbf{f}_F$.

For example, suppose the global DOF indices are $0,1,2,3,4$ and

$$
F=[1,2,4],
\qquad
D=[0,3].
$$

The indices are interleaved in the full system, but the blocks are still
obtained directly by selection:

$$
A_{FF}
=
\begin{bmatrix}
a_{11} & a_{12} & a_{14}\\
a_{21} & a_{22} & a_{24}\\
a_{41} & a_{42} & a_{44}
\end{bmatrix},
$$

$$
A_{FD}
=
\begin{bmatrix}
a_{10} & a_{13}\\
a_{20} & a_{23}\\
a_{40} & a_{43}
\end{bmatrix},
$$

and

$$
\mathbf{f}_F
=
\begin{bmatrix}
f_1\\
f_2\\
f_4
\end{bmatrix},
\qquad
\mathbf{g}_D
=
\begin{bmatrix}
g_0\\
g_3
\end{bmatrix}.
$$

In NumPy notation, the same selections would be written as

```python
A_FF = A[np.ix_(free_ids, free_ids)]
A_FD = A[np.ix_(free_ids, fixed_ids)]
f_F = f[free_ids]
g_D = g[fixed_ids]
```

For a SciPy sparse matrix, our solver adaptor extracts $A_{FF}$ with chained
sparse slicing:

```python
A_FF = A[free_ids][:, free_ids]
```

It does not explicitly extract $A_{FD}$ because the boundary-lift matrix
product computes the same contribution more directly.

The first block row is

$$
A_{FF}\mathbf{u}_F
+
A_{FD}\mathbf{u}_D
=
\mathbf{f}_F.
$$

Because the boundary values are prescribed,

$$
\mathbf{u}_D=\mathbf{g}_D.
$$

Therefore,

$$
A_{FF}\mathbf{u}_F
+
A_{FD}\mathbf{g}_D
=
\mathbf{f}_F.
$$

Moving the known boundary contribution to the right-hand side gives

$$
A_{FF}\mathbf{u}_F
=
\mathbf{f}_F
-
A_{FD}\mathbf{g}_D.
$$

This is the reduced linear system that we send to the generic solver.

## 5. Why the Dirichlet rows are not solved

The second block row would be

$$
A_{DF}\mathbf{u}_F
+
A_{DD}\mathbf{g}_D
=
\mathbf{f}_D.
$$

We do not solve these equations because the values on the Dirichlet boundary
have already been prescribed.

In the weak formulation, test functions vanish on $\Gamma_D$. Therefore, the
algebraic problem only needs the equations corresponding to free test
functions: the free rows of the matrix.

The Dirichlet condition replaces the equations associated with the fixed
degrees of freedom.

## 6. The boundary lift

Another way to understand the same procedure is to split the solution into

$$
u_h=u_{0,h}+u_{D,h},
$$

where:

- $u_{D,h}$ contains the prescribed boundary values.
- $u_{0,h}$ is zero on the Dirichlet boundary.

The discrete boundary lift can be represented by

$$
\mathbf{u}_D^{\mathrm{lift}}
=
\begin{bmatrix}
\mathbf{0}_F\\
\mathbf{g}_D
\end{bmatrix}.
$$

Substituting the decomposition into the full system gives

$$
A\left(
\mathbf{u}_0+\mathbf{u}_D^{\mathrm{lift}}
\right)
=
\mathbf{f}.
$$

Therefore,

$$
A\mathbf{u}_0
=
\mathbf{f}
-
A\mathbf{u}_D^{\mathrm{lift}}.
$$

Restricting this equation to the free rows produces

$$
A_{FF}\mathbf{u}_{0,F}
=
\mathbf{f}_F
-
A_{FD}\mathbf{g}_D.
$$

This is called the extension or lifting technique. NGSolve uses the same
derivation in its
[detailed tutorial on nonhomogeneous Dirichlet conditions](https://docu.ngsolve.org/v6.2.1804/i-tutorials/unit-1.3-dirichlet/dirichlet.html).

## 7. A small matrix example

Suppose

$$
A=
\begin{bmatrix}
2 & -1 & 0\\
-1 & 2 & -1\\
0 & -1 & 2
\end{bmatrix},
\qquad
\mathbf{f}
=
\begin{bmatrix}
0\\
4\\
0
\end{bmatrix}.
$$

Assume degrees of freedom $0$ and $2$ are Dirichlet degrees of freedom with
values

$$
u_0=1,
\qquad
u_2=3.
$$

Degree of freedom $1$ is the only free degree of freedom. Therefore,

$$
\mathbf{u}_F=
\begin{bmatrix}
u_1
\end{bmatrix},
\qquad
\mathbf{g}_D=
\begin{bmatrix}
1\\
3
\end{bmatrix}.
$$

The free-free matrix is

$$
A_{FF}
=
\begin{bmatrix}
2
\end{bmatrix}.
$$

The free-Dirichlet matrix is

$$
A_{FD}
=
\begin{bmatrix}
-1 & -1
\end{bmatrix}.
$$

The reduced right-hand side is

$$
\mathbf{f}_F-A_{FD}\mathbf{g}_D
=
4-
\begin{bmatrix}
-1 & -1
\end{bmatrix}
\begin{bmatrix}
1\\
3
\end{bmatrix}.
$$

Thus,

$$
\mathbf{f}_F-A_{FD}\mathbf{g}_D
=
4-(-4)
=
8.
$$

The reduced system is

$$
2u_1=8,
$$

so

$$
u_1=4.
$$

The reconstructed full solution is

$$
\mathbf{u}
=
\begin{bmatrix}
1\\
4\\
3
\end{bmatrix}.
$$

The first and last values were prescribed; only the middle value was
calculated.

## 8. How our solver adaptor performs the reduction

The relevant implementation is in
[`solver_adaptor.py`](../src/mlmc_linear_systems/integrations/ngsolve/solver_adaptor.py).

First, it obtains the full matrix and right-hand side:

```python
matrix = level.A_csr
right_hand_side = level.f.vec.FV().NumPy().copy()
```

It then constructs a full-length boundary lift:

```python
boundary_lift = np.zeros(level.ndof)
level.enforce_dirichlet(boundary_lift)
```

This vector has the structure

$$
\mathbf{g}
=
\begin{bmatrix}
\mathbf{0}_F\\
\mathbf{g}_D
\end{bmatrix}.
$$

Next, it computes

```python
corrected_right_hand_side = (
    right_hand_side - matrix @ boundary_lift
)
```

Because the free entries of `boundary_lift` are zero,

$$
[A\mathbf{g}]_F=A_{FD}\mathbf{g}_D.
$$

Therefore, selecting the free entries gives

$$
\left[\mathbf{f}-A\mathbf{g}\right]_F
=
\mathbf{f}_F-A_{FD}\mathbf{g}_D.
$$

Finally, the adaptor extracts the reduced system:

```python
free_matrix = matrix[free_ids][:, free_ids]
free_right_hand_side = corrected_right_hand_side[free_ids]
```

This constructs

$$
A_{FF}\mathbf{u}_F
=
\mathbf{f}_F-A_{FD}\mathbf{g}_D.
$$

We never need to construct $A_{FD}$ explicitly. Multiplying the full matrix by
the boundary lift produces its contribution automatically.

## 9. Restoring the full solution

The generic direct or iterative solver only returns the free coefficients:

$$
\mathbf{u}_F.
$$

The NGSolve quantity of interest usually needs the complete finite-element
function, including its boundary values. Therefore,
`restore_free_dof_solution()` places the calculated values into the free
entries:

```python
coefficients[level.free_ids] = solution
```

It then restores the prescribed boundary values:

```python
level.enforce_dirichlet(coefficients)
```

The resulting NGSolve grid function contains

$$
\mathbf{u}
=
\begin{bmatrix}
\mathbf{u}_F\\
\mathbf{g}_D
\end{bmatrix}.
$$

The model can then evaluate its quantity of interest using the complete
`GridFunction`.

## 10. Why use a reduced system?

An alternative is to keep the full system and replace every Dirichlet row with
an identity row. That approach can work, but reducing to free degrees of freedom
has several benefits:

- The solver handles only genuine unknowns.
- The matrix is smaller.
- The finite-element symmetry is preserved.
- Positive definiteness is preserved for problems such as coercive diffusion
  equations.
- Conjugate gradient can operate on the natural free-free system.
- Boundary values cannot drift during iteration.
- The approach agrees directly with the weak formulation.

Preserving symmetry and positive definiteness is particularly important because
our generic solver supports conjugate gradient.

## 11. Homogeneous boundary conditions

If the prescribed boundary condition is homogeneous,

$$
\mathbf{g}_D=\mathbf{0},
$$

then

$$
A_{FD}\mathbf{g}_D=\mathbf{0}.
$$

The reduced system simplifies to

$$
A_{FF}\mathbf{u}_F=\mathbf{f}_F.
$$

The boundary correction is only numerically significant for nonzero Dirichlet
data, but using the same lifting procedure for both cases keeps the
implementation consistent.

## Further reading

- [NGSolve: Setting inhomogeneous Dirichlet boundary conditions](https://docu.ngsolve.org/latest/how_to/howto_dirichlet.html)
  gives a concise explanation of `FreeDofs()` and the residual correction
  $\mathbf{f}-A\mathbf{u}_D$.
- [NGSolve tutorial: Dirichlet boundary conditions](https://docu.ngsolve.org/v6.2.1804/i-tutorials/unit-1.3-dirichlet/dirichlet.html)
  derives the extension technique and the free/Dirichlet block system.
- [Joachim Schöberl: Boundary Conditions](https://jschoeberl.github.io/SciCADE-course/unit1-intro/2_boundary_conditions.html)
  gives a broader finite-element explanation of essential and natural boundary
  conditions.
- [Joachim Schöberl: Numerical Methods for Partial Differential Equations](https://jschoeberl.github.io/iFEM/_downloads/900feda304f95ee42fd24abe742d7564/numpde.pdf)
  is a more complete finite-element reference.

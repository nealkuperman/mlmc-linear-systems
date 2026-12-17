# Development Checklist

## Deferred Until After the MVP

### linear_solver.py
- [ ] Add package-level validation and a clear error message when a callable
      preconditioner returns a vector with the wrong shape. The MVP currently
      relies on SciPy to reject the incompatible output.

### NGSolve integration documentation

- [ ] Expand the boundary-lifting notes. Develop the connection between the
      continuous decomposition `u = u_0 + u_D`, the discrete lift with zero
      free entries and prescribed fixed entries, and the reduced system
      `A_FF u_F = f_F - A_FD g_D`. Include the role of Neumann-boundary DOFs,
      the nonuniqueness of a continuous lift, corner compatibility of boundary
      data, and a complete worked example mapped to `solver_adaptor.py`.

### NGSolve hierarchy boundary data

- [ ] Add an explicit hierarchy-level API for array-valued Dirichlet data.
      Keep raw arrays valid for individual `Level` objects, but avoid treating
      one array as though it automatically applies to every hierarchy level,
      because the number and ordering of fixed DOFs generally change under
      refinement.

- [ ] Support a per-level mode such as `dirichlet_values_by_level`. Require
      exactly one boundary specification per hierarchy level and validate each
      array against that level's fixed DOFs or named-boundary DOFs.

- [ ] Support a finest-level mode such as `finest_dirichlet_values`. Require
      one value per finest-level fixed DOF, use those coefficients to construct
      a persistent finest-level `GridFunction`, and retain that object as
      hierarchy-owned state.

- [ ] Interpolate or project the finest-level boundary `GridFunction` onto
      each coarser boundary space. Do not use `PT` directly for this operation:
      transpose prolongation is a multigrid residual restriction and is not in
      general the correct transfer for nonhomogeneous Dirichlet traces.

- [ ] Define how named-boundary dictionaries, shared-corner conflicts,
      uncovered fixed DOFs, higher-order boundary coefficients, and
      incompatible meshes behave in both array modes.

- [ ] Add tests for incorrect per-level list length, incorrect array shape,
      finest-to-coarse interpolation, spatially varying boundary data, corner
      compatibility, and preservation of the finest boundary field's lifetime.

### NGSolve solver adaptor

- [x] Make the initial-guess behavior explicit when building a free-DOF
      linear system. The default `initial_guess_policy="zero"` gives each
      independent sample a deterministic zero start. The opt-in
      `initial_guess_policy="current"` copies the current free coefficients
      from `level.gfu` for an intentional warm start.

### NGSolve multigrid solver

- [ ] Keep ownership at the hierarchy scope. A multigrid solver targeting
      level `l` must access levels `0, ..., l` through `MultigridHierarchy`;
      individual `Level` objects do not need to store all coarser levels.
      Support the level-0 case as a coarse solve without transfers.

- [ ] Enable `build_transfers=True` for models using multigrid and validate
      that every adjacent pair in the selected hierarchy prefix has compatible
      `P` and `PT`. Check basis order, space-factory compatibility, and DOF
      ordering; do not assume transfers work for every finite-element space.

- [ ] Define the correction-space transfer representation. The current `P`
      and `PT` use full DOF ordering, not only free DOFs. For a reduced
      free-DOF implementation, construct and validate the prolongation block
      with fine free rows and coarse free columns, and its transpose for
      residual restriction. Multigrid corrections must satisfy homogeneous
      Dirichlet conditions even when the physical solution has nonzero
      boundary data. Do not use residual restriction to transfer prescribed
      boundary values.

- [ ] Choose and document coarse-operator construction: rediscretize the PDE
      using the same conductivity realization on every participating mesh,
      or construct Galerkin coarse operators from the current fine operator.
      The present `DarcyLevel.update_conductivity()` updates only one level;
      it does not prepare a sample-consistent multigrid hierarchy.

- [ ] Add model-owned preparation of the operators needed for each solve.
      Before a level-`l` solve, every operator used on levels `0, ..., l`
      must represent the current sample, never a previous sample. Fine and
      coarse MLMC evaluations must retain their shared conductivity. Reuse
      already prepared operators within one correction where valid, while
      keeping the physical coarse QoI operator distinct from a Galerkin
      auxiliary operator when those discretizations differ.

- [ ] Define cache invalidation after operator updates. Refresh CSR matrices,
      smoother data, coarse-solve factorizations, and operator-dependent
      preconditioners. Reuse meshes, spaces, transfers, and work buffers when
      unchanged, but do not reuse a factorization of a previous sample's
      conductivity-dependent operator.

- [ ] Implement a V-cycle with configurable pre/post smoothing, residual
      restriction, coarse error solve, and correction prolongation. Allocate
      residual/error work vectors separately from physical `gfu` and `f.vec`
      so internal multigrid operations do not overwrite sample data or the
      solution later used for QoI evaluation.

- [ ] Provide an explicit solver adaptor that connects the selected hierarchy
      prefix to the existing `SystemSolver`/`LinearSolveResult` contract.
      The current generic `LinearSystem` does not carry hierarchy or level
      identity. Decide how that context reaches a bound solver or
      preconditioner; do not infer it from matrix size or shared global state.
      Keep NGSolve-specific dependencies out of the generic MLMC runner.

- [ ] Support multigrid both as a standalone iterative solve and, initially
      for suitable Darcy operators, as a CG preconditioner. A CG
      preconditioner must be a fixed linear, symmetric positive-definite
      action during each solve; use compatible smoothing/coarse solves and
      a deterministic zero correction start on each application. Document
      when a nonsymmetric or variable cycle instead requires another Krylov
      method. Do not apply the Darcy SPD assumptions to the mixed SPDE
      saddle-point system.

- [ ] Define treatment of singular all-Neumann diffusion systems: compatible
      loads plus an explicit nullspace/mean constraint, or clear rejection.
      Handle constrained DOFs consistently in smoothers and coarse solves.

- [ ] Preserve worker-local reuse for parallel MLMC. Construct one model,
      hierarchy, sampler, and multigrid solver workspace per worker, not per
      sample. Do not share their mutable state across simultaneous corrections.
      Keep fine/coarse evaluations in one worker and construct NGSolve state
      through a worker initializer/model factory rather than assuming a
      complete model can be pickled or deep-copied. Coordinate any internal
      solver threading with worker counts to avoid oversubscription.

- [ ] Add regression tests comparing multigrid and multigrid-preconditioned
      CG against direct solves. Cover selected hierarchy prefixes, level 0,
      nonzero Dirichlet lifting, transfer dimensions and free-DOF constraints,
      repeated samples with different conductivities, cache invalidation, and
      preservation of physical RHS/solution state. Add worker-isolation and
      serial/parallel sample reproducibility tests when parallel execution is
      implemented.

- [ ] Add a teaching example explaining the difference between an MLMC
      correction's coarse PDE evaluation and the internal coarse error solves
      of a V-cycle. Benchmark setup, per-sample hierarchy preparation,
      iteration counts, memory per worker, and solve cost. Keep sample-dependent
      multigrid preparation inside measured correction work; report reusable
      worker/setup costs separately under the timing policy.

### MLMC runner solver configuration

- [ ] Let users configure the package's linear solver directly when creating
      `MLMCRunner`, without defining a one-line wrapper around
      `solve_linear_system()`. Support selecting a method such as `"direct"`
      or `"cg"` and supplying the corresponding solver keyword arguments.
      The intended user-facing workflow should be comparable to:

      ```python
      runner = MLMCRunner(
          model,
          solver="cg",
          solver_kwargs={
              "relative_tolerance": 1.0e-8,
              "max_iterations": 500,
          },
          base_seed=42,
      )
      ```

- [ ] Preserve support for custom `SystemSolver` callables. Decide whether
      `solver` should accept either a method name or a callable, or whether
      built-in method selection should use a separate argument such as
      `solver_method`. Avoid an ambiguous API and retain backward
      compatibility with existing runner code.

- [ ] Copy and validate solver options during runner construction rather than
      retaining a caller-owned mutable dictionary. Report invalid methods,
      unsupported keyword arguments, and incompatible option combinations
      before starting a sample batch when practical.

- [ ] Bind the resolved solver configuration once and continue passing a
      simple `solver(system) -> LinearSolveResult` callable to
      `compute_sample_correction()`. Keep solver selection out of models and
      preserve the existing correction helper's generic solver boundary.

- [ ] Add tests for default direct solving, explicitly selected direct and CG
      methods, solver keyword arguments, preconditioners, custom callables,
      invalid configurations, and compatibility with `run_fixed()` and
      `add_samples()`. Update teaching notebooks to use the direct runner API
      instead of defining wrapper functions solely to select a method.

### MLMC runner reproducibility and parallelization

- [ ] Give every correction sample a deterministic RNG stream identified by:
  - base seed
  - fine level
  - sample index

- [ ] Construct each stream using:

      np.random.SeedSequence(
          [base_seed, fine_level, sample_index]
      )

- [ ] Ensure the runner owns RNG construction. Models must only use the
      generator passed to `sample_randomness()`.

- [ ] Draw randomness once per correction. Fine and coarse inputs must be
      constructed from the same random realization.

- [ ] Do not share one mutable `Generator` between parallel workers.

- [ ] Ensure correction samples are reproducible regardless of parallel task
      completion order.

- [ ] Accumulate parallel results in deterministic `(level, sample_index)`
      order to minimize floating-point ordering differences.

- [ ] Test that changing one level's sample count does not alter the random
      samples assigned to another level.

### MLMC timing and cost semantics

- [ ] Preserve the existing per-correction cost measurement used by
      `LevelStatistics`. `SampleCorrection.elapsed_time` currently measures
      the model work from `sample_randomness()` through the final fine or
      coarse quantity-of-interest evaluation. This is the appropriate level
      cost for variance-and-cost-based MLMC sample allocation.

- [ ] Clarify or rename `MLMCResult.total_cost` to
      `total_correction_cost`. It is the sum of successful correction
      evaluation times, not the complete wall-clock duration experienced by
      the user.

- [ ] Add a separate runner-level cumulative wall-time measurement covering
      sample RNG construction, task scheduling or serial loop overhead,
      correction evaluation, and statistics accumulation for `run_fixed()`
      and every later `add_samples()` batch.

- [ ] Decide whether `MLMCResult` should expose only cumulative runner wall
      time or both `total_wall_time` and `last_batch_wall_time`. Returned
      snapshots must remain immutable after additional batches are run.

- [ ] Define and document whether validation, level-statistics
      initialization, result-snapshot construction, and time spent in failed
      batches belong in runner wall time. Use `try/finally` if failed work
      must contribute to the operational timing record.

- [ ] Do not add `LinearSolveResult.solve_time` to correction cost. Solver
      calls are already inside `SampleCorrection.elapsed_time`, so doing so
      would double-count solve work.

- [ ] Preserve the distinction under parallel execution:
  - total correction cost is the sum of individual successful task times;
  - runner wall time is the actual elapsed execution time;
  - total correction cost may be larger than wall time when tasks overlap.

- [ ] Add timing tests using a controlled or mocked clock. Verify initial and
      additional-batch accumulation, immutable snapshots, failure behavior,
      and the distinction between summed correction work and runner wall
      time without relying on real sleeps.

#### Parallel worker and model boundary

- [ ] Keep fine and coarse evaluations for one correction in the same worker.
      The worker must call `compute_sample_correction()` once so both
      evaluations use the same coupled random realization.

- [ ] Do not naively send the complete model with every process-pool task.
      Passing `model` to `compute_sample_correction()` is only an ordinary
      reference in serial or threaded execution, but process-based execution
      may serialize it for every submitted task.

- [ ] Initialize or construct the model once per worker process and reuse that
      worker-local model for multiple correction samples.

- [ ] Keep individual process task payloads lightweight. A task should be
      identified primarily by `(fine_level, sample_index, base_seed)` rather
      than carrying meshes, matrices, solver state, or solution arrays.

- [ ] Document and test the parallel model contract. User models and solver
      backends may contain non-picklable objects or mutable state and may not
      be thread-safe. Process workers may therefore need a model factory or
      worker initializer instead of a serialized model instance.

- [ ] Avoid returning complete `SampleCorrection` objects from process
      workers by default. They contain fine and coarse `LinearSolveResult`
      objects and potentially large solution arrays that would be serialized
      and copied back to the main process.

- [ ] Introduce a lightweight parallel result summary containing only the
      correction level, sample index, correction value, and elapsed time.
      Keep the full `SampleCorrection` available for serial calls, debugging,
      and optional solver diagnostics.

- [ ] Extract the lightweight summary inside the worker and discard fine and
      coarse solution arrays before returning the result to the main process.

- [ ] Verify that serial and parallel runs assign identical correction values
      to every `(level, sample_index)` task. Timing values are not expected to
      match.

- [ ] Benchmark worker initialization, duplicated model memory, task
      serialization, and result-transfer overhead before selecting a process,
      thread, or batching strategy.

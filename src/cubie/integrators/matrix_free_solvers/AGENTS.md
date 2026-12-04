<!-- Parent: ../AGENTS.md -->

# matrix_free_solvers

## Purpose
This directory owns the CUDA device-function factories for the inner linear and
nonlinear solvers used by implicit and linearly implicit integration steps
(`generic_dirk`, `generic_firk`, `backwards_euler`, `crank_nicolson`, and
Rosenbrock-W):

- **Iterative matrix-free linear solvers** (`MRLinearSolver` for preconditioned
  steepest-descent or minimal-residual, and `BiCGSTABSolver` for preconditioned
  BiCGSTAB) that iterate using caller-supplied operator and preconditioner device
  callbacks plus preallocated scratch buffers, without materialising a Jacobian.
- **Direct sparse LU linear solver** (`LUSolver`, selected by
  `linear_correction_type="lu"`) that wraps a generated sparse `lu_solve` device
  helper in the same linear-solver contract.
- **Nonlinear solver** (`NewtonKrylov`) that runs Newton iterations with a
  warm-started contraction test, calling a child linear solver for each update.

All solver factories inherit from `MatrixFreeSolver`, a
`MultipleInstanceCUDAFactory` subclass.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Re-exports solver factories, configs, caches, and `CUBIE_RESULT_CODES` from `cubie.result_codes`. |
| `base_solver.py` | `MatrixFreeSolver` and `MatrixFreeSolverConfig` base classes owning the convergence norm device function and shared `solver_width`, `max_iters`, and tolerance plumbing. |
| `linear_solver_base.py` | `LinearSolverBase` and `LinearSolverBaseConfig` (shared `zero_initial_guess`, `norm_reference`, buffer, update plumbing, and default `krylov_*` property surface) plus `IterativeLinearSolverBase` and `IterativeLinearSolverConfig` (operator and preconditioner callbacks, iterative stopping settings, and residual-stopping property overrides). |
| `linear_solver.py` | `MRLinearSolver` — matrix-free preconditioned steepest-descent and minimal-residual linear solver. |
| `bicgstab_solver.py` | `BiCGSTABSolver` — matrix-free preconditioned BiCGSTAB linear solver. |
| `lu_solver.py` | `LUSolver` — direct sparse LU solver wrapping the generated `lu_solve` helper (`odesystems/symbolic/codegen/lu_solver.py`) in the shared linear-solver contract. |
| `newton_krylov.py` | `NewtonKrylov` — Newton solver with a warm-started contraction test. |

## Classes
The public solver factories are `MRLinearSolver`, `BiCGSTABSolver`, `LUSolver`,
and `NewtonKrylov`. Access each compiled device callable through its
`.device_function` property.

## Device-function signatures
- **Linear solvers (`MRLinearSolver`, `BiCGSTABSolver`, `LUSolver`):**
  `linear_solver(state, parameters, drivers, base_state, cached_aux, t, h, a_ij,
  rhs, x, shared, persistent_local, krylov_iters_out) -> int32`. `cached_aux`
  may be zero-length, and `krylov_iters_out` is a length-1 `int32` array. For
  iterative solvers, cubie overwrites `rhs` with the final residual and `x`
  (the initial guess) with the solution. For `LUSolver`, cubie leaves `rhs`
  untouched, ignores the initial guess in `x`, and always returns `SUCCESS`.
- **`NewtonKrylov`:**
  `nonlinear_solver_fn(stage_increment, parameters, drivers, cached_aux, t, h,
  a_ij, base_state, step_start, shared_scratch, persistent_scratch, counters) ->
  int32`. Cubie updates `stage_increment` in place. When
  `use_cached_auxiliaries=True`, cubie solves at `step_start`. `counters` is a
  length-2 `int32` array where entry `[0]` records Newton iterations and entry
  `[1]` records total Krylov iterations.
- **Status bits:** Solvers OR-combine `CUBIE_RESULT_CODES` flags (`../AGENTS.md`)
  and never pack iteration counts into the status word. Callers OR the returned
  status into their step status.

## Caller-supplied callbacks (config / `update`)
- `operator_apply_fn` applies `F @ v` with signature
  `(state, parameters, drivers, cached_aux, base_state, t, h, a_ij, v, out)`.
- `preconditioner` has signature `(state, parameters, drivers, cached_aux,
  base_state, t, h, a_ij, rhs, preconditioned_vec, jvp)`. Passing `None` leaves
  `rhs` unpreconditioned as the search direction.
- `residual_fn` (Newton) has signature `(stage_increment, parameters, drivers,
  t, h, a_ij, base_state, residual_out)`.
- `krylov_linear_solver_fn` (Newton) receives the child linear solver's
  `device_function`. `NewtonKrylov.update` forwards `krylov_`-prefixed keys to
  the child linear solver and re-injects its recompiled function.

## Registered buffers (length `solver_width` unless noted)
- `MRLinearSolver`: `preconditioned_vec`, `temp`.
- `BiCGSTABSolver`: `bicg_r0_hat`, `bicg_p`, `bicg_v`, `bicg_tmp`, `bicg_s_hat`.
- `LUSolver`: `lu_factor` (length `lu_nnz`, placed at `lu_factor_location`, or
  length 0 for substitution-only variants).
- `NewtonKrylov`: `delta`, `residual`, `krylov_iters_local` (length 1, `int32`),
  `prev_theta` (length 1, persistent contraction history).

## Norms and convergence
- **Norm types:** Linear solvers use `ScaledNorm`, or `TiledScaledNorm` for
  coupled FIRK solves that tile the single-stage base state across stages.
  `NewtonKrylov` uses `DIRKCorrectionNorm` or `FIRKCorrectionNorm`, scaling each
  update by `atol + rtol * max(|stage_value|, |step_start|)` (using one diagonal
  coefficient for DIRK or the full tableau row for FIRK).
- **Tolerance flooring:** Tolerances are per physical state (`n_states` entries,
  a required norm argument), and stage-tiled norms index entry `i mod n_states`.
  On the host, every norm floors `atol` at `1e-16` per entry with a
  `UserWarning`. Correction norms floor `rtol` at 4 ULPs, while Krylov norms
  keep raw `rtol`.
- **Linear stopping test:** Every iterative linear solve stops when
  `||r|| <= krylov_residual_floor + krylov_residual_reduction * ||b||`, where
  `||.||` is the solver's `ScaledNorm` and `||b||` is the initial right-hand
  side norm (with the squared target capped at `finfo.max`). Cubie binds the
  norm reference at compile time via `norm_reference` (the stage base state when
  owned by `NewtonKrylov`, or the model state when called directly). By default,
  `krylov_atol` and `krylov_rtol` match the controller's `atol` and `rtol`,
  `krylov_residual_reduction` equals the adaptive controller's minimum `rtol`
  (divided by 100 for `is_linear` steps), or machine epsilon for non-adaptive
  runs, and `krylov_residual_floor` equals `sqrt(eps)`. Unset
  `krylov_max_iters` resolves to `ceil(1.5 * solver_width)`.
- **Newton stopping test:** Cubie estimates the contraction factor `theta` from
  consecutive full updates (floored at `0.3 * prev_theta`, warm-started from
  `prev_theta`, stored clamped to 1, and reset by any failed solve). Cubie
  accepts the solve when `theta / (1 - theta) * ||dz|| < 1/100`, on a
  first-iteration update with `||dz|| < 1e-5`, or when `||dz|| >= ||dz_prev||`
  while `||dz|| <= 1`. When an update norm is non-finite, cubie exits
  immediately with `NEWTON_DIVERGENCE`. Otherwise, cubie stops an unconverged
  solve at `newton_max_iters` and adds `NEWTON_DIVERGENCE` if any update with
  `||dz|| > 1` had `theta > 2`. If the linear solver fails, cubie commits
  nothing and clears the contraction history.
- **No line search:** When a Newton solve diverges, cubie returns a nonzero
  status so the adaptive step controller can reject the step.

## CPU references
Keep the CPU reference solvers in `tests/integrators/cpu_reference/cpu_utils.py`
(`newton_solve`, `krylov_solve`) aligned with every change to a device
function's algorithm, signature, buffers, or status logic.

## Dependencies
### Internal
- `cubie.CUDAFactory` — `MultipleInstanceCUDAFactory` and config/cache bases.
- `cubie.integrators.norms` — convergence norm device functions.
- `cubie.buffer_registry` — scratch buffer allocators.
- `cubie._cudasim_extensions` — `cuda` (`cuda.activemask`, `cuda.all_sync`,
  `cuda.any_sync`, `cuda.selp`).
- `cubie._utils` — `build_config`, device and precision validators, and
  `PrecisionDType`.
- Consumed by `cubie.integrators.algorithms.*` (implicit and Rosenbrock-W steps).
### External
- `numba-cuda-mlir`, `attrs`, `numpy`.

<!-- Parent: ../AGENTS.md -->

# algorithms

## Purpose
Here you will find cubie's integration step-function factories. To build
a step, you subclass `BaseAlgorithmStep` (a `CUDAFactory`), through which
cubie compiles one CUDA device function to advance an ODE or DAE by a
single step. For tableau-based algorithms, cubie pairs a step class with
a `*_tableaus.py` module of Butcher coefficients. You will find explicit
Euler, explicit / diagonally implicit / fully implicit Runge-Kutta
(ERK/DIRK/FIRK), Rosenbrock-W, backward Euler (plain and
predictor-corrector), and Crank-Nicolson here. For implicit algorithms,
cubie attaches a `NewtonKrylov` or `LinearSolverBase` subclass from
`../matrix_free_solvers/`. Call `get_algorithm_step()` to resolve an
algorithm name or `ButcherTableau` to the matching factory.

> **Numerical correctness is critical.** Every device function here is
> verified against a plain CPU reference implementation under
> `tests/integrators/cpu_reference/algorithms.py`. When you change an
> algorithm or solver device function's numerical behaviour, you MUST
> replicate that change in its CPU reference counterpart.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Public surface: `get_algorithm_step()`, `algorithm_facts()`, `AlgorithmFacts`, `resolve_algorithm()`, `algorithm_is_adaptive()`, `_ALGORITHM_REGISTRY`, `_TABLEAU_REGISTRY_BY_ALGORITHM`, `resolve_alias`, `resolve_supplied_tableau`, and re-exports of step classes and tableau registries. |
| `base_algorithm_step.py` | Core abstractions: `ButcherTableau` (typed accessors, `diagonal`, `equal_diagonals`, FSAL/error detection, per-tableau `defaults`), `BaseStepConfig`, `StepCache`, `AlgorithmDefaults`, `BaseAlgorithmStep` (`CUDAFactory` base), `ALL_ALGORITHM_STEP_PARAMETERS`. |
| `ode_explicitstep.py` | `ExplicitStepConfig` and `ODEExplicitStep`, where cubie delegates `compile_step()` to `build_step` with no solver and sets `is_implicit` to `False`. |
| `ode_implicitstep.py` | `ImplicitStepConfig` (`operator_beta`, `operator_gamma`, `preconditioner_order`, `preconditioner_type` validated against `PRECONDITIONER_ROLES`) and `ODEImplicitStep`, where cubie attaches a `NewtonKrylov` or `LinearSolverBase` subclass, requests operator/preconditioner/residual helpers by role and variant through `get_solver_helper_fn`, routes solver-parameter updates, and sets `is_implicit` to `True`. |
| `explicit_euler.py` | `ExplicitEulerStep`: forward Euler, order 1, fixed-step. |
| `generic_erk.py` | `ERKStep` and `ERKStepConfig`: streamed-accumulator explicit RK with FSAL caching and controller auto-selection from `tableau.has_error_estimate`. |
| `generic_erk_tableaus.py` | `ERKTableau` and ERK tableaus (Heun, Ralston, Bogacki-Shampine, Dormand-Prince 5(4)/8(5,3), RK4, Cash-Karp, Fehlberg, Tsit5, Vern7), `ERK_TABLEAU_REGISTRY`, `DEFAULT_ERK_TABLEAU`. |
| `generic_dirk.py` | `DIRKStep` and `DIRKStepConfig`: diagonally implicit RK, one Newton solve per implicit stage, stage-skipping for explicit stages, FSAL caching, dense-predictor warm starts. |
| `generic_dirk_tableaus.py` | `DIRKTableau` (where cubie validates `c[i] == sum(a[i])` and trailing-explicit stage order, plus `implicit_stages`, `last_implicit_stage`, `explicit_last_stage`, `prediction_source_stages`) and tableaus (implicit midpoint, trapezoidal/ESDIRK, Kvaerno 3/5, `sdirk_2_2`, L-stable DIRK3 default, L-stable SDIRK4, ELDIRK32 variants). |
| `generic_firk.py` | `FIRKStep` and `FIRKStepConfig`: fully implicit RK solving all stages as one coupled `n * stages` Newton system, with dense-predictor warm starts and Kahan-summed output accumulation. |
| `generic_firk_tableaus.py` | `FIRKTableau` and `RadauIIATableau` (where cubie adds a smoothed error estimate when `inv(a)` has a sole real eigenvalue — odd stage counts only), Gauss-Legendre 2 (default, fixed-step) and 4, Radau IIA 3/5/9, `compute_embedded_weights`. |
| `generic_rosenbrock_w.py` | `GenericRosenbrockWStep` and `RosenbrockWStepConfig`: linearly implicit Rosenbrock-W using a cached Jacobian and one **linear** (not Newton) solve per stage, requiring `driver_derivative_fn` and time-derivative helpers. |
| `generic_rosenbrockw_tableaus.py` | `RosenbrockTableau` (adding `C`, `gamma`, `gamma_stages`), ROS3P (default), RODAS3P, Rosenbrock23/32, and OrdinaryDiffEq.jl's ROS/Rodas tableaus. |
| `backwards_euler.py` | `BackwardsEulerStep` and config: single-stage implicit, order 1, fixed-step, using persistent `increment_cache` to warm-start Newton. |
| `backwards_euler_predict_correct.py` | `BackwardsEulerPCStep`: subclass adding an explicit forward-Euler predictor before the Newton corrector. |
| `crank_nicolson.py` | `CrankNicolsonStep` and config: order-2 adaptive implicit performing two implicit solves per step (CN and backward Euler) and taking their difference as the embedded error estimate. |

## Device step contract (must match `IVPLoop`)
- Every compiled step function has the same signature: `(state, proposed_state,
  parameters, driver_coefficients, drivers_buffer, proposed_drivers,
  observables, proposed_observables, error, dt_scalar, time_scalar,
  first_step_flag, accepted_flag, shared, persistent_local, counters)`. The
  two flags are booleans.
- Cubie allocates `error` with length `n_states` only when `uses_error` is
  `True` (`has_error_estimate and is_adaptive`, where `is_adaptive` comes from
  the controller). Otherwise `error` has length zero, cubie compiles out the
  error estimate, and cubie returns zeros from `error_weights`. In
  `CrankNicolsonStep`, cubie overrides `uses_error` to `True`.
- Every step returns a `uint32` status (`../AGENTS.md` lists the codes). In
  implicit steps, cubie bitwise-ORs in each stage solve's status, and in
  explicit steps cubie returns `SUCCESS`. In the loop, cubie zeroes `counters`
  before every step and adds to it on each solve: `[0]` counts Newton
  iterations for the step and `[1]` counts Krylov iterations across all linear
  solves.
- Keep the commented-out `@cuda.jit` signature block above each kernel
  commented and in sync with the parameter types.

## Factory and dispatch
- When you add a step subclass, implement `build_step(...)` to return
  `StepCache(step_fn=..., nonlinear_solver_fn=...)`. In
  `BaseAlgorithmStep.build()`, cubie fills the remaining fields from the
  same-named properties. Access the compiled step via the `step_fn` property.
- Call `get_algorithm_step(precision, settings, **kwargs)` with
  `settings["algorithm"]` set to either a name (which cubie resolves through
  `_TABLEAU_REGISTRY_BY_ALGORITHM` in `resolve_alias`) or a `ButcherTableau`
  instance (which cubie dispatches by type in `resolve_supplied_tableau`). For
  the bare group names `"erk"`, `"dirk"`, `"firk"` and `"rosenbrock"`, cubie
  selects the class's `default_tableau`. `"euler"`, `"backwards_euler"`,
  `"backwards_euler_pc"` and `"crank_nicolson"` have no tableau.
- Cubie stores one flat settings dict per step class in `AlgorithmDefaults`
  (controller and solver keys together), choosing adaptive or fixed defaults
  from `tableau.has_error_estimate`. In `BaseAlgorithmStep.algorithm_defaults`,
  cubie overlays a tableau's own `defaults` on top of the class defaults. Cubie
  puts keys in `ALL_ALGORITHM_STEP_PARAMETERS` into `step_default_settings` and
  the remaining keys into `controller_default_settings`. Call
  `family_defaults(tableau)` or
  `algorithm_facts(algorithm, tableau)` (`AlgorithmFacts`: step class,
  `family`, tableau, defaults, `has_error_estimate`, `is_implicit`,
  `is_linear`) when you need this metadata without building a step instance.
- In step constructors, cubie picks fixed-step defaults for errorless tableaus
  via `family_defaults()`. In `batchsolving/resolve_defaults.py`, cubie
  enforces fixed stepping (with a `UserWarning`) if you request an adaptive
  controller with an errorless algorithm.
- When you add a new `update` keyword, add it to `ALL_ALGORITHM_STEP_PARAMETERS`
  or cubie will reject it in `update()`. In `BaseAlgorithmStep._update`, cubie
  runs `_apply_updates` (settings and buffers), treats unapplied names from
  that set as recognised, and warns unless `silent=True`. In `ODEImplicitStep`,
  cubie extends `_apply_updates` to forward updates to the child solvers and
  predictor.

## Tableaus
- Add a new tableau to the matching `*_tableaus.py` registry so cubie merges it
  into the valid `algorithm` names in `__init__.py`. In
  `ButcherTableau.__attrs_post_init__`, cubie checks that `b_hat` and
  `embedded_order` are declared together and match `stage_count`. In
  `ERKTableau`, `DIRKTableau` and `FIRKTableau`, cubie calls
  `_validate_weight_sums()` so `b` and `b_hat` sum to 1 (cubie skips that sum
  check for Rosenbrock tableaus).
- Rely on tableau properties for compile-time shortcuts rather than
  hand-rolling them:
  - With `b_matches_a_row`, cubie copies a stage state instead of accumulating.
  - With `error_row` and `accumulates_error`, cubie selects direct row lookup
    or running accumulation for the error estimate.
  - With `first_same_as_last` and `can_reuse_accepted_start`, cubie reuses the
    previous step's final RHS at stage 0 (gated on
    `all_sync(activemask(), accepted_flag != 0)`).
  - With `explicit_first_stage` and `DIRKTableau.last_implicit_stage`, cubie
    separates stage 0, the Newton loop, and trailing explicit stages.
- Cubie computes `algorithm_order` as `min(order, embedded_order)`. Declare
  `embedded_order` whenever you set `b_hat` on a tableau. Cubie passes
  `algorithm_order` to the controller while keeping `order` classical. When
  FIRK error smoothing is active, cubie uses
  `RadauIIATableau.smoothed_embedded_order`.

## Explicit and implicit steps
- Explicit (`ODEExplicitStep`, no solver): `ExplicitEulerStep`, `ERKStep`.
- Implicit (`ODEImplicitStep`, paired with a solver): for `BackwardsEulerStep`,
  `BackwardsEulerPCStep`, `CrankNicolsonStep`, `DIRKStep` and `FIRKStep`, cubie
  uses `NewtonKrylov`. For `GenericRosenbrockWStep`, cubie uses a
  `LinearSolverBase` subclass with no Newton iteration (`is_linear = True`).

## Registered buffers
- For each step, cubie registers its working buffers (such as DIRK's
  `stage_base` and `accumulator`, or Crank-Nicolson's `cn_dxdt`). Cubie aliases
  buffers with disjoint lifetimes (for example, in Crank-Nicolson cubie aliases
  `cn_dxdt` into `solver_shared` and reuses `error` as `base_state`, and in
  DIRK cubie aliases `stage_base` into `accumulator`). For implicit steps, cubie
  obtains child allocators for the solvers via
  `get_child_allocators(self, self.solver, ...)`.
- For `GenericRosenbrockWStep`, cubie registers `cached_auxiliaries` at size 0
  and resizes it in `build_implicit_helpers()` from the solve helper's
  `HelperResult.cached_auxiliary_count`.

## Dense stage prediction (FIRK, DIRK)
For both `FIRKStep` and `DIRKStep`, cubie attaches a `DenseStagePredictor`
(`../stage_predictors.py`) to convert the last accepted step's stage increments
into the next step's Newton starting guesses. Cubie keeps a persistent
`previous_step_size` and folds first-step, rejection, and the tableau's
per-precision `dense_prediction_ratio_*` ceiling (from
`benchmarks/dense_prediction_ratio_sweep.py`) into a flag that cubie commits
per lane with `selp`. Cubie reads three tableau properties for prediction:
`prediction_sample_stages` (one sample per distinct node),
`explicit_first_stage` (which cubie skips during prediction while still
recording its `dt * f` sample in DIRK's history), and DIRK's
`prediction_source_stages` (so cubie starts a repeated stage time from the
earlier stage's row). Cubie passes `predictor_fn` through compile settings, and
you place its buffers with the `predictor_*_location` settings.

## Smoothed error estimate (DIRK, FIRK, Rosenbrock-W)
- With `use_smoothed_error=True`, cubie filters the embedded error estimate
  through `(M - smoothing_gamma * h * J)^-1` in one extra linear solve per
  step. Cubie activates smoothing only when you request it,
  `tableau.supports_smoothed_error` is `True`, and the controller is adaptive. Otherwise cubie
  compiles it out and warns if the tableau does not support it. In
  `FIRKStep.family_defaults(tableau)`, cubie enables smoothing by default for
  Radau tableaus.
- On `ButcherTableau`, `smoothing_gamma` is `a[-1][-1]`. On `RadauIIATableau`,
  cubie computes `smoothing_gamma` from the sole real eigenvalue of `a`,
  computed exactly and rounded once. When smoothing is active on Radau, cubie
  uses `smoothed_error_weights` as `error_weights` and sets `error_row` to
  `None`.
- When `owns_error_solver` is `True`, cubie creates an `error_solver` for DIRK
  and FIRK (width `n_states`, `AT_STATE` helpers, aliased into `solver_shared`)
  and registers it only while smoothing is active. Cubie configures it with
  `instance_label="error"`, reads `error_atol`, `error_rtol`,
  `error_max_iters`, `error_residual_reduction` and `error_residual_floor`
  (falling back to the `krylov_*` settings when omitted), and stores its
  compiled device function as `error_linear_solver_fn`. For
  `GenericRosenbrockWStep`, cubie reuses the cached-Jacobian solver instead.
- Cubie builds the smoothing RHS from the generated `apply_mass` helper. For
  DIRK and Rosenbrock-W, cubie evaluates `M @ raw_error` (for DIRK, at the
  final stage state, time and drivers into `error_rhs`). For FIRK, cubie
  evaluates `M @ (sum_i w_i * K_i) - gamma * h * f(y_n)` at the step-start
  state.

## DIRK stage data
Cubie stores `k_i = M^-1 @ f(Y_i)` in `stage_rhs`. For implicit stages, cubie
stores `stage_increment / dt`. For explicit stages, cubie calls the generated
`evaluate_inv_mass_f` helper (plain `f` for an identity mass matrix).

## Solver helpers
- Pass `get_solver_helper_fn` at construction to implicit steps and the DAE
  initialiser. Cubie calls
  `get_solver_helper_fn(role, jacobian_at=..., prefactored=..., stacked=..., **kwargs).device_function`
  with a role name (`"residual"`, `"linear_operator"`, `"apply_mass"`, ...) or
  the configured `preconditioner_type`: `jacobian_at="step"` for frozen-J
  chains, `stacked=True` for FIRK, `jacobian_at="state"` for error smoothing,
  and `prefactored=True` for step-start LU factors. Cubie validates
  `preconditioner_type` against `PRECONDITIONER_ROLES`.
- At construction and in `update()` (when you pass a recognised key), cubie
  calls `build_implicit_helpers()` to request the solver helpers, pass them to
  the child solver factories, and store their device functions and
  `OperationCounts` on the step config (in `build()`, cubie reads only that
  config). Cubie raises `ValueError` if you change `tableau` or `n_states`
  through a step's `update()` (rebuilding the step in `SingleIntegratorRunCore`
  instead), and keeps the step's existing tableau when you pass `tableau=None`.
- In `BatchSolverKernel.performance_defaults`, cubie reads
  `performance_defaults` and `step_operation_count`. In `Solver.optimize`,
  cubie benchmarks the configurations in `optimisation_candidates`.
- When `linear_correction_type="lu"` (`uses_direct_solver`), cubie requests the
  `lu_solve` role and sizes the solver's `lu_factor` buffer from
  `HelperResult.lu_nnz` via `update(lu_solve_fn=..., lu_nnz=...)`.

## Simplified Newton (`inexact_newton`)
When `ImplicitStepConfig.inexact_newton` is `True` (default `False` on the
config, overridden per algorithm in defaults), cubie freezes the Newton
iteration matrix at the start of each step while keeping the residual exact.
For frozen-J solves, cubie wires a per-step prepare function
(`(state, parameters, drivers, t, h, cached_aux) -> uint32`, OR'd into the step
status) into `compile_settings.prepare_jacobian_fn`, resizes
`cached_auxiliaries`, and sets `use_cached_auxiliaries=True` on the solver.
With LU, `ImplicitStepConfig.prefactored` (default `True`) controls whether
cubie builds step-start LU factors per distinct tableau diagonal (`True`) or
factorises the frozen entries on every call (`False`). For FIRK with LU, cubie
runs the stacked prefactored eigenvalue block transform, and cubie reuses its
real block for error smoothing. For `GenericRosenbrockWStep`, cubie ignores
both flags and always prefactors.

## Dependencies
### Internal
- `cubie.CUDAFactory` — step, config and cache base classes.
- `cubie.buffer_registry` — buffer allocation for shared and local memory.
- `cubie.integrators.matrix_free_solvers` — `NewtonKrylov` and
  `LinearSolverBase` subclasses (`MRLinearSolver`, `BiCGSTABSolver`,
  `LUSolver`, attached to implicit steps).
- `cubie._cudasim_extensions` — `cuda` (`cuda.all_sync`, `cuda.activemask` for
  FSAL warp votes).
- `cubie._utils` — `build_config`, `PrecisionDType`, validators.
- Solver-helper device functions from the ODE system via
  `get_solver_helper_fn` (role names `residual`, `linear_operator`,
  `neumann`/`jacobi`, `apply_mass`, `evaluate_inv_mass_f`,
  `time_derivative_rhs`, paired with variant kwargs).

### External
- `numba` (`cuda`, `uint32`), `attrs`, `numpy` (coefficient math and
  embedded-weight solves).

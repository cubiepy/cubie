<!-- Parent: ../AGENTS.md -->

# codegen

## Purpose
In `cubie.odesystems.symbolic.codegen`, cubie generates Python source strings for
Numba-CUDA device factories from parsed symbolic equations. When you call any
`generate_*` function with `ParsedEquations` (or `JVPEquations`) and a
`SystemLayout`, cubie converts the equations to the `engine/` IR through
`engine.adapter.system_ir` and returns a source string defining a
`*_factory(precision, ...)` function. Cubie does not compile CUDA in this
subpackage. Instead, in `SymbolicODE.get_solver_helper()`, cubie writes the
generated source to disk through `ODEFile`, imports the module, and calls the
factory to JIT-compile a Numba CUDA device function.

In this subpackage, cubie generates the explicit `dxdt` and observables
right-hand sides, explicit time derivatives, the analytic Jacobian and
Jacobian-vector products (JVP), direct sparse LU solves, and the three
matrix-free callbacks that implicit solvers use:

- **Linear operator** (`out = β·M·v − γ·a_ij·h·(J·v)`)
- **Nonlinear residual** (`out = β·M·u − γ·h·f(base_state + a_ij·u)`)
- **Neumann preconditioner** (truncated Horner series approximating
  `(β·I − γ·a_ij·h·J)⁻¹·v`)

Because the linear operator is the exact Jacobian of the nonlinear residual with
respect to the stage increment `u`, cubie places `a_ij` differently in the
operator and the residual by design. Keep all three forms aligned whenever you
change sign or scaling conventions.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Where cubie re-exports `linear_operators`, `lu_solver`, `nonlinear_residuals` and `preconditioners`, plus the engine printer exports (`print_cuda`, `print_cuda_multiple`, `CUDA_FUNCTIONS`). You import `dxdt`, `time_derivative`, `jacobian`, `lu_pivoting`, `_matrix_utils` and `_stage_utils` by full module path. |
| `_matrix_utils.py` | Where cubie normalises a mass matrix (`None` or a 0/1 diagonal) into per-row boolean flags via `mass_diagonal_flags`, checks for identity mass via `mass_matrix_is_identity`, and computes the real block eigenstructure of `inv(A)` via `block_eigenstructure` for transformed FIRK solves. |
| `dxdt.py` | Where cubie generates factories and source lines for `dxdt(state, parameters, drivers, observables, out, t)` (`generate_dxdt_fac_code`, `generate_dxdt_lines`), `get_observables(...)` (`generate_observables_fac_code`, `generate_observables_lines`) and `evaluate_inv_mass_f(...)` (`generate_evaluate_inv_mass_f_code`). Because the identity is the only invertible derived mass matrix, cubie emits the plain `dxdt` body for `evaluate_inv_mass_f` and raises `ValueError` if any mass row is zero. |
| `time_derivative.py` | Where cubie generates `time_derivative_rhs(state, parameters, drivers, driver_dt, observables, out, t)` via `generate_time_derivative_fac_code` (and body lines via `generate_time_derivative_lines`) to compute ∂RHS/∂t (direct time derivative, driver chain rule via `driver_dt`, and chain rule through intermediates) for Rosenbrock-W methods. |
| `jacobian.py` | Where cubie runs pure-symbolic differentiation on the engine IR (without emitting CUDA). In `generate_jacobian`, cubie builds the full analytic Jacobian as row-major IR expression lists via chain rule over auxiliaries, and in `generate_analytical_jvp`, cubie builds a `JVPEquations` container with pinned `j_ij` symbols and `Arr("jvp", i)` product terms. Because each call differentiates the equations from scratch, in `SymbolicODE`, cubie builds both once per compile through `helper_registry.system_jacobian` and `system_jvp_equations`, caches them in `ODECache.helpers`, and passes them into the generators (cubie differentiates on demand only when you omit them). |
| `linear_operators.py` | Where cubie generates matrix-free linear operators (`generate_linear_operator_code`), auxiliary-cache preparation (`generate_prepare_jac_code`, returning `(code, aux_count)`), mass-matrix application (`generate_apply_mass_code`), and shared FIRK JVP stage helpers (`build_stage_jvp_assignments`, `build_stage_cached_jvp_assignments`, `cached_shared_assignments`). |
| `preconditioners.py` | Where cubie generates Neumann-series (`generate_neumann_preconditioner_code`), diagonal-Jacobi (`generate_jacobi_preconditioner_code`) and identity (`generate_no_preconditioner_code`) preconditioners. For Neumann and Jacobi, cubie emits a single factory template per variant whose device signature ends with `..., v, out, jvp` and binds `order` at factory call time (for Jacobi, cubie selects the plain diagonal solve when you pass `order=0`). |
| `lu_pivoting.py` | Where cubie implements four static sparse LU pivot orderings with a shared signature (`markowitz_ordering`, `min_fill_ordering`, `natural_ordering`, `amd_ordering`), plus `best_ordering`, where cubie runs all four and returns the ordering with the fewest `L + U` nonzeros. |
| `lu_solver.py` | Where cubie generates direct sparse LU solves (`generate_lu_solve_code`, `generate_init_lu_solve_code`, `generate_lu_prepare_blocks_code`, `generate_lu_smoothing_solve_code`) for `LUSolver`, returning `(code, lu_nnz)`. Cubie runs symbolic factorisation in `lu_pivoting.best_ordering` order on `W = beta*M - gamma*a_ij*h*J` and emits straight-line elimination and substitution with literal indices. Cubie folds `beta` and `gamma` (and `a_ij` when uniform) in as literals, prefers nonzero-mass diagonals and same-stage-block pivots on stacked FIRK matrices, raises `ValueError` on a structurally singular pattern, stores inverse pivots on the diagonal, compacts prefactored `cached_aux` layouts, and always returns `uint32(0)` from the generated device solve. |
| `nonlinear_residuals.py` | Where cubie generates Newton residual factories (`generate_residual_code` for single-stage and flattened FIRK systems, `generate_init_residual_code` for DAE consistent initialisation) plus `build_stage_substitutions` for multi-stage renaming. |
| `_stage_utils.py` | Where cubie prepares FIRK Butcher tableau metadata for multi-stage builders. In `prepare_stage_data`, cubie converts `A` and `c` into IR values and a stage count, and in `build_stage_metadata`, cubie emits `_cubie_codegen_c_<i>` and `_cubie_codegen_a_<i>_<j>` symbol assignments. |

## Generator variants
When you call a Jacobian-facing generator, you pass a `HelperVariant`, which
combines the request axes `jacobian_at`, `prefactored` and `stacked`:

- **`PLAIN`** (single-stage Newton): cubie treats `state` as the stage increment
  and substitutes `state_sym -> base_state[i] + a_ij * state[i]` inline.
- **`AT_STATE`** (error smoothing): cubie keeps the same signature without
  increment substitution, evaluates `J` at `state`, leaves `base_state` unused,
  and uses `a_ij` only to scale the matrix.
- **`STACKED_STAGES`** (FIRK): cubie flattens all stages into one `s·n` system
  and bakes stage coupling (`A ⊗ J`) and per-stage time nodes into the body
  using `_stage_utils`.
- **`CACHED_STACKED`** (FIRK simplified Newton): cubie evaluates the flattened
  operator against a Jacobian frozen at the step-start state, emitting one
  shared `v`-independent auxiliary chain (`cached_shared_assignments`) with
  cached slots bound and instantiating only the `v`-dependent assignments per
  stage (`build_stage_cached_jvp_assignments`).
- **`PREFACTORED`** (`lu_solve` and `lu_prepare_blocks` only): cubie emits
  substitution against step-start per-diagonal LU factors stored in
  `cached_aux`. When every diagonal entry of the tableau is zero (as in a
  Rosenbrock-W tableau), cubie factorises a single block with `a_ij = 1`.
- **`PREFACTORED_STACKED`** (direct sparse LU): cubie emits the eigenvalue
  block-transform substitution against step-start real and complex block
  factors stored in `cached_aux`.
- **`CACHED` / `prepare_jac`** (step-start Jacobian caching, such as in
  Rosenbrock-W): cubie treats `state` as the evaluation state with no increment
  substitution. Once per step, cubie fills `cached_aux` using the `prepare_jac`
  companion function and reads those slots back in the operator and
  preconditioner. Cubie chooses which `v`-independent JVP assignments (named
  auxiliaries, Jacobian entries and `_cse` locals) to cache in
  `parsing/auxiliary_caching.plan_auxiliary_cache` by solving a maximum-weight
  closure min-cut over device-weighted operation counts
  (`engine.count_device_ops`). Cubie charges `JVPEquations.read_price` (default
  `8`) per operator call for each cached slot, up to `cache_slot_limit` slots
  (default `2 * len(jvp_terms)`, overridable via `max_cached_terms`). Cubie
  keeps assignments that read cached values in the runtime body and moves
  removed nodes whose consumers are all removed into the prepare body without
  allocating a cache slot for them.

For request dispatch and helper identities, see `../AGENTS.md` (the
`get_solver_helper` section) and `../helper_registry.py`. Treat the
device-function signatures in each template docstring as the contract, and
declare factory-binding signatures in the registry.

## Generators emit strings
In each `generate_*` function, cubie formats Python source from a module-level
`*_TEMPLATE`. To wire a new generator into `SymbolicODE`, add a matching
`SolverHelperRole` subclass in `../helper_registry.py`. Templates are
indentation-sensitive: when you join printed bodies from
`print_cuda_multiple(...)`, keep the exact leading spaces (8 inside a factory
body and 12 inside the preconditioner's `for _ in unroll_if(...)` loop). Pass
the factory's `unroll_solver_element` or `unroll_other_small` flag into any
emitted `unroll_if` loop.

## Sign and coefficient convention
Cubie generates the linear operator as `β·M·v − γ·a_ij·h·(J·v)` (with an
explicit `a_ij`), the nonlinear residual as `β·M·u − γ·h·f(base + a_ij·u)`
(with `a_ij` only inside the evaluation point), and the preconditioner as an
approximation to `(β·I − γ·a_ij·h·J)⁻¹` with `h_eff = (γ·a_ij / β)·h`. Because
the operator is `∂residual/∂u`, cubie pulls `a_ij` out of the chain rule in the
operator. Update all three generators together if you ever change these
conventions. For non-cached plain variants, cubie substitutes
`state -> base_state + a_ij * state`, whereas for cached and at-state variants
cubie reads `state` directly without increment substitution.

## The `_cubie_codegen_` namespace
Cubie folds fixed parameters into equations as numeric literals rather than
naming them, and folds `beta` and `gamma` (and `a_ij` when supplied as a
constant) into linear operators, nonlinear residuals, preconditioners and direct
sparse LU factories as numeric literals (keyed through `folded_args` in
`helper_registry.py`). Cubie places every generated name under the
`_cubie_codegen_` prefix, including scalar device arguments
(`_cubie_codegen_h`, `_cubie_codegen_a_ij`), factory locals (`_cubie_codegen_n`,
`_cubie_codegen_order`, `_cubie_codegen_beta_inv`, `_cubie_codegen_h_eff_factor`,
`_cubie_codegen_unroll_element`, `_cubie_codegen_unroll_small`), tableau
metadata (`_cubie_codegen_c_<i>`, `_cubie_codegen_a_<i>_<j>`) and IR locals
(`_cubie_codegen_dx_*`, `_cubie_codegen_dxout_*`, `_cubie_codegen_aux_*`,
`_cubie_codegen_j_*`, `_cubie_codegen_jvp_*`, `_cubie_codegen_inv_diag_*`,
`_cubie_codegen_lu_*`, `_cubie_codegen_time_*`, and stage renames
`_cubie_codegen_s<i>_*`). When you parse a system, cubie rejects any user
variable name starting with `_cubie_codegen_`. In any new generator, bind
nothing outside that prefix except the template's positional argument names (`t`
stays bare). Expose `(precision, lineinfo=None)` on generated factory
signatures, plus `order`, `unroll_solver_element` and `unroll_other_small` on
preconditioner factories.

## Mass matrix and order
Cubie accepts `M` as `None` (identity) or as the 0/1 diagonal matrix that
cubie produces during structural simplification for torn DAE systems, and
converts it into per-row boolean flags. For rows with mass 1, cubie emits the
plain form, and for rows with mass 0, cubie emits the algebraic residual form.
You can pass `order` to preconditioner factories to set the series truncation
degree (default `1` for Neumann, `0` for Jacobi and identity).

## Helper pipeline
Cubie runs helper generation in four stages: parsed equations, JVP graph, cache
selection, and per-helper source emission. Because `generate_analytical_jvp` is
the most expensive stage, pass a prebuilt `JVPEquations` through
`jvp_equations=` to the operator, preconditioner and cached-JVP generators
whenever you have one. When generating cached bodies, cubie reads the graph
views (`cached_runtime_assignments()`, `jacobian_entry(i, j)`,
`prepare_fill_assignments()`, `cached_slot_order`), and for stacked cached
operators cubie renames them per stage through `build_stage_jvp_assignments` or
`build_stage_cached_jvp_assignments`. Keep non-cached variants independent of
the cache selection.

## Printing
Cubie prints IR assignments with `engine/printer.py`, passing `sysir.arrayrefs`
as the scalar-to-array symbol map. During printing, cubie wraps numeric
literals in `precision(...)` while keeping array indices as plain integers,
expands small integer powers into multiplication chains up to
`_POW_CHAIN_LIMIT`, maps functions through `CUDA_FUNCTIONS` and user-function
aliases, and emits `Piecewise` expressions as branchless `cuda.selp` calls.

## Codegen hygiene
- Run `engine.prune_unused(..., output_name=...)` last in every `_build_*`
  helper so cubie drops intermediates that do not contribute to the named
  output (`'out'`, `'jvp'`, `'cached_aux'`, `'x'`).
- In multi-stage builders, apply one combined substitution map per stage in a
  single `engine.xreplace` call, using `build_stage_substitutions` to rename
  every non-`dx` LHS per stage.
- Respect the `cse` flag by calling `cse_and_stack` when `True` and
  `topological_sort` when `False`.
- Register `default_timelogger` events at module import time and bracket each
  generator's work with `start_event` and `stop_event`.
- When testing a new or changed generator, verify emitted operators against
  finite-difference Jacobians and check consistency across the operator,
  residual and preconditioner rather than checking only that the source imports.

## Dependencies
### Internal
- `cubie.odesystems.layout` (`SystemLayout`)
- `cubie.odesystems.symbolic.engine.adapter` (`buffer_maps`, `system_ir`)
- `cubie.odesystems.symbolic.parsing` (`ParsedEquations`, `JVPEquations`,
  `TIME_SYMBOL`)
- `cubie.time_logger` (`default_timelogger`)
- `cubie.odesystems.symbolic.structural.bipartite` (`BipartiteGraph`,
  `maximal_matching` for the LU structural-rank check)
- Consumed by `SymbolicODE` (via `helper_registry`) and, downstream, by
  `cubie.integrators.matrix_free_solvers` and the implicit algorithms.

### External
- `sympy` at the conversion boundary (via `engine.from_sympy`) and for converting
  tableau coefficients to floats in `lu_solver.py`.
- `mpmath` and `numpy` in `_matrix_utils.py` (`block_eigenstructure` and
  `mass_matrix_is_identity`).
- `numba` (CUDA) is the target of the emitted source and is invoked downstream,
  not in this subpackage.

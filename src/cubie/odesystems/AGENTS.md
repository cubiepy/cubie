<!-- Parent: ../AGENTS.md -->

# odesystems

## Purpose
This directory defines the abstract base class, variable/layout
containers, compile-settings containers, mass-matrix helpers and
solver-helper contracts for CUDA-backed ODE and DAE systems.

`BaseODE(CUDAFactory)` is the abstract root (never instantiated
directly). It owns the `CUDAFactory` cache interaction, the declared
parameters and default initial values, the `ODEData` compile settings
(precision, operation ordering and `fn_hash`) and a child factory (the
specialiser) whose `compiled_parameters` setting is the `ParameterSet`
for the batch and whose build products are the system's `layout`,
`mass` and equations. `SymbolicODE` (in `symbolic/`) is the concrete
subclass that generates and compiles `dxdt`, observables and
solver-helper device functions. `ODECache` holds the compiled outputs
that `build()` returns, while `ODEData` and `SystemSizes` store the
system metadata integrator factories read.

See `src/cubie/AGENTS.md` for the `CUDAFactory` build/cache/`update`
contract, closure capture, `_derived` memoisation and attrs conventions.

## Key Files
| File | Description |
|------|-------------|
| `baseODE.py` | Defines `BaseODE(CUDAFactory)` and `ODECache(CUDADispatcherCache)`. `ODECache` stores `dxdt_fn`, `observables_fn`, `helpers: SolverHelperCache` and `operation_counts: OperationCounts` (summed by `BaseODE.operation_count`). `BaseODE(precision, parameters, specialiser, ...)` stores declared parameters, default initial values and the specialiser child; `layout`, `sizes`, `mass`, `states`, `observables`, `swept_parameters`, `fixed_parameter_values` and `compiled_parameters` read from that child. `set_swept_parameters(names, fixed)` builds a `ParameterSet` and updates the child; `set_default_parameters` and `set_initial_values` replace defaults. Pickling or calling `copy()` returns an independent copy without the build cache. |
| `ODEData.py` | Defines `ODEData(CUDAFactoryConfig)` (precision, `operation_ordering` and `fn_hash`, without parameter state because the specialiser owns parameters), `OPERATION_ORDERINGS`, `ALL_ODE_PARAMETERS` and `SystemSizes` (frozen per-category counts passed to kernels, where `drivers` is the full drivers-buffer length including `driver_derivatives`). `SystemSizes.of_layout(layout)` builds counts from a `SystemLayout`. |
| `layout.py` | Defines `SystemLayout`: the ordered `VariableSet`s for states, observables and drivers, the batch's `ParameterSet` (whose swept entries give the parameter-array rows) and the `driver_derivatives` `(driver_index, order)` pairs placed after the drivers. Exposes `state_names`, `swept_names`, `observable_names`, `driver_names`, `dxdt_names` and `num_drivers`, with no defaults and no IR. `symbolic.engine.adapter.buffer_maps(layout)` maps it to IR buffer positions. |
| `solver_helpers.py` | Defines the solver-helper contract without importing `symbolic/`: `HelperVariant`, `SolverHelperRole` (auto-registering into `ROLE_REGISTRY` and `PRECONDITIONER_ROLES`, with capability-derived `legal_variants()`), `SCALAR_FACTORY_ARGS`, `ORDERED_FACTORY_ARGS`, frozen `SolverHelperRequest` (mapping `jacobian_at` in `{"stage", "state", "step"}`, `prefactored` and `stacked` to a `HelperVariant`, normalising `jacobian_at="step"` to `"stage"` on non-Jacobian roles), `HelperResult`, `OperationCounts`, `device_function_operation_count` and mutable `SolverHelperCache`. |
| `variables.py` | Defines frozen variable records (`Variable`, `State`, `Parameter`, `CompiledParameter`), `DIMENSIONLESS`, and ordered immutable sets (`VariableSet`, `ValuedSet`, `ParameterSet`). `ParameterSet.build` marks requested parameters as swept and fixes every other parameter at an explicit override or its default. |
| `_mass_utils.py` | Defines `mass_diagonal_flags(M, n)`, which validates a mass matrix (`None` or an `n x n` 0/1 diagonal) and converts it to a per-state tuple of booleans (`True` for a differential row, `False` for an algebraic row). Exposed on `BaseODE` as `mass_diagonal_flags`. |
| `__init__.py` | Re-exports `BaseODE`, `ODECache`, `ODEData`, `SystemSizes`, `SystemLayout`, the variable classes, and (from `symbolic/`) `SymbolicODE`, `create_ODE_system` and `load_cellml_model`. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `symbolic/` | IR-based CUDA code generation for `SymbolicODE(BaseODE)` (see `symbolic/AGENTS.md`). |

## ODECache and helpers
`SymbolicODE.build()` returns an `ODECache` holding `dxdt_fn`,
`observables_fn`, `operation_counts` and `helpers: SolverHelperCache`.
`SolverHelperRequest` rejects invalid role/variant combinations at
construction; valid requests return a `HelperResult`. When a compile
setting changes, `BaseODE` rebuilds its `ODECache` and starts a fresh
`SolverHelperCache`; the helper identity protocol lives in
`symbolic/AGENTS.md`. `BaseODE.get_solver_helper` raises
`NotImplementedError`, and `SymbolicODE` overrides it.

## BaseODE updates and identity
- The specialiser child (`symbolic/specialiser.py`) holds
  `compiled_parameters` (a `ParameterSet`) and assembles the parsed
  system for that set when it builds. `BaseODE.layout`, `sizes`,
  `mass`, `states` and `observables` read its build products, and
  `config_hash` recurses into the specialiser child.
- `BaseODE._update` forwards every update to the specialiser first.
  When the specialiser replaces its settings snapshot, `BaseODE._update`
  passes the specialiser's `fn_hash` into its own `ODEData` update so
  `BaseODE` rebuilds for the new specialisation. Because the
  specialiser has no child factories, its settings snapshot changes
  whenever its `config_hash` changes. `BaseODE` memoises `states` and
  `swept_set` through `_derived`.
- `BaseODE.set_swept_parameters(names, fixed)` builds a `ParameterSet`
  from the declared parameters, `names` and `fixed` through `_derived`
  and passes it to `update(compiled_parameters=...)`, so repeating the
  same request reuses the existing `ParameterSet` and triggers no
  rebuild.
- `BaseODE` keeps declared parameters and initial values outside its
  compile settings. `set_initial_values()` triggers no rebuild;
  `set_default_parameters()` re-runs `set_swept_parameters` with the
  current swept names so non-swept parameters compile with the updated
  defaults.
- The mass matrix is the specialiser product `mass` (`BaseODE.mass`), a
  float64 0/1 diagonal array or `None` for identity. Code generation
  reads it through `mass_diagonal_flags`; explicit algorithms and
  Neumann preconditioners reject a non-identity mass matrix.

## Adding a component category
To add a fourth category beyond states, parameters and observables, add
a `VariableSet` field on `SystemLayout`, a count field on `SystemSizes`
in `ODEData.py`, a property on `BaseODE` in `baseODE.py`, and construct
the set in `symbolic/parsing/assemble.py`.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDAFactory`, `CUDAFactoryConfig`,
  `CUDADispatcherCache`, `_CubieConfigBase`, `unroll_flag_converter`)
- `cubie._env` (`operation_ordering_default`)
- `cubie._utils` (`PrecisionDType`, `inrangetype_validator`)
- `cubie.backend.intrinsics` (`UnrollFlag`)
- `cubie.odesystems.symbolic` (re-exported in `__init__.py`)

### External
- `attrs`
- `numpy`
- numba-cuda-mlir (compilation in subclasses)

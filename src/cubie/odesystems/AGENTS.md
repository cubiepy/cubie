<!-- Parent: ../AGENTS.md -->

# odesystems

## Purpose
In this directory, cubie defines the `BaseODE` base class behind
`SymbolicODE`, variable and layout containers, compile-settings
containers, mass-matrix helpers and solver-helper contracts for
CUDA-backed ODE and DAE systems.

`BaseODE(CUDAFactory)` is the base class behind `SymbolicODE` (in
`symbolic/`), the only ODE/DAE system class in cubie. Through `BaseODE`,
cubie manages `CUDAFactory` caching, declared parameters and default
initial values, `ODEData` compile settings (precision, operation
ordering and `fn_hash`) and a child factory (the specialiser) whose
`compiled_parameters` setting is the batch's `ParameterSet` and whose
build products provide the system's `layout`, `mass` and equations. In
`SymbolicODE`, cubie generates and compiles `dxdt`, observables and
solver-helper device functions. Cubie returns compiled outputs from
`build()` in an `ODECache`, and stores system metadata for integrator
factories in `ODEData` and `SystemSizes`.

See `src/cubie/AGENTS.md` for the `CUDAFactory` build/cache/`update`
contract, closure capture, `_derived` memoisation and attrs conventions.

## Key Files
| File | Description |
|------|-------------|
| `baseODE.py` | Defines `BaseODE(CUDAFactory)` and `ODECache(CUDADispatcherCache)`. In `ODECache`, cubie stores `dxdt_fn`, `observables_fn`, `helpers: SolverHelperCache` and `operation_counts: OperationCounts` (summed by `BaseODE.operation_count`). In `BaseODE(precision, parameters, specialiser, ...)`, cubie keeps declared parameters, default initial values and the specialiser child, and reads `layout`, `sizes`, `mass`, `states`, `observables`, `swept_parameters`, `fixed_parameter_values` and `compiled_parameters` from that child. When you call `set_swept_parameters(names, fixed)`, cubie builds a `ParameterSet` and updates the child. When you call `set_default_parameters` or `set_initial_values`, cubie replaces defaults. When you pickle a system or call `copy()`, cubie returns an independent copy without the build cache. |
| `ODEData.py` | Defines `ODEData(CUDAFactoryConfig)` (precision, `operation_ordering` and `fn_hash`, without parameter state because the specialiser holds parameters), `OPERATION_ORDERINGS`, `ALL_ODE_PARAMETERS` and `SystemSizes` (frozen per-category counts passed to kernels, where `drivers` is the full drivers-buffer length including `driver_derivatives`). Call `SystemSizes.of_layout(layout)` to compute counts from a `SystemLayout`. |
| `layout.py` | Defines `SystemLayout`: the ordered `VariableSet`s for states, observables and drivers, the batch's `ParameterSet` (whose swept entries give the parameter-array rows) and the `driver_derivatives` `(driver_index, order)` pairs placed after the drivers. Provides `state_names`, `swept_names`, `observable_names`, `driver_names`, `dxdt_names` and `num_drivers`, with no defaults and no IR. Call `symbolic.engine.adapter.buffer_maps(layout)` to map a layout to IR buffer positions. |
| `solver_helpers.py` | Defines the solver-helper contract without importing `symbolic/`: `HelperVariant`, `SolverHelperRole` (auto-registered in `ROLE_REGISTRY` and `PRECONDITIONER_ROLES`, with capability-derived `legal_variants()`), `SCALAR_FACTORY_ARGS`, `ORDERED_FACTORY_ARGS`, frozen `SolverHelperRequest` (resolving `jacobian_at` in `{"stage", "state", "step"}`, `prefactored` and `stacked` to a `HelperVariant` and normalising `jacobian_at="step"` to `"stage"` on non-Jacobian roles), `HelperResult`, `OperationCounts`, `device_function_operation_count` and mutable `SolverHelperCache`. |
| `variables.py` | Defines frozen variable records (`Variable`, `State`, `Parameter`, `CompiledParameter`), `DIMENSIONLESS`, and ordered immutable sets (`VariableSet`, `ValuedSet`, `ParameterSet`). When you call `ParameterSet.build`, cubie marks requested parameters as swept and fixes every other parameter at an explicit override or its default. |
| `_mass_utils.py` | Defines `mass_diagonal_flags(M, n)`, in which cubie validates a mass matrix (`None` or an `n x n` 0/1 diagonal) and converts it to a per-state tuple of booleans (`True` for a differential row, `False` for an algebraic row). Exposed on `BaseODE` as `mass_diagonal_flags`. |
| `__init__.py` | Re-exports `BaseODE`, `ODECache`, `ODEData`, `SystemSizes`, `SystemLayout`, the variable classes, and (from `symbolic/`) `SymbolicODE`, `create_ODE_system` and `load_cellml_model`. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `symbolic/` | IR-based CUDA code generation for `SymbolicODE(BaseODE)` (see `symbolic/AGENTS.md`). |

## ODECache and helpers
When cubie calls `SymbolicODE.build()`, it returns an `ODECache`
holding `dxdt_fn`, `observables_fn`, `operation_counts` and
`helpers: SolverHelperCache`. When you construct a
`SolverHelperRequest`, cubie rejects invalid role/variant combinations
immediately. For every valid request, cubie returns a `HelperResult`.
When a compile setting changes, cubie rebuilds the `ODECache` and
starts a fresh `SolverHelperCache`. See `symbolic/AGENTS.md` for the
helper identity protocol. On `BaseODE`, `get_solver_helper` raises
`NotImplementedError`, and `SymbolicODE` overrides it.

## BaseODE updates and identity
- Cubie stores `compiled_parameters` (a `ParameterSet`) on the
  specialiser child (`symbolic/specialiser.py`) and assembles the
  parsed system for that set when the child builds. Through
  `BaseODE.layout`, `sizes`, `mass`, `states` and `observables`, cubie
  reads the child's build products, and `config_hash` recurses into the
  specialiser child.
- In `BaseODE._update`, cubie forwards every update to the specialiser
  first. When the specialiser replaces its settings snapshot, cubie
  passes the specialiser's `fn_hash` into `BaseODE`'s `ODEData` update
  so the system rebuilds for the new specialisation. Because the
  specialiser has no child factories, its settings snapshot changes
  whenever its `config_hash` changes. Cubie memoises `states` and
  `swept_set` on `BaseODE` through `_derived`.
- When you call `BaseODE.set_swept_parameters(names, fixed)`, cubie
  builds a `ParameterSet` from the declared parameters, `names` and
  `fixed` through `_derived` and passes it to
  `update(compiled_parameters=...)`. Repeating the same request reuses
  the existing `ParameterSet` and triggers no rebuild.
- Cubie keeps declared parameters and initial values outside `BaseODE`'s
  compile settings. Calling `set_initial_values()` triggers no rebuild.
  Calling `set_default_parameters()` re-runs `set_swept_parameters`
  with the current swept names so cubie compiles non-swept parameters
  with the updated defaults.
- Cubie exposes the specialiser's mass matrix through `BaseODE.mass` as
  a float64 0/1 diagonal array, or `None` for an identity mass matrix.
  During code generation, cubie reads it through `mass_diagonal_flags`.
  Cubie rejects a non-identity mass matrix when you select an explicit
  algorithm or a Neumann preconditioner.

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
- numba-cuda-mlir (compilation in `SymbolicODE`)

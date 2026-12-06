<!-- Parent: ../AGENTS.md -->

# symbolic

## Purpose
In `cubie.odesystems.symbolic`, cubie turns symbolic ODE and DAE definitions into
JIT-compiled Numba-CUDA device functions. Cubie uses SymPy only at the parse boundary:
when you pass equation strings, cubie parses them with `sympy.parse_expr`, accepts
SymPy expressions directly, and converts every expression to the hash-consed IR in
`engine/` inside `parsing/normalise.py`. From there, cubie runs structural
simplification, differentiation, substitution, CSE, hashing and printing on IR nodes.

In this top-level directory, cubie defines the user-facing system class (`SymbolicODE`),
its parameter-specialisation child factory (`SystemSpecialiser`), the concrete
solver-helper roles (`helper_registry`), the disk-backed source cache (`ODEFile`), and
shared utilities (hashing and the reserved codegen prefix). Cubie parses equations in `parsing/`, runs
structural simplification in `structural/`, and emits CUDA source strings in `codegen/`.
Through `SymbolicODE`, cubie parses input via `parsing.parse_system`, specialises the
result for the chosen swept parameters into a `SpecialisedSystem`, generates `dxdt`,
`observables` and solver-helper factories via `codegen/`, writes them to a per-system
module on disk, and reloads the compiled factories. Built on `BaseODE`, `SymbolicODE`
is cubie's symbolic ODE and DAE system class and the main entry point for defining
systems: users build one via `create_ODE_system()` (string, SymPy or callable) or
`load_cellml_model()`.

See `CUDAFactory` (root) for the build, cache and `update` contract, closure capture,
config and attrs conventions. See `BaseODE` (parent, `../AGENTS.md`) for `ODECache`,
`config_hash` and parameter updates.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package entry point where cubie star-imports `codegen`, `codegen.dxdt`, `codegen.jacobian`, `codegen.time_derivative`, `odefile`, `parsing`, `symbolicODE` and `sym_utils`, and declares `__all__ = ["SymbolicODE", "create_ODE_system", "load_cellml_model"]`. Cubie does not star-import `specialiser` or `helper_registry` here. |
| `symbolicODE.py` | Where cubie defines `_operation_source_hash`, `SymbolicODE(BaseODE)` and `create_ODE_system()`, coordinating parsing, codegen caching, swept parameters, units, optional Qt GUIs, and `get_solver_helper(role, **request_kwargs)`. Cubie reads `equations`, `user_functions` and `fn_hash` from the `SystemSpecialiser` child. |
| `specialiser.py` | Where cubie defines `SystemSpecialiser(CUDAFactory)` and `SpecialiserConfig` with one compile setting, `compiled_parameters: ParameterSet`. In `build()`, cubie calls `ParsedSystem.assemble(compiled_parameters)` to produce the `SpecialisedSystem` (`layout`, `sizes`, `equations`, `functions`, `fn_hash` and `mass`). |
| `helper_registry.py` | Where cubie registers one `SolverHelperRole` subclass per solver-helper role (`LinearOperator`, `NeumannPreconditioner`, `JacobiPreconditioner`, `NoPreconditioner`, `LuSolve`, `LuPrepareBlocks`, `LuSmoothingSolve`, `Residual`, `InitResidual`, `InitLuSolve`, `ApplyMass`, `EvaluateInvMassF`, `TimeDerivativeRHS`, and internal `PrepareJac`), along with `helper_source_hash`, `helper_member_hash`, `system_jacobian` and `system_jvp_equations`. |
| `odefile.py` | Where cubie defines `HEADER` and the `ODEFile` disk cache. Cubie writes generated factory source to `<cache root>/<name>/<name>_<hash10>.py` (using the root from `cubie.cache_root`, one file per source identity so cubie keeps each cached source file when you switch between swept-parameter sets), salts line 1 with `package_source_hash()[:16]`, guards writes with `_CacheFileLock`, checks per-function caching, and imports factories via `importlib`. |
| `sym_utils.py` | Shared symbolic utilities: `hash_system_definition` (order-independent SHA-256 over IR pair reprs, layouts and function bindings), `RESERVED_CODEGEN_PREFIX`, and SymPy `topological_sort`, `cse_and_stack` and `prune_unused_assignments` kept for CPU reference tests (in production, cubie uses the IR equivalents in `engine/`). |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `engine/` | Hash-consed expression IR and compute passes for SymPy conversion, differentiation, substitution, CSE, ordering, pruning and CUDA printing (see `engine/AGENTS.md`). |
| `codegen/` | CUDA source emitters for `dxdt`, `observables`, Jacobian/JVP, linear operators, preconditioners, residuals and time derivatives on the `engine/` IR (see `codegen/AGENTS.md`). |
| `parsing/` | Where cubie parses string, SymPy, callable and CellML input into a `ParsedSystem` and specialises it into a `SpecialisedSystem`, plus `JVPEquations` and auxiliary-caching heuristics (see `parsing/AGENTS.md`). |
| `structural/` | Structural simplification and tearing (singular derivative-block removal, alias elimination, Pantelides index reduction, dummy derivatives, exact integer-linear SCC matching, Modia tearing) run by cubie on every parsed system. Ported from ModelingToolkit.jl (c4177c335, a2b6dc56), StateSelection.jl (74df007e), BipartiteGraphs.jl (647b6a42), Graphs.jl (dffc7a64) and Modia.jl (via ModelingToolkit.jl). See `structural/AGENTS.md`. |

## get_solver_helper
In `build()`, cubie compiles only `dxdt` and `observables`. You request every other
device function through `get_solver_helper(role, **request_kwargs)`, passing a role name
or preconditioner type, and cubie assembles an immutable `SolverHelperRequest` with two
canonical identities:

- `helper_source_hash`: digest cubie computes from the role, variant, `fn_hash`,
  `operation_ordering`, any stage specification or cache selection used by the variant,
  and the role's `folded_args` to name the generated factory
  `<role>_<variant>_s<source hash>` in the `ODEFile`.
- `helper_member_hash`: digest cubie computes from the source hash plus the role's
  binding arguments to key the bound member in `ODECache.helpers`, so cubie reuses one
  generated factory across requests that share source.

To add a helper, add a `SolverHelperRole` subclass in `helper_registry.py` (declaring
its capabilities and implementing `generate`) and a matching generator in `codegen/`.
Cubie registers subclasses automatically. Cubie resolves `preconditioner_type` through
`PRECONDITIONER_ROLES`, and returns an identity (`out = v`) at the solver width from
`no_preconditioner` when you ask for `"none"`.

Cubie runs `Role.validate` on every request, including cache hits. When you ask for a
Neumann preconditioner on a mass-matrix system, cubie rejects the request. When you ask
for series orders on a Jacobi preconditioner with a stacked multi-stage operator, cubie
rejects that request too. For variants that read `cached_aux` (`cached`,
`cached_stacked`, `prefactored`), cubie builds the role's prepare companion via
`Role.prepare_request_kwargs` (`prepare_jac` for iterative helpers, `lu_prepare_blocks`
for prefactored LU) and reports its buffer size on `HelperResult.cached_auxiliary_count`.
For `lu_solve`, cubie reports the factor-buffer length on `HelperResult.lu_nnz` (`None`
when unsized). Cubie folds `operator_beta`, `operator_gamma` and the LU `a_ij` into
generated source as literals, keys them into the source hash through the role's
`folded_args`, and generates factories accepting `precision` (plus `order` for
preconditioners). For mass-consuming helpers, cubie reads `BaseODE.mass` (`None` or a
0/1 diagonal) and emits the residual form when a row is zero or the plain form when the
matrix is the identity. Cubie accepts only the plain variant for consistent-initialisation
helpers (`InitResidual`, `InitLuSolve`). Cubie generates the system's Jacobian and JVP
once per build through `system_jacobian` and `system_jvp_equations` and caches them in
`ODECache.helpers`.

## Swept and fixed parameters
At the start of code generation (`parsing/parsed_system.py`), cubie substitutes fixed
parameter values into the equations as IR literals, so cubie never emits a fixed
parameter name into generated source or captures fixed values in device functions. Cubie
keeps swept parameters as symbols read from the parameters array.

When you construct `SymbolicODE(parsed_system, precision, swept_parameters=...)`, cubie
builds the `ParameterSet` for those swept parameters and passes it to the
`SystemSpecialiser` child (`create_ODE_system`, `SymbolicODE.create` and
`load_cellml_model` forward `swept_parameters`). On the first read of a specialised
product, cubie assembles the system and orders the swept parameters in `SystemLayout`
to match the system's declared parameter order, regardless of the order you passed them
in. When you omit `name`, cubie derives one from `ParsedSystem.definition_hash`, which
excludes swept parameters and their values, so generated-code and kernel-cache
directories stay the same whichever parameters you sweep. When you call
`BaseODE.set_swept_parameters` with changed swept names or fixed values, cubie updates
`compiled_parameters` on the `SystemSpecialiser` child and re-assembles the parsed
system on the next read (re-running substitution, folding, structural simplification and
tearing, which can change the state layout and mass matrix).

## build() and system identity
In `build()`, cubie hashes `(fn_hash, operation_ordering)` through
`_operation_source_hash` and switches `self.gen_file` to a fresh `ODEFile` whenever
that source digest changes. Cubie computes `fn_hash` via `hash_system_definition` over
the folded equations, name-sorted state, `dxdt`, driver and observable layouts, the
ordered swept-parameter layout, derivative helpers, function aliases and
`nonfloat_functions`. Because cubie sorts equations by LHS name before hashing, cubie hits the same disk
cache whether you define a system with strings or SymPy expressions. On line 1 of each
file, cubie combines the digest with `package_source_hash()[:16]` so cubie regenerates
stale modules automatically when the codegen source changes.

## Gotchas
- In `ODEFile.function_is_cached`, cubie inspects the file textually and requires a
  top-level `def <name>(` with a `return ` indented four spaces deeper than the `def`
  line. Cubie treats any factory missing that structure as uncached.
- Cubie writes generated files under `cubie.cache_root.get_cache_root()` (default
  `<cwd>/generated`, read when you construct `ODEFile` and relocatable with
  `set_cache_root()`), and guards file writes with `_CacheFileLock` on a sibling
  `.lock` file.
- Because cubie builds a fresh `SystemLayout` each time you specialise a system, read
  `SymbolicODE.layout` again after updating swept or fixed parameters instead of
  holding an older reference.
- In `parameters_gui` and `states_gui`, cubie imports `cubie.gui` lazily inside the
  method because Qt is an optional dependency.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDAFactory`, `_CubieConfigBase`)
- `cubie.odesystems.baseODE` (`BaseODE`, `ODECache`)
- `cubie.odesystems.ODEData` (`SystemSizes`)
- `cubie.odesystems.layout` (`SystemLayout`)
- `cubie.odesystems.variables` (`ParameterSet`)
- `cubie.odesystems.solver_helpers` (`HelperResult`, `HelperVariant`, `OperationCounts`,
  `ORDERED_FACTORY_ARGS`, `SCALAR_FACTORY_ARGS`, `SolverHelperRequest`,
  `SolverHelperRole`, `device_function_operation_count`)
- `cubie.odesystems.symbolic.codegen` (source emitters)
- `cubie.odesystems.symbolic.parsing` (`parse_system`, `ParsedSystem`,
  `SpecialisedSystem`, `ParsedEquations`, `JVPEquations`)
- `cubie.odesystems.symbolic.engine.adapter` (`buffer_maps`)
- `cubie.cache_root` (`get_cache_root`) and `cubie.cubie_cache` (`_CacheFileLock`)
- `cubie._serialize` (`canonical_digest`), `cubie._env` (`operation_ordering_default`),
  and `cubie._utils` (`PrecisionDType`, `is_devfunc`, `package_source_hash`)
- `cubie.time_logger` (`default_timelogger`)
- `cubie._cudasim_extensions`, `cubie.backend.jit` and `cubie.backend.intrinsics` (in
  `ODEFile.HEADER`)
- `cubie.gui.*` (lazy, optional)

### External
- `attrs`, `sympy`, `numpy` (`dtype`, `float32`), and `numba-cuda-mlir` (in
  `ODEFile.HEADER`).

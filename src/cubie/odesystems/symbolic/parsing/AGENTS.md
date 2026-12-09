<!-- Parent: ../AGENTS.md -->

# parsing

## Purpose
Front end of the symbolic codegen pipeline. In `cubie.odesystems.symbolic.parsing`,
cubie converts every supported input form — newline-delimited or iterable equation
strings, SymPy equations, a Python callable, or a CellML file — into a
`ParsedSystem` with every parameter left as a symbol. Through `ParsedSystem.assemble`,
cubie folds fixed parameter values into that system as IR literals, runs structural
simplification via `structural.structural_simplify`, and returns a `SpecialisedSystem`
holding the buffer layout, frozen `ParsedEquations`, callables, source hash and mass
matrix.

Cubie routes `SymbolicODE.create` and `load_cellml_model` through `parse_system` and
normalises every input path through `normalise_input`. In this directory, cubie also
loads and caches CellML models (`load_cellml_model` and `CellMLCache`), stores
Jacobian-vector-product assignments (`JVPEquations`), and plans auxiliary caching
(`plan_auxiliary_cache`) for `codegen`.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package entry point where cubie star-imports `auxiliary_caching`, `cellml`, `jvp_equations`, `parse_primitives` and `parser`, and declares `__all__ = ["load_cellml_model"]`. |
| `parser.py` | Entry point (`parse_system`). Cubie detects whether `dxdt` is string, SymPy or callable input, routes callables through `function_parser`, normalises every path via `normalise_input`, and returns a `ParsedSystem`. |
| `parse_primitives.py` | Leaf module below `normalise`, `assemble` and `function_parser`, where cubie defines `ParsedEquations` (frozen attrs container partitioning equations into state derivatives, observables and auxiliaries, plus `mass_matrix` and `driver_derivatives`), `EquationWarning`, `PARSE_TRANSFORMS`, `KNOWN_FUNCTIONS`, `TIME_SYMBOL`, and shared lexing and user-function helpers. |
| `parsed_system.py` | Where cubie defines `ParsedSystem`, keeping every parameter symbolic until specialisation. Cubie exposes `declared_parameters`, `definition_hash`, `specialise(swept, values)` and `assemble(parameters)` on it, and rejects state, observable, parameter or driver names under the reserved codegen prefix. |
| `normalise.py` | Single symbolic front end and the SymPy-to-IR boundary. In `normalise_input`, cubie parses string, SymPy or pre-converted IR equations into `(lhs, rhs)` engine-IR pairs with `DerivativeRegistry` symbols (`NormalisedSystem`), reserving every name in the input so derivative symbols (`x_t`, `x_tt`, ...) cannot collide with user symbols. |
| `assemble.py` | Assembly backend on engine-IR pairs. In `assemble_simplified`, cubie runs `structural_simplify`, inlines observable definitions used by the dynamics with `fixpoint_sub`, builds the `SystemLayout` (sorted states, observables and drivers plus driver-derivative slots) and mass matrix, and returns a `SpecialisedSystem`. |
| `cellml.py` | Where cubie defines `load_cellml_model`. Cubie sanitises CellML symbols, rewrites removable GHK singularities when enabled, converts equations to IR, classifies states, parameters and observables, and calls `parse_system`. |
| `cellml_cache.py` | Where cubie defines `CellMLCache`, maintaining an on-disk LRU cache of `ParsedSystem` objects keyed by file-content SHA-256, loader arguments and GUI-edited values. |
| `jvp_equations.py` | Where cubie defines `JVPEquations` (mutable attrs) for ordered engine-IR JVP and auxiliary assignments (with JVP outputs as `Arr("jvp", i)`). Cubie computes dependency graphs, device-weighted op costs (`engine.count_device_ops`), JVP usage, `v`-dependence and slot limits, caches a `CacheSelection`, and exposes consumer views (`jacobian_entry`, `cached_slot_order`, `cached_partition`, `cached_runtime_assignments`, `prepare_fill_assignments`). |
| `auxiliary_caching.py` | Where cubie defines `CacheSelection` (frozen attrs) and `plan_auxiliary_cache`, solving a min-cut maximum-weight closure problem over the JVP graph to choose which `v`-independent leaves to cache in `cached_aux` slots during `prepare_jac`. |
| `function_inspector.py` | AST analyser for callable ODEs, where cubie defines `inspect_ode_function`, `FunctionInspection`, `_OdeAstVisitor` and `AstToSympyConverter`, handling container accesses, scalar `args=` parameters, `if`/`elif`/`else` synthesis to `IfExp`, constant `for`-loop unrolling, and user-function resolution. |
| `function_parser.py` | Where cubie defines `parse_function_input` and `infer_function_states`. Cubie translates a `FunctionInspection` into `(equation_map, funcs, new_params)` from declared state, parameter, driver and observable names, and infers state names when `states` is omitted. |

## parse_system and assemble
In `parse_system`, cubie returns a `ParsedSystem` with every parameter left as a symbol
(`parsed_system.py`). Through the `SystemSpecialiser` child of `SymbolicODE`, cubie
calls `ParsedSystem.assemble(parameters)` for the batch's `ParameterSet`, substitutes
fixed parameter values as IR literals, runs structural simplification, and returns a
`SpecialisedSystem` with the layout, buffer sizes, equations, callables, source hash
and mass matrix. Because cubie simplifies after substituting fixed values, the reduced
structure can depend on those fixed values. Cubie adds any inferred parameters to
`parsed_system.parameters`.

In `_detect_input_type`, cubie classifies `dxdt` as `"string"`, `"sympy"` or
`"function"`, and passes every path through `normalise_input` (in `_parse_function_path`,
cubie omits `state_priority`, `irreducible` and `simplify_options` because callable
inputs are explicit ODEs). With `strict=False` (default), cubie infers undeclared
right-hand-side symbols as parameters. With `strict=True`, cubie requires you to
declare every right-hand-side symbol and rejects a stateless system. In both modes,
cubie treats a left-hand-side assignment as defining its symbol.

## Normalisation and assembly
In `normalise_input`, cubie applies one set of state-aware rules and converts every
SymPy expression to engine IR before returning (cubie uses SymPy only during string
parsing, derivative-notation replacement and non-device user-function inlining):

- Cubie treats `dX` on the left-hand side as the derivative of `X` only when `X` is a
  declared unknown (or when you declare no states in non-strict mode, in which case
  cubie infers `X` as a state).
- Cubie treats `d(x, t)` (strings) and `sympy.Derivative` (SymPy input), including
  higher-order and nested forms, as explicit derivatives anywhere in an expression.
  Cubie also binds any unassigned `dX` token in an expression LHS or on a RHS to the
  derivative of unknown `X`.
- Cubie treats an equation with a numeric or expression LHS as an implicit equation.
- During assembly, cubie runs structural simplification after substituting fixed
  parameter values, so cubie treats an equation such as `Cs*dU = g(...)` as
  algebraic when `Cs` is zero and differential otherwise.
- When you assign a declared state algebraically, cubie eliminates it and emits an
  `EquationWarning`.
- Cubie inlines any observable definition used in the dynamics, so cubie never
  reads the observables buffer inside `dxdt`.
- Cubie creates SymPy symbols with `real=True` (`TIME_SYMBOL = sp.Symbol("t", real=True)`).

## Hash stability
Cubie computes `fn_hash` over the IR pairs' reprs after folding in fixed parameter
values, so cubie produces the same hash across every input pathway when systems
share the same equations, swept parameter names and fixed values, and a different
hash when fixed values change. Preserve this invariant when changing the
normaliser, assembler or specialisation.

## ParsedEquations and JVPEquations
`ParsedEquations` is frozen. Build an instance with
`ParsedEquations.from_equations`. In `codegen.jacobian.generate_analytical_jvp`,
cubie constructs `JVPEquations`, and in `JVPEquations.__attrs_post_init__`,
cubie populates its private `_*` dependency and cost fields.

## Drivers
When you pass a `drivers` dict to `parse_system`, cubie reads only the driver names
and stores no sampled driver data in the parsed system (you pass sampled data to the
solver via `DriverSamples`). In `ParsedEquations.driver_derivatives`, cubie maps each
driver-derivative symbol read by the equations to `(driver, order)`, and places those
derivative slots after the drivers in the drivers buffer.

## CellML
In `cellml.py`, cubie imports the vendored `cubie.vendored.cellmlmanip` directly. When
`show_gui=False`, cubie checks `CellMLCache` in `load_cellml_model` before loading the
XML file. When `show_gui=True`, cubie opens
`cubie.gui.parameters_editor.edit_pre_parse_dicts` and checks the cache with the edited
values. During conversion, cubie maps the model's single independent derivative
variable to `t` (raising `ValueError` if a model has more than one), converts numeric
`Dummy` atoms (such as `_0.5`) into `sp.Float`/`sp.Integer`, converts equations to
engine IR with `from_sympy`, turns algebraic equations with a numeric RHS into
parameters, and treats remaining algebraic equations as observables or auxiliaries.

Through `CellMLCache`, cubie maintains an on-disk LRU cache (up to 5 configurations per
model) under `<cache root>/<model>/`, keyed by the file's SHA-256 digest plus
serialised arguments in `cellml_cache_manifest.json`. If you change any byte in the
file (including whitespace), cubie invalidates the entry. Because cubie caches the
unspecialised `ParsedSystem`, cubie reuses one cached entry across every choice of
`swept_parameters` and every `precision`.

## User functions
On the string path, cubie renames user functions with a trailing underscore during
parsing so they do not clash with SymPy built-ins. For CUDA device functions and
functions with derivative helpers, cubie wraps each function in a dynamic `sp.Function`
subclass where `fdiff` returns `d_<name>` (or the supplied derivative helper's
`__name__`). You can pass a `user_function_derivatives` entry as a single callable or a
list in increasing derivative order, and cubie records each function and helper mapped
to its next helper's name in `derivative_names`. Give every derivative helper its own
`__name__`, distinct from every user function and every other helper, because cubie
looks helpers up by name in generated modules.

In `check_derivative_orders`, cubie raises `ValueError` when cubie
differentiates a user function past its last supplied helper. Cubie inlines non-device
Python callables symbolically when they accept SymPy arguments. In `function_parser`,
cubie leaves `dxdt` local names out of the symbol map so cubie inlines `expr` from
`dx = expr; return [dx]`.

## function_inspector
In `_OdeAstVisitor`, cubie unrolls `for` loops completely at parse time (including
inside `if` branches) when the loop target is a simple name and the iterable is a
literal `range(...)` with integer-literal arguments or a literal list or tuple. Cubie
raises `NotImplementedError` for any other `for` loop, as well as `while`,
comprehensions, generators, `with`, `try`, `match`, nested `def`, `del`, `assert`,
`raise`, `global` and `nonlocal`. Inside `if`/`elif`/`else` branches, cubie accepts
only assignments and nested `if`/`for` statements.

In `AstToSympyConverter`, cubie resolves user-function calls before `KNOWN_FUNCTIONS`,
inlines `dxdt`-named locals, and (when `strict_names=True`) raises `ValueError` on an
unknown bare name, suggesting the container spelling when that name is declared. In
`inspect_ode_function`, cubie records extra positional arguments used only by bare name
in `scalar_params` (matching SciPy's `args=` convention), and in `function_parser`,
cubie binds each one to the like-named declared parameter or driver (inferring an
undeclared scalar as a parameter with an `EquationWarning` when `strict=False`).

## auxiliary_caching
In `plan_auxiliary_cache`, cubie selects `v`-independent nodes (including `_cse`
locals) to cache in `cached_aux` slots while keeping consumers of a cached leaf in the
runtime operator body so they read from that slot. Cubie models selection as a min-cut
maximum-weight closure problem over the JVP graph: when cubie moves a node out of
runtime it saves that node's device-weighted cost (`engine.count_device_ops`) and pays
`read_price` per operator evaluation for the cached slot, leaving a removed node
uncached only when it removes every consumer of that node as well. When a plan exceeds
`cache_slot_limit`, cubie raises `read_price` by bisection and trims any remaining
excess slots. Cubie records the final price used in `CacheSelection.read_price` and the
work evaluated in both `prepare_jac` and the runtime body in `duplicate_cost`.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDADispatcherCache`)
- `cubie.odesystems.layout` (`SystemLayout`)
- `cubie.odesystems.ODEData` (`SystemSizes`)
- `cubie.odesystems.variables` (`Parameter`, `ParameterSet`, `ValuedSet`, `Variable`,
  `VariableSet`)
- `cubie.odesystems.symbolic.sym_utils` (`RESERVED_CODEGEN_PREFIX`,
  `hash_system_definition`)
- `cubie.odesystems.symbolic.engine` (`expr`, `from_sympy`, `adapter.buffer_maps`)
- `cubie.odesystems.symbolic.structural` (`simplify`, `reassemble`, `symbolics`,
  `system_structure`)
- `cubie.odesystems.symbolic.symbolicODE` (`SymbolicODE`, lazy in `cellml.py`)
- `cubie.odesystems.symbolic.codegen.jacobian` (where cubie builds `JVPEquations`,
  imported by callers rather than here)
- `cubie.vendored.cellmlmanip` (vendored)
- `cubie.cache_root` (`get_cache_root`)
- `cubie._utils` (`is_devfunc`, `devfunc_returns_nonfloat`, `mass_equal`,
  `mass_matrix_converter`, `PrecisionDType`)
- `cubie.time_logger.default_timelogger`
- `cubie.gui.parameters_editor` (lazy)
### External
- `sympy` (symbols, parsing, `Function`, `Piecewise`)
- `attrs` (`ParsedEquations`, `ParsedSystem`, `SpecialisedSystem`, `JVPEquations`,
  `CacheSelection`)
- `numpy` (precision dtype in the CellML loader)
- Stdlib `ast`, `copy`, `inspect`, `textwrap`, `pickle`, `json`, `hashlib`, `logging`,
  `pathlib`, `re`, `time`, `warnings`, `collections`.

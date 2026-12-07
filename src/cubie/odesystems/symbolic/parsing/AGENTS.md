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
normalises every input path through `normalise_input`. This directory also owns CellML
loading (`load_cellml_model` and `CellMLCache`), the Jacobian-vector-product container
(`JVPEquations`), and the auxiliary cache planner (`plan_auxiliary_cache`) used by
`codegen`.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Star-imports `auxiliary_caching`, `cellml`, `jvp_equations`, `parse_primitives` and `parser`, and declares `__all__ = ["load_cellml_model"]`. |
| `parser.py` | Entry point (`parse_system`). Detects whether `dxdt` is string, SymPy or callable input, routes callables through `function_parser`, normalises every path via `normalise_input`, and returns a `ParsedSystem`. |
| `parse_primitives.py` | Leaf module below `normalise`, `assemble` and `function_parser`. Defines `ParsedEquations` (frozen attrs partitioning equations into state derivatives, observables and auxiliaries, plus `mass_matrix` and `driver_derivatives`), `EquationWarning`, `PARSE_TRANSFORMS`, `KNOWN_FUNCTIONS`, `TIME_SYMBOL`, and shared lexing and user-function helpers. |
| `parsed_system.py` | Defines `ParsedSystem`, keeping every parameter symbolic until specialisation. Exposes `declared_parameters`, `definition_hash`, `specialise(swept, values)` and `assemble(parameters)`, and rejects state, observable, parameter or driver names under the reserved codegen prefix. |
| `normalise.py` | Single symbolic front end and the SymPy-to-IR boundary. `normalise_input` parses string, SymPy or pre-converted IR equations into `(lhs, rhs)` engine-IR pairs with `DerivativeRegistry` symbols (`NormalisedSystem`), reserving every name in the input so derivative symbols (`x_t`, `x_tt`, ...) cannot collide with user symbols. |
| `assemble.py` | Assembly backend operating on engine-IR pairs. `assemble_simplified` runs `structural_simplify`, inlines observable definitions used by the dynamics with `fixpoint_sub`, builds the `SystemLayout` (sorted states, observables and drivers plus driver-derivative slots) and mass matrix, and returns a `SpecialisedSystem`. |
| `cellml.py` | Defines `load_cellml_model`. Sanitises CellML symbols, rewrites removable GHK singularities when enabled, converts equations to IR, classifies states, parameters and observables, and calls `parse_system`. |
| `cellml_cache.py` | Defines `CellMLCache`, an on-disk LRU cache of `ParsedSystem` objects keyed by file-content SHA-256, loader arguments and GUI-edited values. |
| `jvp_equations.py` | Defines `JVPEquations` (mutable attrs) for ordered engine-IR JVP and auxiliary assignments (with JVP outputs as `Arr("jvp", i)`). Computes dependency graphs, device-weighted op costs (`engine.count_device_ops`), JVP usage, `v`-dependence and slot limits, caches a `CacheSelection`, and exposes consumer views (`jacobian_entry`, `cached_slot_order`, `cached_partition`, `cached_runtime_assignments`, `prepare_fill_assignments`). |
| `auxiliary_caching.py` | Defines `CacheSelection` (frozen attrs) and `plan_auxiliary_cache`, which solves a min-cut maximum-weight closure problem over the JVP graph to choose which `v`-independent leaves cubie caches in `cached_aux` slots during `prepare_jac`. |
| `function_inspector.py` | AST analyser for callable ODEs. Defines `inspect_ode_function`, `FunctionInspection`, `_OdeAstVisitor` and `AstToSympyConverter`, handling container accesses, scalar `args=` parameters, `if`/`elif`/`else` synthesis to `IfExp`, constant `for`-loop unrolling, and user-function resolution. |
| `function_parser.py` | Defines `parse_function_input` and `infer_function_states`. Translates a `FunctionInspection` into `(equation_map, funcs, new_params)` from declared state, parameter, driver and observable names, and infers state names when `states` is omitted. |

## parse_system and assemble
`parse_system` returns a `ParsedSystem` with every parameter left as a symbol
(`parsed_system.py`). The `SystemSpecialiser` child of `SymbolicODE` calls
`ParsedSystem.assemble(parameters)` for the batch's `ParameterSet`, which substitutes
fixed parameter values as IR literals, runs structural simplification, and returns a
`SpecialisedSystem` with the layout, buffer sizes, equations, callables, source hash
and mass matrix. Because cubie simplifies after substituting fixed values, the reduced
structure can depend on those fixed values. Cubie adds any inferred parameters to
`parsed_system.parameters`.

`_detect_input_type` classifies `dxdt` as `"string"`, `"sympy"` or `"function"`, and
cubie passes every path through `normalise_input` (`_parse_function_path` omits
`state_priority`, `irreducible` and `simplify_options` because callable inputs are
explicit ODEs). With `strict=False` (default), cubie infers undeclared right-hand-side
symbols as parameters; with `strict=True`, cubie requires you to declare every
right-hand-side symbol and rejects a stateless system. In both modes, cubie treats a
left-hand-side assignment as defining its symbol.

## Normalisation and assembly
In `normalise_input`, cubie applies one set of state-aware rules and converts every
SymPy expression to engine IR before returning (SymPy appears only during string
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
  parameter values, so an equation such as `Cs*dU = g(...)` becomes algebraic when
  `Cs` is zero and differential otherwise.
- When you assign a declared state algebraically, cubie eliminates it and emits an
  `EquationWarning`.
- Cubie inlines any observable definition that the dynamics depend on, so generated
  `dxdt` code never reads the observables buffer.
- Cubie creates SymPy symbols with `real=True` (`TIME_SYMBOL = sp.Symbol("t", real=True)`).

## Hash stability
Cubie computes `fn_hash` over the IR pairs' reprs after folding in fixed parameter
values, so identical systems with the same swept parameter names and fixed values
produce the same hash across every input pathway, and different fixed values produce
different hashes. Preserve this invariant when changing the normaliser, assembler or
specialisation.

## ParsedEquations and JVPEquations
`ParsedEquations` is frozen; build an instance with `ParsedEquations.from_equations`.
`codegen.jacobian.generate_analytical_jvp` constructs `JVPEquations`, and
`JVPEquations.__attrs_post_init__` populates its private `_*` dependency and cost
fields.

## Drivers
A `drivers` dict supplies only the driver names; the parsed system stores no sampled
driver data (you pass sampled data to the solver via `DriverSamples`).
`ParsedEquations.driver_derivatives` maps each driver-derivative symbol read by the
equations to `(driver, order)`, and cubie places those derivative slots after the
drivers in the drivers buffer.

## CellML
`cellml.py` imports the vendored `cubie.vendored.cellmlmanip` directly. When
`show_gui=False`, `load_cellml_model` checks `CellMLCache` before loading the XML file;
when `show_gui=True`, it opens `cubie.gui.parameters_editor.edit_pre_parse_dicts` and
checks the cache with the edited values. During conversion, cubie maps the model's
single independent derivative variable to `t` (raising `ValueError` if a model has more
than one), converts numeric `Dummy` atoms (such as `_0.5`) into `sp.Float`/`sp.Integer`,
converts equations to engine IR with `from_sympy`, turns algebraic equations with a
numeric RHS into parameters, and treats remaining algebraic equations as observables or
auxiliaries.

`CellMLCache` maintains an on-disk LRU cache (up to 5 configurations per model) under
`<cache root>/<model>/`, keyed by the file's SHA-256 digest plus serialised arguments
in `cellml_cache_manifest.json`; changing any byte in the file (including whitespace)
invalidates the entry. Because cubie caches the unspecialised `ParsedSystem`, one
cached entry serves every choice of `swept_parameters` and every `precision`.

## User functions
On the string path, cubie renames user functions with a trailing underscore during
parsing so they do not clash with SymPy built-ins. For CUDA device functions and
functions with derivative helpers, cubie wraps each function in a dynamic `sp.Function`
subclass whose `fdiff` emits `d_<name>` (or the supplied derivative helper's
`__name__`). A `user_function_derivatives` entry can be a single callable or a list in
increasing derivative order, and `derivative_names` maps each function and helper to
the next helper's name. Give every derivative helper its own `__name__`, distinct from
every user function and every other helper, because generated modules look helpers up
by name.

`check_derivative_orders` raises `ValueError` when an expression differentiates a user
function past its last supplied helper. Cubie inlines non-device Python callables
symbolically when they accept SymPy arguments. In `function_parser`, cubie leaves
`dxdt` local names out of the symbol map so `dx = expr; return [dx]` inlines `expr`.

## function_inspector
`_OdeAstVisitor` unrolls `for` loops completely at parse time (including inside `if`
branches) when the loop target is a simple name and the iterable is a literal
`range(...)` with integer-literal arguments or a literal list or tuple. Cubie raises
`NotImplementedError` for any other `for` loop, as well as `while`, comprehensions,
generators, `with`, `try`, `match`, nested `def`, `del`, `assert`, `raise`, `global`
and `nonlocal`. Inside `if`/`elif`/`else` branches, cubie accepts only assignments and
nested `if`/`for` statements.

In `AstToSympyConverter`, cubie resolves user-function calls before `KNOWN_FUNCTIONS`,
inlines `dxdt`-named locals, and (when `strict_names=True`) raises `ValueError` on an
unknown bare name, suggesting the container spelling when that name is declared.
`inspect_ode_function` records extra positional arguments used only by bare name in
`scalar_params` (matching SciPy's `args=` convention), and `function_parser` binds each
to the like-named declared parameter or driver (inferring an undeclared scalar as a
parameter with an `EquationWarning` when `strict=False`).

## auxiliary_caching
`plan_auxiliary_cache` selects `v`-independent nodes (including `_cse` locals) to
cache in `cached_aux` slots; consumers of a cached leaf stay in the runtime operator
body and read from that slot. Cubie models selection as a min-cut maximum-weight
closure problem over the JVP graph: removing a node from runtime saves its
device-weighted cost (`engine.count_device_ops`), each cached slot adds `read_price`
per operator evaluation, and cubie leaves a removed node uncached only when it removes
every consumer of that node as well. When a plan exceeds `cache_slot_limit`, cubie
raises `read_price` by bisection and trims any remaining excess slots.
`CacheSelection.read_price` records the final price used and `duplicate_cost` records
the work evaluated in both `prepare_jac` and the runtime body.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDADispatcherCache`); `cubie.odesystems.layout`
  (`SystemLayout`); `cubie.odesystems.ODEData` (`SystemSizes`);
  `cubie.odesystems.variables` (`Parameter`, `ParameterSet`, `ValuedSet`, `Variable`,
  `VariableSet`); `cubie.odesystems.symbolic.sym_utils` (`RESERVED_CODEGEN_PREFIX`,
  `hash_system_definition`); `cubie.odesystems.symbolic.engine` (`expr`, `from_sympy`,
  `adapter.buffer_maps`); `cubie.odesystems.symbolic.structural` (`simplify`,
  `reassemble`, `symbolics`, `system_structure`);
  `cubie.odesystems.symbolic.symbolicODE` (`SymbolicODE`, lazy in `cellml.py`);
  `cubie.odesystems.symbolic.codegen.jacobian` (produces `JVPEquations`; imported by
  callers, not here); `cubie.vendored.cellmlmanip` (vendored); `cubie.cache_root`
  (`get_cache_root`); `cubie._utils` (`is_devfunc`, `devfunc_returns_nonfloat`,
  `mass_equal`, `mass_matrix_converter`, `PrecisionDType`);
  `cubie.time_logger.default_timelogger`; `cubie.gui.parameters_editor` (lazy).
### External
- `sympy` (symbols, parsing, `Function`, `Piecewise`); `attrs` (`ParsedEquations`,
  `ParsedSystem`, `SpecialisedSystem`, `JVPEquations`, `CacheSelection`); `numpy`
  (precision dtype in the CellML loader). Stdlib `ast`, `copy`, `inspect`, `textwrap`,
  `pickle`, `json`, `hashlib`, `logging`, `pathlib`, `re`, `time`, `warnings`,
  `collections`.

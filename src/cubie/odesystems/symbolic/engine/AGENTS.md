<!-- Parent: ../AGENTS.md -->

# engine

## Purpose
In `cubie.odesystems.symbolic.engine`, cubie provides the interned expression IR
and the compute passes used across the symbolic pipeline: SymPy conversion,
differentiation, substitution, common-subexpression elimination, dependency
ordering, pruning, system-IR adaptation and CUDA source emission. Cubie uses
SymPy only at the parse boundary (for string and AST parsing and user-supplied
SymPy expressions). In `parsing/normalise.py` and the CellML loader, cubie
converts every expression to IR with `from_sympy` before any downstream pass,
and reserves `to_sympy` for verification tests.

When Python pickles an IR node, cubie serialises it through its constructor
function so Python re-interns the expression on unpickling (which cubie relies
on for the CellML disk cache).

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package entry point where cubie re-exports the core IR node classes, constructors, constants, passes, SymPy converters and CUDA printer helpers in `__all__`. |
| `expr.py` | Where cubie defines the interned IR node classes (`Expr`, `Num`, `Sym`, `Local`, `Arr`, `Add`, `Mul`, `Pow`, `Call`, `Piecewise`, `Rel`, `BoolOp`, `BoolConst`), weak-pool interning, folding constructors, `xreplace`, `expand`, `rationalize`, `diff`, `free_atoms`, `count_ops`, `count_device_ops` and `DifferentiationError`. Cubie uses `Local` for generated scalar temporaries. |
| `from_sympy.py` | The only module in `engine/` that imports SymPy. Cubie defines memoised `from_sympy` and `convert_assignments` (SymPy to IR, including `sp.Heaviside` to `Piecewise`), `to_sympy` (for verification tests), `derivative_name_map` (to recover `fdiff` placeholder names from the parser's dynamic device-function classes) and `ConversionError`. |
| `adapter.py` | Where cubie defines `BufferMaps` and `buffer_maps(layout)` for read-only symbol-position and array-reference maps, plus `SystemIR` and `system_ir(equations, layout)` for the ordered symbol tables, array references and derivative names used by source generators. In `SystemIR.driver_symbols`, cubie lists drivers first and driver derivatives second. |
| `assignments.py` | Where cubie defines assignment-list transforms: `dfs_order`, `topological_sort` (supporting `liveness_auto`, `kahn`, `greedy` and `dfs` with deterministic tie-breaking), `prune_unused` and `cse_and_stack` (reference-counting CSE with partial `Add`/`Mul` subset matching, atomic-assignment inlining and shared-base power reduction). |
| `printer.py` | Where cubie defines `IRPrinter`, `CUDA_FUNCTIONS`, `indent_lines`, `print_cuda` and `print_cuda_multiple` to render IR as Numba-CUDA source: `precision(...)` casts on numeric literals and user functions (unless listed in `nonfloat_functions`), multiplication chains for small integer and integral-float powers up to `_POW_CHAIN_LIMIT`, `math.sqrt` for half powers, parenthesised reciprocals for negative integer powers, `cuda.selp` and `math.copysign` for `sign`, `%` for `Mod`, branchless `cuda.selp` selections for `Piecewise` with bitwise `&`/`|` predicates, `CUDA_FUNCTIONS` call mapping and scalar-to-array remapping. Cubie also accepts SymPy input at the printer boundary by converting it on entry. |

## Interning
Cubie interns every live expression in a weak pool so cubie stores structurally
identical expressions as one Python object (with `is` equality and `id`
hashing) and lets Python reclaim unused graphs. Inside the constructor
functions, cubie folds algebra as it builds each node: flattening sums and
products, collecting like terms and powers, folding numeric literals and
dropping zero/one identities. In `call`, cubie evaluates known math functions of
numeric literals whenever the result is finite. In `rel`, cubie folds numeric
comparisons to `TRUE` or `FALSE`. In `bool_op`, cubie folds boolean literals. In
`piecewise`, cubie drops false branches, stops at the first `TRUE` branch and
merges trailing branches matching the default value into the default.

Always build IR nodes through the constructor functions (`num`, `sym`, `add`,
and so on). If you instantiate a node class directly, you bypass interning and
break `xreplace` and CSE matching.

## Determinism
Cubie computes a structural `sort_key` on each node at construction and orders
commutative arguments by that key rather than by hash or intern order, so
generated source is byte-identical across processes. Never let set iteration
order influence emitted structure.

## Array references
Cubie represents a fixed-index array element as `Arr(name, index)` with an
integer index. In `from_sympy`, cubie converts bracket-named SymPy symbols
(such as `sp.Symbol("jvp[0]")`) and 1-D `sp.Indexed` leaves to `Arr`. For JVP
outputs, cubie uses `Arr("jvp", i)`.

## Differentiation
In `diff`, cubie looks up analytic rules in `_DERIVATIVES`: cubie turns `Min`
and `Max` into `Piecewise` selections, differentiates `Abs` to `sign`,
differentiates `Mod(a, b)` via `da - floor(a / b) * db`, and differentiates
`sign`, `floor` and `ceiling` to zero. For an unknown function, cubie emits a
`d_<name>` placeholder (stripping trailing underscores from `<name>` and
appending the argument index) unless you pass an override in
`derivative_names`. In `adapter.py`, cubie recovers those names from the
parser's `fdiff` classes with `derivative_name_map`. When you differentiate a
boolean expression (`Rel` or `BoolOp`) or one of the unsupported math functions
(`gamma`, `loggamma`, `hypot`, `fmod`, `remainder` and `copysign`), cubie
raises `DifferentiationError`.

## Substitution
In `xreplace`, cubie applies a single node-for-node mapping in one memoised
pass without revisiting replacement images. Build one combined map per stage
and compose maps when you need sequential substitutions instead of walking the
graph repeatedly.

## Common-subexpression elimination
In `cse_and_stack`, cubie extracts every multiply-referenced composite node and
then runs a partial-subset pass (`_find_partial_subsets`) to recover sharing
hidden by n-ary flattening (for example, `2*e*a` and `e*a`). Cubie continues
`_cse<N>` numbering after any existing generated locals and orders the result
with `topological_sort`. Before and after extraction, cubie inlines literal-,
symbol- and local-valued assignments into later right-hand sides
(`_inline_atomic_assignments`) and reduces related non-integer powers of the
same base (`x**p` with `x**(p±1)`, `x**(2p)`, `x**(2p±1)`) to one named primal
power (`_reduce_pow_families`). In both passes, cubie leaves the original
assignments in place for a later `prune_unused` call to drop.

## Dependencies
### Internal
- Cubie imports `cubie.odesystems.layout.SystemLayout` (in `adapter.py`) and
  `cubie._env.operation_ordering_default` (in `assignments.py`).
- Cubie uses this package across `codegen/`, `structural/`, `parsing/` and
  `symbolicODE.py`.
### External
- `sympy` (only in `from_sympy.py`), `attrs` (`SystemIR`) and stdlib
  `fractions`.

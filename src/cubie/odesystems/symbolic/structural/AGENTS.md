<!-- Parent: ../AGENTS.md -->

# structural

## Purpose
In `cubie.odesystems.symbolic.structural`, cubie runs structural simplification and tearing
for DAE systems, following the continuous-system `mtkcompile` pipeline of
ModelingToolkit.jl. Starting from a general DAE (implicit equations, higher-order
derivatives, and algebraic unknowns), cubie runs singular derivative-block removal,
perfect-alias elimination, trivial tearing, exact integer-linear singularity removal,
Pantelides index reduction, dummy-derivative state selection, exact matching of
integer-linear SCCs, and Modia tearing. Cubie then reassembles an explicit ODE or, when
algebraic loops cannot be torn symbolically, a semi-explicit index-1 system with residual
equations paired with algebraic states.

Call `structural_simplify(StructuralState) -> SimplifiedSystem` to run the full pipeline.
In `parsing/normalise.py` and `parsing/assemble.py`, cubie builds the `StructuralState`,
calls `structural_simplify`, and consumes the resulting `SimplifiedSystem`.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package entry point where cubie exports `structural_simplify`, `SimplifiedSystem`, `StructuralState`, `ExtraEquationsSystemError`, `ExtraVariablesSystemError`, and `InvalidSystemError` in `__all__`. |
| `simplify.py` | Where cubie defines the pipeline driver `structural_simplify` (the `mtkcompile!` equivalent) and verifies the residual and algebraic-state pairing of unbalanced results. |
| `system_structure.py` | Where cubie defines `StructuralState` (combining MTK's `TearingState` and `SystemStructure`). Cubie stores equations as `(lhs, rhs)` IR pairs alongside `fullvars`, incidence and solvable graphs, an integer-linear subsystem matrix, ranks, and priorities. Cubie looks up derivative chains through the registry (`derivative_of`, `primal_of`, `is_algebraic`), analyses solvability via linear expansion, differentiates equations and variables symbolically, and mutates the system through `add_variable`, `add_equation`, `rewrite_from_row`, and `rm_eqs_vars`. |
| `bipartite.py` | Where cubie defines `BipartiteGraph` (sorted forward and backward adjacency between equations and variables), `Matching` with an inverse view, augmenting-path `maximal_matching`, and the `UNASSIGNED` and `SELECTED_STATE` sentinels. |
| `digraph.py` | Where cubie defines matching-oriented directed views (`DiCMOBiGraphT`, `DiCMOBiGraphF`), iterative Tarjan SCC, `find_var_sccs` (BLT ordering), `toposort_equations`, and `IncrementalCycleTracker` to keep tearing assignments acyclic. |
| `diffgraph.py` | Where cubie defines `DiffGraph` for equation differentiation chains with an inverse view. |
| `clil.py` | Where cubie defines the `SparseMatrixCLIL` integer matrix and fraction-free Bareiss elimination (`bareiss`, pivoting through a list of column masks with a CLIL-specialised update and `find_masked_pivot`). |
| `symbolics.py` | Where cubie defines engine-IR primitives: structural `linear_expansion`, `fixpoint_sub` (with a cycle guard), `total_derivative`, `linear_dependencies` (fraction-free elimination with numeric-first pivots gated by a caller predicate, returning the rows spanned by the pivot rows along with their multipliers), and `DerivativeRegistry` (the plain-symbol stand-in for MTK `Differential` terms and the single record of every derivative chain, keyed by interned `ir.Sym` nodes). |
| `derivative_block.py` | Where cubie defines `eliminate_singular_derivative_blocks`. When an equation's derivative terms are an exact linear combination of pivot equations' derivative terms, cubie replaces it with the derivative-free equation implied by that combination. Cubie gates symbolic pivots with the `allow_symbolic` and `allow_parameter` division policy and leaves alone any equation with an unknown in a derivative coefficient. |
| `alias_elimination.py` | Where cubie runs perfect-alias elimination (using sign-tracking union-find and forcing variables in conflict groups to zero), trivial tearing, and the integer-linear `alias_elimination` driver. |
| `singularity_removal.py` | Where cubie runs `structural_singularity_removal` over the integer-linear subsystem and rebuilds the matrix with `get_new_mm`. |
| `pantelides.py` | Where cubie runs Pantelides index reduction and `computed_highest_diff_variables`. |
| `dummy_derivatives.py` | Where cubie selects dummy-derivative states (`dummy_derivative_graph`), computing integer-Jacobian rank via Bareiss elimination one column at a time with a structural-rank fallback. |
| `exact_matching.py` | Where cubie defines `match_linear_sccs`. Before Modia tearing, cubie reduces each square SCC of homogeneous integer-linear equations with Bareiss elimination over its own variables (choosing derivative pivots first) so the variables can be solved explicitly in sequence, then rewrites the equations, `mm` rows, incidence graph, and solvable graph. For a singular SCC, cubie emits a warning and hands it to tearing. |
| `tearing.py` | Where cubie defines `ModiaTearing` (per-SCC greedy tearing of an incidence graph along its solvable graph, kept acyclic with `IncrementalCycleTracker`, followed by a final tear of free equations on overdetermined systems), `TearingResult` (which holds the free equations), and `free_equations`. |
| `reassemble.py` | Where cubie defines `default_reassemble`, producing a `SimplifiedSystem`. Cubie cuts dummy derivatives from their base variables, lowers unsolved higher-order derivatives to first order (turning an unsolved derivative `x_t` into a state and adding `0 ~ D(x) - x_t`), builds differential, observed, and residual equations per SCC in BLT order, and reads the unknowns from the unsolved equations. |
| `consistency.py` | Where cubie checks system balance and structural singularity with best-effort offender reporting. |
| `errors.py` | Where cubie defines `InvalidSystemError`, `ExtraVariablesSystemError`, `ExtraEquationsSystemError`, and `raise_unmatched`, the shared reporter for unmatched equations and variables. |

## Sources
All ported code is translated to Python with 0-based indices. In each module docstring,
cubie records the source (package, commit, file, and function) of every ported part and
marks code written specifically for cubie as "Not ported".

| Source | Licence | Used in |
|--------|---------|---------|
| ModelingToolkit.jl c4177c335 | MIT | `tearing.py`, `reassemble.py`, `dummy_derivatives.py`, `consistency.py`, `system_structure.py`, `alias_elimination.py` (`trivial_tearing`), `singularity_removal.py` (`get_new_mm`), `digraph.py` (`find_var_sccs`, `toposort_equations`), `pantelides.py`, `bipartite.py` (`SelectedState`) |
| ModelingToolkit.jl a2b6dc56 | MIT | `simplify.py` (pipeline order, `_pantelides_reassemble_state`, `_integer_jacobian`), `alias_elimination.py` (perfect-alias and integer-linear alias elimination), `system_structure.py` (`always_present`) |
| StateSelection.jl 74df007e | MIT | `clil.py`, `diffgraph.py`, `pantelides.py`, `singularity_removal.py`, `consistency.py`, `errors.py` |
| BipartiteGraphs.jl 647b6a42 (v0.1.14) | MIT | `bipartite.py`, `digraph.py` (`DiCMOBiGraphT`/`F`) |
| Graphs.jl dffc7a64 (v1.15.0) | BSD-2-Clause | `digraph.py` (`tarjan_scc`, `IncrementalCycleTracker`) |
| Modia.jl, via ModelingToolkit.jl c4177c335 | MIT | `tearing.py` (Modia tearing) |

Licence texts are in the repository's `THIRD_PARTY_LICENSES`.

## Conventions
- Store equations as `(lhs, rhs)` engine IR pairs, and manipulate their sides with
  `ir.sub`, `ir.free_atoms`, and `ir.xreplace`.
- Represent derivative terms as plain registered symbols in `DerivativeRegistry` rather
  than `Differential` wrappers. Cubie names them `x_t`, `x_tt`, and so on when minted,
  appending an underscore while a name is already taken (cubie reserves every name in the
  input during parsing). Cubie keeps `dX` as the name of the `dxdt` output for state `X`.
- Use `DerivativeRegistry` as the single record of derivative chains. Through
  `StructuralState.derivative_of` and `primal_of`, cubie reads a variable's chain from the
  registry and `var2idx`. Cubie uses `DiffGraph` only for `eq_to_diff`. Call
  `registry.cut` to turn a dummy derivative into an ordinary variable, and call
  `registry.move_derivative` to rebase a chain when cubie encounters an existing
  `0 ~ x_t - y` during lowering.
- Modify per-variable lists (`fullvars`, `state_priorities`, `canonical_ranks`,
  `always_present`) only through `add_variable` and `rm_eqs_vars`, and add equations only
  through `add_equation`.
- Call `find_eq_solvables` to recompute an equation's solvable edges from scratch.
- When you differentiate expressions with `ir.diff`, pass
  `StructuralState.derivative_names`.
- When you call `bareiss`, cubie returns the pivot columns in elimination order, so their
  count equals the matrix rank.
- When cubie differentiates a driver term (declared through `StructuralState(drivers=...)`),
  cubie adds the derivative as a known.
- Cubie does not support discrete systems, state machines, hierarchical connections, or
  SDE tearing.

## Determinism
Cubie orders `StructuralState.fullvars` with occurring derivative symbols first (by base
name and derivative order), then the rest of their chains down to the base unknowns (by
base name and descending order), and then the remaining unknowns by base name. When two
candidates tie, cubie picks the lower index. Cubie orders equations by their printed form
`f"{lhs} ~ {rhs}"`.

For both `find_var_sccs` (BLT order of the condensation) and `toposort_equations`
(evaluation order of an SCC's solved equations), cubie uses the engine's depth-first
`dfs_order`. Cubie visits roots (nodes with no incoming dependencies) in index order for
SCCs and in the given equation order within an SCC, follows dependencies in ascending index
order, and emits each node before its dependents. Keep every order determined by indices
and list order rather than hash order, and never iterate a Python `set` when the iteration
order affects the output.

## Mutation
Cubie mutates `StructuralState` in place at every stage of the pipeline. When you assign
an equation through `Matching.__setitem__`, cubie updates the inverse view automatically
and unassigns the equation's previous variable (which cubie relies on in
`generate_derivative_variables`). In `BipartiteGraph`, cubie stores forward and inverse
views in shared backing lists, so mutating one view updates the other. When you remove
equations or variables with `rm_eqs_vars`, cubie renumbers all indices in place. Use the
returned `old_to_new` maps to update external indices, and rebuild `mm` with `get_new_mm`.

## Output contract
Cubie returns `SimplifiedSystem.differential_states` and `algebraic_states` in BLT order,
with `dxdt` storing an explicit right-hand side for each differential state and observed
assignments sorted topologically. Cubie pairs each `residuals[i]` with
`algebraic_states[i]` by walking alternating pre-tearing and tearing matches
(`torn_partner`) from the residual's equation to its torn variable, so each paired
algebraic state is referenced by its residual. When residuals exist, cubie builds the mass
matrix from `differential_states` in `parsing/assemble.py`.

For balanced, nonsingular inputs, cubie pairs every residual with an algebraic state. If
a singular tearing solve leaves an imbalance under `fully_determined=True`, cubie emits a
warning. For `fully_determined=False` results, cubie checks that residuals and algebraic
states can be matched one to one through the states referenced by each residual (directly
or through observed assignments). If unpaired residuals or states remain, cubie raises
`ExtraEquationsSystemError`, `ExtraVariablesSystemError`, or (when both remain)
`InvalidSystemError` naming the unpaired items.

## Dependencies
### Internal
- `cubie.odesystems.symbolic.engine` (for IR nodes, `xreplace`, `diff`, `free_atoms`,
  `dfs_order` for BLT and equation ordering, and `topological_sort` for observed
  sorting). Cubie calls this subpackage from `parsing/normalise.py`, `parsing/assemble.py`,
  and `codegen/lu_pivoting.py` (which uses `bipartite`). Keep modules in `structural/`
  free of upward imports and SymPy imports, because cubie converts every expression to
  engine IR at the parse boundary.
### External
- Stdlib `bisect`, `typing`, `warnings`.

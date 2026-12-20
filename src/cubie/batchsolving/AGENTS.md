<!-- Parent: ../AGENTS.md -->

# batchsolving

## Purpose
In this package, cubie provides its high-level batch-integration layer,
split between two main classes.

- **`Solver`** (and the one-call `solve_ivp` wrapper) is the user-facing
  layer. You pass it a `BaseODE` or `SymbolicODE` system and inputs
  (dicts or arrays of initial values, parameters, and drivers). Cubie
  routes loose keyword arguments into typed settings groups, builds the
  input grid, launches the batch kernel, and returns a `SolveResult` or
  `DeviceSolveResult`.
- **`BatchSolverKernel`** is the CUDA layer and the only kernel with a
  batch-wide view. In one launch, cubie maps each run to a
  `SingleIntegratorRun` device function that integrates one trajectory
  in isolation, while coordinating the integrator, array managers, and
  memory manager.

Host and device buffer management lives in `arrays/`. See
`src/cubie/AGENTS.md` for `CUDAFactory` build, cache, `update`, config,
and `attrs` conventions.

## Key Files
| File | Description |
|------|-------------|
| `solver.py` | Public API: `Solver` and `solve_ivp()`. You can also pass raw equations (a callable, string, or iterable of strings) to `solve_ivp`, which cubie builds via `_system_from_equations` using state names from a `y0` dict and parameter defaults from a `parameters` dict (cubie rejects array `parameters` for raw equations). On `Solver`, cubie keeps `system_interface`, `input_handler` (`BatchInputHandler`), and `kernel` (`BatchSolverKernel`), forwards `driver_interpolator` to the kernel-owned interpolator, and forwards most result and setting getters to `kernel`. You call `Solver.compile(parameters)` to compile the kernel a solve with those parameters would use, and `Solver.set_swept_parameters(names)` to declare which parameters a narrowed parameters array holds. Cubie raises `KeyError` if you pass a system parameter name as a keyword argument. Cubie records what you passed in `Solver.given` (`SolverSettings`) and what cubie solves with in `Solver.effective` (`EffectiveSettings`). You can check overrides with `Solver.is_given(name)`, read the given settings with the current logging level from `Solver.settings_dict(for_new_process=...)` (omitting the memory manager when `for_new_process=True`), clone a solver with `Solver.copy()` (`Solver(system.copy(), **settings_dict())`), and inspect optimisation candidates with `optimisation_candidates(force)` (where cubie keeps user-given performance keys fixed unless `force=True`). |
| `solver_settings.py` | Frozen settings records on `_CubieConfigBase`. In `SolverSettings`, cubie defines one field per setting `Solver` accepts (`None` means not given) and stores given arrays as read-only copies and lists as tuples. In `EffectiveSettings`, cubie adds the fields populated during resolution. When you call `EffectiveSettings.as_kwargs()`, cubie keeps explicit `None` values for optional intervals and `mem_proportion` (the `passes_none` fields). |
| `resolve_defaults.py` | In `resolve(given, system, interface)`, cubie builds `EffectiveSettings` from user-given settings (algorithm, controller and gains, step bounds, algorithm, tableau and DAE step defaults, inner tolerances, output indices via `VariableSelection`, and loop intervals and flags). |
| `BatchSolverKernel.py` | `BatchSolverKernel(CUDAFactory)`, `RunParams`, and `BatchSolverCache`. Here cubie compiles and launches the `@cuda.jit` batch kernel and manages `ArrayInterpolator` (`driver_interpolator`), `InputArrays`, `OutputArrays`, and memory-manager registration. In `build_kernel()`, cubie attaches a `CUBIECache` from the config's `cache` settings and `config_hash`. You pass `BatchSolverKernel(system, **settings)` one flat settings dict covering memory keys, kernel config fields, interpolator keys, and integrator child settings. During `update`, cubie updates the memory manager, interpolator (refreshing driver evaluator settings only when the interpolator's config hash changes), integrator, and finally the kernel config with the integrator's `loop_fn` and compile flags. In `run()`, cubie raises `ValueError` when the system declares drivers and none are supplied. You can compile ahead of time with `compile()` or query the disk cache with `kernel_is_cached()`. |
| `BatchSolverConfig.py` | `BatchSolverConfig(CUDAFactoryConfig)`, `CacheSettings`, and `ActiveOutputs(_CubieConfigBase)`. In `BatchSolverConfig`, cubie stores `precision`, `loop_fn`, `compile_flags`, `coefficients_shape`, `max_registers`, `kernel_name`, plus hash-excluded (`eq=False`) `blocksize`, `auto_performance`, and nested `cache: CacheSettings` (updated through loose keys `cache_enabled`, `max_cache_entries`, `cache_dir` in `ALL_CACHE_PARAMETERS`). In `ActiveOutputs.from_compile_flags(...)`, cubie derives booleans for which output arrays are produced. |
| `BatchInputHandler.py` | `BatchInputHandler` and module-level grid builders (`unique_cartesian_product`, `combinatorial_grid`, `verbatim_grid`, `generate_grid`, `combine_grids`, `extend_grid_to_array`). Here cubie converts user dicts and arrays into `(variable, run)` 2D arrays. Cubie plans assembled grids compactly and writes them directly into a buffer allocated under the memory manager's host policy (pinned within budget, memmap past the spill threshold), avoiding a full-size intermediate. Cubie passes a right-sized, correct-precision user array through without copying. |
| `SystemInterface.py` | Live view onto a bound system's variable sets. Here cubie resolves between labels and indices, and uses `merge_variable_labels_and_idxs` to combine `save_variables` and `summarise_variables` labels with index keyword arguments into final index arrays. |
| `comparison.py` | `ComparisonRunner(solver, inits, params, duration, settling_time, t0)` is the candidate-timing runner cubie shares between `calibrate` and `optimize`. Cubie stages the batch on the device once, switches the solver between `Candidate`s via `Solver.update` (plus block size and residency), and times each candidate on the staged arrays. With `compile(candidates)`, cubie returns accepted candidates and records an error message for each rejected one. With `time(candidates)`, cubie returns `CandidateTiming`s. Cubie handles warm-up and batch sizing with `warm()`, `size_batch(candidates, waves)`, and `fit_batch(measured, target_ms, grow, shrink)`, ranks timings by success tier then time with `rank_timings`, and restores the opening configuration in `close()`. |
| `_compile_worker.py` | Worker entry point run as `python -m cubie.batchsolving._compile_worker`. In `main()`, cubie reads a pickled `(sys.path, system_bytes, cache_root, settings_list)` tuple from standard input, calls `compile_candidates`, and writes a pickled list of one error string per candidate to standard output (or `None` when the worker cannot unpickle the system). |
| `calibration.py` | Backend for `Solver.calibrate`. In `run_calibration`, cubie races `CandidateSpec`s (`algorithm` plus settings) in stages through a `ComparisonRunner` and returns a `CalibrationResult` (winner, ranking, and per-candidate `CandidateResult`s). Cubie selects each stage's winner via `rank_timings`, recalls earlier measurements for repeated configurations, and sizes the batch at the requested duration. |
| `optimize.py` | Backend for `Solver.optimize`. In `run_optimization`, cubie times the solver's `optimisation_candidates(force)` across `launch_candidates(kernel, runs=)` through a `ComparisonRunner` and applies the fastest `LaunchResult` via `apply_launch`. Cubie ramps duration toward `target_ms` before sizing the batch. |
| `solveresult.py` | Pure data containers with no stream or memory operations. In `SolveSpec`, cubie holds a frozen configuration snapshot. In `SolveResult`, cubie owns the solve's host buffers via `OutputArrays.loan_host_arrays` (zero copy), masks failed runs with NaN in place, keeps the solve's `stream`, and derives `time`, `time_domain_array`, `summaries_array`, `as_numpy`, `as_numpy_per_summary`, and `as_pandas` lazily. In `DeviceSolveResult`, cubie holds device-array handles to the output buffers plus the kernel's stream for `Solver.solve(on_device=True)`. |
| `writeback_watcher.py` | `WritebackWatcher` (daemon thread) and `WritebackTask`. Cubie polls CUDA events with `event.query()` to copy completed pinned-buffer chunks into host arrays (D2H writeback) or release H2D staging buffers. |
| `_utils.py` | In `name_and_compile_kernel(kernel_function, kernel_name, jit_kwargs)`, cubie renames `__name__` and the last segment of `__qualname__` before `@cuda.jit` so profiler and disassembly symbols match `kernel_name`. In `format_time_domain_label(label, unit)`, cubie returns `"label [unit]"` or bare `label` when dimensionless. |
| `__init__.py` | Defines the `ArrayTypes` alias (`Optional[Union[NDArray, DeviceNDArrayBase, MappedNDArray]]`) and re-exports the package's public surface. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `arrays/` | Host and device array managers (`InputArrays`, `OutputArrays`, `BaseArrayManager`, `ManagedArray`) for allocation, chunked transfers, and writeback. See `arrays/AGENTS.md`. |

## Data flow
When you call `Solver.solve()`, cubie executes these stages in order:

1. If you passed solve-time settings or changed the system externally,
   cubie calls `Solver.update(**kwargs)`.
2. Cubie validates `duration` against the effective timing settings with
   `check_duration`, memoised through `_derived`.
3. Cubie passes `initial_values` and `parameters` to `input_handler`,
   where cubie first calls `system.set_swept_parameters(swept, fixed)`
   and then builds `(n_vars, n_runs)` `inits` and `params` arrays
   matching `system.layout`. Cubie updates swept parameters before
   building the arrays because a compiled-in value can change which
   states a DAE retains.
4. Cubie calls `Solver.update()`, detects the system change via
   `kernel.system_config_stale`, and rebuilds the kernel when needed.
5. Cubie calls `kernel.run()`, records `RunParams`, queues buffer
   allocations through `InputArrays.update` and `OutputArrays.update`,
   calls `memory_manager.allocate_queue(self)` (splitting along the run
   axis into chunks if needed), and launches the kernel for each chunk.
6. For a host solve, cubie builds `SolveResult` in `Solver._host_result`
   while the kernel runs, synchronizes `kernel.stream`, and masks failed
   runs with NaN.

## Solver settings
In `Solver.__init__` and `Solver.update`, cubie flattens the settings
groups, updates `given`, updates the system's settings, resolves
`effective`, and passes `effective.as_kwargs()` (with `None` for unset
optional keys) to `kernel.update`. When a placement or unroll key is
`None`, cubie fills it in `BatchSolverKernel` from
`kernel.performance_defaults()` under `auto_performance=True`, or falls
back to its declared default when `auto_performance=False`.

- You pass `duration`, `settling_time`, and `t0` per solve rather than
  as solver settings. Cubie validates them with `check_duration` in
  `solve`, and omits them from `compile`.
- Cubie returns early from `Solver.update` when nothing changed and the
  system is not stale.
- When you pass `None` for a setting, cubie clears your override and
  restores the declared default. When you set `time_logging_level`,
  cubie updates the global `TimeLogger`.
- When you pass a `ButcherTableau` as `algorithm`, cubie resolves
  `algorithm` to its registered group name (`"erk"`, `"dirk"`, `"firk"`,
  or `"rosenbrock"` from `AlgorithmFacts`) and forwards the tableau via
  `tableau`.
- When you call `Solver.settings_dict()`, cubie returns the `given`
  record plus the logger's current level. When you call `Solver.copy()`,
  cubie rebuilds a new solver from that dict on a copied system. Cubie
  passes `silent=True` on child `update` calls.
- When you add a new result accessor, define it on `BatchSolverKernel`
  and forward it as a property on `Solver`.
- In `kernel.system_config_stale`, cubie compares the system's current
  settings snapshot against the snapshot the kernel last built from,
  including specialiser `fn_hash` changes propagated by
  `BaseODE._update`. On the next `update`, cubie pushes the full
  `effective` record so every child factory refreshes its generated
  products.

## Swept and fixed parameters
Cubie lays out the parameters array with one row per swept parameter in
alphabetical order by name, labelled by
`SystemInterface.parameter_legend` (forwarded as
`Solver.parameter_legend`). Cubie compiles every other parameter into
the kernel at a fixed value. On each solve, cubie compiles the fixed
values from your input merged over the system's defaults, without
retaining fixed values from earlier solves.

- **Dict input:** cubie compiles in every entry holding a single value
  and sweeps the remaining entries. Cubie compiles omitted parameters
  at their defaults.
- **Full-height array (one row per system parameter):** cubie scans each
  row against its first value (stopping at the first differing value),
  compiles in constant rows, and sweeps the varying rows.
- **Narrowed array (one row per currently swept parameter):** cubie
  keeps those parameters swept, compiles every other parameter at its
  default, and skips row scanning.
- **1D array while one parameter is swept:** cubie treats each element
  as one run of that parameter. If the 1D array length equals the
  system's total parameter count, cubie raises `ValueError` because a
  single-run vector cannot be distinguished from a sweep.
- **`fix_constant_parameters=False`:** cubie sweeps every dict entry and
  every row of a full-height array.
- **`None`, empty dict, or empty 1D array:** cubie compiles every
  parameter at its default.

In `Solver.prepare_grid_arrays`, cubie gives every parameter named in
the dict a row (filling a scalar entry across every run). To compile a
parameter value into the kernel instead, set it as the parameter's
default on the system and omit it from the dict. When you call
`Solver.compile(parameters, fix_constant_parameters)`, cubie compiles
the kernel that a solve with the same inputs would use.

You change system defaults only through `BaseODE.set_default_parameters`.
When you change swept names or fixed values, cubie rebuilds the system
and kernel. When you request the same swept names and fixed values that
are already compiled, cubie does nothing (`BaseODE.set_swept_parameters`
compares keys without building a `ParameterSet`).

## Teardown and memory pressure
When you call `Solver.close()`, cubie waits for its last run stream,
drains pending staging work, and deregisters the kernel and array
managers. You can retry a failed close. In `solve_ivp`, cubie closes the
temporary solver before returning, and for abandoned solvers cubie
schedules deferred teardown through GC finalizers.

Under VRAM pressure, cubie evicts a completed solver's device buffers
through the memory manager and reallocates them on the next run. When
host arrays exceed `HOST_SPILL_FRACTION` of RAM, cubie backs them with
`numpy.memmap` files in the cache root, staged through the pinned pool.
Cubie keeps disk backing on results until you close them, and loads
copies into RAM when you read `as_numpy` or `as_pandas`.

## Grids and variable selection
In `BatchInputHandler`, cubie builds `(variable, run)` arrays using
either `"combinatorial"` (Cartesian product) or `"verbatim"` (paired
run for run). Every public entry point (`solve_ivp`, `Solver.solve`,
`Solver.prepare_grid_arrays`, `Solver.calibrate`, `Solver.optimize`)
defaults to `"combinatorial"`. In `BatchInputHandler._fill_aligned`,
cubie takes a Cartesian product only when `kind == "combinatorial"` and
at least one input is a dict. Otherwise cubie pairs two array inputs run
for run under either grid type, broadcasts a missing or single-run input
across every run, and raises `ValueError` when two array inputs have
different run counts greater than one.

For states and observables, `None` selects all variables, `[]` selects
none, and combining labels with index keyword arguments takes their
union. In `SystemInterface.merge_variable_labels_and_idxs`, cubie pops
`save_variables` and `summarise_variables` and writes
`saved_*_indices` and `summarised_*_indices` into the settings dict.
Cubie defaults summarised selections to saved selections when every
summarise argument is `None`.

## The batch kernel
- Each GPU thread executes a `SingleIntegratorRun` device function for
  one system, and `BatchSolverKernel` is the only batch-wide kernel.
- `RunParams` is frozen and holds `duration`, `warmup`, `t0`, `runs`,
  and chunk metadata. When you index `run_params[i]`, cubie returns a
  copy for chunk `i` (with the remainder count for the last chunk), and
  in `update_from_allocation`, cubie returns a copy with `num_chunks`
  and `chunk_length` populated.
- Cubie keeps `duration`, `warmup`, and `t0` as `float64` in `run()` and
  casts them to `precision` per chunk at launch.
- When batch arrays exceed available VRAM minus the manager's headroom,
  cubie splits the batch along the run axis into even chunks through the
  memory manager, and calls `input_arrays.initialise(i)` (H2D) and
  `output_arrays.finalise(i)` (D2H) for each chunk.
- With `launch_geometry(blocksize=None, runs=None)`, cubie returns block
  size and dynamic shared bytes, and with
  `launchable_shapes(blocksizes, runs=None)`, cubie lists valid launch
  shapes and occupancies (`runs=None` sizes a full block). Cubie caches
  launch choices and geometry per compiled signature, using launch
  policies defined in `optimize.py`.
- Across solves, cubie retains on `BatchSolverKernel` the system
  snapshot identity, the chunk partition until a new allocation replaces
  it, `run_params` while times and run count are unchanged, the timing
  `CUDAEvent`s until chunk count or logger verbosity changes, and the
  configured launch derived through `_derived` from dispatcher,
  geometry, and stream.

## Results
Cubie hands the solve's host buffers to `SolveResult` without copying
via `OutputArrays.loan_host_arrays`. On the next solve, cubie calls
`reclaim_or_release_loan` to reuse buffers from a collected result or
allocate fresh ones. When one time-domain source is active, cubie
returns views from `time` and `time_domain_array`. When both states and
observables are active, cubie concatenates them into RAM on first
access. When you access `as_numpy`, `as_numpy_per_summary`, or
`as_pandas`, cubie builds RAM copies on demand, returning empty
DataFrames in `as_pandas` for inactive outputs and populating
`"summary_legend"` in `as_numpy_per_summary` from
`summarised_variable_legend` (cached on kernel build). Cubie masks runs
with nonzero `status_codes` with NaN in place, decodes them in
`status_messages` via `cubie.result_codes.decode_status_codes`, and
records the configuration snapshot in `SolveSpec`.

## One stream per kernel
Cubie runs every kernel launch and memory transfer on `kernel.stream`,
issued by the memory manager for the kernel's stream group. You do not
pass a stream, and nothing outside the memory manager synchronizes
beyond that stream (never call `cuda.synchronize()`). You can read
`SolveResult.stream` or `DeviceSolveResult.stream` to order follow-up
GPU work.

## Device-resident results and inputs
When you call `Solver.solve(on_device=True)`, cubie skips D2H transfers,
host output buffers, and the host result loan, returning a
`DeviceSolveResult` holding the kernel's device output buffers and
`kernel.stream`. Cubie overwrites those buffers on the next `solve()`
call on the same solver. Single-chunk batches only: cubie raises
`ValueError` if the batch requires chunking. `solve_ivp` does not accept
`on_device`.

You must pass device-array `initial_values` and `parameters` as 2D
arrays with matching variable count (for `parameters`, one row per swept
parameter or one row per system parameter) and dtype, or cubie raises in
`BatchInputHandler._process_device_inputs`. Cubie attaches device inputs
directly via `InputArrays._attach_device_inputs` without host staging,
pairs any host counterpart verbatim, and requires a single-chunk batch.
You can reuse the last run's device inputs through
`Solver.device_initial_values` and `Solver.device_parameters`, which
raise `ValueError` after a chunked run.

In `BatchSolverConfig`, cubie stores `coefficients_shape` as a compile
setting holding the `(num_segments, num_drivers, order + 1)` layout
compiled into the driver evaluators (with a zero first dimension when a
kernel has no drivers), seeded from the kernel-owned interpolator and
refreshed in `kernel.update`. You pass forcing data through `drivers`
as a `DriverSamples` object, where `driver_sample_period` is its sample
spacing and `dt` is the integrator timestep. Because the kernel owns the
interpolator, cubie passes it `ArrayInterpolator.system_inputs(system)`
(the drivers-buffer length, derivative count, and derivative list) on
construction and on every update, matching `SingleIntegratorRunCore`,
because changing a swept or fixed parameter can change which driver
derivatives the reduced equations read.

## Candidate comparisons (`Solver.calibrate`, `Solver.optimize`)
- Cubie runs both methods through `comparison.ComparisonRunner`, keeping
  one device input pair and one device output set while switching
  candidates via `Solver.update`.
- Cubie fixes the timing protocol, success-tier ranking, warm-up, and
  batch sizing in `comparison.py`, and exposes `auto_size`, `waves`,
  and `target_ms` on both public methods.
- Cubie drops any candidate it rejects and records its error message
  without timing it.
- With `run_optimization(compile_only=True)`, cubie compiles the
  candidate kernels without running them.
- In `ComparisonRunner.compile`, cubie compiles the first uncached
  candidate in the calling process. When `worth_parallelising` returns
  `True`, cubie divides the remaining candidates across up to
  `max_parallel` worker processes launched with
  `python -m cubie.batchsolving._compile_worker`, which avoids
  re-importing the user's script and needs no
  `if __name__ == "__main__":` guard. If a worker cannot unpickle the
  system (for example when it references a function defined in
  `__main__`), cubie compiles the remaining candidates in the calling
  process. If a worker exits with a non-zero code, cubie rejects its
  assigned candidates.

## Dependencies
### Internal
- `cubie.CUDAFactory`
- `cubie.integrators` (`SingleIntegratorRun`)
- `cubie.array_interpolator` (`ArrayInterpolator`)
- `cubie.memory` (`default_memmgr`, `MemoryManager`, `ArrayRequest`,
  `ArrayResponse`, `chunk_buffer_pool`)
- `cubie.buffer_registry`
- `cubie.outputhandling` (`OutputCompileFlags`, `output_sizes`,
  `summary_metrics`)
- `cubie.odesystems` (`BaseODE`, `SymbolicODE`, `ParameterSet`,
  `VariableSet`)
- `cubie.cubie_cache` (`CUBIECache`)
- `cubie._cudasim_extensions` (`cuda`)
- `cubie.backend`
- `cubie._utils`

### External
- `cubie-numba-cuda-mlir`
- `numpy`
- `attrs`
- Optional `pandas` (lazy import in `SolveResult.as_pandas`)

<!-- Parent: ../AGENTS.md -->

# batchsolving

## Purpose
This package provides cubie's high-level batch-integration layer, split
between two main classes.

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
| `solver.py` | Public API: `Solver` and `solve_ivp()`. You can also pass raw equations (a callable, string, or iterable of strings) to `solve_ivp`, which cubie builds via `_system_from_equations` using state names from a `y0` dict and parameter defaults from a `parameters` dict (cubie rejects array `parameters` for raw equations). `Solver` owns `system_interface`, `input_handler` (`BatchInputHandler`), and `kernel` (`BatchSolverKernel`), passes `driver_interpolator` through to the kernel-owned interpolator, and forwards most result and setting getters to `kernel`. `Solver.compile(parameters)` compiles the kernel a solve with those parameters would use, and `Solver.set_swept_parameters(names)` declares which parameters a narrowed parameters array holds. Passing a system parameter name as a keyword argument raises `KeyError`. `Solver.given` (`SolverSettings`) records what the user passed, `Solver.effective` (`EffectiveSettings`) records what cubie solves with, `Solver.is_given(name)` checks whether a user set a field, `Solver.settings_dict(for_new_process=...)` returns the given record with the current logging level (omitting the memory manager when `for_new_process=True`), `Solver.copy()` constructs `Solver(system.copy(), **settings_dict())`, and `optimisation_candidates(force)` keeps user-given performance keys fixed unless `force=True`. |
| `solver_settings.py` | Frozen settings records on `_CubieConfigBase`. `SolverSettings` has one field per setting a `Solver` accepts (`None` means not given), storing given arrays as read-only copies and lists as tuples. `EffectiveSettings` adds the fields that resolution populates; its `as_kwargs()` keeps explicit `None` values for optional intervals and `mem_proportion` (the `passes_none` fields). |
| `resolve_defaults.py` | `resolve(given, system, interface)` builds `EffectiveSettings` from user-given settings (algorithm, controller and gains, step bounds, algorithm/tableau/DAE step defaults, inner tolerances, output indices via `VariableSelection`, and loop intervals and flags). |
| `BatchSolverKernel.py` | `BatchSolverKernel(CUDAFactory)`, `RunParams`, and `BatchSolverCache`. Owns the `@cuda.jit` batch kernel, `ArrayInterpolator` (`driver_interpolator`), `InputArrays`, `OutputArrays`, and memory-manager registration. `build_kernel()` attaches a `CUBIECache` from the config's `cache` settings and `config_hash`. `BatchSolverKernel(system, **settings)` takes one flat settings dict covering memory keys, kernel config fields, interpolator keys, and integrator child settings. During `update`, cubie updates the memory manager, interpolator (refreshing driver evaluator settings only when the interpolator's config hash changes), integrator, and finally the kernel config with the integrator's `loop_fn` and compile flags. `run()` raises `ValueError` when the system declares drivers and none are supplied. `compile()` compiles the kernel; `kernel_is_cached()` queries the disk cache. |
| `BatchSolverConfig.py` | `BatchSolverConfig(CUDAFactoryConfig)`, `CacheSettings`, and `ActiveOutputs(_CubieConfigBase)`. `BatchSolverConfig` holds `precision`, `loop_fn`, `compile_flags`, `coefficients_shape`, `max_registers`, `kernel_name`, plus hash-excluded (`eq=False`) `blocksize`, `auto_performance`, and nested `cache: CacheSettings` (updated through loose keys `cache_enabled`, `max_cache_entries`, `cache_dir` in `ALL_CACHE_PARAMETERS`). `ActiveOutputs.from_compile_flags(...)` derives booleans for which output arrays cubie produces. |
| `BatchInputHandler.py` | `BatchInputHandler` and module-level grid builders (`unique_cartesian_product`, `combinatorial_grid`, `verbatim_grid`, `generate_grid`, `combine_grids`, `extend_grid_to_array`). Converts user dicts and arrays into `(variable, run)` 2D arrays. Cubie plans assembled grids compactly and writes them directly into a buffer allocated under the memory manager's host policy (pinned within budget, memmap past the spill threshold), avoiding a full-size intermediate. Cubie passes a right-sized, correct-precision user array through without copying. |
| `SystemInterface.py` | Live view onto a bound system's variable sets. Resolves between labels and indices, and provides `merge_variable_labels_and_idxs` to combine `save_variables`/`summarise_variables` labels with index keyword arguments into final index arrays. |
| `comparison.py` | `ComparisonRunner(solver, inits, params, duration, settling_time, t0)` — the candidate-timing runner shared by `calibrate` and `optimize`. Stages the batch on the device once, switches the solver between `Candidate`s via `Solver.update` (plus block size and residency), and times each candidate on the staged arrays. `compile(candidates)` returns accepted candidates and records an error message for each rejected one; `time(candidates)` returns `CandidateTiming`s; `warm()`, `size_batch(candidates, waves)`, and `fit_batch(measured, target_ms, grow, shrink)` handle warm-up and batch sizing; `rank_timings` ranks by success tier then time; `close()` restores the opening configuration. |
| `_compile_worker.py` | Worker entry point run as `python -m cubie.batchsolving._compile_worker`. `main()` reads a pickled `(sys.path, system_bytes, cache_root, settings_list)` tuple from standard input, calls `compile_candidates`, and writes a pickled list of one error string per candidate to standard output (or `None` when the worker cannot unpickle the system). |
| `calibration.py` | Backend for `Solver.calibrate`. `run_calibration` races `CandidateSpec`s (`algorithm` plus settings) in stages through a `ComparisonRunner` and returns a `CalibrationResult` (winner, ranking, and per-candidate `CandidateResult`s). Cubie selects each stage's winner via `rank_timings`, recalls earlier measurements for repeated configurations, and sizes the batch at the requested duration. |
| `optimize.py` | Backend for `Solver.optimize`. `run_optimization` times the solver's `optimisation_candidates(force)` across `launch_candidates(kernel, runs=)` through a `ComparisonRunner` and applies the fastest `LaunchResult` via `apply_launch`. Cubie ramps duration toward `target_ms` before sizing the batch. |
| `solveresult.py` | Pure data containers with no stream or memory operations. `SolveSpec` holds a frozen configuration snapshot. `SolveResult` owns the solve's host buffers via `OutputArrays.loan_host_arrays` (zero copy), masks failed runs with NaN in place, holds the solve's `stream`, and derives `time`, `time_domain_array`, `summaries_array`, `as_numpy`, `as_numpy_per_summary`, and `as_pandas` lazily. `DeviceSolveResult` holds device-array handles to the output buffers plus the kernel's stream for `Solver.solve(on_device=True)`. |
| `writeback_watcher.py` | `WritebackWatcher` (daemon thread) and `WritebackTask`. Polls CUDA events with `event.query()` to copy completed pinned-buffer chunks into host arrays (D2H writeback) or release H2D staging buffers. |
| `_utils.py` | `name_and_compile_kernel(kernel_function, kernel_name, jit_kwargs)` renames `__name__` and the last segment of `__qualname__` before `@cuda.jit` so profiler and disassembly symbols match `kernel_name`. `format_time_domain_label(label, unit)` returns `"label [unit]"` or bare `label` when dimensionless. |
| `__init__.py` | Defines the `ArrayTypes` alias (`Optional[Union[NDArray, DeviceNDArrayBase, MappedNDArray]]`) and re-exports the package's public surface. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `arrays/` | Host and device array managers (`InputArrays`, `OutputArrays`, `BaseArrayManager`, `ManagedArray`) for allocation, chunked transfers, and writeback. See `arrays/AGENTS.md`. |

## Data flow
When you call `Solver.solve()`, cubie executes these stages in order:

1. If you passed solve-time settings or the system changed externally,
   cubie calls `Solver.update(**kwargs)`.
2. Cubie validates `duration` against the effective timing settings with
   `check_duration`, memoised through `_derived`.
3. Cubie passes `initial_values` and `parameters` to `input_handler`,
   which first updates the system via
   `system.set_swept_parameters(swept, fixed)` and then builds
   `(n_vars, n_runs)` `inits` and `params` arrays matching
   `system.layout`. Cubie updates swept parameters before building the
   arrays because a compiled-in value can change which states a DAE
   retains.
4. Cubie calls `Solver.update()`, which detects the system change via
   `kernel.system_config_stale` and rebuilds the kernel when needed.
5. Cubie calls `kernel.run()`, which records `RunParams`, queues buffer
   allocations through `InputArrays.update` and `OutputArrays.update`,
   calls `memory_manager.allocate_queue(self)` (splitting along the run
   axis into chunks if needed), and launches the kernel for each chunk.
6. For a host solve, `Solver._host_result` builds `SolveResult` while
   the kernel runs, synchronizes `kernel.stream`, and masks failed runs
   with NaN.

## Solver settings
In `Solver.__init__` and `Solver.update`, cubie flattens the settings
groups, updates `given`, updates the system's settings, resolves
`effective`, and passes `effective.as_kwargs()` (with `None` for unset
optional keys) to `kernel.update`. When a placement or unroll key is
`None`, `BatchSolverKernel` fills it from `kernel.performance_defaults()`
under `auto_performance=True`, or falls back to its declared default
when `auto_performance=False`.

- `duration`, `settling_time`, and `t0` are per-solve arguments rather
  than solver settings. `solve` validates them with `check_duration`,
  and `compile` takes none of them.
- `Solver.update` returns early when nothing changed and the system is
  not stale.
- Passing `None` for a setting clears the user override and restores the
  declared default. Setting `time_logging_level` updates the global
  `TimeLogger`.
- Passing a `ButcherTableau` as `algorithm` resolves `algorithm` to its
  registered group name (`AlgorithmFacts.family`: `"erk"`, `"dirk"`,
  `"firk"`, or `"rosenbrock"`) and forwards the tableau via `tableau`.
- `Solver.settings_dict()` returns the `given` record plus the logger's
  current level; `Solver.copy()` rebuilds a new solver from it on a
  copied system. Child `update` calls use `silent=True`.
- Add new result accessors on `BatchSolverKernel` and forward them as
  properties on `Solver`.
- `kernel.system_config_stale` compares the system's current settings
  snapshot against the snapshot the kernel last built from, including
  specialiser `fn_hash` changes propagated by `BaseODE._update`. On the
  next `update`, cubie pushes the full `effective` record so every child
  factory refreshes its generated products.

## Swept and fixed parameters
Cubie lays out the parameters array with one row per swept parameter in
alphabetical order by name, labelled by
`SystemInterface.parameter_legend` (forwarded as
`Solver.parameter_legend`). Cubie compiles every other parameter into
the kernel at a fixed value. Each solve compiles the fixed values from
its input merged over the system's defaults, without retaining fixed
values from earlier solves.

- **Dict input:** cubie compiles in every entry holding a single value
  and sweeps the remaining entries; omitted parameters compile at their
  defaults.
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

`Solver.prepare_grid_arrays` gives every parameter named in the dict a
row (filling a scalar entry across every run). To compile a parameter
value into the kernel instead, set it as the parameter's default on the
system and omit it from the dict. `Solver.compile(parameters,
fix_constant_parameters)` compiles the kernel that a solve with the same
inputs would use.

System defaults change only through `BaseODE.set_default_parameters`.
Changing swept names or fixed values rebuilds the system and kernel;
requesting the same swept names and fixed values already compiled is a
no-op (`BaseODE.set_swept_parameters` compares keys without building a
`ParameterSet`).

## Teardown and memory pressure
`Solver.close()` waits for its last run stream, drains pending staging
work, and deregisters the kernel and array managers; you can retry a
failed close. `solve_ivp` closes its temporary solver before returning,
and GC finalizers schedule deferred teardown for abandoned solvers.

Under VRAM pressure, the memory manager evicts a completed solver's
device buffers, and cubie reallocates them on the next run. When host
arrays exceed `HOST_SPILL_FRACTION` of RAM, cubie backs them with
`numpy.memmap` files in the cache root, staged through the pinned pool;
results retain disk backing until closed, while `as_numpy` and
`as_pandas` load copies into RAM.

## Grids and variable selection
`BatchInputHandler` builds `(variable, run)` arrays using either
`"combinatorial"` (Cartesian product) or `"verbatim"` (paired run for
run). Every public entry point (`solve_ivp`, `Solver.solve`,
`Solver.prepare_grid_arrays`, `Solver.calibrate`, `Solver.optimize`)
defaults to `"combinatorial"`. `BatchInputHandler._fill_aligned` takes a
Cartesian product only when `kind == "combinatorial"` and at least one
input is a dict; it pairs two array inputs run for run under either grid
type, broadcasts a missing or single-run input across every run, and
raises `ValueError` when two array inputs have different run counts
greater than one.

For states and observables, `None` selects all variables, `[]` selects
none, and combining labels with index keyword arguments takes their
union. `SystemInterface.merge_variable_labels_and_idxs` pops
`save_variables` and `summarise_variables` and writes
`saved_*_indices` and `summarised_*_indices` into the settings dict;
summarised selections default to saved selections when every summarise
argument is `None`.

## The batch kernel
- Each GPU thread executes a `SingleIntegratorRun` device function for
  one system; `BatchSolverKernel` is the only batch-wide kernel.
- `RunParams` is frozen and holds `duration`, `warmup`, `t0`, `runs`,
  and chunk metadata. `run_params[i]` returns a copy for chunk `i`
  (with the remainder count for the last chunk), and
  `update_from_allocation` returns a copy with `num_chunks` and
  `chunk_length` populated.
- Cubie keeps `duration`, `warmup`, and `t0` as `float64` in `run()` and
  casts them to `precision` per chunk at launch.
- When batch arrays exceed available VRAM minus the manager's headroom,
  the memory manager splits the batch along the run axis into even
  chunks, and `BatchSolverKernel` runs `input_arrays.initialise(i)`
  (H2D) and `output_arrays.finalise(i)` (D2H) for each chunk.
- `launch_geometry(blocksize=None, runs=None)` returns block size and
  dynamic shared bytes, and `launchable_shapes(blocksizes, runs=None)`
  lists valid launch shapes and occupancies (`runs=None` sizes a full
  block). Cubie caches launch choices and geometry per compiled
  signature; launch policies live in `optimize.py`.
- Across solves, `BatchSolverKernel` retains the system snapshot
  identity, the chunk partition until a new allocation replaces it,
  `run_params` while times and run count are unchanged, the timing
  `CUDAEvent`s until chunk count or logger verbosity changes, and the
  configured launch derived through `_derived` from dispatcher,
  geometry, and stream.

## Results
Cubie hands the solve's host buffers to `SolveResult` without copying
via `OutputArrays.loan_host_arrays`. On the next solve, cubie calls
`reclaim_or_release_loan` to reuse buffers from a collected result or
allocate fresh ones. When one time-domain source is active, `time` and
`time_domain_array` return views; when both states and observables are
active, cubie concatenates them into RAM on first access. `as_numpy`,
`as_numpy_per_summary`, and `as_pandas` build RAM copies on demand,
returning empty DataFrames in `as_pandas` for inactive outputs and
populating `"summary_legend"` in `as_numpy_per_summary` from
`summarised_variable_legend` (cached on kernel build). Cubie masks runs
with nonzero `status_codes` with NaN in place, decodes them in
`status_messages` via `cubie.result_codes.decode_status_codes`, and
records the configuration snapshot in `SolveSpec`.

## One stream per kernel
Every kernel launch and memory transfer runs on `kernel.stream`, issued
by the memory manager for the kernel's stream group. Callers do not pass
a stream, and nothing outside the memory manager synchronizes beyond
that stream (never call `cuda.synchronize()`). `SolveResult.stream` and
`DeviceSolveResult.stream` expose this stream for ordering follow-up
GPU work.

## Device-resident results and inputs
`Solver.solve(on_device=True)` skips D2H transfers, host output buffers,
and the host result loan, returning a `DeviceSolveResult` holding the
kernel's device output buffers and `kernel.stream`. The next `solve()`
call on the same solver overwrites those buffers. Single-chunk batches
only: cubie raises `ValueError` if the batch requires chunking.
`solve_ivp` does not accept `on_device`.

Device-array `initial_values` and `parameters` must be 2D with matching
variable count (for `parameters`, one row per swept parameter or one row
per system parameter) and dtype (`BatchInputHandler._process_device_inputs`
raises otherwise). Cubie attaches them directly via
`InputArrays._attach_device_inputs` without host staging, pairs any host
counterpart verbatim, and requires a single-chunk batch.
`Solver.device_initial_values` and `Solver.device_parameters` return the
last run's device inputs for reuse and raise `ValueError` after a
chunked run.

`coefficients_shape` is a `BatchSolverConfig` compile setting holding
the `(num_segments, num_drivers, order + 1)` layout compiled into the
driver evaluators (with a zero first dimension when a kernel has no
drivers), seeded from the kernel-owned interpolator and refreshed in
`kernel.update`. The `drivers` setting takes a `DriverSamples` object;
`driver_sample_period` is its sample spacing and `dt` is the integrator
timestep. Because the kernel owns the interpolator, cubie passes it
`ArrayInterpolator.system_inputs(system)` (the drivers-buffer length,
derivative count, and derivative list) on construction and on every
update, matching `SingleIntegratorRunCore`, because changing a swept or
fixed parameter can change which driver derivatives the reduced
equations read.

## Candidate comparisons (`Solver.calibrate`, `Solver.optimize`)
- Both run through `comparison.ComparisonRunner`, keeping one device
  input pair and one device output set while switching candidates via
  `Solver.update`.
- `comparison.py` fixes the timing protocol, success-tier ranking,
  warm-up, and batch sizing; both public methods expose `auto_size`,
  `waves`, and `target_ms`.
- Cubie drops any candidate it rejects and records its error message
  without timing it.
- `run_optimization(compile_only=True)` compiles the candidate kernels
  without running them.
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
- `cubie.CUDAFactory`; `cubie.integrators` (`SingleIntegratorRun`);
  `cubie.array_interpolator` (`ArrayInterpolator`);
  `cubie.memory` (`default_memmgr`, `MemoryManager`, `ArrayRequest`,
  `ArrayResponse`, `chunk_buffer_pool`); `cubie.buffer_registry`;
  `cubie.outputhandling` (`OutputCompileFlags`, `output_sizes`,
  `summary_metrics`); `cubie.odesystems` (`BaseODE`, `SymbolicODE`,
  `ParameterSet`, `VariableSet`); `cubie.cubie_cache` (`CUBIECache`);
  `cubie._cudasim_extensions` (`cuda`); `cubie.backend`; `cubie._utils`.

### External
- `cubie-numba-cuda-mlir`; `numpy`; `attrs`; optional `pandas` (lazy
  import in `SolveResult.as_pandas`).

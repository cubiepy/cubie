<!-- Parent: ../AGENTS.md -->

# batchsolving

## Purpose
The high-level batch-integration layer, split in two roles. **`Solver`** (and the `solve_ivp`
wrapper) is the API / instantiation / user-facing-data layer: it takes a `BaseODE`/`SymbolicODE`
system plus user inputs (dicts or arrays of initial values, parameters, drivers), routes loose
kwargs into typed settings groups, builds the input grid, launches, and returns a `SolveResult`.
**`BatchSolverKernel`** is the CUDA layer: the **only** kernel with a batch-wide view — one launch
maps each run to a `SingleIntegratorRun` device function that integrates one system in isolation —
and it drives all the lower-level machinery (the integrator, the array managers, memory). Host/
device buffer coordination lives in `arrays/`.

See `CUDAFactory` (root) for build/cache/`update`, config, and attrs conventions.

## Key Files
| File | Description |
|------|-------------|
| `solver.py` | `Solver` + `solve_ivp()` — the public API. `solve_ivp` also accepts raw equations (callable / string / iterable of strings), building the system via `_system_from_equations` (state names from a `y0` dict, parameter defaults from a `parameters` dict; array `parameters` rejected). `Solver` owns `system_interface`, `input_handler` (`BatchInputHandler`), and `kernel` (`BatchSolverKernel`); `driver_interpolator` is a passthrough to the kernel-owned interpolator, and most getters are thin pass-throughs to `kernel`. `Solver.compile(parameters)` compiles the kernel a solve with those parameters would use. `Solver.set_swept_parameters(names)` sets the parameters a parameters array has rows for. Parameter names given as keyword arguments raise. `Solver.given` (a `SolverSettings`) and `Solver.effective` (an `EffectiveSettings`) are the settings the user set and the settings in use; `Solver.is_given(name)`; `Solver.settings_dict()` is the given record with the logger's level (multiprocessing safe with `for_new_process=True`); `Solver.copy()` is `Solver(system.copy(), **settings_dict())` at the current logging level; `optimisation_candidates(force)` keeps the given performance keys fixed. |
| `solver_settings.py` | `SolverSettings`, one field per setting a Solver accepts (`None` = not given) on `_CubieConfigBase`, and `EffectiveSettings` (adds the names only resolution sets; its `as_kwargs` keeps a `None` interval or memory proportion, the `passes_none` fields). Given arrays are stored as read-only copies and lists as tuples. |
| `resolve_defaults.py` | `resolve(given, system, interface)` returns the `EffectiveSettings` (algorithm, controller and gains, step bounds, family/tableau/DAE step defaults, inner tolerances, output indices via `VariableSelection`, loop intervals and flags). |
| `BatchSolverKernel.py` | `BatchSolverKernel(CUDAFactory)` — the batch `@cuda.jit` kernel; maps each run to the `SingleIntegratorRun` device loop. Owns the `ArrayInterpolator` as a direct child factory (`driver_interpolator`, filled by the `drivers` setting; `update` refreshes the evaluator settings only when the interpolator's config hash changes; `run()` raises `ValueError` when the system declares drivers and none are given). `build_kernel()` attaches a `CUBIECache` built from the config's `cache` settings and `config_hash` to the dispatcher. Defines `RunParams` (frozen: duration/warmup/t0/runs + chunk metadata) and `BatchSolverCache`; owns the `InputArrays`/`OutputArrays` managers and memory-manager registration. `compile()` records time parameters and compiles the kernel; `kernel_is_cached()` asks the disk cache instead. The constructor takes one flat dict (`BatchSolverKernel(system, **settings)`): the memory keys, its own config fields and everything the integrator's children take; the driver interpolator takes its keys from the same dict. `update` runs `memory_manager.update`, the interpolator, the integrator, then its own config with the integrator's `loop_fn` and compile flags. |
| `BatchSolverConfig.py` | `BatchSolverConfig(CUDAFactoryConfig)` — holds `precision`, `loop_fn`, `compile_flags`, `coefficients_shape`, `max_registers`, `kernel_name`, `blocksize` and `auto_performance` (both `eq=False`), and the hash-excluded (`eq=False`) nested `cache: CacheSettings` (`cache_enabled`/`max_cache_entries`/`cache_dir`, loose keys in `ALL_CACHE_PARAMETERS`, all part of `ALL_KERNEL_PARAMETERS`); the loose keys evolve the nested object like `UnrollFlags`. `ActiveOutputs(_CubieConfigBase)` — booleans for which output arrays are produced, built via `ActiveOutputs.from_compile_flags(...)`. |
| `BatchInputHandler.py` | `BatchInputHandler` (plain class) + module-level grid builders (`unique_cartesian_product`, `combinatorial_grid`, `verbatim_grid`, `generate_grid`, `combine_grids`, `extend_grid_to_array`). Converts user dicts/arrays into `(variable, run)` 2D arrays; assembled grids are planned compactly, then written straight into a buffer chosen by the kernel's registered host backing policy (pinned within the cumulative budget, memmap past the spill threshold), so no full-size intermediate coexists with the result. A right-sized correct-precision user array passes through untouched. |
| `SystemInterface.py` | `SystemInterface` — a live view onto the bound system's variable sets; resolves labels↔indices, and `merge_variable_labels_and_idxs` merges `save_variables`/`summarise_variables` labels + index kwargs into final index arrays. |
| `comparison.py` | `ComparisonRunner(solver, inits, params, duration, settling_time, t0)`: the candidate-timing runner `calibrate` and `optimize` share. Stages the batch on the device once, switches the solver itself between `Candidate`s through `Solver.update` (plus block size and residency) and times each with kernel launches on the staged arrays. `compile(candidates)` returns the accepted candidates (recording an error message and no time for each rejected candidate); `time(candidates)` runs the fixed protocol and returns `CandidateTiming`s; `warm()`, `size_batch(candidates, waves)` and `fit_batch(measured, target_ms, grow, shrink)` are the shared warm-up and batch sizing; `rank_timings` ranks by success tier then time; `close` restores the configuration at `open`. |
| `_compile_worker.py` | Entry point of a compile worker process, run as `python -m cubie.batchsolving._compile_worker`. `main` reads a pickled `(sys.path, system_bytes, cache_root, settings_list)` tuple from standard input, calls `compile_candidates`, and writes a pickled list of one error message per candidate to standard output, or `None` when it cannot unpickle the system. |
| `calibration.py` | `Solver.calibrate` backend: `run_calibration` races `CandidateSpec`s (`algorithm` plus settings) in stages through a `ComparisonRunner` and returns a `CalibrationResult` (winner, ranking, per-candidate `CandidateResult`). Each stage's winner is the top of `rank_timings`; a configuration timed once is recalled by later stages. Sizes the batch at the given duration. |
| `optimize.py` | `Solver.optimize` backend: `run_optimization` times the solver's `optimisation_candidates(force)` at `launch_candidates(kernel, runs=)` through a `ComparisonRunner` and applies the best `LaunchResult` through `apply_launch`. Ramps the duration toward `target_ms` before sizing the batch. |
| `solveresult.py` | Configuration snapshot (`SolveSpec`) and result containers (`SolveResult`, `DeviceSolveResult`). In `SolveResult`, cubie loans the solve's host buffers via `OutputArrays.loan_host_arrays` without copying, masks failed runs with NaN in place (leaving the trailing time column in `_state` intact), exposes `state` without the trailing time column (`None` when states are inactive), slices `time` from `_state`, and builds `time_domain_array` (states, then `"time"` when saved, then observables), `summaries_array`, `as_numpy`, `as_numpy_per_summary`, and `as_pandas` lazily. In `DeviceSolveResult`, returned when you pass `on_device=True` to `Solver.solve`, cubie exposes device views of `state` (without the time column, or `None`), `time` (2-D `(time, run)` in default stride order, or `None`), the remaining device output buffers, and `stream` without a D2H copy. Cubie runs no stream or memory operations in this module. |
| `writeback_watcher.py` | `WritebackWatcher` (daemon thread) + `WritebackTask` — polls CUDA events via `event.query()`, copies completed pinned-buffer data into host arrays (D2H writeback) or just releases H2D staging buffers. |
| `_utils.py` | `name_and_compile_kernel(kernel_function, kernel_name, jit_kwargs)` (renames `__name__` and the last `__qualname__` segment before `@cuda.jit` so the profiler/disassembly symbol matches `kernel_name`) and `format_time_domain_label(label, unit)` (returns `"label [unit]"`, or bare `label` when dimensionless). |
| `__init__.py` | Defines the `ArrayTypes` alias (`Optional[Union[NDArray, DeviceNDArrayBase, MappedNDArray]]`) and re-exports the public surface. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `arrays/` | Host/device array managers (`InputArrays`/`OutputArrays`/`BaseArrayManager`/`ManagedArray`) — allocation, chunked transfers, writeback. See `arrays/AGENTS.md`. |

## Data flow
`Solver.solve()` → `update(**kwargs)` when it has solve-time settings or the system is
stale → `check_duration` on the effective timing, memoised through `_derived` →
`input_handler(initial_values, parameters, ...)`, which calls
`system.set_swept_parameters(swept, fixed)` for the parameter input and then builds
`(n_vars, n_runs)` `inits`/`params` against `system.layout` → `update()`, which sees the
system's settings moved (`kernel.system_config_stale`) and rebuilds the kernel →
`kernel.run()` sets `RunParams`, queues allocations via
`InputArrays.update`/`OutputArrays.update`, calls `memory_manager.allocate_queue(self)`
(which may split the batch into chunks) and launches per chunk. For a host solve,
`Solver._host_result` builds the `SolveResult` while the kernel runs, then synchronizes
and masks the failed runs.

The handler sets the swept parameters before it builds the arrays, because a compiled-in
value can change which states a DAE keeps.

## Solver settings
`__init__` and `update` flatten the settings groups, record `given`, update the system's
settings, resolve, and pass `effective.as_kwargs()` (`None` for
every name not in effect) to `kernel.update`. The kernel fills a placement or unroll key
given `None` from `kernel.performance_defaults()` under `auto_performance`; otherwise it
falls to its declared default. `duration`, `settling_time` and `t0` are per-solve
arguments, never settings: `solve` checks them with `check_duration` and `compile` takes
none of them. `update` returns early when nothing changed and the system is not stale.
When you pass `None` for a setting, cubie restores its declared default, and
when you set `time_logging_level`, cubie updates the global logger. When you
pass a `ButcherTableau` as `algorithm`, cubie resolves `algorithm` to the
registered group name (`AlgorithmFacts.family`: `"erk"`, `"dirk"`, `"firk"` or
`"rosenbrock"`) and passes the tableau instance through `tableau`.
`settings_dict()` is the given record plus the logger's level; `copy()`
rebuilds from it on a copied system. Child `update` calls are `silent=True`.
New result accessors go on `kernel` with a `Solver` property.

A system changed outside the Solver is `kernel.system_config_stale`, which checks whether
the system's settings snapshot is the one the kernel last built against; the next
`update` pushes the whole effective record so every child re-reads its products.
`kernel.system_config_stale` also detects a new specialisation, because
`BaseODE._update` passes the specialiser's `fn_hash` into the system's settings whenever
the specialiser's settings change.

## Swept and fixed parameters
The parameters array has one row per swept parameter, in parameter-name order;
`SystemInterface.parameter_legend` labels the rows and `Solver.parameter_legend` passes
it through. Every other parameter is compiled into the code at a fixed value. Each solve
compiles the fixed values its input gives merged over the defaults, and nothing an
earlier call compiled in survives it.
- For a dict, we compile in every entry that holds one value and sweep the others.
  Parameters left out of the dict compile at their defaults.
- For an array with a row per parameter, we compile in every row that holds one value
  and sweep the others. We compare each row with its first value and stop reading a row
  at the first value that differs.
- For an array with a row per swept parameter, we sweep those parameters and compile
  every other parameter at its default. We never scan these arrays.
- For a 1D array while the system sweeps one parameter, we take each value as one run of
  that parameter. We raise `ValueError` for a 1D array the same length as the total
  number of parameters in the system, because we cannot tell whether the user meant one
  run or a sweep.
- With `fix_constant_parameters=False`, we sweep every dict entry and every row of a
  full-height array.
- For `None`, an empty dict, or an empty 1D array, we compile every parameter at its
  default.

`Solver.prepare_grid_arrays` gives every parameter a dict names a row, so a parameter
given a single number has a row with that number in every run. A user who wants a value
compiled in sets it as the parameter's default and leaves it out of the dict.
`Solver.compile(parameters, fix_constant_parameters)` compiles the kernel that a solve
with the same inputs would use.

Defaults change only through `BaseODE.set_default_parameters`. Changing the swept names
or a fixed value rebuilds the system and kernel; asking for the swept names and values
already compiled changes nothing, and `BaseODE.set_swept_parameters` decides that by comparing
keys without building a `ParameterSet`.

## Teardown and memory pressure
`Solver.close()` waits for its last run stream, drains staging work and deregisters the
kernel and array managers; a failed close can be retried. `solve_ivp` closes its
temporary solver before returning. Finalizers clean up abandoned solvers.

VRAM pressure evicts a completed solver's buffers; it reallocates on its next run. Host
arrays above `HOST_SPILL_FRACTION` of RAM are `numpy.memmap` files in the cache root,
staged through the pinned pool; results keep the disk backing until close, and
`as_numpy`/`as_pandas` load them into RAM.

## Grids and variable selection
`BatchInputHandler` builds `(variable, run)` arrays with the module-level grid builders:
`combinatorial` (cartesian product) or `verbatim` (zipped run-for-run). Every entry point
(`solve_ivp`, `Solver.solve`, `Solver.prepare_grid_arrays`, `Solver.calibrate`,
`Solver.optimize`) defaults to `"combinatorial"`. `BatchInputHandler._fill_aligned` crosses
the inputs only when the grid type is `"combinatorial"` and the user gave one of them as a
dict. It pairs two array inputs run for run under either grid type, uses a missing or
single-run input in every run, and raises when two arrays have different run counts above
one.

For states and observables, `None` = all, `[]` = none, labels plus index kwargs = union.
`SystemInterface.merge_variable_labels_and_idxs` pops `save_variables`/
`summarise_variables` and writes `saved_*_indices`/`summarised_*_indices` into the
settings dict; summarised defaults to saved when every summarise input is `None`.

## The batch kernel
- Each thread runs a `SingleIntegratorRun` device function over one system;
  `BatchSolverKernel` is the only batch-wide view.
- `RunParams` is frozen (duration/warmup/t0/runs + chunk metadata): `run_params[i]`
  returns a copy with chunk `i`'s run count (the last chunk takes the remainder).
  `update_from_allocation` returns a copy with `num_chunks` and `chunk_length` set.
- `duration`/`warmup`/`t0` are `float64` in `run()` and cast to `precision` per chunk at
  launch.
- When the batch's arrays exceed available memory less the manager's headroom, the
  memory manager splits along the run axis into even chunks. The run loop calls
  `input_arrays.initialise(i)` (H2D) and `output_arrays.finalise(i)` (D2H) per chunk.
- `launch_geometry(blocksize=None, runs=None)` returns block size and dynamic shared
  bytes; `launchable_shapes(blocksizes, runs=None)` lists valid shapes and occupancy.
  `runs=None` sizes a full block. Launch choices and geometry are cached per signature;
  launch policies live in `optimize.py`.
- Kept across solves: the system snapshot identity, the chunk partition until an
  allocation replaces it, `run_params` while the run's times and size are unchanged, the
  timing `CUDAEvent`s until the chunk count or logger verbosity changes, and the
  configured launch, which `_configured_launch` derives from the dispatcher, geometry
  and stream through `_derived`.

## Results
Cubie hands the solve's host buffers to `SolveResult` without copying via
`OutputArrays.loan_host_arrays`. On the next solve, cubie calls
`reclaim_or_release_loan` to reuse buffers from a collected result or allocates fresh
ones. When you save time, cubie stores the time samples as the trailing column along the
variable axis of `_state` (or as the sole column of `_state` when you save time without
states). When you read `SolveResult.state`, cubie returns `_state_less_time` (a view
without the trailing time column) if states are active, or `None` when states are not
saved. When you read `SolveResult.time`, cubie slices that trailing column out of `_state`
without the variable axis, or returns `None` when time is not saved. When you read
`SolveResult.time_domain_array`, cubie places saved states first, then `"time"` when you
save time, and then saved observables, matching `time_domain_legend` (built in
`BatchSolverKernel._time_domain_legend`). When only one of `_state` or `_observables` is
active, cubie returns a view of that buffer without copying. When both are active, cubie
concatenates them into RAM on first access. When you access `as_numpy`,
`as_numpy_per_summary`, or `as_pandas`, cubie builds RAM copies on demand, returning an
empty DataFrame in `as_pandas` for an inactive output and populating `"summary_legend"` in
`as_numpy_per_summary` from `summarised_variable_legend` (cached on kernel build). Cubie
NaN-masks runs with nonzero `status_codes` in place—masking `_state_less_time` so cubie
leaves the saved times intact—and decodes them in `status_messages` via
`cubie.result_codes.decode_status_codes`. Cubie snapshots the solve configuration in
`SolveSpec`.

## One stream per kernel
Every launch and transfer runs on `kernel.stream`, the stream its memory manager issued
for its stream group. No caller-supplied stream; nothing outside the memory manager
synchronizes more than that stream (no `cuda.synchronize()`). `SolveResult.stream` and
`DeviceSolveResult.stream` expose it for ordering follow-up work.

## Device-resident results and inputs
When you call `Solver.solve(on_device=True)`, cubie skips the D2H transfers, host output
buffers, and result loan, and returns a `DeviceSolveResult` wrapping the kernel's device
output buffers and `kernel.stream`. Cubie exposes `DeviceSolveResult.state` as a device
view of `_state` without the trailing time column (or `None` when states are not saved)
and `DeviceSolveResult.time` as a device view of that trailing time column with the
variable axis removed (shape `(time, run)` in the default stride order, or `None` when
time is not saved). Cubie overwrites these device buffers on the next `solve()` call on
the same solver. When you pass `on_device=True`, cubie requires the batch to fit in a
single chunk and raises `ValueError` otherwise. Cubie exposes `on_device` only on
`Solver.solve`, not on `solve_ivp`.

Device-array `initial_values`/`parameters` must be 2D with the exact variable count (for
`parameters`, a row per swept parameter or per parameter) and dtype (`BatchInputHandler._process_device_inputs` raises otherwise) and attach directly
through `InputArrays._attach_device_inputs`, with no host staging. A lone device input's
host counterpart is paired verbatim. Device inputs are single-chunk only.
`Solver.device_initial_values`/`device_parameters` return the last run's device inputs
for reuse; they raise `ValueError` after a chunked run.

`coefficients_shape` is a `BatchSolverConfig` compile setting (the
`(num_segments, num_drivers, order + 1)` layout compiled into the driver evaluators),
seeded from the kernel-owned interpolator and refreshed through `kernel.update`; shape
checks compare against it. A driverless kernel's layout has a zero first dimension. The
`drivers` setting is a `DriverSamples`; `driver_sample_period` is its sample spacing and
`dt` the integrator timestep. Because the kernel owns the interpolator, we
pass it `ArrayInterpolator.system_inputs(system)` (the drivers-buffer length and the
driver-derivative count and list) on construction and on every update, as
`SingleIntegratorRunCore` does for its children. We repeat it on update because changing
a swept or fixed parameter can change which driver derivatives the reduced equations read.

## Candidate comparisons (`Solver.calibrate`, `Solver.optimize`)
- Both run on the solver through `comparison.ComparisonRunner`: one device input pair,
  one device output set, candidates switched by `Solver.update`.
- The timing protocol, success-tier ranking, warm-up and batch sizing are fixed in
  `comparison.py`; both entry points take `auto_size`, `waves` and `target_ms` only.
- Cubie drops any candidate it rejects, recording its error message with no timing.
- `run_optimization(compile_only=True)` compiles the candidate kernels and runs nothing.
- In `ComparisonRunner.compile`, cubie compiles the first uncached candidate in
  the calling process. When `worth_parallelising` returns `True`, cubie divides
  the remaining candidates across up to `max_parallel` worker processes launched
  with `python -m cubie.batchsolving._compile_worker`, which avoids re-importing
  the user's script and removes any need for an `if __name__ == "__main__":`
  guard. If a worker cannot unpickle the system (for example when it references a
  function defined in `__main__`), cubie compiles the remaining candidates in the
  calling process. If a worker exits with a non-zero code, cubie rejects its
  assigned candidates.

## Dependencies
### Internal
- `cubie.CUDAFactory`; `cubie.integrators` (`SingleIntegratorRun`);
  `cubie.array_interpolator` (`ArrayInterpolator`);
  `cubie.memory` (`default_memmgr`, `MemoryManager`, `ArrayRequest`/`ArrayResponse`,
  `chunk_buffer_pool`) + `cubie.buffer_registry`; `cubie.outputhandling` (`OutputCompileFlags`,
  `output_sizes`, `summary_metrics`); `cubie.odesystems` (`BaseODE`, `SymbolicODE`,
  `ParameterSet`, `VariableSet`); `cubie.cubie_cache` (`CUBIECache`); `cubie._cudasim_extensions` (`cuda`);
  `cubie.backend`; `cubie._utils`.
### External
- numba-cuda-mlir; `numpy`; `attrs`; optional `pandas` (lazy in `as_pandas`).

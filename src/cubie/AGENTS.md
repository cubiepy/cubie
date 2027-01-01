# cubie

## Purpose
In `cubie` (CUDA Batch Integration Engine), cubie compiles CUDA device
functions on the fly with Numba-CUDA to integrate large batches of ODE and
SDE systems in parallel on NVIDIA GPUs without requiring you to write CUDA.
In this package-root directory, cubie keeps the cross-cutting infrastructure
that every subpackage depends on: the `CUDAFactory` cached-compilation base
class, the singleton `buffer_registry`, shared validators and converters in
`_utils.py`, the `cuda` module and its CUDA-simulator extensions in
`_cudasim_extensions.py`, file-based kernel caching in `cubie_cache.py`, and
timing in `time_logger.py`. In `__init__.py`, cubie assembles the public API
by star-importing the subpackages.

## Public API
In `__init__.py`, cubie re-exports symbols from the subpackages and declares
`__all__`:

| Symbol | Origin | Role |
|--------|--------|------|
| `Solver`, `solve_ivp` | `batchsolving` | User-facing batch solver class and convenience function. |
| `SymbolicODE`, `create_ODE_system`, `load_cellml_model` | `odesystems` | Build ODE systems from symbolic expressions or CellML. |
| `summary_metrics` | `outputhandling` | Singleton summary-metric registry. |
| `default_memmgr` | `memory` | Global `MemoryManager` singleton. |
| `ArrayTypes` | `batchsolving` | Array-type helper exported at package level. |
| `TimeLogger`, `default_timelogger` | `time_logger` | Timing and verbosity logger and its global singleton. |
| `DriverSamples` | `array_interpolator` | Sampled time-varying driver container. |
| `CUBIE_RESULT_CODES` | `result_codes` | Bit-flag status codes for the per-run status word (device to solver). |

In `__init__.py`, cubie also raises an install hint when `numba-cuda-mlir` is
missing and resolves `__version__` through
`importlib.metadata.version("cubie")`.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package entry point where cubie checks that `numba-cuda-mlir` is installed, imports `backend/_mlir_compat`, `backend/_mlir_cubie_extensions`, and `backend/_integer_typing`, star-imports subpackages, and defines `__all__` and `__version__`. |
| `CUDAFactory.py` | Core cached-compilation framework where cubie defines `DerivedValues` (the `_derived` memo inherited by `CUDAFactory` and `Solver`), `CUDAFactory` (ABC exposing `jit_kwargs` for `@cuda.jit`, `update` which merges, flattens groups, and raises, and `_update` as the subclass hook), `FrozenSettings` (frozen attrs base whose `update(updates)` returns `(replacement, recognised, changed)` after running converters and validators on the replacement), `values_differ`, `build_config` (builds a config from a settings mapping, routing loose keys such as `unroll_*` and `lineinfo` to nested `FrozenSettings` fields), `nested_config_fields`, `JITFlags` (defaults from `backend.jit.JIT_FLAG_DEFAULTS`), `UnrollFlags`, `UnrollChoice`, `unroll_flag_converter`, `ALL_UNROLL_PARAMETERS`, `CUDAFactoryConfig`, `_CubieConfigBase`, `CUDADispatcherCache`, and the `MultipleInstance*` variants. In `CUDAFactory.settings_dict`, cubie merges every direct child factory's `settings_dict`, overlays the config's `init_kwargs`, and filters by `settings_keys` (`None` keeps every key). Override `settings_dict` when a factory derives values so you return them only as given. In `copy()`, cubie calls `type(self)(**settings_dict)`, so override `copy()` on factories that take a system. Cubie derives all config hashes from `_serialize`. |
| `_serialize.py` | Versioned typed canonical serializer where cubie defines `canonical_bytes` and `canonical_digest` with explicit type tags and length prefixes over the compile-setting value domain (unsupported values raise with no `str()` fallback). Cubie derives every semantic identity (`values_hash`, `config_hash`, helper source and member hashes, swept and fixed parameters) from this serializer, prefixing every digest with `SCHEMA_VERSION`. Implement `_cubie_canonical_()` on custom value objects so cubie can hash them. |
| `_env.py` | `CUBIE_*` environment-variable registry where cubie defines `env_bool`, `lineinfo_default` (`CUBIE_LINEINFO`), `cache_dir_default` (`CUBIE_CACHE_DIR`), `kernel_cache_dir_default` (`CUBIE_KERNEL_CACHE_DIR`), `max_cache_entries_default` (`CUBIE_MAX_CACHE_ENTRIES`), `operation_ordering_default` (`CUBIE_OPERATION_ORDERING`, the codegen ordering-policy default used by every `operation_ordering` signature default), and `block_schedule_default`, `active_block_schedule`, and `set_active_block_schedule` (`CUBIE_BLOCK_SCHEDULE`, the typed-IR scheduler policy, defaulting to `anchor_dfs`). Cubie folds the active block schedule into the kernel-cache fingerprint. Cubie treats environment values as defaults so explicit solver arguments always win. |
| `cache_root.py` | Single source of truth for the on-disk cache root where cubie defines `get_cache_root`, `set_cache_root`, and `get_cache_root_override` with precedence `set_cache_root` override, then `CUBIE_CACHE_DIR`, then `<cwd>/generated`. Cubie resolves the codegen, CellML parse, and compiled-kernel caches through this module. |
| `buffer_registry.py` | Singleton `buffer_registry` (`BufferRegistry`) where cubie manages CUDA buffer metadata, layout, aliasing, and allocator generation, along with `CUDABuffer` and `BufferGroup`. |
| `_utils.py` | Shared helpers where cubie defines `PrecisionDType`, precision and buffer validators and converters, attrs validator factories, `device_function_field`, `merge_kwargs_into_settings`, `ensure_nonzero_size`, `slice_variable_dimension`, `clamp_factory`, `is_devfunc`, `devfunc_returns_nonfloat`, and `is_device_array`. |
| `_cudasim_extensions.py` | Where cubie exposes `cuda` as `numba_cuda_mlir.cuda`, or as the vendored simulator (`vendored/cudasim`) under `NUMBA_ENABLE_CUDASIM=1` with cubie's extensions applied (ignoring GPU-only `jit` options and adding warp votes, `stwt`, `experimental.consteval`, stream `handle`, timed events that report complete, `DeviceNDArray*` aliases over `MemoryPointer` host bytes, flat-byte driver copies, device attributes, single empty-signature kernel overloads, finite memory info, and local/shared arrays whose `view` accepts a Numba type). Cubie exposes `cuda_driver` as `cuda.bindings.driver`, or as a simulated driver over host memory, and also exports `CUDA_SIMULATION`, `Stream`, `DeviceNDArrayBase`, `DeviceNDArray`, `MappedNDArray`, `CudaSupportError`, and `fmax`/`fmin` (NaN-dropping max/min on device and simulator). Always import `cuda` and `cuda_driver` from here and never branch on `CUDA_SIMULATION` in another module. |
| `cubie_cache.py` | File-based compiled-kernel persistence where cubie defines `CUBIECache*` and `toolchain_fingerprint` on top of the MLIR cache bases `MLIRCache` and `MLIRCacheImpl`. In `BatchSolverKernel.build_kernel()`, cubie constructs a `CUBIECache` from its hash-excluded `cache` settings plus `fn_hash` and `config_hash` and attaches it to the dispatcher. Cubie folds a minimal ABI and toolchain fingerprint (schema version, Python ABI tag, block-schedule policy, and `numba-cuda-mlir` version) into the source stamp rather than a full package freeze. |
| `time_logger.py` | Where cubie defines `TimeLogger` (verbosity-gated timing where `"silent"` records host and CUDA events without printing), `CUDAEvent` (GPU event pair), `TimingEvent`, and `default_timelogger`. |
| `result_codes.py` | Where cubie defines `CUBIE_RESULT_CODES(IntFlag)` (the package-central status vocabulary OR-combined into the per-run status word) and `decode_status_codes` for host-side decoding. |
| `array_interpolator.py` | Where cubie defines `ArrayInterpolator(CUDAFactory)`, `ArrayInterpolatorConfig` (`boundary_condition=None` derives `periodic` or `clamped` from `wrap`), `InterpolatorCache`, and `DriverSamples`. Cubie builds piecewise-polynomial spline coefficients from sampled driver arrays and compiles `evaluate_all` (Horner evaluation of all drivers at `t`) and `evaluate_time_derivative`. You supply samples through the nested `drivers` compile setting (`DriverSamples`: name-keyed columns with `t0` and `driver_sample_period`, equal by value and hashed by names, time base, and sample count). Cubie caches `coefficients` as a build output. With no drivers, cubie sets the evaluators to `None` and builds a `(0, 0, order + 1)` table. Cubie reads `n_drivers`, `n_driver_derivatives`, and `driver_derivatives` (`(driver index, order)` pairs) from the system through `ArrayInterpolator.system_inputs(system)` rather than taking them from user input. Cubie evaluates each driver derivative from its driver's coefficients in fully unrolled loops and writes it after the drivers, raising if you request a derivative above the spline order. Cubie stores `num_inputs` as the number of sample columns, attaches the interpolator to `BatchSolverKernel` as `driver_interpolator` (exposed as a passthrough on `Solver`), and uses `driver_sample_period` for sample spacing while reserving `dt` for the integrator timestep. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `backend/` | `numba-cuda-mlir` compatibility shims, `cuda.jit` keyword arguments, hardware and kernel resource queries, cubie device intrinsics (`narrow_f64`, `unroll_if`) and their lowering, and the typed-IR block scheduler (see `backend/AGENTS.md`). |
| `batchsolving/` | High-level batch integration API: `Solver`, `solve_ivp`, `BatchSolverKernel`, grid building, system interface, result containers, and host/device array managers (see `batchsolving/AGENTS.md`). |
| `integrators/` | Numerical integration components: `SingleIntegratorRun`, algorithm step factories, step controllers, matrix-free solvers, and CUDA loop builders (see `integrators/AGENTS.md`). |
| `memory/` | GPU memory subsystem: `MemoryManager` singleton (`default_memmgr`), array request/response containers, stream groups, and reused stream-ordered device and pinned allocations (see `memory/AGENTS.md`). |
| `odesystems/` | ODE system definitions and IR-based CUDA code generation (see `odesystems/AGENTS.md`). |
| `outputhandling/` | Output and summary-metric system (see `outputhandling/AGENTS.md`). |
| `gui/` | Optional Qt-based editors for `SymbolicODE` parameters and states (see `gui/AGENTS.md`). |
| `vendored/` | Third-party code: the CUDA simulator and `cellmlmanip` (see `vendored/AGENTS.md`). |

## CUDAFactory (cached compilation)
In subpackage `AGENTS.md` files, document only what that subpackage adds to
these conventions.

- Override `build()` in each subclass to return a `CUDADispatcherCache`
  subclass instance (returning a bare callable raises `TypeError`), and
  expose compiled device functions as named properties such as
  `device_function` or `dxdt_fn`. Read those properties rather than calling
  `build()` or `get_cached_output(name)`. Do not keep a stored reference to a
  device function across settings updates, because cubie rebuilds lazily on
  the next property access.
- In `build()`, cubie compiles by closure capture, baking the current
  `compile_settings`, registry allocators, and child device functions into
  the compiled function as closure constants. Any change to those settings
  requires a rebuild.
- Cubie uses three cache layers:
  1. **Compiled-kernel cache** (`cubie_cache`), keyed by `config_hash` (each
     factory's `values_hash` re-hashed with its children's hashes). When
     `config_hash` is unchanged, cubie reuses the on-disk kernel. Cubie
     includes a system's swept parameter names and fixed parameter values in
     its `config_hash`.
  2. **Object build cache** (`CUDAFactory._cache` and `_cache_valid`). In
     `update_compile_settings`, cubie invalidates this cache only when a
     setting changed.
  3. **Codegen source cache** (`odesystems/symbolic`: `ODEFile`), keyed by
     `fn_hash`, where cubie writes one generated source file per source
     identity.
- Compute any value derived from settings snapshots, build products, or
  runtime defaults through `DerivedValues._derived(name, inputs, compute)` so
  cubie recomputes it only when `inputs` change. Both `CUDAFactory` and
  `Solver` inherit `DerivedValues`. Cubie matches `inputs` by value for
  numbers and strings and by identity for every other object, so pass objects
  that cubie replaces on change (settings snapshots, build products, and
  frozen variable sets). Cubie uses `_derived` for `config_hash`,
  `BaseODE.set_swept_parameters`, `BaseODE.states`, `BaseODE.swept_set`,
  `BatchSolverKernel._configured_launch`, `Solver.solve_info`, and
  `Solver._check_duration`. Put a value that depends only on compile settings
  in the build products instead, and hold a value derived from a frozen attrs
  class's own fields as an `init=False` field set in `__attrs_post_init__`.
  Do not store derived values in any other in-memory cache (`functools`
  caches, module-level dicts, or hand-written key/value attributes). You may
  use `functools.cache` only for a function of a class or of the toolchain
  that cannot change while the process runs.
- Follow the `update` and `update_compile_settings` contract: pass keys by
  their non-underscored field names. Cubie raises `KeyError` on an
  unrecognised key unless `silent=True`, and returns a `set` of recognised
  labels. In `CUDAFactory.update`, cubie merges `updates_dict` and kwargs,
  flattens dict values (counting group names as recognised), and calls
  `_update(updates, silent)`. Override `_update` rather than `update` (the
  default calls `update_compile_settings`). Inside `_update`, you may add
  entries to `updates` and return the names any child took. In config-level
  `update`, cubie returns `(replacement, recognised, changed)` without
  mutating the config, and `update_compile_settings` swaps the replacement in
  and invalidates the build when any field changed. To detect changes, cubie
  compares post-conversion values: device-function fields by identity, arrays
  elementwise, and all other fields by inequality. In config-level `update`,
  cubie returns `self` without building a replacement when every given value
  is the stored object, or has the stored value's type and compares equal
  after a converter that reads no other field. When you pass a value of a
  different type, cubie builds a replacement so the field's validators check
  it. Cubie excludes `eq=False` fields from `values_hash`, while still
  rebuilding the consumer when an `eq=False` callable is replaced. Cubie
  seals every snapshot: attribute assignment raises, array fields are owned
  read-only copies, and value objects such as variable sets are frozen.
  Derive a new object on update and pass it through the boundary. In a
  subclass `update` docstring, document only what that subclass adds.
- When computing `config_hash`, cubie recurses into direct child
  `CUDAFactory` attributes in alphabetical order. List diagnostic services in
  `_excluded_child_factories` when they should not contribute to identity.
- Subclass `MultipleInstanceCUDAFactory` when a component appears multiple
  times. Cubie maps prefixed external keys (such as `krylov_atol`) to
  unprefixed fields through `instance_label`, and builds configs with
  `build_config(...)`. Cubie includes the label in `products` and
  `settings_dict` keys (such as `krylov_linear_solver_fn`), and you can call
  `prefixed(name)` to form a labelled key. Name a consumer field filled by a
  labelled child with that label (`newton_nonlinear_solver_fn`,
  `error_linear_solver_fn`), and declare a labelled consumer's own device
  slot with `device_function_field(prefixed=True)` so cubie keys it as
  `{label}_norm_fn`.

## Config classes (attrs convention)
- Define compile settings as **frozen** attrs classes subclassing
  `CUDAFactoryConfig` or `MultipleInstanceCUDAFactoryConfig`. Store
  variable-typed or float-typed members with an underscore prefix and expose
  them, type-coerced, through a same-named property. Accept the
  non-underscored names in `__init__` and `update`.
- Every `CUDAFactoryConfig` includes `jit_flags: JITFlags` and
  `unroll: UnrollFlags` compile settings, plus a read-only `lineinfo`
  passthrough. Calling `init_kwargs` returns the `__init__` fields by their
  `__init__` name without device-function slots.
- Recompute derived fields in `__attrs_post_init__` via `object.__setattr__`.
  Because cubie re-runs converters and validators on every replacement,
  normalise collections to immutable values (tuples rather than lists).
- Cubie runs each system at one precision (`ALLOWED_PRECISIONS` = float16,
  float32, or float64) and casts float members through `self.precision(...)`.
- In `build()`, write the sizes, flags, and device functions a parent needs
  into the cache. At update time, read children's `products` to feed
  siblings.
- Cubie resolves all settings at `Solver`: in
  `batchsolving/solver_settings.py`, cubie records the settings you gave
  (`None` means not given), in `batchsolving/resolve_defaults.py`, cubie
  resolves the rest, and cubie passes the effective settings as one flat
  dict down `update`. Factories resolve no defaults themselves. When you pass
  `None` to a config's `update` or `build_config`, cubie sets the field's
  declared default. In `build_config`, cubie folds loose nested keys
  (`unroll_*`, jit flags, `cache_*`) through the config's `update`. Include
  `ALL_UNROLL_PARAMETERS` and `ALL_JIT_PARAMETERS` in every child's `ALL_*`
  key set.
- Name device functions `<full words>_fn` on both sides (`dxdt_fn`,
  `step_fn`, `loop_fn`). Name counts `n_states`, `n_observables`,
  `n_parameters`, and `n_drivers`, and use `solver_width` for a solver's
  vector length.
- Declare device-function fields with `device_function_field()` from `_utils`
  so cubie compares them by identity and excludes them from hashing. Call
  `CUDAFactory.products` to get a build's cache fields by name (cubie builds
  first if needed).
- Mark callables with `eq=False` to exclude them from equality and hashing
  (array fields use a custom `eq`). Do not use plain `dict` fields because
  cubie rejects them: wrap compile-critical data in an attrs class instead.
  Make sure every eq-participating value is canonically serializable through
  `_serialize.py`.

## buffer_registry (CUDA memory layout)
- Register a factory's managed buffers with `register(name, parent, size,
  location, persistent=...)` in `register_buffers()`, and allocate them
  through `get_allocator(name, self)` or
  `get_child_allocators(parent, child, name)`. Read sizes from the
  `*_buffer_size` properties. Use `'local'` or `'shared'` for `location`.
- When you call `get_child_allocators`, cubie calls
  `register_child(parent, child, name)` to record the ownership edge so
  cubie cascades `clear_parent` through it when you swap a component. You
  can pass `aliases=` to either call to name a shared entry that the
  child's buffers can share, and you must repeat `aliases=` on every
  re-registration. If you alias a buffer against persistent storage, cubie
  gives it its own allocation instead.
- Cubie defaults a buffer's `dtype` to the parent's precision. For other
  element types (such as `np_uint32` counters), pass `dtype=` so cubie returns
  the slice as a `view` of the parent array.
- In a child `AGENTS.md`, list only the buffers that subpackage registers and
  do not repeat how the registry works.

## Array sizing (`ArraySizingClass`)
Cubie computes host-side shapes through `ArraySizingClass` subclasses in
`outputhandling/output_sizes.py`. Call `.nonzero` (which floors every
dimension to 1) before allocating.

## Device code
- Import `cuda` and `cuda_driver` from `_cudasim_extensions`, never from
  `numba_cuda_mlir`, `cuda.bindings`, or `vendored.cudasim`, and call CUDA
  intrinsics such as `cuda.selp` and `cuda.all_sync` through it. Import
  scalar types and `from_dtype` from `numba_cuda_mlir`, jit kwargs from
  `backend.jit`, and `unroll_if` from `backend.intrinsics`.
- Bracket device-function bodies with `# no cover: start` and
  `# no cover: end` because coverage cannot see compiled code, and keep those
  brackets when editing.
- Import NumPy scalar types with an `np_` prefix (`from numpy import float32
  as np_float32`) and prefer explicit imports over `import numpy as np`.
- Write compile-time loops as `for i in unroll_if(range(n), flag)` with
  `flag` bound as a closure local from `compile_settings.unroll`. For
  warp-voted iteration loops, use `unroll_newton_exits` (Newton and DAE
  initialiser) or `unroll_krylov_exits` (Krylov). For runtime-bounded loops,
  use plain `range`.
- Use `uint32` for every integer that cannot be negative, and `int32` for
  every other integer. Do not mix the two in one expression, because
  `numba-cuda-mlir` then widens the result to 64 bits.
- Write integer literals bare in expressions (`save_idx += 1`,
  `save_idx < 2`). Cast a literal where it sets the type of a value, such as
  a counter's first value (`save_idx = uint32(0)`), a `cuda.selp` argument,
  or a returned status.
- Subtract `uint32` values only where the result cannot be negative, because
  the result wraps below zero.
- Validate sizes and counts against `_utils.MAX_DEVICE_INDEX`.
- Prefer `cuda.selp` over branches, except on closure constants that the
  compiler prunes.
- Let all threads compute and gate their commits rather than their
  participation.
- Make iteration exits warp-coherent with `cuda.all_sync` or `cuda.any_sync`.
- Never use `xfail`, `importorskip`, or other conditional skips in tests.

## Gotchas
- In `cubie_cache`, cubie relies on `numba-cuda-mlir` internals (`MLIRCache`,
  `MLIRCacheImpl`, `IndexDataCacheFile`) that can change between wheel
  versions.
- Cubie starts `default_timelogger` at `verbosity=None` (no timing). Enable
  timing by passing `time_logging_level=` to `solve_ivp` or `Solver`.

## Dependencies
### Internal
Every subpackage depends on this package-root infrastructure. Within the
root, the rough dependency order is `_cudasim_extensions` and `backend.jit`
before `_utils`, then `buffer_registry` and `CUDAFactory`. In `cubie_cache`,
cubie depends on `CUDAFactory`, `_utils`, `time_logger`, and `cache_root`.
Cubie resolves the base directory for all three disk cache layers (codegen
source, CellML parse, and compiled kernels) through
`cache_root.get_cache_root()`, so calling `set_cache_root()` relocates all
three together.

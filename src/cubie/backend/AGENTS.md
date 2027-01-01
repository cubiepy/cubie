<!-- Parent: ../AGENTS.md -->

# backend/

## Purpose
In `cubie.backend`, cubie holds its numba-cuda-mlir compatibility shims
(applied at `import cubie`), `cuda.jit` keyword defaults, device
intrinsics and their MLIR lowering, hardware and kernel resource
queries, and the typed-IR block scheduler. Cubie exports public helpers
from `jit.py` and `utils.py` in the API reference and keeps the
remaining modules internal.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Cubie keeps only the package docstring here, so importing `cubie.backend` has no side effects. |
| `utils.py` | Cubie defines driver, occupancy, and compiled-kernel queries here: `compile_kernel_specialization` (compiles a launch specialization and raises its dynamic shared-memory limit to the opt-in maximum), `device_hardware()` / `DeviceHardware` (SM count, L2 cache size, shared memory per SM, per-block reserve, opt-in dynamic shared-memory limit, and instruction-cache capacity from `INSTRUCTION_CACHE_BYTES`), `register_sub_partitions`, `register_limited_threads`, `shared_keeps_occupancy`, `shared_limited_threads`, `max_shared_memory_per_block`, `sass_bytes_from_cubin`, `kernel_resources`, and `active_blocks_per_multiprocessor`. On import, cubie replaces `numba-cuda-mlir`'s `_array_cache_key` with a faster version, which Numba calls for every array on each kernel launch to decide whether to recompile. If an array has a `launch_key` attribute (set on cubie's device views in `cubie.memory.mem_manager.c_contiguous_view`), cubie returns it directly. Otherwise it builds the key from a single `__cuda_array_interface__` read, or falls back to Numba's stock check when `__cuda_array_interface__` is absent. |
| `_mlir_compat.py` | Imported first from `cubie/__init__.py`. Cubie keeps one section per open `numba-cuda-mlir` pull request it uses, titled with that pull request's branch name. In each section, cubie replaces the exact functions, methods, and classes changed by that pull request with their source as merged onto the pinned `cubie-numba-cuda-mlir` wheel's upstream base, and applies every section unconditionally. Cubie also keeps one local section without an open pull request: in `transformed-callee-cache`, cubie caches each inlinee produced by the `inlined-callee-ast-transforms-pr` transforms so cubie reuses its cached callee IR from `perf-inline-callee-ir-cache` at every call site (planned for upstream once either pull request merges). Finally, cubie calls `register_typed_block_scheduler` to register `TypedBlockScheduler` with the wheel's typed-planner hook. |
| `_mlir_cubie_extensions.py` | Cubie implements the `unroll_if` AST pass here, rewriting loops into `cuda.experimental.unroll` hints or plain loops from the `(unroll, count)` closure flag. Cubie emits `cuda.experimental.unroll(range(n))` for `True`, `cuda.experimental.unroll(range(n), k)` for `(True, k)`, and a plain `range(n)` for `False`. When `unroll` is `True` and you pass an explicit `count` argument, cubie overrides `k`. Cubie imports this module from `cubie/__init__.py` after `_mlir_compat`. |
| `_integer_typing.py` | Cubie adds the `integer32_arithmetic` option to `cuda.jit` here and registers typing for `+`, `-`, `*`, `//`, `%`, and `range` that checks it. When you give every operand as `uint32`, or as a literal that fits in `uint32`, you get a `uint32` result that wraps on overflow. The same holds for `int32`. Cubie sets the option in every keyword dictionary from `jit.py`. A device function inlined into a cubie kernel compiles with the kernel's options, and a separately compiled one keeps its own. Cubie imports this module from `cubie/__init__.py`. |
| `intrinsics.py` | Cubie defines device intrinsics with `numba-cuda-mlir` typing and lowering here: `narrow_f64` (float64-to-float32 narrowing without subnormal flush, with a plain `np.float32` Python fallback), `unroll_if(range(n), flag[, count])` (returns its iterable at runtime and is rewritten by cubie in `_mlir_cubie_extensions`), and `UnrollFlag` (the `(unroll, count)` flag type). |
| `jit.py` | Cubie defines `cuda.jit` keyword arguments here: `JIT_FLAG_DEFAULTS`, `compile_kwargs` (for import-time device functions), and `get_jit_kwargs` (builds a keyword dictionary from a `JITFlags` instance). Use the `CUDAFactory.jit_kwargs` property as the single sanctioned route to build keyword arguments for factories. Cubie includes `experimental_ast_transforms=True` and `integer32_arithmetic=True` in every keyword dictionary. |
| `_block_schedule_policies.py` | Cubie defines ordering policies for the typed-IR block scheduler (`BLOCK_SCHEDULE_POLICIES`, `ScheduleNode`, `order_nodes`, `modeled_peak`) as pure graph computations with no CUDA backend imports. |
| `_typed_block_scheduler.py` | Cubie defines `TypedBlockScheduler` to build a per-block dependency DAG (flow edges, name chains, per-element memory chains, barriers, and `Del` pins) over the fully inlined typed Numba IR and reorder each block under the active policy. Cubie registers it through `numba_cuda_mlir.extending.register_typed_planner` with `cache_safe = True` and folds the active policy into the kernel-cache fingerprint. Because cubie imports the CUDA backend when loading this module, import it only through `_mlir_compat`. |

## Conventions
- Keep the import order in `cubie/__init__.py`: import `_mlir_compat` before
  `_mlir_cubie_extensions`, and import `_typed_block_scheduler` only through
  `_mlir_compat`.
- Leave upstream `numba-cuda-mlir` patch bodies in `_mlir_compat.py` verbatim
  so they stay aligned with their upstream pull requests.

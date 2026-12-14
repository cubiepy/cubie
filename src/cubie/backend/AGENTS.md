# backend/

## Purpose
In `cubie.backend`, cubie holds its numba-cuda-mlir compatibility shims
(applied at `import cubie`), `cuda.jit` keyword defaults, device
intrinsics and their MLIR lowering, hardware and kernel resource
queries, and the typed-IR block scheduler. `jit.py` and `utils.py`
declare `__all__` and appear in the API reference. The remaining
modules are internal.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Docstring only. Importing the package has no side effects. |
| `utils.py` | Driver and compiled-kernel queries: `compile_kernel_specialization` (compiles a launch's specialization and raises its dynamic shared limit to the opt-in maximum), `device_hardware()` / `DeviceHardware` (SM count, L2 size, shared memory per SM, per-block reserve, opt-in dynamic-shared limit, and instruction-cache capacity from `INSTRUCTION_CACHE_BYTES`), `kernel_resources(dispatcher)`, `active_blocks_per_multiprocessor`, and `max_shared_memory_per_block`. |
| `_mlir_compat.py` | Imported first from `cubie/__init__`. Cubie keeps one section per open numba-cuda-mlir pull request it uses, titled with that pull request's branch name. In each section, cubie replaces the exact functions, methods and classes that the pull request changes with their source as merged onto the pinned `cubie-numba-cuda-mlir` wheel's upstream base, and applies every section unconditionally. Four sections have no open pull request. In `ccam80/mixed-bool-number`, cubie registers Boolean/Float comparisons, which numba-cuda-mlir does not lower. In `perf-device-array-readonly`, cubie answers a launch's readonly check on a Numba device array with `False`, so Numba never builds the array's CUDA array interface for that check. In `typing-exception-frame-cycles`, cubie patches `BaseContext.resolve_value_type` and `BaseFunction.get_call_type` to delete the caught typing exceptions held in locals before returning or raising, so Python frees the locals of a compile's callers without waiting for the cycle collector. In `transformed-callee-cache`, cubie caches each inlinee produced by the `inlined-callee-ast-transforms-pr` transforms so every call site finds its callee IR in the `perf-inline-callee-ir-cache` cache (planned for upstream once either pull request merges). Finally, cubie calls `register_typed_block_scheduler` to register `TypedBlockScheduler` with the wheel's typed-planner hook. |
| `_mlir_cubie_extensions.py` | Where cubie implements the `unroll_if` AST pass, rewriting loops into `cuda.unroll` hints or plain loops from the closure flag `(unroll, count)`: `True` gives `cuda.unroll(range(n))`, `(True, k)` gives `cuda.unroll(range(n), k)`, and `False` gives a plain `range(n)`. An explicit `count` argument overrides `k`. Imported from `cubie/__init__` after `_mlir_compat`. |
| `intrinsics.py` | Where cubie defines device intrinsics with numba-cuda-mlir typing and lowering: `narrow_f64` (float64-to-float32 narrowing without subnormal flush, with a plain `np.float32` Python fallback), `unroll_if(range(n), flag[, count])` (returns its iterable and is rewritten by `_mlir_cubie_extensions`), and `UnrollFlag` (the `(unroll, count)` flag type). |
| `jit.py` | Where cubie defines `cuda.jit` keyword arguments: `JIT_FLAG_DEFAULTS`, `compile_kwargs` (for import-time device functions), and `get_jit_kwargs` (renders a `JITFlags`). Use the `CUDAFactory.jit_kwargs` property as the single sanctioned route to build kwargs for factories. Cubie includes `experimental_ast_transforms=True` in every keyword dictionary. |
| `_block_schedule_policies.py` | Ordering policies for the typed-IR block scheduler (`ScheduleNode`, `order_nodes`, `modeled_peak`) — pure graph computations with no CUDA backend imports, unit-testable everywhere. |
| `_typed_block_scheduler.py` | Where cubie defines `TypedBlockScheduler` to build a per-block dependency DAG (flow edges, name chains, per-element memory chains, barriers, and `Del` pins) over the fully inlined typed Numba IR and reorder each block under the active policy. Cubie registers it through `numba_cuda_mlir.extending.register_typed_planner` with `cache_safe = True` and folds the active policy into the kernel-cache fingerprint. Because this module imports the backend at import time, import it only through `_mlir_compat`. |


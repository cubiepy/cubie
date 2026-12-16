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
| `__init__.py` | Where cubie holds the package docstring only, so importing `cubie.backend` has no side effects. |
| `utils.py` | Where cubie defines driver and compiled-kernel queries: `compile_kernel_specialization` (where cubie compiles a launch's specialization and raises its dynamic shared limit to the opt-in maximum), `device_hardware()` / `DeviceHardware` (SM count, L2 size, shared memory per SM, per-block reserve, opt-in dynamic-shared limit, and instruction-cache capacity from `INSTRUCTION_CACHE_BYTES`), `kernel_resources(dispatcher)`, `active_blocks_per_multiprocessor`, and `max_shared_memory_per_block`. On import, cubie replaces numba-cuda-mlir's launch-time readonly check with `_array_readonly`. For a device array whose class keeps Numba's own `__cuda_array_interface__`, cubie answers `False` without building the interface dict on every launch. Cubie passes every other argument to the stock check, so a read-only device array stays read-only. |
| `_mlir_compat.py` | Imported first from `cubie/__init__`. Cubie keeps one section per open numba-cuda-mlir pull request it uses, titled with that pull request's branch name. In each section, cubie replaces the exact functions, methods and classes that the pull request changes with their source as merged onto the pinned `cubie-numba-cuda-mlir` wheel's upstream base, and applies every section unconditionally. Three sections have no open pull request. In `ccam80/mixed-bool-number`, cubie registers Boolean/Float comparisons, which numba-cuda-mlir does not lower. In `typing-exception-frame-cycles`, cubie patches `BaseContext.resolve_value_type` and `BaseFunction.get_call_type` to delete the caught typing exceptions held in locals before returning or raising, so Python frees the locals of a compile's callers without waiting for the cycle collector. In `transformed-callee-cache`, cubie caches each inlinee produced by the `inlined-callee-ast-transforms-pr` transforms so every call site finds its callee IR in the `perf-inline-callee-ir-cache` cache (planned for upstream once either pull request merges). Finally, cubie calls `register_typed_block_scheduler` to register `TypedBlockScheduler` with the wheel's typed-planner hook. |
| `_mlir_cubie_extensions.py` | Where cubie implements the `unroll_if` AST pass, rewriting loops into `cuda.unroll` hints or plain loops from the closure flag `(unroll, count)`: `True` gives `cuda.unroll(range(n))`, `(True, k)` gives `cuda.unroll(range(n), k)`, and `False` gives a plain `range(n)`. When you pass an explicit `count` argument, cubie overrides `k`. Imported from `cubie/__init__` after `_mlir_compat`. |
| `intrinsics.py` | Where cubie defines device intrinsics with numba-cuda-mlir typing and lowering: `narrow_f64` (float64-to-float32 narrowing without subnormal flush, with a plain `np.float32` Python fallback), `unroll_if(range(n), flag[, count])` (which returns its iterable at runtime and which cubie rewrites in `_mlir_cubie_extensions`), and `UnrollFlag` (the `(unroll, count)` flag type). |
| `jit.py` | Where cubie defines `cuda.jit` keyword arguments: `JIT_FLAG_DEFAULTS`, `compile_kwargs` (for import-time device functions), and `get_jit_kwargs` (where cubie renders a `JITFlags`). Use the `CUDAFactory.jit_kwargs` property as the single sanctioned route to build kwargs for factories. Cubie includes `experimental_ast_transforms=True` in every keyword dictionary. |
| `_block_schedule_policies.py` | Where cubie defines ordering policies for the typed-IR block scheduler (`ScheduleNode`, `order_nodes`, `modeled_peak`) as pure graph computations with no CUDA backend imports. |
| `_typed_block_scheduler.py` | Where cubie defines `TypedBlockScheduler` to build a per-block dependency DAG (flow edges, name chains, per-element memory chains, barriers, and `Del` pins) over the fully inlined typed Numba IR and reorder each block under the active policy. Cubie registers it through `numba_cuda_mlir.extending.register_typed_planner` with `cache_safe = True` and folds the active policy into the kernel-cache fingerprint. Because cubie imports the CUDA backend at import time here, import this module only through `_mlir_compat`. |


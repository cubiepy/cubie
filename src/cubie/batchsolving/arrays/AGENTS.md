<!-- Parent: ../AGENTS.md -->

# arrays

## Purpose
This subpackage coordinates host and device arrays for batch solves. It
owns the NumPy host arrays and Numba CUDA device arrays that the batch
kernel reads and writes, brokering sizing, allocation, host-device
transfers, and run-axis chunking through the shared `MemoryManager`.
`BatchSolverKernel` owns one `InputArrays` instance and one
`OutputArrays` instance (both `BaseArrayManager` subclasses). Each
manager holds a `host` container and a `device` container of
`ManagedArray` metadata wrappers, one per logical array, matched across
containers by field name.

See `CUDAFactory` (root) for the `ArraySizingClass`/`.nonzero` pattern
and attrs conventions. Allocation, streams, and chunk sizing live in
`cubie.memory`.

## Key Files
| File | Description |
|------|-------------|
| `BaseArrayManager.py` | `staging_blocks` (bounded contiguous `(device_block, host_block)` slicer), `ManagedArray` (per-array metadata: dtype, `stride_order`, shapes, chunk axis/length, backing array), `ArrayContainer` (ABC), `BaseArrayManager` (ABC: registration, size/dtype checks, host updates, loans, allocation, chunk-aware transfer). |
| `BatchInputArrays.py` | `InputArrayContainer` (`initial_values`, `parameters`, `driver_coefficients`) and `InputArrays` — sizes from `BatchInputSizes`; `initialise` transfers queued slots H2D, skipping zero-size host data; `update` with `driver_coefficients=None` leaves the attached table in place. |
| `BatchOutputArrays.py` | `OutputArrayContainer` (`state`, `observables`, `state_summaries`, `observable_summaries`, `status_codes`, `iteration_counters`) and `OutputArrays` — sizes from `BatchOutputSizes`; `finalise` copies active outputs D2H with async writeback when staged. |
| `__init__.py` | Empty — import managers from their modules directly. |

## Containers
Each manager owns a `host` container and a `device` container of the
same subtype, with arrays matched by field name. `_iter_managed_arrays`
yields device slots then host slots; `container.iter_managed_arrays()`
yields one container's slots. Containers use `@define(slots=False)` and
build a cached label map (`_managed_map()`) by scanning `__dict__` for
`ManagedArray` instances. `set_array` raises `AttributeError` on an unknown label, while `attach`
emits a `UserWarning` and ignores it. Cubie sets host slot `memory_type`
to the attached array's backing (`"pinned"`, `"host"`, or `"memmap"`)
and sets device slots to `"device"`.

## ManagedArray and chunking
- `ManagedArray.__attrs_post_init__` initializes `_array` with a
  `np_zeros` placeholder when `array` is `None`, or coerces a supplied
  host array to `dtype`. `OutputArrays` clears host slots to `None`
  after a loan or a device-only run until cubie backs them on the next
  transfer.
- Cubie chunks along the `"run"` axis (`stride_order.index("run")`).
  Cubie does not chunk arrays without `"run"` or with `is_chunked=False`
  (`driver_coefficients`). `needs_chunked_transfer` returns `True` only
  when `shape` differs from `chunked_shape`.
- Cubie stores `status_codes` as `int32` with `("run",)` and
  `iteration_counters` as `int32` with `("time", "variable", "run")`.
  `update_from_solver` updates floating-point slots to the solver
  precision and leaves integer slots unchanged.

## Lifecycle
- `from_solver(solver_instance)` builds a manager with sizes only and no
  device buffers (`InputArrays.from_solver` takes raw `BatchInputSizes`;
  `OutputArrays.from_solver` applies `.nonzero` immediately).
- `InputArrays.update(solver_instance, initial_values, parameters,
  driver_coefficients)` refreshes sizes, precision, and run count,
  attaches host arrays verbatim with their actual backing recorded
  (casting once on a dtype mismatch; cubie queues `_needs_overwrite`
  when the shape matches and also queues `_needs_reallocation` when the
  shape changes), and calls `allocate()`. When the caller re-supplies
  the exact attached host arrays with matching dtypes and no device
  inputs are active, `_fast_path_update` queues overwrites directly.
- `OutputArrays.update(solver_instance, transfer_outputs=True)` records
  active output names from `compile_flags` and `transfer_outputs`,
  refreshes sizes via `update_from_solver`, drops host buffers whose
  shape or dtype does not match, queues every device output when sizes
  changed, and calls `allocate()`.
- `allocate()` builds `ArrayRequest` objects shaped by
  `_request_shape(label)`, drops the device reference of every requested
  slot, and queues them with `MemoryManager.queue_request`. When the
  memory manager calls `_on_allocation_complete(response)`, the manager
  attaches the device arrays, records `chunked_shape`, `chunk_length`,
  and `num_chunks` on both containers, and runs `_after_allocation()`.
  `_invalidate_hook()` drops device references, clears `_size_sig`, and
  marks every device slot for reallocation (in `InputArrays`, it also
  clears `_device_inputs` and marks all host slots for overwrite).
- `OutputArrays` allocates host output buffers only for transferring
  runs: `_ensure_host_arrays()` (called from `_after_allocation()` and
  `finalise(0)`) keeps an existing buffer only when its shape, dtype,
  and backing match the run partition (pinned only when unchunked,
  pageable only when the policy does not pin it, memmap always).
- `InputArrays` routes device-array inputs (`_utils.is_device_array`)
  to `_attach_device_inputs`: cubie verifies exact shape (via
  `ensure_nonzero_size`) and dtype (raising `ValueError` or
  `TypeError`), attaches the array directly as the kernel-facing device
  input, and records it in `_device_inputs` with no allocation or H2D
  transfer. If the caller passes a slot's own managed device buffer
  back, `InputArrays` queues nothing; if a slot switches back to a host
  array, `InputArrays` queues reallocation.
  `BatchSolverKernel._execute_run` enforces single-chunk execution when
  `has_device_inputs` is `True`. `initial_values`, `parameters`, and
  `driver_coefficients` return the attached device array when supplied
  on device, or the host slot array otherwise.

## Per-chunk hooks
- `InputArrays.initialise(chunk_index, stream=None)` (pre-launch)
  transfers queued slots H2D, skipping zero-size host data. Cubie
  transfers pinned contiguous sources directly and stages chunked or
  non-pinned sources block by block through `ChunkBufferPool` buffers,
  handing each block to `_transfer_watcher` with its own CUDA event.
- `OutputArrays.finalise(chunk_index, stream=None)` (post-launch)
  transfers active outputs D2H. Cubie transfers pinned unchunked slots
  directly and stages chunked or non-pinned slots block by block through
  `_watcher` (`WritebackWatcher`), which copies each block into the host
  target and releases the buffer.
- Neither hook blocks the host on the CUDA stream; `wait_pending()`
  drains pending watcher tasks on either manager (direct pinned copies
  require stream synchronisation). Cubie paces the pipeline using the
  pool depth, RAM headroom, and pinned budget so the host can stage
  chunk N+1 while chunk N runs on the GPU.
- `staging_blocks(device_array, host_array, budget_bytes)` yields
  contiguous `(device_block, host_block)` pairs of at most
  `budget_bytes` (capped at `HOST_STAGING_BYTES`), cutting along the
  leading axis and descending into oversized rows over the shared extent
  of both arrays.

## Host memory types and loans
After the memory manager establishes the chunk partition, `OutputArrays`
creates host buffers using the backing selected by
`MemoryManager.choose_host_memory_type`: `"memmap"` above the spill
threshold, `"pinned"` for unchunked arrays within the pinned budget, and
`"host"` (pageable, staged through the pool) otherwise. Cubie caps
staging blocks at `HOST_STAGING_BYTES` and charges them to the pinned
budget.

`loan_host_arrays(owner)` moves every host buffer reference into a
weakref-tracked loan for the returned `SolveResult` and empties the host
slots. `reclaim_or_release_loan()` (called in
`OutputArrays.update_from_solver` for transferring runs and in
`SolveResult.from_solver`) returns unreferenced buffers to their slots
when the owner has been garbage collected and leaves any buffer still
referenced by a caller array or view with that caller. When the owner
is still alive, cubie drops the loan record so the owner keeps the
buffers and cubie allocates fresh backing on the next transfer.

## Writeback and teardown
The transfer and writeback watchers release pinned buffers once each
CUDA event completes; the writeback watcher also copies staged output
data into the host target arrays. On a failed writeback copy, staging failure, or event
query error, the managers and watchers release acquired buffers and
store the error so `wait_all` raises it once the queue drains. `close()`
runs `_teardown_cleanups()` (draining watchers, clearing staging pools,
and clearing device references), releases the memory-manager
registration, calls `BaseArrayManager.reset(self)`, and detaches
`_finalizer`. Finalizers do not capture the manager instance.

## Sizes
`_sizes` holds a `BatchInputSizes` or `BatchOutputSizes` instance.
`update_sizes` raises `TypeError` when given a different subtype, and
`update_from_solver` applies `.nonzero`. `BatchInputSizes` takes
`driver_coefficients` from `kernel.coefficients_shape`, so every
dimension is concrete.

## Dependencies
### Internal
- `cubie.memory` (`default_memmgr`, `MemoryManager`, `ArrayRequest`,
  `ArrayResponse`, `HOST_STAGING_BYTES`, `defer_instance_teardown`,
  `ChunkBufferPool`, `is_pinned_array`)
- `cubie.outputhandling.output_sizes` (`ArraySizingClass`,
  `BatchInputSizes`, `BatchOutputSizes`)
- `cubie.batchsolving` (`ArrayTypes`, `WritebackWatcher`)
- `cubie._cudasim_extensions` (`cuda`, `DeviceNDArrayBase`)
- `cubie._utils` (`ensure_nonzero_size`, `is_device_array`, validators)

### External
- `numpy`, `attrs`, `numba-cuda-mlir` (CUDA events in staging paths)

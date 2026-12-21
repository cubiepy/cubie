<!-- Parent: ../AGENTS.md -->

# arrays

## Purpose
In `cubie.batchsolving.arrays`, cubie coordinates the NumPy host arrays
and Numba CUDA device arrays for batch solves. Cubie uses this
subpackage to manage sizing, allocation, host-device transfers, and
run-axis chunking through the shared `MemoryManager`. On each
`BatchSolverKernel`, cubie owns one `InputArrays` instance and one
`OutputArrays` instance (both `BaseArrayManager` subclasses). On each
manager, cubie keeps a `host` container and a `device` container of
`ManagedArray` metadata wrappers, one slot per logical array, matched
across containers by field name.

See `src/cubie/AGENTS.md` for the `ArraySizingClass`/`.nonzero` pattern
and `attrs` conventions. Cubie handles allocation, streams, and chunk
sizing in `cubie.memory`.

## Key Files
| File | Description |
|------|-------------|
| `BaseArrayManager.py` | Cubie defines `staging_blocks` (contiguous `(device_block, host_block)` slicer bounded by byte budget), `ManagedArray` (per-array metadata for dtype, `stride_order`, shapes, chunk axis and length, and backing array), `ArrayContainer` (base container), and `BaseArrayManager` (base manager for registration, size and dtype checks, host updates, loans, allocation, and chunk-aware transfers). |
| `BatchInputArrays.py` | Cubie defines `InputArrayContainer` (`initial_values`, `parameters`, `driver_coefficients`) and `InputArrays`. Cubie sizes inputs from `BatchInputSizes`, transfers queued slots H2D in `initialise` while skipping zero-size host data, and leaves the attached driver table in place when you call `update` with `driver_coefficients=None`. |
| `BatchOutputArrays.py` | Cubie defines `OutputArrayContainer` (`state`, `observables`, `state_summaries`, `observable_summaries`, `status_codes`, `iteration_counters`) and `OutputArrays`. Cubie sizes outputs from `BatchOutputSizes` and copies active outputs D2H in `finalise`, using async writeback when outputs are staged. |
| `__init__.py` | Empty — import managers from their modules directly. |

## Containers
On each manager, cubie pairs a `host` container and a `device` container
of the same subtype, with arrays matched by field name. When you iterate
`_iter_managed_arrays`, cubie yields device slots followed by host
slots. When you call `container.iter_managed_arrays()`, cubie yields the
slots of that one container. Cubie decorates container classes with
`@define(slots=False)` and builds a cached label map in `_managed_map()`
by scanning `__dict__` for `ManagedArray` instances. If you pass an
unknown label to `set_array`, cubie raises `AttributeError`. If you pass
an unknown label to `attach`, cubie emits a `UserWarning` and ignores
the call. Cubie sets host slot `memory_type` to the attached array's
backing (`"pinned"`, `"host"`, or `"memmap"`) and sets device slots to
`"device"`.

## ManagedArray and chunking
- In `ManagedArray.__attrs_post_init__`, cubie initialises `_array` with
  a `np_zeros` placeholder. On `OutputArrays`, cubie clears host slots
  to `None` after a loan or when dropping mismatched host buffers, and
  skips allocating host buffers on device-only runs until the next
  transferring run.
- Cubie chunks along the `"run"` axis (`stride_order.index("run")`).
  Cubie does not chunk arrays without a `"run"` axis or with
  `is_chunked=False` (`driver_coefficients`). Cubie reports
  `needs_chunked_transfer` as `True` only when `shape` differs from
  `chunked_shape`.
- Cubie stores `status_codes` as `int32` with `("run",)` and
  `iteration_counters` as `int32` with `("time", "variable", "run")`. In
  `update_from_solver`, cubie updates floating-point slots to the solver
  precision and leaves integer slots unchanged.

## Lifecycle
- When you call `from_solver(solver_instance)`, cubie builds a manager
  with sizes only and no device buffers. In `InputArrays.from_solver`,
  cubie stores the raw `BatchInputSizes`. In `OutputArrays.from_solver`,
  cubie applies `.nonzero` immediately.
- When you call `InputArrays.update(solver_instance, initial_values,
  parameters, driver_coefficients)`, cubie refreshes sizes, precision,
  and run count, attaches host arrays verbatim with their actual backing
  recorded, and calls `allocate()`. If a host array has a mismatched
  dtype, cubie casts it once into a new array. Cubie queues
  `_needs_overwrite` when the shape matches and also queues
  `_needs_reallocation` when the shape changes. When you re-supply the
  exact attached host arrays with matching dtypes and no device inputs
  are active, cubie takes `_fast_path_update` to queue overwrites
  directly.
- When you call `OutputArrays.update(solver_instance,
  transfer_outputs=True)`, cubie records active output names from
  `compile_flags` and `transfer_outputs`, refreshes sizes via
  `update_from_solver`, drops host buffers whose shape or dtype does not
  match, queues every device output when sizes change, and calls
  `allocate()`.
- In `allocate()`, cubie builds `ArrayRequest` objects shaped by
  `_request_shape(label)`, drops the device reference of every requested
  slot, and queues them with `MemoryManager.queue_request`. When cubie
  completes allocation via `_on_allocation_complete(response)`, cubie
  attaches the device arrays, records `chunked_shape`, `chunk_length`,
  and `num_chunks` on both containers, and runs `_after_allocation()`.
  In `_invalidate_hook()`, cubie drops device references, clears
  `_size_sig`, and marks every device slot for reallocation. On
  `InputArrays`, cubie also clears `_device_inputs` and marks every host
  slot for overwrite.
- On `OutputArrays`, cubie allocates host output buffers only for
  transferring runs. In `_ensure_host_arrays()` (called from
  `_after_allocation()` and `finalise(0)`), cubie keeps an existing
  buffer only when its shape, dtype, and backing match the run partition
  (pinned only when unchunked, pageable only when the policy does not
  pin it, and memmap always).
- When you pass device-array inputs (`_utils.is_device_array`), cubie
  routes them to `InputArrays._attach_device_inputs`. Cubie verifies the
  exact shape (via `ensure_nonzero_size`) and dtype (raising
  `ValueError` or `TypeError`), attaches the array directly as the
  kernel-facing device input, and records it in `_device_inputs` with no
  allocation or H2D transfer. If you pass a slot's own managed device
  buffer back, cubie queues nothing. If you switch a slot back to a host
  array, cubie queues reallocation. In `BatchSolverKernel._execute_run`,
  cubie enforces single-chunk execution when `has_device_inputs` is
  `True`. When you read `initial_values` or `parameters`, cubie returns
  the attached device array if supplied on device. When you read
  `driver_coefficients`, cubie returns the host slot array.

## Per-chunk hooks
- Before each chunk launches, cubie calls
  `InputArrays.initialise(chunk_index, stream=None)` to transfer slots
  H2D (queued `_needs_overwrite` slots for single-chunk runs, or every
  slot's slice on chunked runs), skipping zero-size host data. Cubie
  transfers pinned contiguous sources directly and stages chunked or
  non-pinned sources block by block through `ChunkBufferPool` buffers,
  handing each block and its CUDA event to `_transfer_watcher`.
- After each chunk finishes, cubie calls
  `OutputArrays.finalise(chunk_index, stream=None)` to transfer active
  outputs D2H. Cubie transfers pinned unchunked slots directly and
  stages chunked or non-pinned slots block by block through `_watcher`
  (`WritebackWatcher`), where cubie copies each completed block into the
  host target and releases the buffer.
- In neither hook does cubie block the host on the CUDA stream. You can
  call `wait_pending()` on either manager to drain pending watcher tasks
  (synchronise the CUDA stream separately for direct pinned copies).
  Cubie paces the pipeline using the pool depth, RAM headroom, and
  pinned budget so the host can stage chunk N+1 while chunk N runs on
  the GPU.
- When you call `staging_blocks(device_array, host_array,
  budget_bytes)`, cubie yields contiguous `(device_block, host_block)`
  pairs of at most `budget_bytes`, cutting along the leading axis and
  descending into oversized rows over the shared extent of both arrays.
  In `_stage_array`, cubie passes `HOST_STAGING_BYTES` as
  `budget_bytes`.

## Host memory types and loans
After cubie establishes the chunk partition through the memory manager,
cubie creates host buffers for `OutputArrays` using the backing chosen
by `MemoryManager.choose_host_memory_type`: `"memmap"` above the spill
threshold, `"pinned"` for unchunked arrays within the pinned budget, and
`"host"` (pageable, staged through the pool) otherwise. Cubie caps
staging blocks at `HOST_STAGING_BYTES` and charges them to the pinned
budget.

When you call `loan_host_arrays(owner)`, cubie moves every host buffer
reference into a weakref-tracked loan for the returned `SolveResult` and
empties the host slots. In `reclaim_or_release_loan()` (called in
`OutputArrays.update_from_solver` for transferring runs and in
`SolveResult.from_solver`), cubie returns buffers to their slots when
the owner has been garbage collected, except any memmap buffer the owner
closed (`MemoryManager.host_array_released`). When the owner is still
alive, cubie drops the loan record so the owner keeps the buffers and
cubie allocates fresh backing on the next transfer.

## Writeback and teardown
Through the transfer and writeback watchers, cubie releases pinned
buffers once the GPU finishes each transfer, and copies staged output
data into the host target arrays. On a failed writeback copy, staging
failure, or event query error, cubie releases acquired buffers and
records the error so cubie raises it from `wait_all` once all pending
tasks finish. When you call `close()`, cubie runs `_teardown_cleanups()`
(draining watchers, clearing staging pools, and clearing device
references), releases the memory-manager registration, calls
`BaseArrayManager.reset(self)`, and detaches `_finalizer`. Cubie
registers each finalizer without capturing the manager instance.

## Sizes
In `_sizes`, cubie stores a `BatchInputSizes` or `BatchOutputSizes`
instance. If you pass a different subtype to `update_sizes`, cubie
raises `TypeError`. In `update_from_solver`, cubie applies `.nonzero`.
Cubie populates `BatchInputSizes.driver_coefficients` from
`kernel.coefficients_shape`, so every dimension is concrete.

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

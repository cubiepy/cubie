<!-- Parent: ../AGENTS.md -->

# memory

## Purpose
In `cubie.memory`, cubie manages GPU and host-staging memory for batch solves.
Through `MemoryManager`, cubie registers caller instances, enforces
per-instance VRAM caps, chunks batches along the run axis when they exceed
available VRAM, and routes host/device transfers to the right CUDA stream.
Cubie creates a process-wide instance (`default_memmgr`) in `__init__.py` at
import time as a singleton by convention rather than enforcing one via
`__new__`, and leaves Numba's own memory manager unchanged.

For each registered device label, cubie returns native `DeviceNDArray` views of
a flat buffer drawn from the device's stream-ordered pool and freed on the
owner's stream so freeing never waits for the whole device. In
`c_contiguous_view`, cubie sets `launch_key` on each returned device view so
cubie skips inspecting the array interface in
`cubie.backend.utils._array_cache_key` on each kernel launch. For pinned host
arrays, cubie allocates Numba page-locked blocks and keeps collected blocks for
reuse by the next request that fits. In the supporting modules, cubie provides
`StreamGroups` (CUDA stream grouping), `ArrayRequest` and `ArrayResponse`
(allocation metadata), `driver_memory` (CUDA driver calls), and
`ChunkBufferPool` (reusable pinned staging buffers).

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Where cubie creates `default_memmgr = MemoryManager()` and re-exports `MemoryManager` and `NoCudaDeviceError`. |
| `mem_manager.py` | Where cubie defines `MemoryManager`, `NoCudaDeviceError`, `InstanceMemorySettings`, `ALL_MEMORY_MANAGER_PARAMETERS`, `MIN_AUTOPOOL_SIZE`, and `c_contiguous_view`. |
| `array_requests.py` | Where cubie defines `ArrayRequest` (shape, dtype, and placement spec) and `ArrayResponse` (allocated arrays and chunk metadata). |
| `stream_groups.py` | Where cubie defines `StreamGroups`, which cubie uses to map instance ids to named groups backed by dedicated CUDA streams. |
| `driver_memory.py` | Where cubie wraps `cuda_driver` calls: `stream_ordered_buffer`, `pool_idle_bytes`, `stream_idle`, `page_locked_block`, `flush_deferred_frees`, and `is_pinned_array`. |
| `chunk_buffer_pool.py` | Where cubie defines `PinnedBuffer` and `ChunkBufferPool` for reusable pinned staging buffers (not exported from `__init__.py`). |

## Registration and pools
- Call `register(instance, proportion=None, invalidate_cache_hook=…,
  allocation_ready_hook=…, stream_group="default")` once per object. With
  `proportion=None`, cubie puts the instance in the auto pool for an equal
  share of the remaining VRAM. With a float `proportion`, cubie assigns the
  instance to the manual pool.
- Cubie reserves at least `MIN_AUTOPOOL_SIZE` of VRAM for the auto pool. When
  you request a manual proportion that would crowd that reserve, cubie raises
  `ValueError` if auto instances exist, and otherwise emits a warning.
- Call `proportion(instance)` for the fraction currently assigned to the
  instance, and `manual_proportion(instance)` for the explicit fraction given
  at registration (`None` when the instance is in the auto pool).
- Cubie keys the registry by `id(instance)`. Keep a live reference to every
  registered object so Python cannot reuse its id for a new object while the
  entry is expected to stay live.
- Call `set_limit_mode()` to choose `"passive"` (default), where cubie computes
  caps without enforcing them, or `"active"`, where cubie enforces per-instance
  caps.

## No device
- In `probe_device()`, cubie reads `totalmem`. When probing fails because no
  device is present (`CudaSupportError` or the unpacking `ValueError`), cubie
  stores the probe error and leaves `totalmem` and `pinned_max_bytes` as
  `None`. Cubie propagates any other failure.
- When you call a sizing operation (`pinned_budget_bytes`,
  `allocate_pinned_array`, `get_available_memory`, `get_chunk_parameters`, or a
  pinned choice in `choose_host_memory_type`) on an unsized manager, cubie
  probes again and raises `NoCudaDeviceError` chained to the probe error if no
  device responds. Cubie needs no device to choose `"memmap"` or pageable
  `"host"` backing in `choose_host_memory_type`.
- In `register()`, cubie requests a group stream from `stream_groups`, so cubie
  fails there in a driverless process. Cubie converts a proportion to bytes
  only in `_cap_bytes`. In the precompile plugin, cubie patches
  `get_memory_info` after `import cubie` and calls `probe_device()` before
  registering.

## Deregistration and eviction
- Cubie keeps registered device buffers alive in the registry until
  deregistration or eviction. Call `release_instance` to remove one exact
  registry entry (cubie checks object identity to guard against reused ids).
  In `free_all`, cubie synchronises the owner's last stream so the pool returns
  the freed bytes to the device.
- In `release_idle_memory(keep_recent=True)`, cubie frees pinned blocks that
  have been idle since the previous call and runs Numba's queued frees, only
  while every group stream is idle. Cubie calls `release_idle_memory()` after
  each host-result `Solver.solve`, and calls it with `keep_recent=False` when
  closing a kernel.
- When you call close explicitly, cubie reports cleanup failures so you can
  retry them. In GC finalizers, cubie performs best-effort cleanup and stays
  silent at interpreter shutdown.
- Cubie performs allocation, copies, launch, and release on the run's stream,
  and chunks batches to stay within memory caps without device-wide
  synchronisation or garbage collection.
- Under VRAM pressure, cubie evicts whole idle owners, oldest first, once the
  completion event recorded by `end_work` has fired. Cubie never evicts an
  owner with work in flight. Because every registered holder is an eviction
  candidate, cubie rejects `queue_request` for an instance registered without a
  live `invalidate_cache_hook`. Cubie reallocates an evicted owner's buffers on
  its next solve.

## Host backing
- In `choose_host_memory_type(nbytes, allow_pinned)`, cubie selects `"memmap"`
  above `HOST_SPILL_FRACTION` of RAM, `"pinned"` up to `pinned_max_bytes`
  (defaulting to total VRAM), and `"host"` (pageable) otherwise.
- Cubie enforces the pinned ceiling cumulatively: in `allocate_pinned_array`,
  cubie reserves against `min(pinned_max_bytes, HOST_SPILL_FRACTION × total
  RAM)` in an atomic ledger of live plus idle bytes without consulting other
  processes' RAM use. When a pinned array is collected, cubie moves its block
  to the idle list and reuses it for the next fitting request once every group
  stream is idle. Under pinned-budget pressure, cubie frees idle blocks after
  waiting for the device.
- In `create_host_array`, cubie allocates the requested memory type. When a
  `"pinned"` reservation or `cudaHostAlloc` fails, cubie falls back to a
  pageable array. Cubie places `"memmap"` arrays in the cache root. Cubie
  stages pageable and memmap transfers through the pinned pool and charges
  them to the same budget (cubie lets the first buffer per label exceed the
  budget). Cubie keeps spill settings on the solver kernel.
- Cubie closes a memmap host array and deletes its file in
  `release_host_array(array)`. Check `host_array_released(array)` before
  returning a loaned memmap array to a slot.
- Cubie caches chunk parameters per `(stream group, owner)`. On partial
  reallocations, cubie reuses the cached partition if it covers the batch
  exactly (`partition_covers`), and on a full reallocation of the owner's
  registrations, cubie computes a new partition. Cubie drops the cached
  partition when its owner deregisters.
- In `change_stream_group(instance, group)`, cubie moves every registration of
  the instance's owner, their queued requests, and the cached partition to
  `group`.

## Allocation provider
Cubie wraps CUDA driver calls in `driver_memory.py`: `stream_ordered_buffer`
(pool bytes freed on their stream when the last view is collected),
`pool_idle_bytes`, `stream_idle`, `page_locked_block`, `flush_deferred_frees`,
and `is_pinned_array`. In `get_memory_info`, cubie reports device free memory
plus the pool's idle bytes. In `allocate_all`, cubie gives each `"device"`
label a buffer that same-stream requests reuse when they fit, and replaces the
buffer when a request does not fit or uses a different stream.
In `allocated_bytes`, cubie counts device buffers at their full size plus any
other allocated arrays. In `allocate()`, cubie returns a fresh `"device"` array
or an `allocate_pinned_array` result, and raises `ValueError` for any other
placement. In `to_device` and `from_device`, cubie issues streamed copies
between pinned host buffers and native device arrays (you must allocate the
device arrays through `allocate_queue` first).

## Queued and chunked allocation
- For each participating instance, you call `queue_request(instance, {label:
  ArrayRequest(...)})`, and then call `allocate_queue(triggering_instance)`
  once. Cubie sizes chunks across the queued requests of the trigger's owner in
  its stream group and calls each of those instances'
  `allocation_ready_hook(ArrayResponse)`, leaving other owners' requests
  queued.
- Cubie still calls `allocation_ready_hook` for the owner's other instances in
  the group that queued nothing, passing an empty `arr` and the owner's chunk
  parameters. When the owner has nothing queued, cubie calls no hook in
  `allocate_queue` and callers keep their previous partition.
- When chunking, cubie replaces `shape[chunk_axis_index]` with `chunk_length`
  and keeps the full shape for requests with `unchunkable=True`.
- In `get_chunk_parameters`, cubie offers `min((1 − CHUNK_HEADROOM_FRACTION) ×
  available, physical free − allocation_granule_bytes)` bytes, sets
  `num_chunks` to what the largest fitting chunk needs, and sets
  `chunk_length = ceil(runs / num_chunks)`. In tests that fake
  `get_memory_info` at byte scale, pass `allocation_granule_bytes=0`.
- For `ArrayRequest`, pass `dtype` as `float64`, `float32`, or `int32` and
  `memory` as `"device"` or `"pinned"`. Cubie defaults `chunk_axis_index` to
  `2` (the run axis of the 3-D output layout) and uses `total_runs >= 1` for
  chunk sizing. In `ArrayResponse`, cubie stores `arr`, `chunks`,
  `chunk_length`, and `chunked_shapes`.

## Stream groups
- In `StreamGroups`, cubie maps instance ids to named groups, each backed by a
  shared `cuda.stream()`. Cubie creates the `"default"` group on its first use.
  Call `reinit_streams()` to replace every group's stream after a context
  reset. You can pass either an `int` id or an object to `add_instance`,
  `get_group`, `get_stream`, `remove_instance`, and `change_group`.

## ChunkBufferPool
In `ChunkBufferPool`, cubie pools pinned staging buffers per `array_name`. In
`acquire`, cubie reuses an idle buffer of the label that fits (re-viewed to the
block's shape) or replaces an idle buffer that is too small. Cubie allocates a
new buffer while fewer than `STAGING_POOL_DEPTH` buffers of the label are in
flight, available RAM stays above `HOST_OS_RESERVE_BYTES`, and the pinned
budget allows (cubie always allocates the first buffer when nothing of that
label is in flight). Otherwise, cubie blocks in `acquire` until the transfer
watcher releases a buffer, which paces the transfer pipeline. Call `release` to
return a buffer and wake waiters, and `clear` to free all buffers on cleanup or
error paths. Cubie charges pool buffers to the pinned ledger.

## Dependencies
### Internal
- `cubie._cudasim_extensions` (`cuda`, `cuda_driver`, `Stream`,
  `DeviceNDArray*`, `CudaSupportError`) and `cubie._utils` (validators in
  `array_requests.py`).
### External
- `numba-cuda-mlir` (context and stream management, page-locked blocks, driver
  copies), `cuda.bindings` (stream-ordered pool, pointer and stream queries),
  `attrs`, and `numpy`.

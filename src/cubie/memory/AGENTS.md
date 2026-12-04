<!-- Parent: ../AGENTS.md -->

# memory

## Purpose
GPU memory management for CuBIE. `MemoryManager` is a proportion-based VRAM allocator that
registers caller instances, enforces per-instance memory caps, chunks batches along the run
axis when they exceed available VRAM, and routes host/device transfers to the right CUDA
stream. It runs as a process-wide instance (`default_memmgr`, created in `__init__.py` at
import) — a singleton **by convention**, not enforced via `__new__`. Numba's own memory
manager is used unchanged. Registered device arrays are native `DeviceNDArray` views of a
flat buffer per label, drawn from the device's stream-ordered pool and freed on the
owner's stream, so a free never waits for the device. Pinned host arrays come from Numba
page-locked blocks that a collected array hands on to the next request that fits.
Supporting pieces:
`StreamGroups` (CUDA stream grouping), `ArrayRequest`/`ArrayResponse` (allocation metadata),
`ChunkBufferPool` (reusable pinned staging buffers).

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Instantiates `default_memmgr = MemoryManager()`; re-exports `MemoryManager`, `NoCudaDeviceError`. |
| `mem_manager.py` | `MemoryManager` (central allocator); `NoCudaDeviceError`; `InstanceMemorySettings` (per-instance registry entry); `ALL_MEMORY_MANAGER_PARAMETERS`; `MIN_AUTOPOOL_SIZE`; `c_contiguous_view` (C view of a flat device buffer). |
| `array_requests.py` | `ArrayRequest` (shape/dtype/placement spec) and `ArrayResponse` (allocated arrays + chunk metadata). |
| `stream_groups.py` | `StreamGroups` — maps instance ids to named groups, each backed by a CUDA stream. |
| `driver_memory.py` | Driver calls through `cuda_driver`: `stream_ordered_buffer`, `pool_idle_bytes`, `stream_idle`, `page_locked_block`, `flush_deferred_frees`, `is_pinned_array`. |
| `chunk_buffer_pool.py` | `PinnedBuffer` + `ChunkBufferPool` — reusable pinned staging buffers. Not exported from `__init__.py`. |

## Registration and pools
- `register(instance, proportion=None, invalidate_cache_hook=…, allocation_ready_hook=…,
  stream_group="default")` once per object. `proportion=None` joins the auto pool (an
  equal share of the remaining VRAM); a float takes a manual pool. `MIN_AUTOPOOL_SIZE`
  reserves part of VRAM for the auto pool; a manual proportion that would crowd it raises
  `ValueError` when auto instances exist, else warns. `proportion(instance)` is the
  fraction the instance may use now; `manual_proportion(instance)` the fraction given at
  registration (`None` for the auto pool).
- The registry is keyed by `id(instance)`: keep a live reference to every registered
  object, or a new object can claim its slot.
- Limit mode (`set_limit_mode()`): `"passive"` (default) computes caps without enforcing
  them; `"active"` enforces per-instance caps.

## No device
- `probe_device()` reads `totalmem`. A device-absence failure (`CudaSupportError`, the
  unpacking `ValueError`) stores its error and leaves `totalmem` and `pinned_max_bytes`
  `None`; other failures propagate.
- Sizing decisions (`pinned_budget_bytes`, `allocate_pinned_array`,
  `get_available_memory`, `get_chunk_parameters`, a pinned choice in
  `choose_host_memory_type`) reprobe an unsized manager, then raise `NoCudaDeviceError`
  chained to the probe error. Disk and pageable choices need no device.
- `register` needs a group stream, so a driverless process fails in `stream_groups`.
  `_cap_bytes` is the only place a proportion becomes bytes. The precompile plugin
  patches `get_memory_info` after `import cubie` and calls `probe_device()` before
  registering.

## Deregistration and eviction
- Registry buffers keep device memory alive until deregistration or eviction.
  `release_instance` removes one exact registry entry (an identity check guards against
  reused ids). `free_all` syncs the owner's last stream so the pool returns the freed
  bytes to the device.
- `release_idle_memory(keep_recent=True)` frees pinned blocks idle since its previous
  call and runs Numba's queued frees, only while every group stream is idle.
  `Solver.solve` calls it after each host-result solve; kernel close calls it with
  `keep_recent=False`.
- Explicit close reports cleanup failures and can be retried; finalizers are best
  effort and silent at interpreter shutdown.
- Allocation, copies, launch and release use the run's stream; memory caps chunk the
  batch without device-wide synchronization or garbage collection.
- Physical pressure evicts whole idle owners, oldest first, once their completion event
  (recorded by `end_work`) has fired; owners with work in flight are never evicted.
  Every registration is a candidate, so `queue_request` rejects an instance registered
  without a live `invalidate_cache_hook`. Evicted owners reallocate on their next solve.

## Host backing
- `choose_host_memory_type(nbytes, allow_pinned)`: memmap above `HOST_SPILL_FRACTION` of
  RAM, pinned up to `pinned_max_bytes` (default: total VRAM), else pageable.
- The pinned ceiling is cumulative: `allocate_pinned_array` reserves against
  `min(pinned_max_bytes, HOST_SPILL_FRACTION × total RAM)` in an atomic ledger of live
  plus idle bytes, never consulting other processes' RAM use. A collected pinned array's
  block goes idle and serves the next fitting request once every group stream is idle.
  Budget pressure frees idle blocks, waiting for the device.
- `create_host_array` allocates the requested type; a `"pinned"` request whose
  reservation or `cudaHostAlloc` fails lands pageable; `"memmap"` arrays land in the
  cache root. Pageable and memmap transfers stage through the pinned pool, charged to
  the same budget (the first buffer per label may exceed it). Spill settings live on the
  solver kernel.
- `release_host_array(array)` closes a spill array's mapping and removes its file;
  `host_array_released(array)` reports a spill array already released, which no slot
  may take back.
- Chunk parameters are cached per `(stream group, owner)`. Partial reallocations reuse
  the cached partition; a full reallocation of the owner's registrations picks a new
  one. A cached partition is reused only when it covers the batch exactly
  (`partition_covers`) and is dropped when its owner deregisters.
- `change_stream_group(instance, group)` moves every registration of the instance's
  owner, their queued requests and the cached partition.

## Allocation provider
Driver calls live in `driver_memory.py`: `stream_ordered_buffer` (pool bytes freed on
their stream when the last view dies), `pool_idle_bytes`, `stream_idle`,
`page_locked_block`, `flush_deferred_frees`. `get_memory_info` reports device free memory
plus the pool's idle bytes. `allocate_all` gives each `"device"` label a buffer that
same-stream requests that fit view; others replace it. `allocated_bytes`
counts buffers at full size. `allocate()` returns a fresh `"device"` array or an
`allocate_pinned_array` result; any other placement raises `ValueError`. `to_device`/
`from_device` issue streamed copies between pinned host buffers and native device
arrays; device arrays must be allocated through `allocate_queue` first.

## Queued and chunked allocation
- Each participating instance calls `queue_request(instance, {label:
  ArrayRequest(...)})`, then one `allocate_queue(triggering_instance)`. The manager sizes
  chunks across the queued requests of the trigger's owner in its stream group and calls
  each of those instances' `allocation_ready_hook(ArrayResponse)`; other owners' requests
  stay queued.
- Instances in the group and owner with nothing queued still get the hook, with an empty
  `arr` and the chunk parameters. With nothing queued for the owner, `allocate_queue`
  calls no hook; callers keep their last partition.
- Chunking replaces `shape[chunk_axis_index]` with `chunk_length`; `unchunkable=True`
  keeps the full shape.
- `get_chunk_parameters` offers `min((1 − CHUNK_HEADROOM_FRACTION) × available, physical
  free − allocation_granule_bytes)` bytes; `num_chunks` is what the largest fitting chunk
  needs and `chunk_length = ceil(runs / num_chunks)`. Tests faking `get_memory_info` at
  byte scale pass `allocation_granule_bytes=0`.
- `ArrayRequest.dtype` must be exactly `float64`/`float32`/`int32` and `memory` one of
  `device`/`pinned`; `chunk_axis_index` defaults to `2` (the run axis of the 3-D output
  layout); `total_runs ≥ 1` sizes the chunks. `ArrayResponse` holds `arr`, `chunks`,
  `chunk_length`, `chunked_shapes`.

## Stream groups
- Groups map instance ids to a shared `cuda.stream()`. The `"default"` group is created
  on its first registration. `reinit_streams()` replaces every group's stream.
  `add_instance`/`get_group`/`get_stream`/`change_group` take an `int` id or an object.

## ChunkBufferPool
Pinned staging buffers per `array_name`. `acquire` reuses an idle buffer of the label
that fits (re-viewed to the block's shape), replacing an idle one too small, grows while
fewer than `STAGING_POOL_DEPTH` of the label are in flight, available RAM stays above
`HOST_OS_RESERVE_BYTES` and the pinned budget allows (a label with nothing in flight always gets one), and
otherwise blocks until the transfer watcher releases a buffer; this bound paces the
pipeline. `release` frees a buffer and wakes waiters; `clear` frees all (use on error
paths). Buffers are charged to the pinned ledger.

## Dependencies
### Internal
- `cubie._cudasim_extensions` (`cuda`, `cuda_driver`, `Stream`, `DeviceNDArray*`,
  `CudaSupportError`); `cubie._utils` (validators in
  `array_requests.py`).
### External
- numba-cuda-mlir (context/stream management, kernel launch, page-locked blocks,
  driver copies); `cuda.bindings` (stream-ordered pool, pointer and stream queries);
  `attrs`; `numpy`.

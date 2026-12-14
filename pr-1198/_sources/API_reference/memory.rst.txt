Memory
======

``cubie.memory``
----------------

.. currentmodule:: cubie.memory

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   memory/default_memmgr
   memory/memory_manager
   memory/array_request
   memory/array_response
   memory/stream_groups
   memory/driver_memory

In :mod:`cubie.memory`, cubie coordinates GPU and pinned host allocations
across the package. Cubie exposes the shared
:class:`~cubie.memory.mem_manager.MemoryManager` through
:data:`default_memmgr` so integrators can request array buffers and register
CUDA streams without repeating allocation logic. Cubie allocates device
arrays from the device's stream-ordered pool and reuses freed buffers for
later requests that fit, and allocates pinned host arrays from Numba's
page-locked blocks. You use the supporting modules here to describe
allocation requests, inspect chunked responses, and manage stream groups.

Entry point
-----------

When you import :mod:`cubie.memory`, cubie creates :data:`default_memmgr` as
a shared :class:`~cubie.memory.mem_manager.MemoryManager` with stream
grouping ready to configure. You register an instance with it and submit
:class:`~cubie.memory.array_requests.ArrayRequest` objects describing the
arrays you need.

Core manager
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`default_memmgr <memory/default_memmgr>`
     - Default :class:`MemoryManager` instance shared across the
       package.
   * - :doc:`MemoryManager <memory/memory_manager>`
     - Manager cubie uses for allocation requests and stream
       registration.

Array specifications
--------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ArrayRequest <memory/array_request>`
     - Specification of requested buffers, precision factories, and
       chunking.
   * - :doc:`ArrayResponse <memory/array_response>`
     - Allocated buffers and metadata returned to callers.

Stream coordination
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`StreamGroups <memory/stream_groups>`
     - Manager for assigning host instances to CUDA streams and
       synchronisation policies.

Driver memory
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Driver memory <memory/driver_memory>`
     - Low-level CUDA driver helpers cubie uses for stream-ordered
       buffers, page-locked memory, and stream or pool queries.

Dependencies
------------

Cubie uses :mod:`numba_cuda_mlir.cuda` for stream management, context
access, and page-locked host allocations, and ``cuda.bindings`` for the
stream-ordered device pool.

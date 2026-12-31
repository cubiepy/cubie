Memory
======

``cubie.memory``
----------------

.. module:: cubie.memory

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

In :mod:`cubie.memory`, cubie coordinates GPU memory allocation,
automatic chunking, and CUDA stream groups. Cubie exposes a shared
:class:`~cubie.memory.mem_manager.MemoryManager` as
:data:`default_memmgr` so solvers and array managers can request buffers
and share CUDA streams. Cubie allocates device arrays from the device's
stream-ordered pool and reuses existing buffers for later requests that
fit. It allocates pinned host arrays from Numba's page-locked host
memory.

Entry point
-----------

Cubie creates :data:`default_memmgr` as a package-level
:class:`~cubie.memory.mem_manager.MemoryManager` instance at import
time. You can register an owner's objects with :data:`default_memmgr`,
queue :class:`~cubie.memory.array_requests.ArrayRequest` objects for the
arrays you need, and trigger coordinated allocation across that owner's
registrations in its stream group.

Core manager
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`default_memmgr <memory/default_memmgr>`
     - Default :class:`~cubie.memory.mem_manager.MemoryManager` instance shared across the
       package.
   * - :doc:`MemoryManager <memory/memory_manager>`
     - Manager cubie uses for allocation requests, chunking, and stream
       registration, along with :exc:`~cubie.memory.mem_manager.NoCudaDeviceError`.

Array specifications
--------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ArrayRequest <memory/array_request>`
     - Specification for a requested array's shape, dtype, memory
       placement, and chunking.
   * - :doc:`ArrayResponse <memory/array_response>`
     - Allocated buffers and chunking metadata returned to callers.

Stream coordination
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`StreamGroups <memory/stream_groups>`
     - Manager cubie uses to assign registered instances to named CUDA
       stream groups.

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

Cubie uses ``numba_cuda_mlir.cuda`` for stream management, context
access, and page-locked host allocations, and ``cuda.bindings`` for the
stream-ordered device pool.

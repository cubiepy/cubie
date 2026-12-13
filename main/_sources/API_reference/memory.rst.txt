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

The memory package coordinates GPU allocations across cubie. It exposes the
package-level :class:`~cubie.memory.mem_manager.MemoryManager` through
``default_memmgr`` so integrators can request array buffers and register CUDA
streams without rewriting the coordination code. Device arrays come from
the device's stream-ordered pool and are reused by later requests that fit;
pinned host arrays come from Numba's page-locked allocations. Supporting
modules describe allocation requests, track chunked response metadata, and
manage stream groups.

Entry point
-----------

``default_memmgr`` creates :class:`cubie.memory.mem_manager.MemoryManager`
with stream grouping ready to configure. Typical callers obtain this
singleton, register their instance identifier, and submit
:class:`cubie.memory.array_requests.ArrayRequest` objects that describe the
arrays they need.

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

The package requires :mod:`numba_cuda_mlir.cuda` for kernel launch, stream management,
and context access, and ``cuda.bindings`` for the stream-ordered device
pool.

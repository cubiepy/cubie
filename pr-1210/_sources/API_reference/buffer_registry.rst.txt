Buffer registry
===============

.. module:: cubie.buffer_registry

In :mod:`cubie.buffer_registry`, cubie tracks shared and local device buffers
registered by each factory and computes sliced allocator device functions at
build time. You register buffers and request allocators through the shared
:data:`buffer_registry` instance.

.. autodata:: buffer_registry

.. autoclass:: BufferRegistry
   :members:
   :show-inheritance:

.. autoclass:: CUDABuffer
   :members:
   :show-inheritance:

.. autoclass:: BufferGroup
   :members:
   :show-inheritance:

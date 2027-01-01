Driver and kernel utilities
===========================

.. module:: cubie.backend.utils

In :mod:`cubie.backend.utils`, cubie queries CUDA device limits, compiles
kernel specialisations, and inspects register, shared-memory, and SASS
resource usage.

Hardware and kernel records
---------------------------

.. autoclass:: DeviceHardware
   :members:
   :show-inheritance:

.. autoclass:: KernelResources
   :members:
   :show-inheritance:

Queries and occupancy helpers
-----------------------------

.. autofunction:: device_hardware

.. autofunction:: register_sub_partitions

.. autofunction:: register_limited_threads

.. autofunction:: shared_keeps_occupancy

.. autofunction:: shared_limited_threads

.. autofunction:: max_shared_memory_per_block

.. autofunction:: sass_bytes_from_cubin

.. autofunction:: kernel_resources

.. autofunction:: active_blocks_per_multiprocessor

.. autofunction:: compile_kernel_specialization

Constants
---------

.. autodata:: SASS_INSTRUCTION_BYTES

.. autodata:: INSTRUCTION_CACHE_BYTES

.. autodata:: DEFAULT_INSTRUCTION_CACHE_BYTES

.. autodata:: MAX_REGISTERS_PER_THREAD

.. autodata:: REGISTER_ALLOCATION_GRANULARITY

.. autodata:: SHARED_SKEW_BYTES

.. autodata:: LAUNCH_BLOCKSIZES

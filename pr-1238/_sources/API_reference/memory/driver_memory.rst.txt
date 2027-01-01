Driver memory
=============

.. module:: cubie.memory.driver_memory

In :mod:`cubie.memory.driver_memory`, cubie wraps CUDA driver calls to
allocate stream-ordered device buffers, create page-locked host blocks,
flush deferred frees, and query stream and memory-pool state.

.. autofunction:: page_locked_block

.. autofunction:: stream_ordered_buffer

.. autofunction:: pool_idle_bytes

.. autofunction:: stream_idle

.. autofunction:: flush_deferred_frees

.. autofunction:: is_pinned_array

Buffer Registry
===============

Cubie centralises device buffer layout through :mod:`~cubie.buffer_registry`.
In each CUDA-generating component, you register the shared and local buffers
you need, and cubie computes a combined layout to allocate once at kernel
launch time.

``CUDABuffer`` Descriptors
--------------------------

You describe each buffer with a ``CUDABuffer``:

``name``
   Unique identifier scoped to the buffer's parent component.

``size``
   Number of elements.

``location``
   ``"shared"`` (fast on-chip memory shared across a block, capped per
   block by the GPU) or ``"local"`` (per-thread, in registers or L1).

``persistent``
   When ``True``, cubie preserves the buffer across steps (for example,
   state arrays). You can alias non-persistent buffers.

``aliases``
   Name of another buffer that can share storage with this buffer when their
   lifetimes do not overlap.

``dtype``
   Element type of the buffer. Cubie defaults to the parent's run precision.
   For buffers with another element type (such as ``np.uint32`` iteration
   counters), pass an explicit ``dtype`` so cubie returns a typed view of
   the underlying slice.

Registering Buffers
-------------------

Register your component's buffers in ``register_buffers()``:

.. code-block:: python

   from cubie.buffer_registry import buffer_registry

   buffer_registry.register(
       name="stage_k",
       parent=self,
       size=self.n_states * self.n_stages,
       location="shared",
   )

Allocators
----------

Once you have registered all buffers, cubie computes their offsets and
produces allocator callables:

``get_allocator(name, parent, zero=False)``
   Cubie returns a device callable ``(shared, persistent) -> array`` that
   slices the named buffer from the parent's memory or allocates a local
   array.

``get_toplevel_allocators(kernel)``
   Cubie returns ``(alloc_shared, alloc_persistent)`` zero-argument device
   callables for the top-level kernel launch.

``get_child_allocators(parent, child, name=None, aliases=None)``
   Cubie registers the child's shared and persistent footprints on the
   parent and returns ``(alloc_shared, alloc_persistent)`` callables
   slicing the parent's regions.

Shared Memory Budget
--------------------

Shared memory per block is capped by the GPU's dynamic shared-memory limit
(cubie opts each kernel in to the device maximum automatically). When your
buffers use more shared memory per thread, cubie launches fewer threads per
block to fit within that limit.

You can alias buffers with non-overlapping lifetimes to reduce shared memory
pressure. For example, you can alias intermediate stage vectors needed only
during a step against the output writeback buffer.

Layout Queries
--------------

``buffer_registry.shared_buffer_size(parent)``
   Total shared memory elements (in the parent's precision) for a component
   and its children.

``buffer_registry.local_buffer_size(parent)``
   Total non-persistent local memory elements.

``buffer_registry.persistent_local_buffer_size(parent)``
   Total persistent local memory elements (in the parent's precision).

Use these queries to check that your component's memory footprint is
reasonable.

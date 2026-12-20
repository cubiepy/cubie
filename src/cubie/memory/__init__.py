"""GPU memory management subsystem for cubie.

Provide GPU memory management, including:

- Stream-ordered device buffers reused by same-size or smaller requests
- Stream group management for asynchronous CUDA operations
- Array request and response containers for coordinated allocation
- Manual or automatic VRAM limits across registered instances
- Automatic chunking for batches that exceed available memory

The main components are:

- :class:`MemoryManager`: Process-wide manager for GPU allocations,
  chunking, and CUDA streams
- :class:`~cubie.memory.array_requests.ArrayRequest`: Specification
  for an array allocation request
- :class:`~cubie.memory.array_requests.ArrayResponse`: Result of a
  coordinated allocation
- :class:`~cubie.memory.stream_groups.StreamGroups`: Manager for named
  CUDA stream groups

The shared manager instance is :data:`default_memmgr`. Importing this
package succeeds without a CUDA device, and sizing calls raise
:class:`NoCudaDeviceError` when no device responds.
"""

from cubie.memory.mem_manager import MemoryManager, NoCudaDeviceError

default_memmgr = MemoryManager()
"""Default :class:`~cubie.memory.mem_manager.MemoryManager` instance
shared across cubie."""

__all__ = [
    "default_memmgr",
    "MemoryManager",
    "NoCudaDeviceError",
]

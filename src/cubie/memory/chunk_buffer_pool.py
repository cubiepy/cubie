"""Reusable pinned buffer pool for chunked array transfers.

Manage allocation and lifecycle of pinned host memory buffers used for
staging data during chunked host-device transfers. Each buffer is sized
for one transfer block and reused across blocks and chunks to avoid
repeated allocation overhead.

An idle buffer of a label serves any block that fits in it. Pool depth
is bounded by ``STAGING_POOL_DEPTH`` per label, RAM headroom, and the
memory manager's pinned budget. When the pool is full,
:meth:`ChunkBufferPool.acquire` blocks until another buffer is
released. The first buffer requested for a label is always allocated.

Published Classes
-----------------
:class:`PinnedBuffer`
    Wrapper for a reusable pinned memory buffer.

    >>> from numpy import zeros, float64
    >>> buf = PinnedBuffer(buffer_id=0, array=zeros((10,), float64))
    >>> buf.in_use
    False

:class:`ChunkBufferPool`
    Pool of reusable pinned buffers for chunked transfers.

    >>> pool = ChunkBufferPool()
    >>> buf = pool.acquire("state", (100, 4), float64)
    >>> pool.release(buf)

See Also
--------
:class:`~cubie.memory.mem_manager.MemoryManager`
    Coordinate chunked allocations that consume these buffers.
:class:`~cubie.batchsolving.arrays.BatchInputArrays.InputArrays`
    Primary consumer for host-to-device staging.
:class:`~cubie.batchsolving.arrays.BatchOutputArrays.OutputArrays`
    Primary consumer for device-to-host staging.
"""

from math import prod
from typing import Dict, List, Optional, Tuple
from threading import Condition

from attrs import define, field
from attrs.validators import instance_of as attrsval_instance_of
from numpy import ndarray, uint8
from numpy import dtype as np_dtype

from cubie.memory import default_memmgr
from cubie.memory.mem_manager import (
    MemoryManager,
    STAGING_POOL_DEPTH,
    host_headroom_bytes,
)


def _staging_view(
    array: ndarray, shape: Tuple[int, ...], dtype: np_dtype
) -> Optional[ndarray]:
    """Return a view of the buffer prefix, or ``None`` if too small."""
    if array.shape == tuple(shape) and array.dtype == dtype:
        return array
    root = array
    while isinstance(root.base, ndarray):
        root = root.base
    nbytes = int(prod(shape)) * np_dtype(dtype).itemsize
    if nbytes > root.nbytes:
        return None
    flat = root.reshape(-1).view(uint8)
    return flat[:nbytes].view(dtype).reshape(shape)


@define
class PinnedBuffer:
    """Wrapper for a reusable pinned memory buffer.

    Attributes
    ----------
    buffer_id : int
        Unique identifier for this buffer.
    array : ndarray
        The pinned numpy array.
    in_use : bool
        Whether the buffer is currently in use.
    """

    buffer_id: int = field(validator=attrsval_instance_of(int))
    array: ndarray = field(validator=attrsval_instance_of(ndarray))
    in_use: bool = field(default=False, validator=attrsval_instance_of(bool))


@define
class ChunkBufferPool:
    """Pool of reusable pinned buffers for chunked transfers.

    Manage allocation and lifecycle of pinned memory buffers used to
    stage data during chunked device transfers. Each buffer is sized
    for one transfer block and reused across blocks and chunks.

    Attributes
    ----------
    _buffers : Dict[str, List[PinnedBuffer]]
        Pool of buffers organised by array name.
    _condition : Condition
        Condition variable guarding the pool and waking blocked
        acquirers on release.
    _next_id : int
        Counter for unique buffer IDs.
    _memory_manager : MemoryManager
        Memory manager whose cumulative pinned budget accounts for the
        pool's buffers.
    """

    _buffers: Dict[str, List[PinnedBuffer]] = field(factory=dict)
    _condition: Condition = field(factory=Condition)
    _next_id: int = field(default=0)
    _memory_manager: MemoryManager = field(
        default=default_memmgr,
        validator=attrsval_instance_of(MemoryManager),
    )

    def acquire(
        self,
        array_name: str,
        shape: Tuple[int, ...],
        dtype: np_dtype,
    ) -> PinnedBuffer:
        """Acquire a pinned buffer for the given array.

        Reuse an idle buffer of the label that fits, replacing any idle
        buffer that is too small. Grow the pool within the depth,
        RAM-headroom, and pinned-budget bounds, and otherwise block
        until another buffer is released.

        Parameters
        ----------
        array_name
            Identifier for the array type (for example, ``"state"`` or
            ``"observables"``).
        shape
            Required shape for the buffer.
        dtype
            Data type for the buffer elements.

        Returns
        -------
        PinnedBuffer
            Buffer ready for use, either reused or newly allocated.
        """
        with self._condition:
            while True:
                buffers = self._buffers.setdefault(array_name, [])
                in_flight = 0
                too_small = []
                for buf in buffers:
                    if buf.in_use:
                        in_flight += 1
                        continue
                    view = _staging_view(buf.array, shape, dtype)
                    if view is not None:
                        buf.array = view
                        buf.in_use = True
                        return buf
                    too_small.append(buf)
                for buf in too_small:
                    buffers.remove(buf)

                if not in_flight:
                    # First buffer per label: forced, never None.
                    new_buffer = self._allocate_buffer(
                        shape, dtype, force=True
                    )
                else:
                    # None when a bound refuses.
                    new_buffer = None
                    if (
                        in_flight < STAGING_POOL_DEPTH
                        and self._headroom_allows(shape, dtype)
                    ):
                        new_buffer = self._allocate_buffer(shape, dtype)
                if new_buffer is not None:
                    new_buffer.in_use = True
                    buffers.append(new_buffer)
                    return new_buffer

                # Wait for a buffer release, then retry.
                self._condition.wait()

    @staticmethod
    def _headroom_allows(shape: Tuple[int, ...], dtype: np_dtype) -> bool:
        """Return whether RAM headroom permits one more buffer."""
        nbytes = int(prod(shape)) * np_dtype(dtype).itemsize
        return nbytes < host_headroom_bytes()

    def release(self, buffer: PinnedBuffer) -> None:
        """Release a buffer back to the pool.

        Parameters
        ----------
        buffer
            The buffer to release.
        """
        with self._condition:
            buffer.in_use = False
            self._condition.notify_all()

    def clear(self) -> None:
        """Clear all buffers from the pool.

        Free all pooled pinned buffers on cleanup or error and wake any
        blocked acquirer so it re-evaluates against the emptied pool.
        """
        with self._condition:
            self._buffers.clear()
            self._next_id = 0
            self._condition.notify_all()

    def _allocate_buffer(
        self,
        shape: Tuple[int, ...],
        dtype: np_dtype,
        force: bool = False,
    ) -> Optional[PinnedBuffer]:
        """Allocate a new budget-accounted pinned buffer.

        Parameters
        ----------
        shape
            Shape for the buffer.
        dtype
            Data type for the buffer elements.
        force
            When ``True``, reserve memory even past the manager's
            pinned budget.

        Returns
        -------
        PinnedBuffer or None
            Newly allocated pinned buffer, or ``None`` when the budget
            refuses the reservation.
        """
        arr = self._memory_manager.allocate_pinned_array(
            shape, dtype, force=force
        )
        if arr is None:
            return None
        arr.fill(0)

        buffer_id = self._next_id
        self._next_id += 1

        return PinnedBuffer(buffer_id=buffer_id, array=arr)

"""Structured array allocation requests and responses for GPU memory.

Define lightweight containers for array allocation requirements and
outcomes, including shape, precision, memory placement, allocated
buffers, and chunking metadata.

Published Classes
-----------------
:class:`ArrayRequest`
    Specification for requesting an array allocation.

    >>> from numpy import float64
    >>> req = ArrayRequest(dtype=float64, shape=(100, 4, 1))
    >>> req.memory
    'device'

:class:`ArrayResponse`
    Result of an array allocation containing buffers and chunking
    metadata.

    >>> resp = ArrayResponse(chunks=2, chunk_length=50)
    >>> resp.chunks
    2

See Also
--------
:class:`~cubie.memory.mem_manager.MemoryManager`
    Process :class:`ArrayRequest` objects and return
    :class:`ArrayResponse` instances.
"""

from typing import Optional

import attrs
import attrs.validators as val
import numpy as np

from cubie._utils import opt_getype_validator, getype_validator
from cubie._cudasim_extensions import DeviceNDArrayBase


@attrs.define
class ArrayRequest:
    """Specification for requesting an array allocation.

    Parameters
    ----------
    dtype
        NumPy scalar constructor for the array elements. Must be
        :class:`numpy.float64`, :class:`numpy.float32`, or
        :class:`numpy.int32`.
    shape
        Tuple describing the requested array shape. Defaults to
        ``(1, 1, 1)``.
    memory
        Memory placement option, either ``"device"`` or ``"pinned"``.
        Defaults to ``"device"``.
    chunk_axis_index
        Index of the axis along which chunking may occur, or ``None``
        when the array has no run axis. Defaults to ``2``.
    unchunkable
        When ``True``, disable chunking for this allocation. Defaults
        to ``False``.
    total_runs
        Total number of runs for chunking calculations (at least 1).
        Defaults to ``1`` for arrays not chunked along the run axis.

    Attributes
    ----------
    dtype
        NumPy scalar constructor for the array elements.
    shape
        Tuple describing the requested array shape.
    memory
        Memory placement option (``"device"`` or ``"pinned"``).
    chunk_axis_index
        Axis index along which chunking may occur, or ``None``.
    unchunkable
        Whether chunking is disabled for this allocation.
    total_runs
        Total number of runs for chunking calculations (at least 1).
    """

    dtype = attrs.field(
        validator=val.in_([np.float64, np.float32, np.int32]),
    )
    shape: tuple[int, ...] = attrs.field(
        default=(1, 1, 1),
        validator=val.deep_iterable(
            val.instance_of(int), val.instance_of(tuple)
        ),
    )
    memory: str = attrs.field(
        default="device",
        validator=val.in_(["device", "pinned"]),
    )
    chunk_axis_index: Optional[int] = attrs.field(
        default=2,
        validator=opt_getype_validator(int, 0),
    )
    unchunkable: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )
    total_runs: int = attrs.field(
        default=1,
        validator=getype_validator(int, 1),
    )


@attrs.define
class ArrayResponse:
    """Result of an array allocation with buffers and chunking data.

    Parameters
    ----------
    arr
        Dictionary mapping array labels to allocated arrays.
    chunks
        Number of chunks into which the batch was divided.
    chunk_length
        Length of each chunk along the run axis, except possibly the
        last chunk.
    chunked_shapes
        Mapping from array labels to their per-chunk shapes, or an
        empty dictionary for instances with no queued requests.

    Attributes
    ----------
    arr
        Dictionary mapping array labels to allocated arrays.
    chunks
        Number of chunks into which the batch was divided.
    chunk_length
        Length of each chunk along the run axis.
    chunked_shapes
        Mapping from array labels to their per-chunk shapes.
    """

    arr: dict[str, DeviceNDArrayBase] = attrs.field(
        default=attrs.Factory(dict), validator=val.instance_of(dict)
    )
    chunks: int = attrs.field(
        default=1,
    )
    chunk_length: int = attrs.field(
        default=1,
    )
    chunked_shapes: dict[str, tuple[int, ...]] = attrs.field(
        default=attrs.Factory(dict), validator=val.instance_of(dict)
    )

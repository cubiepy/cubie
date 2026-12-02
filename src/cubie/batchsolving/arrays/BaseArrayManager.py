"""Base classes for managing host and device batch arrays.

Published Classes
-----------------
:class:`ManagedArray`
    Metadata wrapper storing one array reference alongside its shape,
    dtype, axis order, and chunk metadata.

:class:`ArrayContainer`
    Base attrs container grouping :class:`ManagedArray` slots by name.

:class:`BaseArrayManager`
    Abstract base class shared by input and output array managers.

Notes
-----
When a batch is too large to fit on the GPU at once, cubie splits it
along the run axis automatically.

See Also
--------
:class:`~cubie.batchsolving.arrays.BatchInputArrays.InputArrays`
    Concrete input array manager.
:class:`~cubie.batchsolving.arrays.BatchOutputArrays.OutputArrays`
    Concrete output array manager.
:mod:`cubie.memory`
    Memory management infrastructure used for GPU allocation.
"""

from abc import ABC, abstractmethod
from math import prod
from sys import getrefcount
from typing import Any, Callable, Dict, Iterator, List, Optional, Union
from warnings import warn
from weakref import finalize, ref as weakref_ref

from attrs import define, field
from attrs.validators import (
    deep_iterable as attrsval_deep_iterable,
    in_ as attrsval_in,
    instance_of as attrsval_instance_of,
    optional as attrsval_optional,
)
from numpy import (
    asarray as np_asarray,
    ascontiguousarray as np_ascontiguousarray,
    dtype as np_dtype,
    float32 as np_float32,
    memmap as np_memmap,
    zeros as np_zeros,
    ndarray,
)
from numpy.typing import NDArray

from cubie._utils import (
    ensure_nonzero_size,
    getype_validator,
    is_device_array,
    opt_gttype_validator,
)
from cubie._cudasim_extensions import DeviceNDArrayBase
from cubie.memory.driver_memory import is_pinned_array
from cubie.memory import default_memmgr
from cubie.memory.mem_manager import (
    ArrayRequest,
    ArrayResponse,
    MemoryManager,
    defer_instance_teardown,
)
from cubie.outputhandling.output_sizes import ArraySizingClass


def staging_blocks(
    device_array: DeviceNDArrayBase,
    host_array: NDArray,
    budget_bytes: int,
) -> Iterator[tuple[DeviceNDArrayBase, NDArray]]:
    """Yield contiguous ``(device_block, host_block)`` slice pairs.

    Cubie cuts along the leading axis over the extent shared by both
    arrays so each block fits within ``budget_bytes``, descending into
    individual rows when a single row exceeds ``budget_bytes``.

    Parameters
    ----------
    device_array
        Device array participating in the transfer.
    host_array
        Host array paired with ``device_array``.
    budget_bytes
        Maximum byte size per yielded block.

    Yields
    ------
    tuple[DeviceNDArrayBase, NDArray]
        Paired contiguous device and host slices.
    """
    itemsize = device_array.dtype.itemsize
    row_bytes = int(prod(device_array.shape[1:])) * itemsize
    length = min(device_array.shape[0], host_array.shape[0])
    if row_bytes == 0:
        return
    if row_bytes <= budget_bytes:
        rows = max(1, budget_bytes // row_bytes)
        for start in range(0, length, rows):
            stop = min(start + rows, length)
            yield device_array[start:stop], host_array[start:stop]
        return
    for index in range(length):
        yield from staging_blocks(
            device_array[index], host_array[index], budget_bytes
        )


@define(slots=False)
class ManagedArray:
    """Store an array reference alongside its shape and chunk metadata.

    Cubie uses ``ManagedArray`` slots inside :class:`ArrayContainer`
    subclasses to track each host and device array's dtype, axis order,
    memory backing, and run-axis chunking. You do not instantiate this
    class directly.

    Parameters
    ----------
    dtype
        NumPy scalar type expected for the array.
    stride_order
        Axis names in storage order (for example,
        ``("time", "variable", "run")``).
    default_shape
        Fallback shape reported when no array is attached.
    memory_type
        Backing memory label: ``"device"``, ``"pinned"``, ``"host"``,
        or ``"memmap"``.
    is_chunked
        Whether cubie may split this array along the ``"run"`` axis.
    array
        Initial backing array, or ``None`` to allocate a zero-filled
        placeholder from ``default_shape`` and ``dtype``.
    chunked_shape
        Per-chunk array shape assigned after GPU allocation, or
        ``None``.
    chunk_length
        Number of runs per chunk along the ``"run"`` axis, or ``None``.
    num_chunks
        Total number of chunks across the batch.
    num_runs
        Total number of integration runs in the batch.
    """

    dtype: type = field(
        default=np_float32, validator=attrsval_instance_of(type)
    )
    stride_order: tuple[str, ...] = field(
        factory=tuple,
        validator=attrsval_deep_iterable(
            member_validator=attrsval_instance_of(str),
            iterable_validator=attrsval_instance_of(tuple),
        ),
    )
    default_shape: tuple[Optional[int], ...] = field(
        factory=tuple,
        validator=attrsval_deep_iterable(
            member_validator=opt_gttype_validator(int, 0),
            iterable_validator=attrsval_instance_of(tuple),
        ),
    )
    memory_type: str = field(
        default="device",
        validator=attrsval_in(["device", "pinned", "host", "memmap"]),
    )
    is_chunked: bool = field(
        default=True, validator=attrsval_instance_of(bool)
    )
    _array: Optional[Union[NDArray, DeviceNDArrayBase]] = field(
        default=None,
        repr=False,
    )
    chunked_shape: Optional[tuple[int, ...]] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_deep_iterable(
                member_validator=attrsval_instance_of(int),
                iterable_validator=attrsval_instance_of(tuple),
            )
        ),
    )
    chunk_length: Optional[int] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(int)),
    )
    num_chunks: int = field(
        default=1,
        validator=getype_validator(int, 1),
    )
    num_runs: int = field(
        default=1,
        validator=getype_validator(int, 1),
    )
    _chunk_axis_index: Optional[int] = field(
        default=None,
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self):
        """Initialize the backing array and run-axis index."""
        stride_order = self.stride_order
        if self._array is None:
            shape = self.shape
            defaultshape = shape if shape else (1,) * len(stride_order)
            self._array = np_zeros(defaultshape, dtype=self.dtype)
        elif not is_device_array(self._array):
            if (
                not isinstance(self._array, ndarray)
                or self._array.dtype != np_dtype(self.dtype)
            ):
                self._array = np_asarray(self._array, dtype=self.dtype)

        if "run" in stride_order:
            self._chunk_axis_index = stride_order.index("run")

    @property
    def shape(self) -> tuple[Optional[int], ...]:
        """Return the attached array shape, or ``default_shape``."""
        if self._array is not None:
            return self._array.shape
        else:
            return self.default_shape

    @property
    def needs_chunked_transfer(self) -> bool:
        """Return whether ``shape`` differs from ``chunked_shape``."""
        if self.chunked_shape is None:
            return False
        return self.shape != self.chunked_shape

    def chunk_slice(
        self, chunk_index: int
    ) -> Union[ndarray, DeviceNDArrayBase]:
        """Return the slice of this array for ``chunk_index``.

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk to slice.

        Returns
        -------
        Union[ndarray, DeviceNDArrayBase]
            View of the array for ``chunk_index``, or the full array
            when chunking is inactive.

        Raises
        ------
        TypeError
            If ``chunk_index`` is not an integer.

        Notes
        -----
        When ``is_chunked`` is ``False``, no ``"run"`` axis is present,
        or ``chunk_length`` is ``None``, this method returns the full
        array. Otherwise it slices along the ``"run"`` axis, extending
        the final chunk to the end of that axis.
        """
        # Validate chunk_index type
        if not isinstance(chunk_index, int):
            raise TypeError(
                f"chunk_index must be int, got {type(chunk_index).__name__}"
            )

        # Fast path: no chunking
        if (
            self._chunk_axis_index is None
            or self.is_chunked is False
            or self.chunk_length is None
        ):
            return self.array

        start = chunk_index * self.chunk_length

        if chunk_index == self.num_chunks - 1:
            end = None
        else:
            end = start + self.chunk_length

        # Build slice tuple - slice on chunk axis, full slice on others
        chunk_slice_list = [slice(None)] * len(self.shape)
        chunk_slice_list[self._chunk_axis_index] = slice(start, end)

        return self.array[tuple(chunk_slice_list)]

    @property
    def array(self) -> Optional[Union[NDArray, DeviceNDArrayBase]]:
        """Return the attached array reference, or ``None``."""
        return self._array

    @array.setter
    def array(
        self, value: Optional[Union[NDArray, DeviceNDArrayBase]]
    ) -> None:
        """Attach an array reference to this slot."""

        self._array = value


@define(slots=False)
class ArrayContainer(ABC):
    """Base container grouping :class:`ManagedArray` slots by name.

    Cubie uses ``InputArrayContainer`` and ``OutputArrayContainer`` to
    hold the host and device slots for a solver. You do not instantiate
    this class directly.
    """

    _managed_map_cache: Optional[Dict[str, ManagedArray]] = field(
        default=None, init=False, eq=False, repr=False
    )

    def _managed_map(self) -> Dict[str, ManagedArray]:
        """Return a cached mapping of slot names to managed arrays."""
        if self._managed_map_cache is None:
            self._managed_map_cache = {
                name: value
                for name, value in self.__dict__.items()
                if isinstance(value, ManagedArray)
            }
        return self._managed_map_cache

    def _iter_field_items(self) -> Iterator[tuple[str, ManagedArray]]:
        return iter(self._managed_map().items())

    def iter_managed_arrays(self) -> Iterator[tuple[str, ManagedArray]]:
        """Yield ``(label, managed)`` pairs for every slot."""

        return self._iter_field_items()

    def array_names(self) -> List[str]:
        """Return the slot names held by this container."""

        return list(self._managed_map())

    def get_managed_array(self, label: str) -> ManagedArray:
        """Return the :class:`ManagedArray` slot for ``label``.

        Parameters
        ----------
        label
            Name of the slot to retrieve.

        Returns
        -------
        ManagedArray
            Metadata wrapper for ``label``.

        Raises
        ------
        AttributeError
            If no slot named ``label`` exists on this container.
        """

        managed = self._managed_map().get(label)
        if managed is None:
            raise AttributeError(
                f"Managed array with label '{label}' does not exist."
            )
        return managed

    def get_array(
        self, label: str
    ) -> Optional[Union[NDArray, DeviceNDArrayBase]]:
        """Return the array stored in slot ``label``, or ``None``.

        Parameters
        ----------
        label
            Name of the slot to read.

        Raises
        ------
        AttributeError
            If no slot named ``label`` exists on this container.
        """

        return self.get_managed_array(label).array

    def set_array(
        self, label: str, array: Optional[Union[NDArray, DeviceNDArrayBase]]
    ) -> None:
        """Store ``array`` in slot ``label``.

        Unlike :meth:`attach`, this method raises ``AttributeError``
        when ``label`` does not exist on this container.

        Parameters
        ----------
        label
            Name of the slot to update.
        array
            Array reference to store, or ``None``.

        Raises
        ------
        AttributeError
            If no slot named ``label`` exists on this container.
        """
        self.get_managed_array(label).array = array

    def set_memory_type(self, memory_type: str) -> None:
        """Set ``memory_type`` on every slot in this container.

        Parameters
        ----------
        memory_type
            Backing memory label (``"device"``, ``"pinned"``,
            ``"host"``, or ``"memmap"``).
        """

        for _, managed in self.iter_managed_arrays():
            managed.memory_type = memory_type

    @property
    def memory_type(self) -> str:
        """Return the memory type of the first managed slot."""

        for _, managed in self.iter_managed_arrays():
            return managed.memory_type
        return "No arrays managed"

    def delete_all(self) -> None:
        """Clear every array reference in this container to ``None``."""

        for _, managed in self.iter_managed_arrays():
            managed.array = None

    def attach(self, label: str, array: NDArray) -> None:
        """Store ``array`` in slot ``label``, warning if unknown.

        Unlike :meth:`set_array`, this method emits a ``UserWarning``
        and ignores the call when ``label`` does not exist on this
        container.

        Parameters
        ----------
        label
            Name of the slot to update.
        array
            Array reference to store.

        Warns
        -----
        UserWarning
            If no slot named ``label`` exists on this container.
        """

        try:
            self.set_array(label, array)
        except AttributeError:
            warn(
                f"Array with label '{label}' does not exist, ignoring.",
                UserWarning,
            )


@define
class BaseArrayManager(ABC):
    """Abstract base class for solver host and device array managers.

    You do not construct ``BaseArrayManager`` directly. Cubie creates
    :class:`~cubie.batchsolving.arrays.BatchInputArrays.InputArrays` and
    :class:`~cubie.batchsolving.arrays.BatchOutputArrays.OutputArrays`
    instances for each solver to manage input attachment, GPU memory
    allocation, run-axis chunking, and host output lifetime.

    Parameters
    ----------
    precision
        Floating-point dtype used for floating-point arrays.
    sizes
        Expected shapes for arrays managed by this instance, or
        ``None``.
    device
        Container holding device-side array slots.
    host
        Container holding host-side array slots.
    chunks
        Number of chunks along the run axis.
    stream_group
        Stream group name used for CUDA allocation and transfers.
    memory_proportion
        Fraction of available GPU memory reserved for this manager, or
        ``None`` to use the memory manager's default.
    memory_manager
        Memory manager used to allocate GPU buffers and streams.
    memory_owner
        Owner object grouping memory registrations for eviction, or
        ``None`` to register under this manager.
    num_runs
        Total number of integration runs in the batch.

    Notes
    -----
    Subclasses implement :meth:`update`, :meth:`initialise`, and
    :meth:`finalise` to define per-solve and per-chunk behaviour.
    """

    _precision: type = field(
        default=np_float32, validator=attrsval_instance_of(type)
    )
    _sizes: Optional[ArraySizingClass] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ArraySizingClass)),
    )
    device: ArrayContainer = field(
        factory=ArrayContainer, validator=attrsval_instance_of(ArrayContainer)
    )
    host: ArrayContainer = field(
        factory=ArrayContainer, validator=attrsval_instance_of(ArrayContainer)
    )
    _chunks: int = field(default=0, validator=attrsval_instance_of(int))
    _stream_group: str = field(
        default="default", validator=attrsval_instance_of(str)
    )
    _memory_proportion: Optional[float] = field(
        default=None, validator=attrsval_optional(attrsval_instance_of(float))
    )
    _needs_reallocation: list[str] = field(factory=list, init=False)
    # Labels sent in the most recent allocation request; a response
    # missing one of these is a genuine allocation mismatch.
    _requested_labels: set[str] = field(factory=set, init=False)
    _needs_overwrite: list[str] = field(factory=list, init=False)
    _memory_manager: MemoryManager = field(default=default_memmgr)
    # Owner whose registration carries spill settings and whose
    # registrations are evicted as one unit; the kernel for solver
    # array managers, this instance itself when unset.
    _memory_owner: Optional[object] = field(default=None, eq=False)
    num_runs: int = field(default=1, validator=getype_validator(int, 1))
    # Signature of the solver state that determines array sizes; when
    # unchanged, update_from_solver skips rebuilding the size objects.
    _size_sig: object = field(default=None, init=False)
    # Host buffers loaned to a result object: (weakref to the owner,
    # label -> array, label -> memory type). Once the owner and all
    # caller views of a buffer are collected, cubie returns the buffer
    # to its slot. Otherwise the next transfer allocates fresh backing.
    _loan: Optional[tuple] = field(
        default=None, init=False, eq=False, repr=False
    )
    # weakref.finalize handle that deregisters this manager and frees its
    # buffers when the manager is collected (or when close() runs it early).
    _finalizer: object = field(default=None, init=False, eq=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """Register with the memory manager and clear device slots."""
        self.register_with_memory_manager()
        self._invalidate_hook()

    @property
    def is_chunked(self) -> bool:
        """Return ``True`` when cubie splits the batch into chunks."""
        return self._chunks > 1

    def set_array_runs(self, num_runs: int) -> None:
        """Set ``num_runs`` on this manager and every managed slot.

        Parameters
        ----------
        num_runs
            Total number of integration runs in the batch (at least 1).
        """
        # Update the num_runs attribute
        self.num_runs = num_runs
        for _, array in self._iter_managed_arrays:
            array.num_runs = num_runs

    @property
    def _iter_managed_arrays(self) -> Iterator[tuple[str, ManagedArray]]:
        """Yield ``(label, managed)`` pairs for device then host slots.

        Yields
        ------
        tuple[str, ManagedArray]
            Slot name and metadata wrapper.
        """
        for label, managed in self.device.iter_managed_arrays():
            yield label, managed
        for label, managed in self.host.iter_managed_arrays():
            yield label, managed

    @abstractmethod
    def update(self, *args: object, **kwargs: object) -> None:
        """Refresh array state for a solve and queue GPU allocation.

        Parameters
        ----------
        *args
            Positional arguments defined by subclasses.
        **kwargs
            Keyword arguments defined by subclasses.
        """

    def _on_allocation_complete(self, response: ArrayResponse) -> None:
        """Attach allocated device arrays and record chunk metadata.

        Parameters
        ----------
        response
            Allocation response from the memory manager.

        Warns
        -----
        UserWarning
            If a label sent in the latest allocation request is missing
            from a non-empty response.
        """
        chunked_shapes = response.chunked_shapes
        arrays = response.arr
        if not arrays:
            return

        # Extract chunk parameters from response
        chunks = response.chunks
        chunk_length = response.chunk_length

        for array_label in self._needs_reallocation:
            if array_label not in arrays:
                # Only a label that was actually requested and not
                # answered signals a mismatch; labels waiting on host
                # data are simply not requested yet.
                if array_label in self._requested_labels:
                    warn(
                        f"Device array {array_label} not found in "
                        f"allocation response. See "
                        f"BaseArrayManager._on_allocation_complete "
                        f"docstring for more info.",
                        UserWarning,
                    )
                continue
            self.device.attach(array_label, arrays[array_label])
            # Store chunked_shape and chunk parameters in ManagedArray
            if array_label in response.chunked_shapes:
                for container in (self.device, self.host):
                    array = container.get_managed_array(array_label)
                    array.chunked_shape = chunked_shapes[array_label]
                    array.chunk_length = chunk_length
                    array.num_chunks = chunks

        self._chunks = response.chunks
        self._needs_reallocation = [
            label
            for label in self._needs_reallocation
            if label not in arrays
        ]
        self._requested_labels -= set(arrays)
        self._after_allocation()

    def _after_allocation(self) -> None:
        """Run subclass setup once the chunk partition is known."""

    def _request_shape(self, label: str) -> Optional[tuple]:
        """Return the shape to request for ``label``, or ``None``."""
        host_array = self.host.get_managed_array(label).array
        if host_array is None:
            return None
        return ensure_nonzero_size(tuple(host_array.shape))

    def register_with_memory_manager(self) -> None:
        """Register this manager and its teardown hooks."""
        self._memory_manager.register(
            self,
            proportion=self._memory_proportion,
            invalidate_cache_hook=self._invalidate_hook,
            allocation_ready_hook=self._on_allocation_complete,
            stream_group=self._stream_group,
            owner=self._memory_owner,
        )
        settings = self._memory_manager.get_registration(self)
        self._finalizer = finalize(
            self,
            defer_instance_teardown,
            self._memory_manager,
            id(self),
            settings,
            tuple(self._teardown_cleanups()),
        )

    def _teardown_cleanups(self) -> List[Callable[[], None]]:
        """Return cleanup callables that do not capture ``self``."""
        return [self.device.delete_all]

    def close(self) -> None:
        """Drain pending work and release this manager's resources."""
        settings = self._memory_manager.registry.get(id(self))
        if settings is None:
            return
        for cleanup in self._teardown_cleanups():
            cleanup()
        self._memory_manager.release_instance(id(self), settings)
        BaseArrayManager.reset(self)
        if self._finalizer is not None:
            self._finalizer.detach()

    def request_allocation(
        self,
        request: dict[str, ArrayRequest],
    ) -> None:
        """Queue device allocation requests with the memory manager.

        Parameters
        ----------
        request
            Mapping from slot labels to ``ArrayRequest`` objects.

        Notes
        -----
        Cubie queues each request under this manager's stream group so
        the memory manager can size and chunk all arrays in that group
        together.
        """
        self._memory_manager.queue_request(self, request)

    def _invalidate_hook(self) -> None:
        """Clear device array references and queue full reallocation."""
        self._needs_reallocation.clear()
        self._needs_overwrite.clear()
        self.device.delete_all()
        self._needs_reallocation.extend(self.device.array_names())
        # Force the next update_from_solver to rebuild sizes, in case an
        # invalidating config change altered a size the signature misses.
        self._size_sig = None

    def update_sizes(self, sizes: ArraySizingClass) -> None:
        """Replace the configured sizes object for this manager.

        Parameters
        ----------
        sizes
            Array sizing object with updated dimensions.

        Raises
        ------
        TypeError
            If ``sizes`` is not an instance of the current sizes type.
        """
        if not isinstance(sizes, type(self._sizes)):
            raise TypeError(
                "Expected the new sizes object to be the "
                "same type as the previous one "
                f"({type(self._sizes)}), got {type(sizes)}"
            )
        self._sizes = sizes

    def check_type(self, arrays: Dict[str, NDArray]) -> Dict[str, bool]:
        """Check whether each array matches its slot's expected dtype.

        Parameters
        ----------
        arrays
            Mapping from slot names to arrays (or ``None``).

        Returns
        -------
        Dict[str, bool]
            Mapping indicating whether each array is ``None`` or
            matches its slot's dtype.

        Raises
        ------
        AttributeError
            If a key in ``arrays`` is not a slot on the host container.
        """
        matches = {}
        for array_name, array in arrays.items():
            host_dtype = self.host.get_managed_array(array_name).dtype
            if array is not None and array.dtype != host_dtype:
                matches[array_name] = False
            else:
                matches[array_name] = True
        return matches

    def check_sizes(
        self, new_arrays: Dict[str, NDArray], location: str = "host"
    ) -> Dict[str, bool]:
        """Check whether each array matches its configured shape.

        Parameters
        ----------
        new_arrays
            Mapping from slot names to arrays.
        location
            ``"host"`` or ``"device"`` selecting which container's slot
            names to validate against.

        Returns
        -------
        Dict[str, bool]
            Mapping indicating whether each array exists on the target
            container and matches its expected shape. Cubie accepts any
            length for ``None`` dimensions and accepts zero-size arrays
            when their rank matches.

        Raises
        ------
        AttributeError
            If ``location`` is not ``"host"`` or ``"device"``.
        """
        try:
            container = getattr(self, location)
        except AttributeError:
            raise AttributeError(
                f"Invalid location: {location} - must be 'host' or 'device'"
            )
        expected_sizes = self._sizes
        matches = {}

        for array_name, array in new_arrays.items():
            if array_name not in container.array_names():
                matches[array_name] = False
                continue

            array_shape = array.shape
            expected_size_tuple = getattr(expected_sizes, array_name)
            expected_shape = list(expected_size_tuple)

            if len(array_shape) != len(expected_shape):
                matches[array_name] = False
            elif array.size == 0:
                # Zero-size data fits the unit slot sizing floors it to.
                matches[array_name] = True
            else:
                shape_matches = True
                for actual_dim, expected_dim in zip(
                    array_shape, expected_shape
                ):
                    if expected_dim is not None and actual_dim != expected_dim:
                        shape_matches = False
                        break
                matches[array_name] = shape_matches
        return matches

    @abstractmethod
    def finalise(self, chunk_index: int) -> None:
        """Run post-chunk work after ``chunk_index`` finishes on device.

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk that finished on the device.
        """

    @abstractmethod
    def initialise(self, chunk_index: int) -> None:
        """Run pre-chunk work before ``chunk_index`` launches on device.

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk about to run on the device.
        """

    def check_incoming_arrays(
        self, arrays: Dict[str, NDArray], location: str = "host"
    ) -> Dict[str, bool]:
        """Check shape and dtype for each array in ``arrays``.

        Parameters
        ----------
        arrays
            Mapping from slot names to arrays.
        location
            ``"host"`` or ``"device"`` selecting the target container.

        Returns
        -------
        Dict[str, bool]
            Mapping indicating whether each array matches both its
            expected shape and expected dtype.
        """
        dims_ok = self.check_sizes(arrays, location=location)
        types_ok = self.check_type(arrays)
        all_ok = {}
        for array_name in arrays:
            all_ok[array_name] = dims_ok[array_name] and types_ok[array_name]
        return all_ok

    def _update_host_array(
        self,
        new_array: NDArray,
        current_array: Optional[NDArray],
        label: str,
    ) -> None:
        """Attach one host array and record allocation or upload needs.

        Parameters
        ----------
        new_array
            Replacement host array for the slot.
        current_array
            Previously stored host array, or ``None``.
        label
            Slot name to update.

        Raises
        ------
        ValueError
            If ``new_array`` is ``None``.

        Notes
        -----
        When ``new_array`` matches the slot dtype, cubie attaches it
        directly without copying and records its backing type. When its
        dtype differs, cubie casts it once into a new array. Because
        cubie reads attached input arrays when you run a solve, if you
        modify a submitted array between solves, cubie uses the updated
        values on the next solve.
        """
        if new_array is None:
            raise ValueError("New array is None")
        managed = self.host.get_managed_array(label)

        if new_array.dtype != managed.dtype:
            # The only copy in the update path: device transfers need
            # the slot dtype, so a mismatched array is cast once.
            new_array = np_ascontiguousarray(
                new_array.astype(managed.dtype)
            )

        if current_array is new_array:
            if label not in self._needs_overwrite:
                self._needs_overwrite.append(label)
            return None

        if current_array is None:
            self._needs_reallocation.append(label)
            self._needs_overwrite.append(label)
        else:
            same_size = (
                current_array.shape == new_array.shape
                and new_array.dtype == managed.dtype
            )
            if not same_size and label not in self._needs_reallocation:
                self._needs_reallocation.append(label)
            if label not in self._needs_overwrite:
                self._needs_overwrite.append(label)

        self._memory_manager.release_host_array(current_array)
        self.host.attach(label, new_array)
        managed.memory_type = self._host_memory_type(new_array)
        return None

    def loan_host_arrays(self, owner: object) -> None:
        """Hand every host buffer to ``owner`` and clear the host slots.

        Cubie tracks ``owner`` (typically a
        :class:`~cubie.batchsolving.solveresult.SolveResult`) with a
        weak reference so its arrays stay intact while you keep
        ``owner`` or any view of those arrays. Once ``owner`` has been
        garbage collected, cubie reclaims unreferenced buffers on the
        next solve and allocates fresh backing for any buffer you still
        hold.

        Parameters
        ----------
        owner
            Object taking ownership of the current host arrays.
        """
        self.reclaim_or_release_loan()
        arrays = {}
        types = {}
        for label, managed in self.host.iter_managed_arrays():
            arrays[label] = managed.array
            types[label] = managed.memory_type
            managed.array = None
        self._loan = (weakref_ref(owner), arrays, types)

    def reclaim_or_release_loan(self) -> None:
        """Reclaim loaned host buffers that have no live references.

        When the loan owner is still alive, cubie drops the loan record
        so the owner keeps its arrays exclusively, and cubie allocates
        fresh host buffers on the next transfer. Once the owner has
        been garbage collected, cubie returns each unreferenced buffer
        to its host slot for reuse and leaves any buffer you still
        reference with your array or view.
        """
        if self._loan is None:
            return
        owner_ref, arrays, types = self._loan
        self._loan = None
        if owner_ref() is not None:
            return
        probe = object()
        sole_refcount = getrefcount(probe)
        for label in list(arrays):
            array = arrays.pop(label)
            if array is None or getrefcount(array) > sole_refcount:
                continue
            cleanup = getattr(array, "_cubie_spill_cleanup", None)
            if cleanup is not None and not cleanup.alive:
                continue
            managed = self.host.get_managed_array(label)
            managed.array = array
            managed.memory_type = types[label]

    @staticmethod
    def _host_memory_type(array: NDArray) -> str:
        """Classify host array backing as pinned, memmap, or host."""
        if isinstance(array, np_memmap):
            return "memmap"
        if is_pinned_array(array) and array.flags["C_CONTIGUOUS"]:
            return "pinned"
        return "host"

    @staticmethod
    def _requires_staging(array: NDArray, memory_type: str) -> bool:
        """Return whether ``memory_type`` requires staging buffers."""
        return memory_type != "pinned"

    def update_host_arrays(self, new_arrays: Dict[str, NDArray]) -> None:
        """Validate shapes, attach host arrays, and record updates.

        Parameters
        ----------
        new_arrays
            Mapping from slot names to host arrays.

        Raises
        ------
        ValueError
            If any array in ``new_arrays`` does not match its expected
            shape.

        Warns
        -----
        UserWarning
            If ``new_arrays`` contains slot names that do not exist on
            the host container.
        """
        host_names = set(self.host.array_names())
        badnames = [
            array_name
            for array_name in new_arrays
            if array_name not in host_names
        ]
        new_arrays = {k: v for k, v in new_arrays.items() if k in host_names}

        if any(badnames):
            warn(
                f"Host arrays {badnames} do not exist, ignoring update.",
                UserWarning,
            )
        mismatched = [
            f"{name}: got {tuple(new_arrays[name].shape)}, expected "
            f"{tuple(getattr(self._sizes, name))}"
            for name, matches in self.check_sizes(new_arrays).items()
            if not matches
        ]
        if mismatched:
            raise ValueError(
                "Provided arrays do not match the expected system sizes: "
                + "; ".join(mismatched)
            )
        for array_name in new_arrays:
            current_array = self.host.get_array(array_name)
            self._update_host_array(
                new_arrays[array_name], current_array, array_name
            )

    def allocate(self) -> None:
        """Queue GPU allocation requests for slots marked for update.

        Notes
        -----
        Cubie builds an ``ArrayRequest`` for every slot queued for
        reallocation, drops each slot's previous device reference, and
        submits the requests to the memory manager.
        """
        requests = {}
        for array_label in list(set(self._needs_reallocation)):
            shape = self._request_shape(array_label)
            if shape is None:
                # Pending data; requested once it arrives.
                continue
            host_array_object = self.host.get_managed_array(array_label)
            device_array_object = self.device.get_managed_array(array_label)
            total_runs = self.num_runs
            request = ArrayRequest(
                shape=shape,
                dtype=device_array_object.dtype,
                memory=device_array_object.memory_type,
                chunk_axis_index=host_array_object._chunk_axis_index,
                unchunkable=not host_array_object.is_chunked,
                total_runs=total_runs,
            )
            requests[array_label] = request
            # Drop the buffer this request replaces.
            device_array_object.array = None
        self._requested_labels = set(requests)
        if requests:
            self.request_allocation(requests)

    def reset(self) -> None:
        """Release host arrays and clear cached device allocations."""
        if self._loan is not None:
            owner_ref, arrays, _ = self._loan
            self._loan = None
            if owner_ref() is None:
                probe = object()
                sole_refcount = getrefcount(probe)
                # Release only buffers that have no surviving view.
                for label in list(arrays):
                    array = arrays.pop(label)
                    if (
                        array is not None
                        and getrefcount(array) <= sole_refcount
                    ):
                        self._memory_manager.release_host_array(array)
        for _, managed in self.host.iter_managed_arrays():
            if managed.array is not None:
                self._memory_manager.release_host_array(managed.array)
        self.host.delete_all()
        self._invalidate_hook()

    def to_device(
        self,
        from_arrays: List[object],
        to_arrays: List[object],
        stream: Optional[Any] = None,
    ) -> None:
        """Copy host arrays to device arrays through the memory manager.

        Parameters
        ----------
        from_arrays
            Source host arrays.
        to_arrays
            Destination device arrays.
        stream
            CUDA stream for the copy, or ``None`` to use this manager's
            stream.
        """
        self._memory_manager.to_device(
            self, from_arrays, to_arrays, stream=stream
        )

    def from_device(
        self,
        from_arrays: List[object],
        to_arrays: List[object],
        stream: Optional[Any] = None,
    ) -> None:
        """Copy device arrays to host arrays through the memory manager.

        Parameters
        ----------
        from_arrays
            Source device arrays.
        to_arrays
            Destination host arrays.
        stream
            CUDA stream for the copy, or ``None`` to use this manager's
            stream.
        """
        self._memory_manager.from_device(
            self, from_arrays, to_arrays, stream=stream
        )

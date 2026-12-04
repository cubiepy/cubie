"""Host and device input array containers and manager for batch solves.

Published Classes
-----------------
:class:`InputArrayContainer`
    Container grouping ``initial_values``, ``parameters``, and
    ``driver_coefficients`` slots.

:class:`InputArrays`
    Concrete :class:`BaseArrayManager` subclass that holds input arrays
    for a solver and transfers them to the GPU.

See Also
--------
:class:`~cubie.batchsolving.arrays.BaseArrayManager.BaseArrayManager`
    Abstract base providing allocation and transfer infrastructure.
:class:`~cubie.batchsolving.arrays.BatchOutputArrays.OutputArrays`
    Counterpart managing output arrays.
:class:`~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel`
    Solver kernel that owns input array managers.
"""

from attrs import Factory as attrsFactory, define, field
from attrs.validators import (
    instance_of as attrsval_instance_of,
    optional as attrsval_optional,
)
from numpy import (
    dtype as np_dtype,
    float32 as np_float32,
    floating as np_floating,
    issubdtype as np_issubdtype,
)

from numpy.typing import NDArray
from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from cubie.batchsolving.BatchSolverKernel import BatchSolverKernel

from cubie._utils import ensure_nonzero_size, is_device_array
from cubie._cudasim_extensions import cuda
from cubie.memory.chunk_buffer_pool import ChunkBufferPool
from cubie.memory.mem_manager import HOST_STAGING_BYTES
from cubie.batchsolving.writeback_watcher import WritebackWatcher
from cubie.outputhandling.output_sizes import BatchInputSizes
from cubie.batchsolving.arrays.BaseArrayManager import (
    ArrayContainer,
    BaseArrayManager,
    ManagedArray,
    staging_blocks,
)
from cubie.batchsolving import ArrayTypes


@define(slots=False)
class InputArrayContainer(ArrayContainer):
    """Group host or device input array slots for a solver.

    Cubie creates one host container and one device container inside
    each :class:`InputArrays` manager. You do not instantiate this
    container directly.

    Parameters
    ----------
    initial_values
        Slot holding the initial-value array and its metadata.
    parameters
        Slot holding the parameter array and its metadata.
    driver_coefficients
        Slot holding the driver-coefficient array and its metadata.
    """

    initial_values: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("variable", "run"),
            default_shape=(1, 1),
        )
    )
    parameters: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("variable", "run"),
            default_shape=(1, 1),
        )
    )
    driver_coefficients: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            default_shape=(1, 1, 1),
            is_chunked=False,
        )
    )

    @classmethod
    def host_factory(
        cls, memory_type: str = "pinned"
    ) -> "InputArrayContainer":
        """Create a container configured for host memory.

        Parameters
        ----------
        memory_type
            Backing memory label applied to each slot (``"pinned"``,
            ``"host"``, or ``"memmap"``); the default is ``"pinned"``.

        Returns
        -------
        InputArrayContainer
            Host-side container instance.
        """
        container = cls()
        container.set_memory_type(memory_type)
        return container

    @classmethod
    def device_factory(cls) -> "InputArrayContainer":
        """Create a container configured for device memory.

        Returns
        -------
        InputArrayContainer
            Device-side container instance.
        """
        container = cls()
        container.set_memory_type("device")
        return container


@define
class InputArrays(BaseArrayManager):
    """Hold host and device input arrays for a batch solver.

    You do not construct ``InputArrays`` directly; cubie creates one
    for each solver via :meth:`from_solver` to hold your initial
    values, parameters, and driver coefficients.

    When you pass a C-contiguous NumPy array in the solver's expected
    shape and precision, cubie reads from it directly without making a
    copy. If the dtype, memory layout, or shape does not match, cubie
    copies or casts the array before solving. Because cubie reads from
    your attached input arrays when you run a solve, if you modify an
    array you already passed, cubie uses the updated values on the next
    solve.

    When you pass a CUDA device array whose shape and dtype match the
    solver's expectations, cubie runs on it directly on the GPU without
    copying from the host. You can use device inputs only when your
    batch fits on the GPU in a single chunk.

    Parameters
    ----------
    sizes
        Expected shapes for the input arrays, or ``None``.
    host
        Container holding host-side input array slots.
    precision
        Floating-point dtype used for input arrays.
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
    """

    _sizes: Optional[BatchInputSizes] = field(
        factory=BatchInputSizes,
        validator=attrsval_optional(attrsval_instance_of(BatchInputSizes)),
    )
    host: InputArrayContainer = field(
        factory=InputArrayContainer.host_factory,
        validator=attrsval_instance_of(InputArrayContainer),
        init=True,
    )
    device: InputArrayContainer = field(
        factory=InputArrayContainer.device_factory,
        validator=attrsval_instance_of(InputArrayContainer),
        init=False,
    )
    # The pool charges its pinned buffers to this manager's budget.
    _buffer_pool: ChunkBufferPool = field(
        default=attrsFactory(
            lambda self: ChunkBufferPool(
                memory_manager=self._memory_manager
            ),
            takes_self=True,
        ),
        init=False,
    )
    _transfer_watcher: WritebackWatcher = field(
        factory=WritebackWatcher, init=False
    )
    _device_inputs: Dict[str, object] = field(factory=dict, init=False)

    def __attrs_post_init__(self) -> None:
        """Register this manager and initialize memory type labels."""
        super().__attrs_post_init__()
        self.host.set_memory_type("pinned")
        self.device.set_memory_type("device")

    def update(
        self,
        solver_instance: "BatchSolverKernel",
        initial_values: NDArray,
        parameters: NDArray,
        driver_coefficients: Optional[NDArray],
    ) -> None:
        """Attach input arrays for a solve and queue GPU allocation.

        Parameters
        ----------
        solver_instance
            Solver kernel providing sizes, precision, and run count.
        initial_values
            Initial state values for each integration run (host or
            device array).
        parameters
            Parameter values for each integration run (host or device
            array).
        driver_coefficients
            Driver coefficient table, or ``None`` to keep the attached
            table unchanged.

        Raises
        ------
        ValueError
            If any host or device input array does not match the
            solver's expected shape.
        TypeError
            If a device input array does not match the solver's
            precision.

        Notes
        -----
        When you pass a host array whose dtype matches the solver's
        precision, cubie attaches it directly without copying. When you
        pass a host array with a different dtype, cubie casts it once
        into a new array.

        When you pass a CUDA device array, cubie attaches it directly
        as the kernel input without allocating a managed device buffer
        or copying from the host. If you pass a slot's own managed
        device buffer back, cubie leaves it in place without
        re-uploading it.
        """
        self.update_from_solver(solver_instance)
        if self._fast_path_update(
            initial_values, parameters, driver_coefficients
        ):
            return
        updates_dict = {
            "initial_values": initial_values,
            "parameters": parameters,
        }
        if driver_coefficients is not None:
            updates_dict["driver_coefficients"] = driver_coefficients
        device_updates = {}
        host_updates = {}
        for name, arr in updates_dict.items():
            if not is_device_array(arr):
                host_updates[name] = arr
            elif (
                name not in self._device_inputs
                and arr is self.device.get_managed_array(name).array
            ):
                # The slot's own buffer: nothing to upload.
                continue
            else:
                device_updates[name] = arr
        for name in list(self._device_inputs):
            if name in host_updates:
                # Back to host input: reallocate the device buffer.
                del self._device_inputs[name]
                if name not in self._needs_reallocation:
                    self._needs_reallocation.append(name)
        if host_updates:
            self.update_host_arrays(host_updates)
        if device_updates:
            self._attach_device_inputs(device_updates)
        self.allocate()  # Will queue request if in a stream group

    def _attach_device_inputs(
        self, device_arrays: Dict[str, object]
    ) -> None:
        """Attach caller-supplied device arrays as kernel inputs.

        Parameters
        ----------
        device_arrays
            Mapping of array names to device arrays.

        Raises
        ------
        ValueError
            If a device array's shape differs from the expected size.
        TypeError
            If a device array's dtype differs from the slot dtype.
        """
        for name, arr in device_arrays.items():
            slot = self.device.get_managed_array(name)
            expected = tuple(getattr(self._sizes, name))
            shape = tuple(arr.shape)
            if ensure_nonzero_size(shape) != expected:
                raise ValueError(
                    f"Device input '{name}' has shape {shape}; "
                    f"expected {expected}."
                )
            if np_dtype(arr.dtype) != np_dtype(slot.dtype):
                raise TypeError(
                    f"Device input '{name}' has dtype {arr.dtype}; "
                    f"expected {np_dtype(slot.dtype).name}. Cast it "
                    f"on the device before solving."
                )
            self.device.attach(name, arr)
            self._device_inputs[name] = arr
            if name in self._needs_reallocation:
                self._needs_reallocation.remove(name)
            if name in self._needs_overwrite:
                self._needs_overwrite.remove(name)

    def _fast_path_update(
        self,
        initial_values: NDArray,
        parameters: NDArray,
        driver_coefficients: Optional[NDArray],
    ) -> bool:
        """Queue overwrites when the attached inputs are re-supplied."""

        # Device inputs always take the full update path.
        if self._device_inputs:
            return False
        # Bail unless the caller re-supplied the attached arrays.
        if not self._matches_slot("initial_values", initial_values):
            return False
        if not self._matches_slot("parameters", parameters):
            return False
        overwrite = ["initial_values", "parameters"]
        if driver_coefficients is not None:
            if not self._matches_slot(
                "driver_coefficients", driver_coefficients
            ):
                return False
            overwrite.append("driver_coefficients")
        # Same buffers as last solve: only queue the value uploads.
        for name in overwrite:
            if name not in self._needs_overwrite:
                self._needs_overwrite.append(name)
        # Rebuild device buffers dropped by an invalidation.
        if self._needs_reallocation:
            self.allocate()
        return True

    def _matches_slot(self, name: str, array: NDArray) -> bool:
        """Return whether ``array`` matches the attached slot."""
        slot = self.host.get_managed_array(name)
        return array is slot.array and array.dtype == slot.dtype

    @property
    def has_device_inputs(self) -> bool:
        """Return ``True`` if any input is a caller device array."""
        return bool(self._device_inputs)

    @property
    def initial_values(self) -> ArrayTypes:
        """Return the initial-value array used in the last run.

        When you pass initial values as a CUDA device array, cubie
        returns that device array; otherwise cubie returns the host
        array.
        """
        return self._device_inputs.get(
            "initial_values", self.host.initial_values.array
        )

    @property
    def parameters(self) -> ArrayTypes:
        """Return the parameter array used in the last run.

        When you pass parameters as a CUDA device array, cubie returns
        that device array; otherwise cubie returns the host array.
        """
        return self._device_inputs.get(
            "parameters", self.host.parameters.array
        )

    @property
    def driver_coefficients(self) -> ArrayTypes:
        """Return the driver-coefficients array used in the last run.

        When you pass driver coefficients as a CUDA device array, cubie
        returns that device array. Otherwise cubie returns the host
        array.
        """
        return self._device_inputs.get(
            "driver_coefficients", self.host.driver_coefficients.array
        )

    @property
    def device_initial_values(self) -> ArrayTypes:
        """Return the device initial-values array, or ``None``."""
        return self.device.initial_values.array

    @property
    def device_parameters(self) -> ArrayTypes:
        """Return the device parameters array, or ``None``."""
        return self.device.parameters.array

    @property
    def device_driver_coefficients(self) -> ArrayTypes:
        """Return the device driver-coefficients array, or ``None``."""

        return self.device.driver_coefficients.array

    @classmethod
    def from_solver(
        cls, solver_instance: "BatchSolverKernel"
    ) -> "InputArrays":
        """Create an ``InputArrays`` manager configured from a solver.

        Cubie reads the expected shapes for initial values, parameters,
        and driver coefficients from ``solver_instance`` without
        allocating GPU buffers.

        Parameters
        ----------
        solver_instance
            Solver kernel providing system sizes, precision, and memory
            settings.

        Returns
        -------
        InputArrays
            New input array manager configured for ``solver_instance``.
        """
        sizes = BatchInputSizes.from_solver(solver_instance)
        return cls(
            sizes=sizes,
            precision=solver_instance.precision,
            memory_manager=solver_instance.memory_manager,
            stream_group=solver_instance.stream_group,
            memory_owner=solver_instance,
        )

    def update_from_solver(self, solver_instance: "BatchSolverKernel") -> None:
        """Refresh expected shapes, precision, and run count.

        Parameters
        ----------
        solver_instance
            Solver kernel providing updated configuration.
        """
        # Input sizes are system sizes scaled by num_runs; skip the rebuild
        # (attrs construction) when those determinants are unchanged.
        sysz = solver_instance.system_sizes
        sig = (
            solver_instance.num_runs,
            solver_instance.precision,
            sysz.states,
            sysz.swept_parameters,
            sysz.drivers,
            solver_instance.coefficients_shape,
        )
        if sig == self._size_sig:
            return
        self._sizes = BatchInputSizes.from_solver(solver_instance).nonzero
        self._precision = solver_instance.precision
        self.set_array_runs(solver_instance.num_runs)

        for name, arr_obj in self._iter_managed_arrays:
            if np_issubdtype(np_dtype(arr_obj.dtype), np_floating):
                arr_obj.dtype = self._precision
        self._size_sig = sig

    def finalise(self, chunk_index: int, stream=None) -> None:
        """Complete post-chunk input handling (no-op for inputs).

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk that finished on the device.
        stream
            CUDA stream associated with the chunk, or ``None``.
        """

    def initialise(self, chunk_index: int, stream=None) -> None:
        """Copy queued host input arrays for a chunk to the GPU.

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk about to run on the device.
        stream
            CUDA stream for the transfers, or ``None`` to use this
            manager's stream.

        Notes
        -----
        Cubie skips empty host arrays. When cubie splits a batch into
        chunks, cubie copies only the slice for ``chunk_index`` along
        the run axis.
        """
        if stream is None:
            stream = self._memory_manager.get_stream(self)
        from_ = []
        to_ = []

        if self._chunks <= 1:
            arrays_to_copy = [array for array in self._needs_overwrite]
            self._needs_overwrite = []
        else:
            # Device-input passthrough cannot reach here: an attached
            # slot queues no allocation, so this manager's chunk count
            # stays 1. BatchSolverKernel guards chunked runs against
            # device inputs before the chunk loop starts.
            arrays_to_copy = list(self.device.array_names())

        for array_name in arrays_to_copy:
            device_obj = self.device.get_managed_array(array_name)
            host_obj = self.host.get_managed_array(array_name)
            if host_obj.array.size == 0:
                continue
            host_slice = (
                host_obj.chunk_slice(chunk_index)
                if host_obj.needs_chunked_transfer
                else host_obj.array
            )
            needs_staging = host_obj.needs_chunked_transfer or (
                self._requires_staging(host_slice, host_obj.memory_type)
            )
            if needs_staging:
                self._stage_array(
                    array_name,
                    host_slice,
                    device_obj.array,
                    stream,
                )
            else:
                from_.append(host_slice)
                to_.append(device_obj.array)

        if from_:
            self.to_device(from_, to_, stream=stream)

    def _stage_array(
        self, array_name, host_array, device_array, stream
    ) -> None:
        """Stage one non-pinned input through pooled pinned buffers.

        Because a chunk slice or memmap view can have fewer runs than
        the device array on the final chunk, cubie copies each block
        from ``staging_blocks`` with shape-aware indexing rather than
        flattening. Cubie submits each block and its CUDA event to the
        transfer watcher, which releases the buffer back to the pool
        once the copy finishes.
        """
        dtype = host_array.dtype
        for device_block, host_block in staging_blocks(
            device_array, host_array, HOST_STAGING_BYTES
        ):
            buffer = self._buffer_pool.acquire(
                array_name, device_block.shape, dtype
            )
            # Ours to release until the watcher takes it.
            try:
                trim = tuple(
                    slice(0, extent) for extent in host_block.shape
                )
                buffer.array[trim] = host_block
                self.to_device(
                    [buffer.array], [device_block], stream=stream
                )
                event = cuda.event()
                event.record(stream)
                self._transfer_watcher.submit_release(
                    event,
                    buffer,
                    self._buffer_pool,
                    array_name,
                )
            except BaseException:
                # Drain any queued copy before the buffer is reusable.
                try:
                    if stream is not None:
                        stream.synchronize()
                finally:
                    self._buffer_pool.release(buffer)
                raise

    def wait_pending(self, timeout: Optional[float] = None) -> None:
        """Wait for pending background input copies to finish.

        Parameters
        ----------
        timeout
            Maximum seconds to wait, or ``None`` to wait indefinitely.

        Notes
        -----
        Cubie waits only for background copies here. If you also want
        to wait for direct GPU stream copies, you should synchronise
        the CUDA stream separately.
        """
        self._transfer_watcher.wait_all(timeout=timeout)

    def _invalidate_hook(self) -> None:
        """Drop device inputs and queue attached host data."""
        super()._invalidate_hook()
        self._device_inputs.clear()
        self._needs_overwrite.extend(self.host.array_names())

    def reset(self) -> None:
        """Clear all cached arrays and reset allocation tracking."""
        super().reset()
        self._transfer_watcher.shutdown()
        self._buffer_pool.clear()
        self._device_inputs.clear()

    def _teardown_cleanups(self):
        """Return transfer cleanup calls."""
        return [
            self._transfer_watcher.shutdown,
            self._buffer_pool.clear,
            *super()._teardown_cleanups(),
        ]

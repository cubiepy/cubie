"""Host and device output array containers and manager for batch solves.

Published Classes
-----------------
:class:`OutputArrayContainer`
    Container grouping ``state``, ``observables``, ``state_summaries``,
    ``observable_summaries``, ``status_codes``, and
    ``iteration_counters`` slots.

:class:`OutputArrays`
    Concrete :class:`BaseArrayManager` subclass that holds output
    arrays for a solver, transfers requested outputs to the host, and
    hands ownership to each result object.

See Also
--------
:class:`~cubie.batchsolving.arrays.BaseArrayManager.BaseArrayManager`
    Abstract base providing allocation and transfer infrastructure.
:class:`~cubie.batchsolving.arrays.BatchInputArrays.InputArrays`
    Counterpart managing input arrays.
:class:`~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel`
    Solver kernel that owns output array managers.
"""

from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:
    from cubie.batchsolving.BatchSolverKernel import BatchSolverKernel

from math import prod

from attrs import Factory as attrsFactory, define, field
from attrs.validators import instance_of as attrsval_instance_of
from cubie._cudasim_extensions import cuda
from numpy import (
    dtype as np_dtype,
    float32 as np_float32,
    floating as np_floating,
    int32 as np_int32,
    integer as np_integer,
    issubdtype as np_issubdtype,
)
from numpy.typing import NDArray

from cubie.outputhandling.output_sizes import BatchOutputSizes
from cubie.batchsolving.arrays.BaseArrayManager import (
    ArrayContainer,
    BaseArrayManager,
    ManagedArray,
    staging_blocks,
)
from cubie.batchsolving import ArrayTypes
from cubie.memory.chunk_buffer_pool import ChunkBufferPool
from cubie.memory.mem_manager import HOST_STAGING_BYTES
from cubie.batchsolving.writeback_watcher import WritebackWatcher

ChunkIndices = Union[slice, NDArray[np_integer]]


@define(slots=False)
class OutputArrayContainer(ArrayContainer):
    """Group host or device output array slots for a solver.

    Cubie creates one host container and one device container inside
    each :class:`OutputArrays` manager. You do not instantiate this
    container directly.

    Parameters
    ----------
    state
        Slot holding the state trajectory array and its metadata.
    observables
        Slot holding the observables array and its metadata.
    state_summaries
        Slot holding the state summary array and its metadata.
    observable_summaries
        Slot holding the observable summary array and its metadata.
    status_codes
        Slot holding the per-run status code array and its metadata.
    iteration_counters
        Slot holding the iteration counter array and its metadata.
    """

    state: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("time", "variable", "run"),
            default_shape=(1, 1, 1),
        )
    )
    observables: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("time", "variable", "run"),
            default_shape=(1, 1, 1),
        )
    )
    state_summaries: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("time", "variable", "run"),
            default_shape=(1, 1, 1),
        )
    )
    observable_summaries: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_float32,
            stride_order=("time", "variable", "run"),
            default_shape=(1, 1, 1),
        )
    )
    status_codes: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_int32,
            stride_order=("run",),
            default_shape=(1,),
        )
    )
    iteration_counters: ManagedArray = field(
        factory=lambda: ManagedArray(
            dtype=np_int32,
            stride_order=("time", "variable", "run"),
            default_shape=(1, 4, 1),
        )
    )

    @classmethod
    def host_factory(
        cls, memory_type: str = "pinned"
    ) -> "OutputArrayContainer":
        """Create a container configured for host memory.

        Parameters
        ----------
        memory_type
            Backing memory label applied to each slot (``"pinned"``,
            ``"host"``, or ``"memmap"``). Defaults to ``"pinned"``.

        Returns
        -------
        OutputArrayContainer
            Host-side container instance.
        """
        container = cls()
        container.set_memory_type(memory_type)
        return container

    @classmethod
    def device_factory(cls) -> "OutputArrayContainer":
        """Create a container configured for device memory.

        Returns
        -------
        OutputArrayContainer
            Device-side container instance.
        """
        container = cls()
        container.set_memory_type("device")
        return container


@define
class OutputArrays(BaseArrayManager):
    """Hold host and device output arrays for a batch solver.

    You do not construct ``OutputArrays`` directly; cubie creates one
    for each solver via :meth:`from_solver` to hold state trajectories,
    observables, summary statistics, per-run status codes, and
    iteration counters.

    After a host solve completes, cubie hands the host output arrays to
    the returned :class:`~cubie.batchsolving.solveresult.SolveResult`.
    Those arrays remain intact for as long as you keep that result, so
    later solves will not overwrite data you are still using.

    When you run a solve with ``on_device=True``
    (``transfer_outputs=False``), cubie keeps the outputs on the GPU
    and skips allocating host output buffers.

    Parameters
    ----------
    sizes
        Expected shapes for the output arrays.
    host
        Container holding host-side output array slots.
    precision
        Floating-point dtype used for floating-point output arrays.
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

    _sizes: BatchOutputSizes = field(
        factory=BatchOutputSizes,
        validator=attrsval_instance_of(BatchOutputSizes),
    )
    host: OutputArrayContainer = field(
        factory=OutputArrayContainer.host_factory,
        validator=attrsval_instance_of(OutputArrayContainer),
        init=True,
    )
    device: OutputArrayContainer = field(
        factory=OutputArrayContainer.device_factory,
        validator=attrsval_instance_of(OutputArrayContainer),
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
    _watcher: WritebackWatcher = field(factory=WritebackWatcher, init=False)
    # Outputs the kernel writes this run; None means transfer all.
    _active_names: Optional[frozenset] = field(default=None, init=False)
    # Whether this run copies its outputs to the host.
    _transfer: bool = field(default=True, init=False)

    def __attrs_post_init__(self) -> None:
        """Register this manager and initialize memory type labels."""
        super().__attrs_post_init__()
        self.host.set_memory_type("pinned")
        self.device.set_memory_type("device")

    def update(
        self,
        solver_instance: "BatchSolverKernel",
        transfer_outputs: bool = True,
    ) -> None:
        """Size device outputs for a solve and queue GPU allocation.

        Parameters
        ----------
        solver_instance
            Solver kernel providing compile flags, sizes, precision,
            and run count.
        transfer_outputs
            When ``True``, cubie prepares host buffers and copies
            active outputs back after the solve. When ``False``, cubie
            leaves outputs on the GPU without allocating host buffers.
        """
        cf = solver_instance.compile_flags
        active = {"status_codes"}  # always written by the kernel
        if cf.save_state:
            active.add("state")
        if cf.save_observables:
            active.add("observables")
        if cf.summarise_state:
            active.add("state_summaries")
        if cf.summarise_observables:
            active.add("observable_summaries")
        if cf.save_counters:
            active.add("iteration_counters")
        self._active_names = frozenset(active)
        self._transfer = bool(transfer_outputs)
        self.update_from_solver(solver_instance)
        self.allocate()

    @property
    def state(self) -> ArrayTypes:
        """Return the host state trajectory array, or ``None``."""
        return self.host.state.array

    @property
    def observables(self) -> ArrayTypes:
        """Return the host observables array, or ``None``."""
        return self.host.observables.array

    @property
    def state_summaries(self) -> ArrayTypes:
        """Return the host state summary array, or ``None``."""
        return self.host.state_summaries.array

    @property
    def observable_summaries(self) -> ArrayTypes:
        """Return the host observable summary array, or ``None``."""
        return self.host.observable_summaries.array

    @property
    def device_state(self) -> ArrayTypes:
        """Return the device state trajectory array, or ``None``."""
        return self.device.state.array

    @property
    def device_observables(self) -> ArrayTypes:
        """Return the device observables array, or ``None``."""
        return self.device.observables.array

    @property
    def device_state_summaries(self) -> ArrayTypes:
        """Return the device state summary array, or ``None``."""
        return self.device.state_summaries.array

    @property
    def device_observable_summaries(self) -> ArrayTypes:
        """Return the device observable summary array, or ``None``."""
        return self.device.observable_summaries.array

    @property
    def status_codes(self) -> ArrayTypes:
        """Return the host status code array, or ``None``."""
        return self.host.status_codes.array

    @property
    def device_status_codes(self) -> ArrayTypes:
        """Return the device status code array, or ``None``."""
        return self.device.status_codes.array

    @property
    def iteration_counters(self) -> ArrayTypes:
        """Return the host iteration counter array, or ``None``."""
        return self.host.iteration_counters.array

    @property
    def device_iteration_counters(self) -> ArrayTypes:
        """Return the device iteration counter array, or ``None``."""
        return self.device.iteration_counters.array

    @classmethod
    def from_solver(
        cls, solver_instance: "BatchSolverKernel"
    ) -> "OutputArrays":
        """Create an ``OutputArrays`` manager configured from a solver.

        Sets expected output array shapes from the solver without
        allocating GPU buffers.

        Parameters
        ----------
        solver_instance
            Solver kernel providing output sizes, precision, and memory
            settings.

        Returns
        -------
        OutputArrays
            New output array manager configured for ``solver_instance``.
        """
        sizes = BatchOutputSizes.from_solver(solver_instance).nonzero
        return cls(
            sizes=sizes,
            precision=solver_instance.precision,
            memory_manager=solver_instance.memory_manager,
            stream_group=solver_instance.stream_group,
            memory_owner=solver_instance,
        )

    def update_from_solver(
        self, solver_instance: "BatchSolverKernel"
    ) -> Optional[bool]:
        """Refresh expected shapes, precision, and run count.

        Parameters
        ----------
        solver_instance
            Solver kernel providing updated configuration.

        Returns
        -------
        bool or None
            ``True`` when sizes changed and cubie queued every device
            output for reallocation, or ``None`` when sizes were
            unchanged.
        """
        # Only a transferring run takes a dead result's buffers back.
        if self._transfer:
            self.reclaim_or_release_loan()
        # Output sizes depend on num_runs, precision, the time dimensions
        # (output_length / summaries_length, which fold in duration and the
        # save/summarise intervals), the per-variable heights (which fold
        # in the output selection), and whether iteration counters are
        # saved.
        h = solver_instance.output_array_heights
        sig = (
            solver_instance.num_runs,
            solver_instance.precision,
            solver_instance.output_length,
            solver_instance.summaries_length,
            h.state,
            h.observables,
            h.state_summaries,
            h.observable_summaries,
            h.per_variable,
            solver_instance.save_counters,
        )
        if sig == self._size_sig:
            return None
        self._sizes = BatchOutputSizes.from_solver(solver_instance).nonzero
        self._precision = solver_instance.precision
        self.set_array_runs(solver_instance.num_runs)
        for name, slot in self.host.iter_managed_arrays():
            if np_issubdtype(slot.dtype, np_floating):
                slot.dtype = self._precision
            current = slot.array
            if current is not None and not self._host_fits(name, slot):
                # A host buffer of another shape is dropped here.
                self._memory_manager.release_host_array(current)
                slot.array = None
        for name, slot in self.device.iter_managed_arrays():
            if np_issubdtype(slot.dtype, np_floating):
                slot.dtype = self._precision
            if name not in self._needs_reallocation:
                self._needs_reallocation.append(name)
        self._size_sig = sig
        return True

    def _request_shape(self, label: str) -> tuple:
        """Return the configured device shape for ``label``."""
        return tuple(getattr(self._sizes, label))

    def _host_fits(self, label: str, slot: ManagedArray) -> bool:
        """Return whether ``slot`` has the expected shape and dtype."""
        array = slot.array
        return (
            array is not None
            and array.shape == tuple(getattr(self._sizes, label))
            and array.dtype == slot.dtype
        )

    def _after_allocation(self) -> None:
        """Prepare host output buffers when the solve transfers."""
        if self._transfer:
            self._ensure_host_arrays()

    def _ensure_host_arrays(self) -> None:
        """Ensure every output slot has a host buffer for transfers.

        Cubie keeps an existing buffer when its shape, dtype, and
        backing fit the run partition (pinned only when unchunked,
        pageable only when the policy does not pin it, memmap always).
        Cubie zeroes a new pinned buffer only for outputs that the
        kernel does not write.
        """
        allow_pinned = not self.is_chunked
        manager = self._memory_manager
        active = self._active_names
        for name, slot in self.host.iter_managed_arrays():
            shape = tuple(getattr(self._sizes, name))
            dtype = slot.dtype
            nbytes = int(prod(shape)) * np_dtype(dtype).itemsize
            wanted = manager.choose_host_memory_type(
                nbytes, allow_pinned=allow_pinned
            )
            if self._host_fits(name, slot):
                backing = slot.memory_type
                if backing == "memmap" or backing == wanted:
                    continue
                if backing == "host" and wanted != "pinned":
                    continue
            backing = wanted
            array = None
            if wanted == "pinned":
                array = manager.allocate_pinned_array(shape, dtype)
                if array is None:
                    # The pinned budget refused; stage through the pool.
                    backing = "host"
                elif active is not None and name not in active:
                    array.fill(0)
            if array is None:
                array = manager.create_host_array(shape, dtype, backing)
            manager.release_host_array(slot.array)
            slot.array = array
            slot.memory_type = backing

    def finalise(self, chunk_index: int, stream=None) -> None:
        """Copy active device outputs for a chunk back to the host.

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk that finished on the device.
        stream
            CUDA stream for the transfers, or ``None`` to use this
            manager's stream.

        Notes
        -----
        On chunk 0, cubie ensures host output buffers exist before
        copying. Only outputs active for the current solve are
        transferred; when cubie splits a batch into chunks, each
        transfer writes the slice for ``chunk_index`` along the run
        axis.
        """
        from_ = []
        to_ = []
        if stream is None:
            stream = self._memory_manager.get_stream(self)
        if chunk_index == 0:
            self._ensure_host_arrays()
        active = self._active_names

        for array_name, slot in self.host.iter_managed_arrays():
            # Skip inactive outputs: their device array is a (1, 1, 1)
            # placeholder, so transferring it just wastes a d2h dispatch.
            if active is not None and array_name not in active:
                continue
            device_array = self.device.get_array(array_name)
            host_array = slot.array

            host_slice = (
                slot.chunk_slice(chunk_index)
                if slot.needs_chunked_transfer
                else host_array
            )
            needs_staging = slot.needs_chunked_transfer or (
                self._requires_staging(host_slice, slot.memory_type)
            )
            if needs_staging:
                self._stage_array(
                    array_name, device_array, host_slice, stream
                )
            else:
                to_.append(host_slice)
                from_.append(device_array)

        if from_:
            self.from_device(from_, to_, stream=stream)

    def _stage_array(
        self, array_name, device_array, host_array, stream
    ) -> None:
        """Stage one device output through pooled pinned buffers.

        Because the host target may be a strided view (a chunk slice or
        a memmap), cubie writes completed blocks through strided
        assignment rather than flattening. ``staging_blocks`` supplies
        the block pairs, and the watcher trims each buffer to the host
        block's shape because the device array may have extra run-axis
        padding on the final chunk. Each block is submitted to the
        writeback watcher with its own event so the watcher copies it
        into the host target and releases the buffer once the transfer
        lands.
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
                self.from_device(
                    [device_block], [buffer.array], stream=stream
                )
                event = cuda.event()
                event.record(stream)
                self._watcher.submit(
                    event=event,
                    buffer=buffer,
                    target_array=host_block,
                    buffer_pool=self._buffer_pool,
                    array_name=array_name,
                    data_shape=host_block.shape,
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
        """Wait for pending staged host writebacks to finish.

        Parameters
        ----------
        timeout
            Maximum seconds to wait, or ``None`` to wait indefinitely.

        Notes
        -----
        Waits only for background writeback tasks from staged
        transfers. Synchronize the CUDA stream separately to wait for
        direct pinned transfers.
        """
        self._watcher.wait_all(timeout=timeout)

    def initialise(self, chunk_index: int, stream=None) -> None:
        """Prepare device output arrays before a chunk (no-op).

        Parameters
        ----------
        chunk_index
            Zero-based index of the chunk about to run on the device.
        stream
            CUDA stream associated with the chunk, or ``None``.
        """
        pass

    def reset(self) -> None:
        """Drain transfers and clear all arrays and staging buffers."""
        super().reset()
        self._watcher.shutdown()
        self._buffer_pool.clear()

    def _teardown_cleanups(self):
        """Return writeback cleanup calls."""
        return [
            self._watcher.shutdown,
            self._buffer_pool.clear,
            *super()._teardown_cleanups(),
        ]

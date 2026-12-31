"""Driver, occupancy, and compiled-kernel queries.

Published Objects
-----------------
:func:`compile_kernel_specialization`
    Compile a launch specialization and raise its dynamic
    shared-memory limit to the opt-in maximum.
:class:`DeviceHardware` / :func:`device_hardware`
    Hardware limits and cache capacities of the active CUDA device.
:class:`KernelResources` / :func:`kernel_resources`
    Register, local-memory, and SASS size of a compiled kernel.
:func:`active_blocks_per_multiprocessor`
    Resident blocks per SM for a compiled kernel and launch geometry.
:func:`register_sub_partitions`
    Number of register-file sub-partitions per SM.
:func:`register_limited_threads` / :func:`shared_limited_threads`
    Maximum resident threads per SM under the register or
    shared-memory limit.
:func:`shared_keeps_occupancy`
    Whether shared-memory usage preserves register-limited occupancy.
:func:`max_shared_memory_per_block`
    Opt-in dynamic shared-memory limit per block in bytes.
:func:`sass_bytes_from_cubin`
    Combined size of ``.text.*`` sections in an ELF cubin.
"""

from struct import unpack_from
from typing import Any, Optional, Tuple

from attrs import frozen
from numba_cuda_mlir import descriptor as _descriptor
from numba_cuda_mlir.array_storage import array_is_aligned
from numba_cuda_mlir.numba_cuda.api_util import (
    resolve_cuda_array_interface_dtype,
)

from cubie._cudasim_extensions import cuda, cuda_driver

SASS_INSTRUCTION_BYTES = 16
"""Size of a single SASS machine instruction in bytes."""

INSTRUCTION_CACHE_BYTES = {(7, 5): 65536, (8, 9): 131072}
"""Estimated instruction-cache capacity in bytes, keyed by
``(major, minor)`` compute capability."""

DEFAULT_INSTRUCTION_CACHE_BYTES = 131072
"""Fallback instruction-cache capacity in bytes for compute
capabilities not listed in :data:`INSTRUCTION_CACHE_BYTES`."""

MAX_REGISTERS_PER_THREAD = 255
"""Maximum number of 32-bit registers addressable by one thread."""

REGISTER_ALLOCATION_GRANULARITY = 256
"""Hardware register allocation granularity in registers per warp."""

SHARED_SKEW_BYTES = 4
"""Extra bytes per run added to shared-memory layouts to reduce bank
conflicts."""

LAUNCH_BLOCKSIZES = (32, 64, 128, 256)
"""Candidate thread-block sizes evaluated by launch and occupancy
estimates."""


@frozen
class DeviceHardware:
    """Hardware limits and cache capacities of the active CUDA device.

    Attributes
    ----------
    compute_capability : tuple[int, int]
        CUDA compute capability as ``(major, minor)``.
    multiprocessor_count : int
        Number of streaming multiprocessors (SMs) on the device.
    l2_cache_bytes : int
        L2 cache capacity in bytes.
    shared_memory_per_multiprocessor : int
        Total shared memory per SM in bytes.
    reserved_shared_memory_per_block : int
        Driver-reserved shared memory per resident block in bytes.
    max_dynamic_shared_memory_per_block : int
        Opt-in maximum dynamic shared memory per block in bytes.
    instruction_cache_bytes : int
        Estimated instruction-cache capacity in bytes from
        :data:`INSTRUCTION_CACHE_BYTES` (or
        :data:`DEFAULT_INSTRUCTION_CACHE_BYTES`).
    registers_per_multiprocessor : int
        Number of 32-bit registers per SM.
    max_threads_per_multiprocessor : int
        Maximum number of resident threads per SM.
    max_blocks_per_multiprocessor : int
        Maximum number of resident blocks per SM.
    warp_size : int
        Number of threads per warp.
    """

    compute_capability: Tuple[int, int]
    multiprocessor_count: int
    l2_cache_bytes: int
    shared_memory_per_multiprocessor: int
    reserved_shared_memory_per_block: int
    max_dynamic_shared_memory_per_block: int
    instruction_cache_bytes: int
    registers_per_multiprocessor: int
    max_threads_per_multiprocessor: int
    max_blocks_per_multiprocessor: int
    warp_size: int


@frozen
class KernelResources:
    """Register, local-memory, and SASS sizes of a compiled kernel.

    Attributes
    ----------
    registers_per_thread : int
        Number of 32-bit registers allocated per thread.
    local_bytes_per_thread : int
        Per-thread local-memory frame size in bytes.
    sass_bytes : int
        Combined size in bytes of the kernel's ``.text.*`` ELF
        sections.
    """

    registers_per_thread: int
    local_bytes_per_thread: int
    sass_bytes: int


def device_hardware() -> DeviceHardware:
    """Query hardware limits and cache capacities of the current device.

    Returns
    -------
    DeviceHardware
        Hardware limits and cache capacities for the active CUDA
        device.
    """
    device = cuda.get_current_device()
    major, minor = device.compute_capability
    capability = (int(major), int(minor))
    return DeviceHardware(
        compute_capability=capability,
        multiprocessor_count=int(device.MULTIPROCESSOR_COUNT),
        l2_cache_bytes=int(device.L2_CACHE_SIZE),
        shared_memory_per_multiprocessor=int(
            device.MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
        ),
        reserved_shared_memory_per_block=int(
            device.RESERVED_SHARED_MEMORY_PER_BLOCK
        ),
        max_dynamic_shared_memory_per_block=int(
            device.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        ),
        instruction_cache_bytes=INSTRUCTION_CACHE_BYTES.get(
            capability, DEFAULT_INSTRUCTION_CACHE_BYTES
        ),
        registers_per_multiprocessor=int(
            device.MAX_REGISTERS_PER_MULTIPROCESSOR
        ),
        max_threads_per_multiprocessor=int(
            device.MAX_THREADS_PER_MULTIPROCESSOR
        ),
        max_blocks_per_multiprocessor=int(
            device.MAX_BLOCKS_PER_MULTIPROCESSOR
        ),
        warp_size=int(device.WARP_SIZE),
    )


def register_sub_partitions(hardware: DeviceHardware) -> int:
    """Return the number of register-file sub-partitions per SM.

    Parameters
    ----------
    hardware : DeviceHardware
        Device hardware record.

    Returns
    -------
    int
        Number of register-file sub-partitions per SM (2 for compute
        capability 6.0, 4 otherwise).
    """
    if hardware.compute_capability == (6, 0):
        return 2
    return 4


def register_limited_threads(
    hardware: DeviceHardware, registers_per_thread: int
) -> int:
    """Return maximum resident threads per SM under a register budget.

    Round per-warp register usage up to
    :data:`REGISTER_ALLOCATION_GRANULARITY` and allocate warps from
    each register-file sub-partition.

    Parameters
    ----------
    hardware : DeviceHardware
        Device hardware record.
    registers_per_thread : int
        Number of 32-bit registers used by each thread.

    Returns
    -------
    int
        Maximum resident threads per SM allowed by register capacity,
        capped at ``hardware.max_threads_per_multiprocessor``.
    """
    unit = REGISTER_ALLOCATION_GRANULARITY
    warp_registers = registers_per_thread * hardware.warp_size
    warp_registers = -(-warp_registers // unit) * unit
    partitions = register_sub_partitions(hardware)
    warps_per_partition = (
        hardware.registers_per_multiprocessor // partitions
    ) // warp_registers
    threads = warps_per_partition * partitions * hardware.warp_size
    return min(threads, hardware.max_threads_per_multiprocessor)


def shared_keeps_occupancy(
    hardware: DeviceHardware, bytes_per_run: int, fraction: int = 1
) -> bool:
    """Return whether shared memory keeps register-limited occupancy.

    Check whether ``bytes_per_run`` of shared memory per thread keeps
    at least ``1 / fraction`` of the resident threads available at
    :data:`MAX_REGISTERS_PER_THREAD`.

    Parameters
    ----------
    hardware : DeviceHardware
        Device hardware record.
    bytes_per_run : int
        Dynamic shared memory used per thread (run) in bytes.
    fraction : int
        Reciprocal occupancy target (default ``1`` requires full
        register-limited occupancy).

    Returns
    -------
    bool
        ``True`` when ``fraction * shared_limited_threads(...)`` is at
        least ``register_limited_threads(hardware,
        MAX_REGISTERS_PER_THREAD)``.
    """
    shared_threads = shared_limited_threads(hardware, bytes_per_run)
    register_threads = register_limited_threads(
        hardware, MAX_REGISTERS_PER_THREAD
    )
    return fraction * shared_threads >= register_threads


def shared_limited_threads(
    hardware: DeviceHardware, bytes_per_run: int
) -> int:
    """Return maximum resident threads per SM for a shared-memory size.

    Evaluate each block size in :data:`LAUNCH_BLOCKSIZES` against
    per-block opt-in dynamic shared memory, per-SM shared memory
    (including the driver reserve), and per-SM thread and block limits.

    Parameters
    ----------
    hardware : DeviceHardware
        Device hardware record.
    bytes_per_run : int
        Dynamic shared memory used per thread (run) in bytes.

    Returns
    -------
    int
        Highest resident thread count per SM across
        :data:`LAUNCH_BLOCKSIZES`, or ``0`` if no block size fits.
    """
    best = 0
    for blocksize in LAUNCH_BLOCKSIZES:
        dynamic_bytes = bytes_per_run * blocksize
        if dynamic_bytes > hardware.max_dynamic_shared_memory_per_block:
            continue
        block_bytes = (
            dynamic_bytes + hardware.reserved_shared_memory_per_block
        )
        blocks = min(
            hardware.shared_memory_per_multiprocessor // block_bytes,
            hardware.max_threads_per_multiprocessor // blocksize,
            hardware.max_blocks_per_multiprocessor,
        )
        best = max(best, blocks * blocksize)
    return best


def max_shared_memory_per_block() -> int:
    """Return the opt-in dynamic shared-memory limit per block in bytes.

    Returns
    -------
    int
        Maximum dynamic shared memory per block on the current CUDA
        device, in bytes.
    """
    return device_hardware().max_dynamic_shared_memory_per_block


def _compiled_kernel(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> Any:
    """Return the compiled kernel definition for a dispatcher overload.

    Parameters
    ----------
    dispatcher : Any
        Compiled kernel dispatcher.
    signature : tuple, optional
        Argument-type signature of the overload. Defaults to the single
        compiled overload on ``dispatcher`` when ``None``.

    Returns
    -------
    Any
        Compiled kernel definition from ``dispatcher.overloads``.
    """
    if signature is None:
        (signature,) = dispatcher.overloads
    return dispatcher.overloads[signature]


def _compiled_kernel_function(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> Any:
    """Return the CUDA driver function of a compiled specialization.

    Parameters
    ----------
    dispatcher : Any
        Compiled kernel dispatcher.
    signature : tuple, optional
        Argument-type signature of the overload. Defaults to the single
        compiled overload on ``dispatcher`` when ``None``.

    Returns
    -------
    Any
        Loaded CUDA driver function handle.
    """
    kernel = _compiled_kernel(dispatcher, signature)
    return kernel._codelibrary.get_cufunc()


def _compiled_cubin(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> bytes:
    """Return the ELF cubin image of a compiled specialization.

    Parameters
    ----------
    dispatcher : Any
        Compiled kernel dispatcher.
    signature : tuple, optional
        Argument-type signature of the overload. Defaults to the single
        compiled overload on ``dispatcher`` when ``None``.

    Returns
    -------
    bytes
        Raw ELF cubin image bytes.
    """
    definition = _compiled_kernel(dispatcher, signature)
    return bytes(definition._codelibrary._cubin)


def sass_bytes_from_cubin(cubin: bytes) -> int:
    """Return the combined size of ``.text.*`` sections in an ELF cubin.

    Parameters
    ----------
    cubin : bytes
        Raw ELF cubin image bytes.

    Returns
    -------
    int
        Total size in bytes of all sections whose name starts with
        ``.text.``.

    Raises
    ------
    ValueError
        If ``cubin`` does not start with the ELF magic header.
    """
    if cubin[:4] != b"\x7fELF":
        raise ValueError("cubin is not an ELF image")
    if cubin[4] == 2:
        (section_offset,) = unpack_from("<Q", cubin, 0x28)
        entry_size, count, names_index = unpack_from("<HHH", cubin, 0x3A)
        header = "<IIQQQQ"
    else:
        (section_offset,) = unpack_from("<I", cubin, 0x20)
        entry_size, count, names_index = unpack_from("<HHH", cubin, 0x2E)
        header = "<IIIIII"

    def section(index):
        fields = unpack_from(
            header, cubin, section_offset + index * entry_size
        )
        name, _, _, _, offset, size = fields
        return name, offset, size

    _, names_offset, _ = section(names_index)
    total = 0
    for index in range(count):
        name, _, size = section(index)
        start = names_offset + name
        end = cubin.index(b"\0", start)
        if cubin[start:end].startswith(b".text."):
            total += size
    return total


def kernel_resources(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> KernelResources:
    """Return register, local-memory, and SASS sizes of a kernel.

    Parameters
    ----------
    dispatcher : Any
        Compiled kernel dispatcher.
    signature : tuple or None
        Argument-type signature of the specialization. Defaults to the
        single compiled overload on ``dispatcher`` when ``None``.

    Returns
    -------
    KernelResources
        Per-thread register count, per-thread local-memory frame size,
        and total SASS machine-code size in bytes.
    """
    if signature is None:
        (signature,) = dispatcher.overloads
    registers = dispatcher.get_regs_per_thread()[signature]
    local_bytes = dispatcher.get_local_mem_per_thread()[signature]
    sass_bytes = sass_bytes_from_cubin(_compiled_cubin(dispatcher, signature))
    return KernelResources(int(registers), int(local_bytes), sass_bytes)


def active_blocks_per_multiprocessor(
    dispatcher: Any, blocksize: int, dynamic_shared: int,
    signature: Optional[Tuple] = None,
) -> int:
    """Return resident blocks per SM reported by the CUDA driver.

    Parameters
    ----------
    dispatcher : Any
        Compiled kernel dispatcher.
    blocksize : int
        Number of threads per block.
    dynamic_shared : int
        Dynamic shared memory requested per block in bytes.
    signature : tuple or None
        Argument-type signature of the specialization. Defaults to the
        single compiled overload on ``dispatcher`` when ``None``.

    Returns
    -------
    int
        Active blocks per SM at the given launch geometry.
    """
    return int(
        cuda.current_context().get_active_blocks_per_multiprocessor(
            _compiled_kernel_function(dispatcher, signature),
            int(blocksize),
            int(dynamic_shared),
        )
    )


def _set_function_attribute(cufunc, attribute, value) -> None:
    """Set one driver attribute on a loaded kernel function.

    Parameters
    ----------
    cufunc : Any
        Loaded CUDA driver function handle.
    attribute : Any
        CUDA function attribute enum value.
    value : int
        Integer attribute value to set.

    Raises
    ------
    RuntimeError
        If ``cuFuncSetAttribute`` returns a non-success status code.
    """
    (err,) = cuda_driver.cuFuncSetAttribute(
        cufunc.handle, attribute, int(value)
    )
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuFuncSetAttribute failed with error {err}"
        )


def _compile(dispatcher: Any, args: Tuple) -> Tuple:
    """Compile the specialization and return its signature.

    Parameters
    ----------
    dispatcher
        Kernel dispatcher to compile.
    args
        Sample kernel arguments defining the specialization.

    Returns
    -------
    tuple
        Argument type tuple of the compiled specialization.
    """
    compiled = dispatcher.compile_for(*args)
    return compiled.signature.args


_MAX_DYNAMIC_SHARED_ATTRIBUTE = (
    cuda_driver.CUfunction_attribute
    .CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
)


def compile_kernel_specialization(dispatcher: Any, args: Tuple) -> Tuple:
    """Compile a specialization and raise its dynamic shared limit.

    Compile ``dispatcher`` for the types of ``args``, then set its
    ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` attribute to
    :func:`max_shared_memory_per_block`.

    Parameters
    ----------
    dispatcher : Any
        Kernel dispatcher to compile.
    args : tuple
        Sample kernel arguments defining the specialization.

    Returns
    -------
    tuple
        Argument-type tuple of the compiled specialization.
    """
    signature = _compile(dispatcher, args)
    _set_function_attribute(
        _compiled_kernel_function(dispatcher, signature),
        _MAX_DYNAMIC_SHARED_ATTRIBUTE,
        max_shared_memory_per_block(),
    )
    return signature


_stock_array_cache_key = _descriptor._array_cache_key


def _contiguous(extents: Any, strides: Any, itemsize: int) -> bool:
    """Return whether ``strides`` are contiguous for ``extents``."""
    step = itemsize
    for extent, stride in zip(extents, strides):
        if stride != step:
            return False
        step *= extent
    return True


def _array_cache_key(
    arg: Any, ty: Any, *, runtime_type: Any = None
) -> Tuple:
    """Return the launch cache key for a kernel array argument.

    Return ``arg.launch_key`` directly when present. Otherwise read
    ``__cuda_array_interface__`` once to build the cache key, or
    delegate to Numba's stock function when ``arg`` has no
    ``__cuda_array_interface__``.

    Parameters
    ----------
    arg
        Array passed to the kernel.
    ty, runtime_type
        Type arguments forwarded to Numba's stock cache-key function
        when ``arg`` does not expose ``__cuda_array_interface__``.

    Returns
    -------
    tuple
        ``(dtype, ndim, layout, readonly, aligned)``, where ``layout``
        is ``"C"``, ``"F"``, or ``"A"`` for neither.
    """
    key = getattr(arg, "launch_key", None)
    if key is not None:
        return key
    # Read this once, because each read is slow.
    interface = getattr(arg, "__cuda_array_interface__", None)
    if interface is None:
        return _stock_array_cache_key(arg, ty, runtime_type=runtime_type)
    dtype = resolve_cuda_array_interface_dtype(
        interface["typestr"], getattr(arg, "dtype", None)
    )
    shape = getattr(arg, "shape", None)
    if shape is None:
        shape = interface["shape"]
    strides = getattr(arg, "strides", None)
    if strides is None:
        strides = interface.get("strides")
    itemsize = dtype.itemsize
    if strides is None or _contiguous(
        reversed(shape), reversed(strides), itemsize
    ):
        layout = "C"
    elif _contiguous(shape, strides, itemsize):
        layout = "F"
    else:
        layout = "A"
    pointer, readonly = interface["data"]
    aligned = array_is_aligned(dtype, pointer, strides)
    return (dtype, len(shape), layout, bool(readonly), aligned)


_descriptor._array_cache_key = _array_cache_key


__all__ = [
    "DEFAULT_INSTRUCTION_CACHE_BYTES",
    "INSTRUCTION_CACHE_BYTES",
    "LAUNCH_BLOCKSIZES",
    "MAX_REGISTERS_PER_THREAD",
    "REGISTER_ALLOCATION_GRANULARITY",
    "SASS_INSTRUCTION_BYTES",
    "SHARED_SKEW_BYTES",
    "DeviceHardware",
    "KernelResources",
    "active_blocks_per_multiprocessor",
    "compile_kernel_specialization",
    "device_hardware",
    "kernel_resources",
    "max_shared_memory_per_block",
    "register_limited_threads",
    "register_sub_partitions",
    "sass_bytes_from_cubin",
    "shared_keeps_occupancy",
    "shared_limited_threads",
]

"""Driver and compiled-kernel queries.

Published Objects
-----------------
:func:`compile_kernel_specialization`
    Compile a launch's specialization and raise its dynamic shared
    limit to the opt-in maximum.
:class:`DeviceHardware` / :func:`device_hardware`
    Driver-reported quantities of the current device.
:class:`KernelResources` / :func:`kernel_resources`
    Register, local-memory and SASS size of a compiled kernel.
:func:`active_blocks_per_multiprocessor`
    Resident blocks per SM at a launch geometry.
:func:`register_limited_threads` / :func:`shared_limited_threads`
    Resident threads per SM under the register or shared-memory limit.
:func:`shared_keeps_occupancy`
    Whether a shared buffer keeps the register-limited thread count.
:func:`max_shared_memory_per_block`
    Opt-in dynamic shared-memory limit per block.
"""

from struct import unpack_from
from typing import Any, Optional, Tuple

from attrs import frozen
from numba_cuda_mlir import descriptor as _descriptor

from cubie._cudasim_extensions import cuda, cuda_driver

SASS_INSTRUCTION_BYTES = 16
"""Bytes per SASS instruction."""

INSTRUCTION_CACHE_BYTES = {(7, 5): 65536, (8, 9): 131072}
"""Measured instruction-cache capacity by compute capability."""

DEFAULT_INSTRUCTION_CACHE_BYTES = 131072
"""Capacity assumed for an unmeasured compute capability."""

MAX_REGISTERS_PER_THREAD = 255
"""Registers a thread can address (hardware: the ISA operand limit)."""

REGISTER_ALLOCATION_GRANULARITY = 256
"""Per-warp register allocation unit (hardware: ``cuda_occupancy.h``)."""

SHARED_SKEW_BYTES = 4
"""Bytes the kernel adds per run to skew shared-memory bank access."""

LAUNCH_BLOCKSIZES = (32, 64, 128, 256)
"""Block sizes considered by launch and occupancy estimates."""


@frozen
class DeviceHardware:
    """Driver-reported quantities of the current device.

    Attributes
    ----------
    compute_capability
        ``(major, minor)``.
    multiprocessor_count
        SMs on the device.
    l2_cache_bytes
        L2 size in bytes.
    shared_memory_per_multiprocessor
        Shared memory per SM in bytes.
    reserved_shared_memory_per_block
        Driver reserve per resident block in bytes.
    max_dynamic_shared_memory_per_block
        Opt-in dynamic shared limit per block in bytes.
    instruction_cache_bytes
        Instruction-cache capacity from :data:`INSTRUCTION_CACHE_BYTES`.
    registers_per_multiprocessor
        32-bit registers per SM.
    max_threads_per_multiprocessor
        Resident thread limit per SM.
    max_blocks_per_multiprocessor
        Resident block limit per SM.
    warp_size
        Threads per warp.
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
    """Per-thread resources of a compiled kernel.

    Attributes
    ----------
    registers_per_thread
        Registers allocated per thread.
    local_bytes_per_thread
        Local-memory frame per thread in bytes.
    sass_bytes
        Machine-code size of the kernel's ``.text`` sections.
    """

    registers_per_thread: int
    local_bytes_per_thread: int
    sass_bytes: int


def device_hardware() -> DeviceHardware:
    """Return the current device's quantities."""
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
    """Return the sub-partitions an SM's register file is split into."""
    if hardware.compute_capability == (6, 0):
        return 2
    return 4


def register_limited_threads(
    hardware: DeviceHardware, registers_per_thread: int
) -> int:
    """Return the register-limited resident threads per SM.

    Allocate registers per warp from each sub-partition's share.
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
    at least ``1 / fraction`` of the register-limited threads resident.
    """
    shared_threads = shared_limited_threads(hardware, bytes_per_run)
    register_threads = register_limited_threads(
        hardware, MAX_REGISTERS_PER_THREAD
    )
    return fraction * shared_threads >= register_threads


def shared_limited_threads(
    hardware: DeviceHardware, bytes_per_run: int
) -> int:
    """Return the most resident threads per SM ``bytes_per_run`` allows."""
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
    """Return the opt-in dynamic shared-memory limit per block in bytes."""
    return device_hardware().max_dynamic_shared_memory_per_block


def _compiled_kernel(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> Any:
    if signature is None:
        (signature,) = dispatcher.overloads
    return dispatcher.overloads[signature]


def _compiled_kernel_function(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> Any:
    """Return the driver function of a compiled specialization."""
    kernel = _compiled_kernel(dispatcher, signature)
    return kernel._codelibrary.get_cufunc()


def _compiled_cubin(
    dispatcher: Any, signature: Optional[Tuple] = None
) -> bytes:
    """Return the cubin of a compiled specialization."""
    definition = _compiled_kernel(dispatcher, signature)
    return bytes(definition._codelibrary._cubin)


def sass_bytes_from_cubin(cubin: bytes) -> int:
    """Return the summed size of the ``.text`` sections of an ELF cubin."""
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
    """Return the register, local-memory and SASS size of a compiled kernel."""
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
    """Return the driver's resident blocks per SM at a launch geometry."""
    return int(
        cuda.current_context().get_active_blocks_per_multiprocessor(
            _compiled_kernel_function(dispatcher, signature),
            int(blocksize),
            int(dynamic_shared),
        )
    )


def _set_function_attribute(cufunc, attribute, value) -> None:
    """Set one driver attribute on a loaded kernel function."""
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
    """Compile the launch specialization and return its signature."""
    signature = _compile(dispatcher, args)
    _set_function_attribute(
        _compiled_kernel_function(dispatcher, signature),
        _MAX_DYNAMIC_SHARED_ATTRIBUTE,
        max_shared_memory_per_block(),
    )
    return signature


_stock_array_readonly = _descriptor._array_readonly
_device_array_interface = (
    _descriptor.DeviceNDArrayBase.__cuda_array_interface__
)


def _array_readonly(arg: Any, ty: Any = None) -> bool:
    """Return whether a launch argument is a read-only array.

    Parameters
    ----------
    arg
        Launch argument.
    ty
        Numba type of ``arg``, if known.

    Returns
    -------
    bool
        ``False`` for a device array whose class keeps Numba's own
        array interface, otherwise the stock numba-cuda-mlir answer.
    """
    # Numba hard-codes writable data in its own device-array
    # interface, so skip building that dict on every launch. Use the
    # stock check for a class that overrides the interface, because
    # its author can mark the data read-only.
    if (
        getattr(type(arg), "__cuda_array_interface__", None)
        is _device_array_interface
    ):
        return False
    return _stock_array_readonly(arg, ty)


_descriptor._array_readonly = _array_readonly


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

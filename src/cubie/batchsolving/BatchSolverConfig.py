"""Compile-time configuration for batch solver kernels.

Published Classes
-----------------
:class:`ActiveOutputs`
    Boolean flags indicating which output types are enabled.

:class:`BatchSolverConfig`
    Compile-critical settings that trigger kernel recompilation when changed.

See Also
--------
~cubie.CUDAFactory.CUDAFactoryConfig
    Parent class for compile-critical configuration.
~cubie.outputhandling.output_config.OutputCompileFlags
    Source flags from which ``ActiveOutputs`` is derived.
~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel
    Consumer of this configuration.
"""

from pathlib import Path
from typing import Callable, Optional, Tuple

import attrs
from attrs import validators as val

from cubie._env import kernel_cache_dir_default, max_cache_entries_default
from cubie._utils import (
    device_function_field,
    getype_validator,
)
from cubie.CUDAFactory import CUDAFactoryConfig, _CubieConfigBase
from cubie.outputhandling.output_config import OutputCompileFlags


@attrs.frozen
class ActiveOutputs(_CubieConfigBase):
    """Track which output arrays are configured to be produced.

    Hold boolean flags indicating which output types are enabled
    according to compile-time configuration flags, such as values
    derived from
    :class:`~cubie.outputhandling.output_config.OutputCompileFlags`.

    Parameters
    ----------
    state
        Whether state output is active.
    observables
        Whether observables output is active.
    state_summaries
        Whether state summaries output is active.
    observable_summaries
        Whether observable summaries output is active.
    status_codes
        Whether status code output is active.
    iteration_counters
        Whether iteration counter output is active.
    """

    state: bool = attrs.field(default=False, validator=val.instance_of(bool))
    observables: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )
    state_summaries: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )
    observable_summaries: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )
    status_codes: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )
    iteration_counters: bool = attrs.field(
        default=False, validator=val.instance_of(bool)
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

    @classmethod
    def from_compile_flags(cls, flags: OutputCompileFlags) -> "ActiveOutputs":
        """Create ActiveOutputs from compile flags.

        Parameters
        ----------
        flags
            The compile flags determining which outputs are active.

        Returns
        -------
        ActiveOutputs
            Instance with flags derived from compile flags.

        Notes
        -----
        Maps OutputCompileFlags to ActiveOutputs:
        - save_state → state
        - save_observables → observables
        - summarise_state → state_summaries
        - summarise_observables → observable_summaries
        - save_counters → iteration_counters
        - status_codes is always True (always written during execution)
        """
        return cls(
            state=flags.save_state,
            observables=flags.save_observables,
            state_summaries=flags.summarise_state,
            observable_summaries=flags.summarise_observables,
            status_codes=True,
            iteration_counters=flags.save_counters,
        )


@attrs.frozen
class CacheSettings(_CubieConfigBase):
    """Disk-cache settings for the compiled kernel.

    Attributes
    ----------
    cache_enabled
        Whether the compiled kernel persists to a disk cache.
    max_cache_entries
        Entries kept per cache directory before LRU eviction. ``0``
        disables eviction.
    cache_dir
        Cache directory. ``None`` uses the shared cache root.
    """

    cache_enabled: bool = attrs.field(
        default=True, validator=val.instance_of(bool)
    )
    max_cache_entries: int = attrs.field(
        factory=max_cache_entries_default,
        validator=getype_validator(int, 0),
    )
    cache_dir: Optional[Path] = attrs.field(
        factory=kernel_cache_dir_default,
        validator=val.optional(val.instance_of((str, Path))),
        converter=attrs.converters.optional(Path),
    )


ALL_CACHE_PARAMETERS = frozenset(
    fld.name for fld in attrs.fields(CacheSettings) if fld.init
)
"""Loose keyword names of the :class:`CacheSettings` fields."""

# Kernel-level kwargs the Solver routes to the kernel.
ALL_KERNEL_PARAMETERS = (
    frozenset(
        {
            "max_registers",
            "kernel_name",
            "blocksize",
            "auto_performance",
        }
    )
    | ALL_CACHE_PARAMETERS
)


def _as_int_tuple(value: Tuple) -> Tuple[int, ...]:
    """Coerce an iterable of dimension sizes to a tuple of ints."""
    return tuple(int(dim) for dim in value)


def _three_dims(instance, attribute, value) -> None:
    """Validate that a shape tuple has exactly three dimensions."""
    if len(value) != 3:
        raise ValueError(
            f"{attribute.name} must have three dimensions, got {value}."
        )


DEFAULT_BLOCKSIZE = 64
"""Threads per block for an unset ``blocksize`` without ``auto_performance``."""


@attrs.frozen
class BatchSolverConfig(CUDAFactoryConfig):
    """Compile-critical settings for the batch solver kernel.

    Attributes
    ----------
    precision
        NumPy floating-point data type used for host and device arrays.
    loop_fn
        CUDA device loop function generated by
        :class:`~cubie.integrators.SingleIntegratorRun.SingleIntegratorRun`.
    compile_flags
        Boolean compile-time controls for output features.
    max_registers
        Per-thread register cap passed to ``cuda.jit``. When ``None``,
        the CUDA compiler chooses register allocation. Setting a cap
        trades register spills for higher occupancy.
    coefficients_shape
        Driver-coefficient layout ``(num_segments, num_drivers,
        order + 1)`` compiled into the driver evaluators. Kept aligned
        with ``ArrayInterpolator.coefficients_shape`` and validated
        against supplied coefficient arrays. The zero default marks
        kernels with no driver data.
    kernel_name
        Base name of the compiled kernel function shown in profiler and
        disassembly output, or ``None`` for
        ``{algorithm}_{system name}``. ``_ltoon`` or ``_ltooff`` is
        appended to both custom and default names.
    cache
        :class:`CacheSettings` updated through the ``cache_enabled``,
        ``max_cache_entries`` and ``cache_dir`` settings.
    blocksize
        Threads per CUDA block. When ``None``, chosen automatically
        under ``auto_performance`` and otherwise set to
        ``DEFAULT_BLOCKSIZE``.
    auto_performance
        Whether to choose the launch block size and residency
        automatically.
    """

    loop_fn: Optional[Callable] = device_function_field()
    compile_flags: Optional[OutputCompileFlags] = attrs.field(
        factory=OutputCompileFlags,
        validator=attrs.validators.optional(
            attrs.validators.instance_of(OutputCompileFlags)
        ),
    )
    max_registers: Optional[int] = attrs.field(
        default=None,
        validator=attrs.validators.optional(getype_validator(int, 1)),
    )
    coefficients_shape: Tuple[int, int, int] = attrs.field(
        default=(0, 0, 0),
        converter=_as_int_tuple,
        validator=[
            val.deep_iterable(val.instance_of(int), val.instance_of(tuple)),
            _three_dims,
        ],
    )
    kernel_name: Optional[str] = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.instance_of(str)
        ),
    )
    cache: CacheSettings = attrs.field(
        factory=CacheSettings,
        validator=val.instance_of(CacheSettings),
        eq=False,
    )
    blocksize: Optional[int] = attrs.field(
        default=None,
        validator=val.optional(getype_validator(int, 1)),
        eq=False,
    )
    auto_performance: bool = attrs.field(
        default=True, validator=val.instance_of(bool), eq=False
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

    @property
    def active_outputs(self) -> ActiveOutputs:
        """Active output array flags derived from ``compile_flags``."""
        return ActiveOutputs.from_compile_flags(self.compile_flags)

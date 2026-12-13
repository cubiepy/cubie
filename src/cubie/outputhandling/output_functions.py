"""Factories for compiling and caching CUDA output routines.

Published Classes
-----------------
:class:`OutputFunctionCache`
    Cache container where cubie stores compiled output device functions
    and derived buffer dimensions.

:class:`OutputFunctions`
    Factory in which cubie compiles and caches save-state,
    update-summary, and save-summary CUDA device functions.

    >>> from numpy import float32
    >>> of = OutputFunctions(
    ...     n_states=3,
    ...     n_observables=2,
    ...     precision=float32,
    ...     saved_state_indices=[0, 1, 2],
    ... )
    >>> of.n_saved_states
    3

Module-Level Constants
----------------------
:data:`ALL_OUTPUT_FUNCTION_PARAMETERS`
    Keyword arguments that you can pass to :class:`OutputFunctions`.

See Also
--------
:class:`~cubie.outputhandling.output_config.OutputConfig`
    Validated configuration for output selection and sizing.
:class:`~cubie.CUDAFactory.CUDAFactory`
    Base factory for CUDA compilation and cache management.
:mod:`~cubie.outputhandling.save_state`
    State-saving device function factory.
:mod:`~cubie.outputhandling.save_summaries`
    Summary-saving device function factory.
:mod:`~cubie.outputhandling.update_summaries`
    Summary-update device function factory.
"""

from typing import Any, Callable, Dict, Sequence, Union, Optional

from attrs import define, field, validators
from numpy import int_
from numpy.typing import ArrayLike, NDArray

from cubie.CUDAFactory import (
    ALL_JIT_PARAMETERS,
    ALL_UNROLL_PARAMETERS,
    CUDAFactory,
    CUDADispatcherCache,
)
from cubie.outputhandling.output_config import OutputCompileFlags, OutputConfig
from cubie.outputhandling.output_sizes import OutputArrayHeights
from cubie.outputhandling.save_state import save_state_factory
from cubie.outputhandling.save_summaries import save_summary_factory
from cubie.outputhandling.summarymetrics import summary_metrics
from cubie.outputhandling.update_summaries import update_summary_factory
from cubie._utils import PrecisionDType


ALL_OUTPUT_FUNCTION_PARAMETERS = {
    "output_types",
    "saved_state_indices",
    "saved_observable_indices",
    "summarised_state_indices",
    "summarised_observable_indices",
    "sample_summaries_every",
    "precision",
} | ALL_UNROLL_PARAMETERS | ALL_JIT_PARAMETERS
"""Keyword arguments that you can pass to :class:`OutputFunctions`.

You can pass these keyword arguments to :class:`OutputFunctions` or to
:meth:`OutputFunctions.update`. Cubie also includes the unroll and JIT
parameter names from :mod:`cubie.CUDAFactory` in this set, and uses it
to filter forwarded ``**kwargs`` from parent components.

.. list-table:: Parameter Summary
   :header-rows: 1

   * - Parameter
     - Accepted By
     - Description
   * - ``output_types``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Output type names (``"state"``, ``"observables"``, ``"time"``,
       ``"iteration_counters"``, and summary metric names).
   * - ``saved_state_indices``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Indices of state variables to save.
   * - ``saved_observable_indices``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Indices of observable variables to save.
   * - ``summarised_state_indices``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Indices of state variables to summarise.
   * - ``summarised_observable_indices``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Indices of observable variables to summarise.
   * - ``sample_summaries_every``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Time interval between summary metric samples.
   * - ``precision``
     - :class:`~cubie.outputhandling.output_config.OutputConfig`
     - Floating-point dtype for output calculations.
"""


@define
class OutputFunctionCache(CUDADispatcherCache):
    """Cache container for compiled output device functions and sizes.

    Attributes
    ----------
    save_state_fn
        Compiled CUDA device function for saving state, observables,
        timestamps, and counters.
    update_summaries_fn
        Compiled CUDA device function for updating summary metrics.
    save_summaries_fn
        Compiled CUDA device function for writing summary results.
    compile_flags
        Compile-time output flags for the cached build, or ``None``.
    n_counters
        Width of the per-save iteration-counter row (``4`` or ``0``).
    state_summaries_buffer_height
        Total working buffer slots for state summaries.
    observable_summaries_buffer_height
        Total working buffer slots for observable summaries.
    output_array_heights
        Per-sample row counts for the output arrays, or ``None``.
    """

    save_state_fn: Callable = field(
        validator=validators.instance_of(Callable)
    )
    update_summaries_fn: Callable = field(
        validator=validators.instance_of(Callable)
    )
    save_summaries_fn: Callable = field(
        validator=validators.instance_of(Callable)
    )
    compile_flags: Optional[OutputCompileFlags] = field(default=None)
    n_counters: int = field(default=0)
    state_summaries_buffer_height: int = field(default=0)
    observable_summaries_buffer_height: int = field(default=0)
    output_array_heights: Optional[OutputArrayHeights] = field(default=None)


class OutputFunctions(CUDAFactory):
    """Compile and cache CUDA output device functions.

    Parameters
    ----------
    n_states
        Total number of state variables in the system.
    n_observables
        Total number of observable variables in the system.
    precision
        Floating-point precision for output calculations.
    output_types
        Output type names to enable. When ``None``, cubie defaults to
        ``["state"]``.
    saved_state_indices
        Indices of state variables to save in time-domain output. When
        ``None``, cubie uses an empty ``int32`` array.
    saved_observable_indices
        Indices of observable variables to save in time-domain output.
        When ``None``, cubie uses an empty ``int32`` array.
    summarised_state_indices
        Indices of state variables to include in summary calculations.
        When ``None``, cubie uses an empty ``int32`` array.
    summarised_observable_indices
        Indices of observable variables to include in summary
        calculations. When ``None``, cubie uses an empty ``int32``
        array.
    sample_summaries_every
        Time interval between summary metric samples in simulation time
        units, which cubie uses to scale finite-difference derivative
        metrics. The default is ``None``.
    **compile_flags
        Unroll and JIT flag overrides forwarded to
        :class:`~cubie.outputhandling.output_config.OutputConfig`.

    Notes
    -----
    When you instantiate this class, cubie builds a frozen
    :class:`~cubie.outputhandling.output_config.OutputConfig` as its
    compile settings. Cubie compiles each device callback once per
    configuration and caches it through
    :class:`~cubie.CUDAFactory.CUDAFactory`.
    """

    settings_keys = frozenset(ALL_OUTPUT_FUNCTION_PARAMETERS)

    @classmethod
    def system_inputs(cls, system: Any) -> Dict[str, Any]:
        """Return output settings from a system object."""
        return dict(
            precision=system.precision,
            n_states=system.sizes.states,
            n_observables=system.sizes.observables,
        )

    def __init__(
        self,
        n_states: int,
        n_observables: int,
        precision: PrecisionDType,
        output_types: list[str] = None,
        saved_state_indices: Union[Sequence[int], ArrayLike] = None,
        saved_observable_indices: Union[Sequence[int], ArrayLike] = None,
        summarised_state_indices: Union[Sequence[int], ArrayLike] = None,
        summarised_observable_indices: Union[Sequence[int], ArrayLike] = None,
        sample_summaries_every: Optional[float] = None,
        **compile_flags: object,
    ):
        super().__init__()

        if output_types is None:
            output_types = ["state"]

        # Create and setup output configuration as compile settings
        config = OutputConfig.from_loop_settings(
            output_types=output_types,
            n_states=n_states,
            n_observables=n_observables,
            saved_state_indices=saved_state_indices,
            saved_observable_indices=saved_observable_indices,
            summarised_state_indices=summarised_state_indices,
            summarised_observable_indices=summarised_observable_indices,
            sample_summaries_every=sample_summaries_every,
            precision=precision,
            **compile_flags,
        )
        self.setup_compile_settings(config)

    def _update(self, updates: Dict[str, Any], silent: bool) -> set[str]:
        """Trim stored indices to new dimensions and apply updates.

        Parameters
        ----------
        updates
            Mapping of setting names to new values. When ``n_states``
            or ``n_observables`` changes, cubie inserts trimmed index
            arrays into this mapping for any stored selection that
            exceeds the new bounds.
        silent
            Whether cubie ignores unrecognised setting names in
            :meth:`update`.

        Returns
        -------
        set[str]
            Setting names that cubie recognises for the output
            configuration.

        Notes
        -----
        When you pass explicit index arrays in the same update, cubie
        keeps your explicit indices instead of trimming the previous
        ones.
        """
        config = self.compile_settings
        new_n_states = updates.get("n_states", config.n_states)
        new_n_observables = updates.get(
            "n_observables", config.n_observables
        )
        if (
            new_n_states != config.n_states
            or new_n_observables != config.n_observables
        ):
            trimmed = config.trimmed_index_updates(
                new_n_states, new_n_observables
            )
            for key, indices in trimmed.items():
                # Explicit indices in the same update win.
                updates.setdefault(key, indices)
        return self.update_compile_settings(updates, silent=True)

    def build(self) -> OutputFunctionCache:
        """Compile output device functions and cache derived sizes.

        Returns
        -------
        OutputFunctionCache
            Cache container where cubie stores the compiled device
            callbacks and buffer dimensions for the current
            configuration.

        Notes
        -----
        Cubie calls this method lazily through
        :class:`~cubie.CUDAFactory.CUDAFactory` the first time you
        access a compiled device function, and reuses the cache until
        the configuration changes.
        """
        config = self.compile_settings

        summary_metrics.update(
            sample_summaries_every=config.sample_summaries_every,
            precision=config.precision,
            lineinfo=config.lineinfo,
        )

        # Build functions using output sizes objects
        save_state_fn = save_state_factory(
            config.saved_state_indices,
            config.saved_observable_indices,
            config.save_state,
            config.save_observables,
            config.save_time,
            config.save_counters,
            lineinfo=config.lineinfo,
            unroll=config.unroll.unroll_other_small,
        )

        update_summary_metrics_func = update_summary_factory(
            config.summaries_buffer_height_per_var,
            config.summarised_state_indices,
            config.summarised_observable_indices,
            config.summary_types,
            lineinfo=config.lineinfo,
            unroll=config.unroll.unroll_other_small,
        )

        save_summaries_fn = save_summary_factory(
            config.summaries_buffer_height_per_var,
            config.summarised_state_indices,
            config.summarised_observable_indices,
            config.summary_types,
            lineinfo=config.lineinfo,
            unroll=config.unroll.unroll_other_small,
        )

        return OutputFunctionCache(
            save_state_fn=save_state_fn,
            update_summaries_fn=update_summary_metrics_func,
            save_summaries_fn=save_summaries_fn,
            compile_flags=config.compile_flags,
            n_counters=config.buffer_sizes_dict["n_counters"],
            state_summaries_buffer_height=(
                config.state_summaries_buffer_height
            ),
            observable_summaries_buffer_height=(
                config.observable_summaries_buffer_height
            ),
            output_array_heights=OutputArrayHeights.from_output_fns(self),
        )

    @property
    def save_state_fn(self) -> Callable:
        """Compiled CUDA device function for saving state outputs."""
        return self.get_cached_output("save_state_fn")

    @property
    def update_summaries_fn(self) -> Callable:
        """Compiled CUDA device function for updating summaries."""
        return self.get_cached_output("update_summaries_fn")

    @property
    def output_types(self) -> tuple[str, ...]:
        """Configured output type names in declaration order."""
        return self.compile_settings.output_types

    @property
    def save_summaries_fn(self) -> Callable:
        """Compiled CUDA device function for saving summary outputs."""
        return self.get_cached_output("save_summaries_fn")

    @property
    def compile_flags(self) -> OutputCompileFlags:
        """Compile-time output flags for the active configuration."""
        return self.compile_settings.compile_flags

    @property
    def save_time(self) -> bool:
        """Whether cubie saves timestamps alongside states."""
        return self.compile_settings.save_time

    @property
    def save_counters(self) -> bool:
        """Whether cubie saves iteration counters at each save point."""
        return self.compile_settings.save_counters

    @property
    def has_time_domain_outputs(self) -> bool:
        """Whether cubie saves states, observables, or timestamps."""
        config = self.compile_settings
        save_time = config.save_time
        save_state = config.save_state
        save_observables = config.save_observables
        return save_time or save_state or save_observables

    @property
    def has_summary_outputs(self) -> bool:
        """Whether cubie summarises at least one state or observable."""
        config = self.compile_settings
        return config.summarise_state or config.summarise_observables

    @property
    def saved_state_indices(self) -> NDArray[int_]:
        """Indices of states saved in time-domain output."""
        return self.compile_settings.saved_state_indices

    @property
    def saved_observable_indices(self) -> NDArray[int_]:
        """Indices of observables saved in time-domain output."""
        return self.compile_settings.saved_observable_indices

    @property
    def summarised_state_indices(self) -> NDArray[int_]:
        """Indices of states included in summary calculations."""
        return self.compile_settings.summarised_state_indices

    @property
    def summarised_observable_indices(self) -> NDArray[int_]:
        """Indices of observables included in summary calculations."""
        return self.compile_settings.summarised_observable_indices

    @property
    def n_saved_states(self) -> int:
        """Number of state variables saved in time-domain output."""
        return self.compile_settings.n_saved_states

    @property
    def n_saved_observables(self) -> int:
        """Number of observables saved in time-domain output."""
        return self.compile_settings.n_saved_observables

    @property
    def state_summaries_output_height(self) -> int:
        """Total output row count for state summaries."""
        return self.compile_settings.state_summaries_output_height

    @property
    def observable_summaries_output_height(self) -> int:
        """Total output row count for observable summaries."""
        return self.compile_settings.observable_summaries_output_height

    @property
    def summaries_buffer_height_per_var(self) -> int:
        """Summary working-buffer height per summarised variable."""
        return self.compile_settings.summaries_buffer_height_per_var

    @property
    def state_summaries_buffer_height(self) -> int:
        """Total working-buffer height for state summaries."""
        return self.compile_settings.state_summaries_buffer_height

    @property
    def observable_summaries_buffer_height(self) -> int:
        """Total working-buffer height for observable summaries."""
        return self.compile_settings.observable_summaries_buffer_height

    @property
    def summaries_output_height_per_var(self) -> int:
        """Summary output row count per summarised variable."""
        return self.compile_settings.summaries_output_height_per_var

    @property
    def output_array_heights(self) -> OutputArrayHeights:
        """Array heights for the active output configuration."""
        return OutputArrayHeights.from_output_fns(self)

    @property
    def summary_legend_per_variable(self) -> dict[int, str]:
        """Mapping from summary slot index to metric label."""
        return self.compile_settings.summary_legend_per_variable

    @property
    def summary_unit_modifications(self) -> dict[int, str]:
        """Mapping from summary slot index to unit template string."""
        return self.compile_settings.summary_unit_modifications

    @property
    def buffer_sizes_dict(self) -> dict[str, int | OutputCompileFlags]:
        """Dictionary of output buffer sizes and compile flags."""
        return self.compile_settings.buffer_sizes_dict

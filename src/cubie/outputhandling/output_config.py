"""Output configuration for solver output selection and validation.

Published Classes
-----------------
:class:`OutputCompileFlags`
    Boolean compile-time controls for CUDA output features.

    >>> flags = OutputCompileFlags(save_state=True, summarise=True)
    >>> flags.save_state
    True

:class:`OutputConfig`
    Validated configuration for solver outputs and summaries.

    >>> from numpy import float32
    >>> config = OutputConfig(
    ...     n_states=3,
    ...     n_observables=2,
    ...     saved_state_indices=[0, 1, 2],
    ...     output_types=["state"],
    ...     precision=float32,
    ... )
    >>> config.save_state
    True

Module-Level Functions
----------------------
:func:`_indices_validator`
    Validate index arrays for bounds and uniqueness (internal).

See Also
--------
:class:`~cubie.outputhandling.output_functions.OutputFunctions`
    Factory in which cubie compiles CUDA callbacks from this
    configuration.
:class:`~cubie.CUDAFactory.CUDAFactoryConfig`
    Parent configuration class for precision and config hashing.
"""

from typing import Any, List, Tuple, Union, Optional, Sequence
from warnings import warn

from attrs import (
    cmp_using as attrs_cmp_using,
    Factory as attrsFactory,
    field,
    frozen,
)
from attrs.validators import instance_of as attrsval_instance_of
from numpy import (
    any as np_any,
    array as np_array,
    array_equal as np_array_equal,
    asarray as np_asarray,
    int32 as np_int32,
    ndarray,
    unique as np_unique,
)
from numpy.typing import NDArray

from cubie._utils import opt_gttype_validator, PrecisionDType
from cubie.CUDAFactory import (
    CUDAFactoryConfig,
    _CubieConfigBase,
    build_config,
)
from cubie.outputhandling.summarymetrics import summary_metrics


def _indices_validator(
    array: Optional[NDArray[np_int32]], max_index: int
) -> None:
    """Validate an index array for dtype, bounds, and uniqueness.

    Parameters
    ----------
    array
        Array of indices to validate, or ``None``.
    max_index
        Exclusive upper bound for valid indices.

    Raises
    ------
    TypeError
        If ``array`` is not an ``int32`` NumPy array.
    ValueError
        If any index is negative, at least ``max_index``, or
        duplicated.
    """
    if array is not None:
        if not isinstance(array, ndarray) or array.dtype != np_int32:
            raise TypeError("Index array must be a numpy array of integers.")

        if np_any((array < 0) | (array >= max_index)):
            raise ValueError(f"Indices must be in the range [0, {max_index})")

        unique_array, duplicate_count = np_unique(array, return_counts=True)
        duplicates = unique_array[duplicate_count > 1]
        if len(duplicates) > 0:
            raise ValueError(f"Duplicate indices found: {duplicates.tolist()}")


def _output_types_converter(value: Any) -> Tuple[str, ...]:
    """Normalise output type specifications to a tuple of strings."""
    if value is None:
        return tuple()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise TypeError(
        f"Output types must be a list or tuple of strings, "
        f"or a single string. Got {type(value)}"
    )


def _index_array_converter(value: Any) -> NDArray[np_int32]:
    """Copy index specifications into an owned read-only int array."""
    if value is None:
        value = []
    array = np_array(value, dtype=np_int32)
    array.setflags(write=False)
    return array


def _parse_output_types(
    output_types: Tuple[str, ...],
) -> tuple[dict[str, bool], Tuple[str, ...]]:
    """Parse output type names into save flags and summary types.

    Parameters
    ----------
    output_types
        Output type names to parse.

    Returns
    -------
    tuple[dict[str, bool], tuple[str, ...]]
        Flags for ``"state"``, ``"observables"``, ``"time"``, and
        ``"iteration_counters"``, paired with the summary metric
        identifiers in declaration order. When you pass an unrecognised
        name, cubie emits a warning and ignores it.
    """
    direct_types = ("state", "observables", "time", "iteration_counters")
    flags = {name: name in output_types for name in direct_types}
    summary_types = []
    for output_type in output_types:
        if any(
            output_type.startswith(name)
            for name in summary_metrics.implemented_metrics
        ):
            summary_types.append(output_type)
        elif output_type not in direct_types:
            warn(
                f"Summary type '{output_type}' is not implemented. "
                f"Ignoring."
            )
    return flags, tuple(summary_types)


@frozen
class OutputCompileFlags(_CubieConfigBase):
    """Boolean compile-time controls for CUDA output features.

    Attributes
    ----------
    save_state
        Whether cubie saves state variables. The default is ``False``.
    save_observables
        Whether cubie saves observable variables. The default is
        ``False``.
    summarise
        Whether cubie computes any summary statistics. The default is
        ``False``.
    summarise_observables
        Whether cubie computes summaries for observables. The default
        is ``False``.
    summarise_state
        Whether cubie computes summaries for state variables. The
        default is ``False``.
    save_counters
        Whether cubie saves iteration counters. The default is
        ``False``.
    """

    save_state: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    save_observables: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    summarise: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    summarise_observables: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    summarise_state: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    save_counters: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()


@frozen
class OutputConfig(CUDAFactoryConfig):
    """Validated configuration for solver outputs and summaries.

    Parameters
    ----------
    precision
        Floating-point precision for output calculations.
    n_states
        Total number of state variables in the system.
    n_observables
        Total number of observable variables in the system.
    saved_state_indices
        Indices of state variables to save in time-domain output. When
        omitted or ``None``, cubie stores an empty ``int32`` array.
    saved_observable_indices
        Indices of observable variables to save in time-domain output.
        When omitted or ``None``, cubie stores an empty ``int32``
        array.
    summarised_state_indices
        Indices of state variables to summarise. When omitted or
        ``None``, cubie stores an empty ``int32`` array.
    summarised_observable_indices
        Indices of observable variables to summarise. When omitted or
        ``None``, cubie stores an empty ``int32`` array.
    output_types
        Requested output type names, including ``"state"``,
        ``"observables"``, ``"time"``, ``"iteration_counters"``, and
        summary metric identifiers. When omitted or ``None``, cubie
        stores an empty tuple.
    sample_summaries_every
        Time interval between summary metric samples in simulation time
        units, which cubie uses to scale finite-difference derivative
        metrics. The default is ``None``.

    Notes
    -----
    In ``__attrs_post_init__``, cubie derives the output flags and
    summary metric tuple from ``output_types``, validates every index
    array against ``n_states`` and ``n_observables``, and raises
    ``ValueError`` if no output path is enabled.
    """

    # System dimensions, used to validate indices
    _n_states: int = field(validator=attrsval_instance_of(int))
    _n_observables: int = field(validator=attrsval_instance_of(int))

    _saved_state_indices: Optional[
        Union[List[int], NDArray[np_int32]]
    ] = field(
        default=attrsFactory(list),
        converter=_index_array_converter,
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    _saved_observable_indices: Optional[
        Union[List[int], NDArray[np_int32]]
    ] = (
        field(
            default=attrsFactory(list),
            converter=_index_array_converter,
            eq=attrs_cmp_using(eq=np_array_equal),
        )
    )
    _summarised_state_indices: Optional[
        Union[List[int], NDArray[np_int32]]
    ] = (
        field(
            default=attrsFactory(list),
            converter=_index_array_converter,
            eq=attrs_cmp_using(eq=np_array_equal),
        )
    )
    _summarised_observable_indices: Optional[
        Union[List[int], NDArray[np_int32]]
    ] = field(
        default=attrsFactory(list),
        converter=_index_array_converter,
        eq=attrs_cmp_using(eq=np_array_equal),
    )

    _output_types: Tuple[str, ...] = field(
        default=attrsFactory(tuple),
        converter=_output_types_converter,
    )
    _save_state: bool = field(
        default=False, init=False, repr=False, eq=False
    )
    _save_observables: bool = field(
        default=False, init=False, repr=False, eq=False
    )
    _save_time: bool = field(
        default=False, init=False, repr=False, eq=False
    )
    _save_counters: bool = field(
        default=False, init=False, repr=False, eq=False
    )
    _summary_types: Tuple[str, ...] = field(
        default=attrsFactory(tuple), init=False, repr=False, eq=False
    )
    _sample_summaries_every: Optional[float] = field(
        default=None, validator=opt_gttype_validator(float, 0.0)
    )

    def __attrs_post_init__(self) -> None:
        """Derive output flags and validate the frozen snapshot.

        On every constructed or updated snapshot, cubie recomputes the
        derived flags from ``output_types``, validates index bounds,
        and confirms that at least one output path is enabled.
        """
        super().__attrs_post_init__()
        flags, summary_types = _parse_output_types(self._output_types)
        # Frozen attrs require object.__setattr__ to install derived
        # init=False fields on the new snapshot.
        object.__setattr__(self, "_save_state", flags["state"])
        object.__setattr__(
            self, "_save_observables", flags["observables"]
        )
        object.__setattr__(self, "_save_time", flags["time"])
        object.__setattr__(
            self, "_save_counters", flags["iteration_counters"]
        )
        object.__setattr__(self, "_summary_types", summary_types)
        self._validate_index_arrays()
        self._check_for_no_outputs()

    def _validate_index_arrays(self) -> None:
        """Validate every index array for bounds and uniqueness."""
        index_arrays = [
            self._saved_state_indices,
            self._saved_observable_indices,
            self._summarised_state_indices,
            self._summarised_observable_indices,
        ]
        maxima = [
            self._n_states,
            self._n_observables,
            self._n_states,
            self._n_observables,
        ]
        for i, array in enumerate(index_arrays):
            _indices_validator(array, maxima[i])

    def _check_for_no_outputs(self) -> None:
        """Verify that at least one output type is enabled.

        Raises
        ------
        ValueError
            If no output path is enabled.
        """
        any_output = (
            self._save_state
            or self._save_observables
            or self._save_time
            or self._save_counters
            or self.save_summaries
        )
        if not any_output:
            raise ValueError(
                "At least one output type must be enabled (state, "
                "observables, time, iteration_counters, summaries)"
            )

    def trimmed_index_updates(
        self, n_states: int, n_observables: int
    ) -> dict:
        """Return stored index arrays trimmed to new system dimensions.

        Parameters
        ----------
        n_states
            New total number of state variables.
        n_observables
            New total number of observable variables.

        Returns
        -------
        dict
            Mapping of index field names to trimmed ``int32`` arrays.
            Cubie omits any field whose indices already fit within the
            new bounds.
        """
        stored = {
            "saved_state_indices": (
                self._saved_state_indices, n_states,
            ),
            "summarised_state_indices": (
                self._summarised_state_indices, n_states,
            ),
            "saved_observable_indices": (
                self._saved_observable_indices, n_observables,
            ),
            "summarised_observable_indices": (
                self._summarised_observable_indices, n_observables,
            ),
        }
        updates = {}
        for key, (array, bound) in stored.items():
            if array is not None and array.size and (
                int(array.max()) >= bound
            ):
                updates[key] = array[array < bound]
        return updates

    @property
    def n_states(self) -> int:
        """Total number of state variables in the system."""
        return self._n_states

    @property
    def n_observables(self) -> int:
        """Total number of observable variables in the system."""
        return self._n_observables

    @property
    def save_state(self) -> bool:
        """Whether cubie saves states with non-empty indices."""
        return self._save_state and (len(self._saved_state_indices) > 0)

    @property
    def save_observables(self) -> bool:
        """Whether cubie saves observables with non-empty indices."""
        return self._save_observables and (
            len(self._saved_observable_indices) > 0
        )

    @property
    def save_time(self) -> bool:
        """Whether cubie saves timestamps alongside states."""
        return self._save_time

    @property
    def save_counters(self) -> bool:
        """Whether cubie saves iteration counters at each save point."""
        return self._save_counters

    @property
    def save_summaries(self) -> bool:
        """Whether any summary metric is configured."""
        return len(self._summary_types) > 0

    @property
    def summarise_state(self) -> bool:
        """Whether cubie summarises at least one state variable."""
        return self.save_summaries and self.n_summarised_states > 0

    @property
    def summarise_observables(self) -> bool:
        """Whether cubie summarises at least one observable variable."""
        return self.save_summaries and self.n_summarised_observables > 0

    @property
    def compile_flags(self) -> OutputCompileFlags:
        """Return compile-time output flags for this configuration.

        Returns
        -------
        OutputCompileFlags
            Boolean flags for the output paths that cubie compiles.
        """
        return OutputCompileFlags(
            save_state=self.save_state,
            save_observables=self.save_observables,
            summarise=self.save_summaries,
            summarise_observables=self.summarise_observables,
            summarise_state=self.summarise_state,
            save_counters=self.save_counters,
        )

    @property
    def saved_state_indices(self) -> NDArray[np_int32]:
        """State indices to save, or an empty array when disabled."""
        if not self._save_state:
            return np_asarray([], dtype=np_int32)
        return self._saved_state_indices

    @property
    def saved_observable_indices(self) -> NDArray[np_int32]:
        """Observable indices to save, or empty when disabled."""
        if not self._save_observables:
            return np_asarray([], dtype=np_int32)
        return self._saved_observable_indices

    @property
    def summarised_state_indices(self) -> NDArray[np_int32]:
        """State indices to summarise, or empty when disabled."""
        if not self.save_summaries:
            return np_asarray([], dtype=np_int32)
        return self._summarised_state_indices

    @property
    def summarised_observable_indices(self) -> NDArray[np_int32]:
        """Observable indices to summarise, or empty when disabled."""
        if not self.save_summaries:
            return np_asarray([], dtype=np_int32)
        return self._summarised_observable_indices

    @property
    def n_saved_states(self) -> int:
        """Return the number of state variables cubie saves.

        Returns
        -------
        int
            Length of ``saved_state_indices`` when state saving is
            enabled, or ``0`` otherwise.
        """
        return len(self._saved_state_indices) if self._save_state else 0

    @property
    def n_saved_observables(self) -> int:
        """Return the number of observable variables cubie saves.

        Returns
        -------
        int
            Length of ``saved_observable_indices`` when observable
            saving is enabled, or ``0`` otherwise.
        """
        return (
            len(self._saved_observable_indices)
            if self._save_observables
            else 0
        )

    @property
    def n_summarised_states(self) -> int:
        """Return the number of state variables cubie summarises.

        Returns
        -------
        int
            Length of ``summarised_state_indices`` when summaries are
            enabled, or ``0`` otherwise.
        """
        return (
            len(self._summarised_state_indices) if self.save_summaries else 0
        )

    @property
    def n_summarised_observables(self) -> int:
        """Return the number of observable variables cubie summarises.

        Returns
        -------
        int
            Length of ``summarised_observable_indices`` when summaries
            are enabled, or ``0`` otherwise.
        """
        return (
            len(self._summarised_observable_indices)
            if self.save_summaries
            else 0
        )

    @property
    def summary_types(self) -> Tuple[str, ...]:
        """Summary metric identifiers in declaration order."""
        return self._summary_types

    @property
    def summary_legend_per_variable(self) -> dict[int, str]:
        """Return a mapping from summary slot index to metric label.

        Returns
        -------
        dict[int, str]
            Per-variable summary slot indices mapped to their metric
            names, or an empty dictionary when summaries are disabled.
        """
        if not self._summary_types:
            return {}
        legend_tuple = summary_metrics.legend(self._summary_types)
        legend_dict = dict(zip(range(len(legend_tuple)), legend_tuple))
        return legend_dict

    @property
    def summary_unit_modifications(self) -> dict[int, str]:
        """Return a mapping from summary slot index to unit template.

        Returns
        -------
        dict[int, str]
            Per-variable summary slot indices mapped to their unit
            modification strings, or an empty dictionary when summaries
            are disabled.
        """
        if not self._summary_types:
            return {}
        unit_mod_tuple = summary_metrics.unit_modifications(
            self._summary_types
        )
        unit_mod_dict = dict(zip(range(len(unit_mod_tuple)), unit_mod_tuple))
        return unit_mod_dict

    @property
    def sample_summaries_every(self) -> Optional[float]:
        """Time interval between summary metric samples."""
        return self._sample_summaries_every

    @property
    def summaries_buffer_height_per_var(self) -> int:
        """Return the summary working-buffer height per variable.

        Returns
        -------
        int
            Number of working buffer slots cubie reserves per
            summarised variable.
        """
        if not self.summary_types:
            return 0
        # Convert summary_types set to list for summarymetrics
        summary_list = list(self._summary_types)
        total_buffer_size = summary_metrics.summaries_buffer_height(
            summary_list
        )
        return total_buffer_size

    @property
    def summaries_output_height_per_var(self) -> int:
        """Return the summary output height per variable.

        Returns
        -------
        int
            Number of summary output rows cubie reserves per summarised
            variable.
        """
        if not self._summary_types:
            return 0
        # Convert summary_types tuple to list for summarymetrics
        summary_list = list(self._summary_types)
        total_output_size = summary_metrics.summaries_output_height(
            summary_list
        )
        return total_output_size

    @property
    def state_summaries_buffer_height(self) -> int:
        """Return the total working-buffer height for state summaries.

        Returns
        -------
        int
            Total working buffer slots across all summarised states.
        """
        return self.summaries_buffer_height_per_var * self.n_summarised_states

    @property
    def observable_summaries_buffer_height(self) -> int:
        """Return the working-buffer height for observable summaries.

        Returns
        -------
        int
            Total working buffer slots across all summarised
            observables.
        """
        return (
            self.summaries_buffer_height_per_var
            * self.n_summarised_observables
        )

    @property
    def total_summary_buffer_size(self) -> int:
        """Return the combined state and observable summary buffer size.

        Returns
        -------
        int
            Total working buffer slots for all state and observable
            summaries.
        """
        return (
            self.state_summaries_buffer_height
            + self.observable_summaries_buffer_height
        )

    @property
    def state_summaries_output_height(self) -> int:
        """Return the total output height for state summaries.

        Returns
        -------
        int
            Total output rows across all summarised states.
        """
        return self.summaries_output_height_per_var * self.n_summarised_states

    @property
    def observable_summaries_output_height(self) -> int:
        """Return the total output height for observable summaries.

        Returns
        -------
        int
            Total output rows across all summarised observables.
        """
        return (
            self.summaries_output_height_per_var
            * self.n_summarised_observables
        )

    @property
    def n_counters(self) -> int:
        """Width of the per-save iteration-counter row (4 or 0)."""
        return 4 if self._save_counters else 0

    @property
    def buffer_sizes_dict(self) -> dict[str, int | OutputCompileFlags]:
        """Return output buffer sizes and compile flags as a dict."""
        return {
            "n_saved_states": self.n_saved_states,
            "n_saved_observables": self.n_saved_observables,
            "n_summarised_states": self.n_summarised_states,
            "n_summarised_observables": self.n_summarised_observables,
            "state_summaries_buffer_height": (
                self.state_summaries_buffer_height
            ),
            "observable_summaries_buffer_height": (
                self.observable_summaries_buffer_height
            ),
            "total_summary_buffer_size": self.total_summary_buffer_size,
            "state_summaries_output_height": (
                self.state_summaries_output_height
            ),
            "observable_summaries_output_height": (
                self.observable_summaries_output_height
            ),
            "compile_flags": self.compile_flags,
            "n_counters": self.n_counters,
        }

    @property
    def output_types(self) -> Tuple[str, ...]:
        """Configured output type names in declaration order."""
        return self._output_types

    @classmethod
    def from_loop_settings(
        cls,
        output_types: List[str],
        precision: PrecisionDType,
        saved_state_indices: Union[
            Sequence[int], NDArray[np_int32], None
        ] = None,
        saved_observable_indices: Union[
            Sequence[int], NDArray[np_int32], None
        ] = None,
        summarised_state_indices: Union[
            Sequence[int], NDArray[np_int32], None
        ] = None,
        summarised_observable_indices: Union[
            Sequence[int], NDArray[np_int32], None
        ] = None,
        n_states: int = 0,
        n_observables: int = 0,
        sample_summaries_every: Optional[float] = 0.01,
        **compile_flags: object,
    ) -> "OutputConfig":
        """Build an output configuration from integrator settings.

        Parameters
        ----------
        output_types
            Output type names including ``"state"``, ``"observables"``,
            ``"time"``, ``"iteration_counters"``, and summary metric
            identifiers such as ``"max"`` or ``"rms"``.
        precision
            Floating-point precision for output calculations.
        saved_state_indices
            Indices of states to save in time-domain output. When
            ``None``, cubie uses an empty ``int32`` array.
        saved_observable_indices
            Indices of observables to save in time-domain output. When
            ``None``, cubie uses an empty ``int32`` array.
        summarised_state_indices
            Indices of states for summary calculations. When ``None``,
            cubie uses an empty ``int32`` array.
        summarised_observable_indices
            Indices of observables for summary calculations. When
            ``None``, cubie uses an empty ``int32`` array.
        n_states
            Total number of state variables in the system. The default
            is ``0``.
        n_observables
            Total number of observable variables in the system. The
            default is ``0``.
        sample_summaries_every
            Time interval between summary metric samples in simulation
            time units, which cubie uses to scale finite-difference
            derivative metrics. The default is ``0.01``.
        **compile_flags
            Unroll and JIT flag overrides forwarded to
            :class:`OutputConfig`.

        Returns
        -------
        OutputConfig
            Validated frozen output configuration.

        Notes
        -----
        Cubie converts any ``None`` index sequence into an empty
        ``int32`` array before constructing the frozen
        :class:`OutputConfig`.
        """
        # Set boolean compile flags for output types
        output_types = list(output_types)

        # Convert None index inputs into empty arrays before building
        # the frozen OutputConfig.
        if saved_state_indices is None:
            saved_state_indices = np_asarray([], dtype=np_int32)
        if saved_observable_indices is None:
            saved_observable_indices = np_asarray([], dtype=np_int32)
        if summarised_state_indices is None:
            summarised_state_indices = np_asarray([], dtype=np_int32)
        if summarised_observable_indices is None:
            summarised_observable_indices = np_asarray([], dtype=np_int32)

        return build_config(
            cls,
            required={
                "n_states": n_states,
                "n_observables": n_observables,
                "saved_state_indices": saved_state_indices,
                "saved_observable_indices": saved_observable_indices,
                "summarised_state_indices": summarised_state_indices,
                "summarised_observable_indices": (
                    summarised_observable_indices
                ),
                "output_types": output_types,
                "sample_summaries_every": sample_summaries_every,
                "precision": precision,
            },
            **compile_flags,
        )

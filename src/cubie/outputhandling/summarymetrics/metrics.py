"""Infrastructure for registering and dispatching CUDA summary metrics.

Published Classes
-----------------
:class:`MetricFuncCache`
    Cache container holding compiled update and save device functions.

:class:`MetricConfig`
    Compile configuration for summary metrics.

:class:`SummaryMetric`
    Abstract base class for summary metrics. Subclasses implement
    :meth:`build` to return compiled CUDA device functions.

:class:`SummaryMetrics`
    Registry and dispatcher for buffer sizing, legends, combined
    metric substitution, and compiled device functions.

    >>> from numpy import float32
    >>> registry = SummaryMetrics(precision=float32)
    >>> registry.implemented_metrics
    []

Module-Level Functions
----------------------
:func:`register_metric`
    Decorator that instantiates and registers a metric class.

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactory`
    Base factory for compilation and cache management.
:mod:`~cubie.outputhandling.summarymetrics`
    Package that creates :data:`summary_metrics` and registers
    built-in metrics.
"""

from typing import Any, Callable, Optional, Union
from warnings import warn
from abc import abstractmethod
from attrs import define, field, frozen
from attrs.validators import instance_of, optional as val_optional

from cubie._utils import (
    gttype_validator,
    PrecisionDType,
    precision_converter,
    precision_validator,
)
from cubie.CUDAFactory import (
    CUDAFactory,
    CUDAFactoryConfig,
    CUDADispatcherCache,
)


@define
class MetricFuncCache(CUDADispatcherCache):
    """Hold compiled update and save CUDA device functions for a metric.

    Attributes
    ----------
    update_fn
        Compiled CUDA device function called at each summary sample.
    save_fn
        Compiled CUDA device function called at the end of each window.
    """

    update_fn: Callable = field(default=None)
    save_fn: Callable = field(default=None)


@frozen
class MetricConfig(CUDAFactoryConfig):
    """Store compile-time settings for a summary metric.

    Attributes
    ----------
    sample_summaries_every
        Time spacing between summary samples, used by derivative
        metrics to scale finite differences. Defaults to ``0.01``.
    precision
        Floating-point dtype for metric calculations.
    """

    _sample_summaries_every: float = field(
        default=0.01, validator=val_optional(gttype_validator(float, 0.0))
    )

    @property
    def sample_summaries_every(self) -> float:
        """Return the time interval between summary samples."""
        return self._sample_summaries_every


def register_metric(registry: "SummaryMetrics") -> Callable:
    """Return a decorator that instantiates and registers a metric.

    Parameters
    ----------
    registry
        Registry to add the metric to.

    Returns
    -------
    Callable
        Decorator that instantiates the wrapped
        :class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric`
        subclass with ``registry.precision`` and registers it.

    Notes
    -----
    The decorator instantiates the class immediately when the class
    definition runs, so importing the metric's module registers it.
    """

    def decorator(cls):
        instance = cls(registry.precision)
        registry.register_metric(instance)
        return cls

    return decorator


class SummaryMetric(CUDAFactory):
    """Abstract base class for CUDA summary metrics.

    Define a custom GPU summary metric by subclassing this class,
    implementing :meth:`build`, and decorating the subclass with
    :func:`~cubie.outputhandling.summarymetrics.register_metric` so its
    ``name`` is recognised in ``output_types``.

    Attributes
    ----------
    buffer_size
        Number of working buffer slots per variable, or a callable
        ``f(n)`` for a parameterised metric requested as ``name[n]``.
    output_size
        Number of output elements per variable, or a callable ``f(n)``
        for a parameterised metric requested as ``name[n]``.
    name
        String identifier used in ``output_types`` and the registry.
    unit_modification
        Unit template for summary legends, using ``"[unit]"`` as the
        variable-unit placeholder.
    output_names
        Column headings for each output element in output order, or
        ``None`` to use ``name`` (single output) or numbered headings
        ``{name}_1``, ``{name}_2``, ... (multiple outputs).
    update_fn
        Compiled CUDA device function called at each summary sample.
    save_fn
        Compiled CUDA device function called at the end of each window.

    Notes
    -----
    Your :meth:`build` method must return a :class:`MetricFuncCache`
    whose device functions have the signatures
    ``update(value, buffer, current_index, customisable_variable)`` and
    ``save(buffer, output_array, summarise_every,
    customisable_variable)``.
    """

    def __init__(
        self,
        buffer_size: Union[int, Callable],
        output_size: Union[int, Callable],
        name: str,
        precision: PrecisionDType,
        unit_modification: str = "[unit]",
        sample_summaries_every: float = 0.01,
        output_names: Optional[list] = None,
    ) -> None:
        """Initialise metadata and compile settings for a metric.

        Parameters
        ----------
        buffer_size
            Number of per-variable working slots, or a callable
            accepting the integer metric parameter.
        output_size
            Number of per-variable output elements, or a callable
            accepting the integer metric parameter.
        name
            String identifier used for registration and
            ``output_types``.
        precision
            Floating-point dtype for metric calculations.
        unit_modification
            Unit template for summary legends, with ``"[unit]"`` as
            placeholder. Defaults to ``"[unit]"``.
        sample_summaries_every
            Time interval between summary samples. Defaults to
            ``0.01``.
        output_names
            Column headings for each output element in output order, or
            ``None`` to use default naming.

        Raises
        ------
        ValueError
            If ``output_names`` is provided with a fixed integer
            ``output_size`` and their lengths differ.
        """

        super().__init__()
        self.buffer_size = buffer_size
        self.output_size = output_size
        self.name = name
        self.unit_modification = unit_modification
        if (
            output_names is not None
            and not callable(output_size)
            and len(output_names) != output_size
        ):
            raise ValueError(
                f"Metric '{name}': output_names has "
                f"{len(output_names)} entries but output_size is "
                f"{output_size}."
            )
        self.output_names = output_names

        # Instantiate empty settings object for CUDAFactory compatibility
        self.setup_compile_settings(
            MetricConfig(
                sample_summaries_every=sample_summaries_every,
                precision=precision,
            )
        )

    @abstractmethod
    def build(self) -> MetricFuncCache:
        """Compile and return the metric's CUDA device functions.

        Returns
        -------
        MetricFuncCache
            Container holding ``update_fn`` and ``save_fn``.

        Notes
        -----
        Both callbacks should be decorated with
        ``@cuda.jit(device=True, inline=True, **self.jit_kwargs)`` and
        use the signatures
        ``update(value, buffer, current_index, customisable_variable)``
        and ``save(buffer, output_array, summarise_every,
        customisable_variable)``.
        """

        pass

    @property
    def update_fn(self) -> Callable:
        """Return the compiled CUDA device update function."""

        return self.get_cached_output("update_fn")

    @property
    def save_fn(self) -> Callable:
        """Return the compiled CUDA device save function."""

        return self.get_cached_output("save_fn")


@define
class SummaryMetrics:
    """Register metrics and dispatch sizing, legends, and callbacks.

    Parses requested metric strings (including bracketed parameters
    such as ``"peaks[5]"``), substitutes combined metrics when matching
    individual metrics are requested together, and supplies buffer
    layouts and compiled device functions.

    Parameters
    ----------
    precision
        Floating-point dtype used when registering new metrics and
        propagated via
        :meth:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetrics.update`.
    """

    precision: PrecisionDType = field(
        validator=precision_validator, converter=precision_converter
    )
    _names: list[str] = field(
        validator=instance_of(list), factory=list, init=False
    )
    _buffer_sizes: dict[str, Union[int, Callable]] = field(
        validator=instance_of(dict),
        factory=dict,
        init=False,
    )
    _output_sizes: dict[str, Union[int, Callable]] = field(
        validator=instance_of(dict),
        factory=dict,
        init=False,
    )
    _output_names: dict[str, Optional[list]] = field(
        validator=instance_of(dict),
        factory=dict,
        init=False,
    )
    _metric_objects = field(
        validator=instance_of(dict), factory=dict, init=False
    )
    _params: dict[str, Optional[Any]] = field(
        validator=instance_of(dict),
        factory=dict,
        init=False,
    )
    _combined_metrics: dict[frozenset[str], str] = field(
        validator=instance_of(dict),
        factory=dict,
        init=False,
    )

    def __attrs_post_init__(self) -> None:
        """Initialise the parameter cache and combined-metric map."""

        self._params = {}
        # Define combined metrics registry:
        # Maps frozenset of individual metrics to the combined metric name
        # Only combine when ALL constituent parts are requested
        # This ensures user gets exactly what they requested
        self._combined_metrics = {
            frozenset(["mean", "std", "rms"]): "mean_std_rms",
            frozenset(["mean", "std"]): "mean_std",
            frozenset(["std", "rms"]): "std_rms",
            frozenset(["max", "min"]): "extrema",
            frozenset(["dxdt_max", "dxdt_min"]): "dxdt_extrema",
            frozenset(["d2xdt2_max", "d2xdt2_min"]): "d2xdt2_extrema",
        }

    def update(self, **kwargs) -> set[str]:
        """Update compile settings on every registered metric.

        Parameters
        ----------
        **kwargs
            Compile settings to forward to each registered metric (for
            example, ``sample_summaries_every=0.02``,
            ``precision=np.float64``).

        Returns
        -------
        set[str]
            Setting names recognised by at least one registered metric.

        Notes
        -----
        Updates each registered metric with ``silent=True``.
        """
        if "precision" in kwargs:
            self.precision = kwargs["precision"]
        recognised = set()
        for metric in self._metric_objects.values():
            recognised |= metric.update(kwargs, silent=True)
        return recognised

    def register_metric(self, metric: SummaryMetric) -> None:
        """Add a summary metric to the registry.

        Parameters
        ----------
        metric
            Metric instance to register under ``metric.name``.

        Raises
        ------
        ValueError
            If a metric with the same name is already registered.
        """

        if metric.name in self._names:
            raise ValueError(f"Metric '{metric.name}' is already registered.")

        self._names.append(metric.name)
        self._buffer_sizes[metric.name] = metric.buffer_size
        self._output_sizes[metric.name] = metric.output_size
        self._output_names[metric.name] = metric.output_names
        self._metric_objects[metric.name] = metric
        self._params[metric.name] = 0

    def _apply_combined_metrics(self, request: list[str]) -> list[str]:
        """Replace matching groups of metrics with combined metrics.

        Parameters
        ----------
        request
            Parsed metric names to check for combined substitutions.

        Returns
        -------
        list[str]
            Metric names with larger matching combinations substituted
            first, preserving the order of first appearance.
        """
        result = []
        used = set()

        # Sort by size (descending) to prefer larger combinations
        sorted_combinations = sorted(
            self._combined_metrics.items(),
            key=lambda x: len(x[0]),
            reverse=True,
        )

        # Process each metric in the original request order
        for metric in request:
            if metric in used:
                # Already processed as part of a combination
                continue

            # Check if this metric is part of any combination
            combined_found = False
            for metric_set, combined_name in sorted_combinations:
                if metric in metric_set and metric_set.issubset(request):
                    # Check if combined metric is registered and not already
                    # used
                    if (
                        combined_name in self._names
                        and combined_name not in result
                    ):
                        result.append(combined_name)
                        used.update(metric_set)
                        # Add parameter entry for combined metric (always 0)
                        self._params[combined_name] = 0
                        combined_found = True
                        break

            if not combined_found:
                # No combination found, add the metric as-is
                result.append(metric)
                used.add(metric)

        return result

    def preprocess_request(self, request: list[str]) -> list[str]:
        """Parse parameters, substitute combined metrics, and validate.

        Parameters
        ----------
        request
            Metric specification strings, optionally with ``[param]``
            suffixes.

        Returns
        -------
        list[str]
            Registered metric names after parameter parsing and
            combined-metric substitution.

        Notes
        -----
        Warns and skips any metric name that is not registered.
        """
        clean_request = self.parse_string_for_params(request)

        # Apply combined metric substitutions
        clean_request = self._apply_combined_metrics(clean_request)

        # Validate that all metrics exist and filter out unregistered ones
        validated_request = []
        for metric in clean_request:
            if metric not in self._names:
                warn(
                    f"Metric '{metric}' is not registered. Skipping.",
                    stacklevel=2,
                )
            else:
                validated_request.append(metric)
        return validated_request

    @property
    def implemented_metrics(self) -> list[str]:
        """Return the names of all registered summary metrics."""

        return self._names

    def summaries_buffer_height(
        self,
        output_types_requested: list[str],
    ) -> int:
        """Return the total working-buffer slots needed per variable.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        int
            Total working-buffer slots per variable across the
            requested metrics.
        """
        parsed_request = self.preprocess_request(output_types_requested)

        offset = 0
        for metric in parsed_request:
            size = self._get_size(metric, self._buffer_sizes)
            offset += size
        return offset

    def buffer_offsets(
        self,
        output_types_requested: list[str],
    ) -> tuple[int, ...]:
        """Return starting working-buffer offsets for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[int, ...]
            Starting buffer offset for each resolved metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)

        offset = 0
        offsets_dict = {}
        for metric in parsed_request:
            offsets_dict[metric] = offset
            size = self._get_size(metric, self._buffer_sizes)
            offset += size
        return tuple(offsets_dict[metric] for metric in parsed_request)

    def buffer_sizes(
        self,
        output_types_requested: list[str],
    ) -> tuple[int, ...]:
        """Return working-buffer slot counts for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[int, ...]
            Working-buffer size for each resolved metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        return tuple(
            self._get_size(metric, self._buffer_sizes)
            for metric in parsed_request
        )

    def output_offsets(
        self,
        output_types_requested: list[str],
    ) -> tuple[int, ...]:
        """Return starting output-array offsets for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[int, ...]
            Starting output offset for each resolved metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)

        offset = 0
        offsets_dict = {}
        for metric in parsed_request:
            offsets_dict[metric] = offset
            size = self._get_size(metric, self._output_sizes)
            offset += size
        return tuple(offsets_dict[metric] for metric in parsed_request)

    def summaries_output_height(
        self,
        output_types_requested: list[str],
    ) -> int:
        """Return the total output elements needed per variable.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        int
            Total output elements per variable across the requested
            metrics.
        """
        parsed_request = self.preprocess_request(output_types_requested)

        total_size = 0
        for metric in parsed_request:
            size = self._get_size(metric, self._output_sizes)
            total_size += size
        return total_size

    def _get_size(
        self,
        metric_name: str,
        size_dict: dict[str, Union[int, Callable]],
    ) -> int:
        """Evaluate a fixed or parameterised metric size.

        Parameters
        ----------
        metric_name
            Registered name of the metric to look up.
        size_dict
            Mapping from metric name to an integer size or a callable
            of the parsed integer parameter.

        Returns
        -------
        int
            Resolved size for the metric.

        Warnings
        --------
        UserWarning
            Issued when a callable size is evaluated with parameter
            ``0``.
        """
        size = size_dict.get(metric_name)
        if callable(size):
            param = self._params.get(metric_name)
            if param == 0:
                warn(
                    f"Metric '{metric_name}' has a callable size "
                    f"but parameter is set to 0. This results in a size"
                    "of 0, which is likely not what you want",
                    UserWarning,
                    stacklevel=2,
                )
            return size(param)

        return size

    def legend(self, output_types_requested: list[str]) -> list[str]:
        """Return column headings for requested summary metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        list[str]
            Column headings for each output element, in order.

        Notes
        -----
        Uses ``output_names`` directly when a metric declares them.
        Otherwise, uses the metric name for a single output, and
        numbered headings (``{name}_1``, ``{name}_2``, ...) for
        multiple outputs.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        headings = []

        for metric in parsed_request:
            output_size = self._get_size(metric, self._output_sizes)
            declared_names = self._output_names.get(metric)

            if declared_names is not None:
                headings.extend(declared_names)
            elif output_size == 1:
                headings.append(metric)
            else:
                for i in range(output_size):
                    headings.append(f"{metric}_{i + 1}")

        return headings

    def unit_modifications(
        self, output_types_requested: list[str]
    ) -> list[str]:
        """Return unit-modification templates for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        list[str]
            One unit-modification string per output element, in order.
            For multi-output metrics, repeats the metric's template for
            each element.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        modifications = []

        for metric in parsed_request:
            output_size = self._get_size(metric, self._output_sizes)
            unit_mod = self._metric_objects[metric].unit_modification

            for _ in range(output_size):
                modifications.append(unit_mod)

        return modifications

    def output_sizes(
        self,
        output_types_requested: list[str],
    ) -> tuple[int, ...]:
        """Return output element counts for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[int, ...]
            Output size for each resolved metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        return tuple(
            self._get_size(metric, self._output_sizes)
            for metric in parsed_request
        )

    def save_functions(
        self,
        output_types_requested: list[str],
    ) -> tuple[Callable, ...]:
        """Return compiled CUDA save functions for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[Callable, ...]
            Compiled CUDA device save function for each resolved
            metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        # Retrieve device functions from metric objects at call time
        return tuple(
            self._metric_objects[metric].save_fn
            for metric in parsed_request
        )

    def update_functions(
        self,
        output_types_requested: list[str],
    ) -> tuple[Callable, ...]:
        """Return compiled CUDA update functions for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[Callable, ...]
            Compiled CUDA device update function for each resolved
            metric, in order.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        # Retrieve device functions from metric objects at call time
        return tuple(
            self._metric_objects[metric].update_fn
            for metric in parsed_request
        )

    def params(self, output_types_requested: list[str]) -> tuple[Any, ...]:
        """Return parsed integer parameters for requested metrics.

        Parameters
        ----------
        output_types_requested
            Requested metric strings.

        Returns
        -------
        tuple[Any, ...]
            Parsed parameter for each resolved metric, or ``0`` for
            metrics without a bracketed parameter.
        """
        parsed_request = self.preprocess_request(output_types_requested)
        return tuple(self._params[metric] for metric in parsed_request)

    def parse_string_for_params(self, dirty_request: list[str]) -> list[str]:
        """Strip ``[param]`` suffixes and store parsed values.

        Parameters
        ----------
        dirty_request
            Metric specifications that may include integer ``[param]``
            suffixes such as ``"peaks[5]"``.

        Returns
        -------
        list[str]
            Metric names with any bracketed parameter removed.

        Raises
        ------
        ValueError
            If a bracketed parameter cannot be parsed as an integer.
        """
        clean_request = []
        self._params = {}
        for string in dirty_request:
            if "[" in string:
                name, param_part = string.split("[", 1)
                param_str = param_part.split("]")[0]

                try:
                    param_value = int(param_str)
                except ValueError:
                    raise ValueError(
                        f"Parameter in '{string}' must be an integer."
                    )

                self._params[name] = param_value
                clean_request.append(name)
            else:
                clean_request.append(string)
                self._params[string] = 0

        return clean_request

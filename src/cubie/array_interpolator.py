"""Piecewise polynomial interpolation of array-driven forcing terms.

Published Classes
-----------------
:class:`DriverSamples`
    Uniformly sampled driver series and their time base for the
    ``drivers`` setting of a :class:`~cubie.batchsolving.solver.Solver`.

:class:`ArrayInterpolatorConfig`
    Configuration container describing an input-array interpolation
    problem (order, wrap, boundary condition, samples).

:class:`ArrayInterpolator`
    CUDAFactory that computes spline coefficients from sampled driver
    arrays and compiles CUDA device functions for on-device evaluation.

    >>> from numpy import float64, linspace, pi, sin
    >>> from cubie.array_interpolator import (
    ...     ArrayInterpolator,
    ...     DriverSamples,
    ... )
    >>> times = linspace(0, 1, 11)
    >>> drivers = DriverSamples(
    ...     {"driver_0": sin(2 * pi * times)}, time=times
    ... )
    >>> interp = ArrayInterpolator(precision=float64, drivers=drivers)
    >>> interp.num_inputs
    1

See Also
--------
~cubie.CUDAFactory.CUDAFactory
    Parent factory class.
~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel
    Primary consumer that owns an :class:`ArrayInterpolator` as
    ``driver_interpolator`` (exposed on
    :class:`~cubie.batchsolving.solver.Solver`).
"""

import math
from types import MappingProxyType
from typing import (
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    TYPE_CHECKING,
    Any,
    Tuple,
)

from numpy import (
    bool_ as np_bool,
    allclose,
    any as np_any,
    arange,
    array_equal,
    asarray,
    column_stack,
    concatenate,
    diff,
    empty,
    floating,
    full_like,
    transpose as np_transpose,
    uint32 as np_uint32,
    zeros,
    vstack,
)
from numpy.linalg import solve as np_solve
from attrs import cmp_using, define, field, fields, validators, frozen
from numba_cuda_mlir.types import int32, uint32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if
from numpy.typing import NDArray

from cubie.CUDAFactory import (
    ALL_JIT_PARAMETERS,
    ALL_UNROLL_PARAMETERS,
    CUDAFactory,
    CUDAFactoryConfig,
    CUDADispatcherCache,
    FrozenSettings,
    build_config,
)
from cubie._utils import (
    PrecisionDType,
    getype_validator,
    gttype_validator,
)
from cubie.memory import default_memmgr

if TYPE_CHECKING:
    from cubie.memory.mem_manager import MemoryManager


FloatArray = NDArray[floating]


@define
class InterpolatorCache(CUDADispatcherCache):
    """Build outputs of :class:`ArrayInterpolator`.

    Attributes
    ----------
    drivers_fn
        Device function filling the drivers buffer.
    driver_derivative_fn
        Device function filling each buffer entry's time derivative.
    coefficients
        Host ``(num_segments, num_inputs, order + 1)`` table.
    coefficients_shape
        Shape ``(num_segments, num_inputs, order + 1)`` of
        ``coefficients``.
    """

    drivers_fn: Optional[Callable] = field(default=None)
    driver_derivative_fn: Optional[Callable] = field(default=None)
    coefficients: Optional[FloatArray] = field(default=None)
    coefficients_shape: Tuple[int, int, int] = field(default=(0, 0, 0))


ALL_INTERPOLATOR_PARAMETERS = (
    frozenset({"drivers", "order", "wrap", "boundary_condition"})
    | ALL_UNROLL_PARAMETERS
    | ALL_JIT_PARAMETERS
)
"""Keyword args for the driver samples and interpolation settings."""


def _sample_converter(
    samples: Mapping[str, Any],
) -> Mapping[str, FloatArray]:
    """Return ``samples`` as a read-only mapping of owned 1-D arrays."""
    owned = {}
    for name, values in samples.items():
        try:
            array = asarray(values, dtype=float).copy()
        except (TypeError, ValueError):
            raise ValueError(
                f"Forcing array {name} could not be converted to a NumPy "
                "array."
            )
        if array.ndim != 1:
            raise ValueError(f"Forcing array {name} must be one-dimensional.")
        array.setflags(write=False)
        owned[str(name)] = array
    return MappingProxyType(owned)


def _optional_time_converter(value: Any) -> Optional[FloatArray]:
    """Return ``value`` as an owned 1-D float array, or ``None``."""
    if value is None:
        return None
    array = asarray(value, dtype=float).copy()
    if array.ndim != 1:
        raise ValueError("Time array must be one-dimensional.")
    array.setflags(write=False)
    return array


@frozen
class DriverSamples(FrozenSettings):
    """Uniformly sampled driver series and their time base.

    Parameters
    ----------
    samples
        Dict mapping each driver's name to its 1-D sample array.
    time
        Uniformly spaced sample times. Mutually exclusive with
        ``driver_sample_period`` and ``t0``.
    driver_sample_period
        Spacing between samples. Mutually exclusive with ``time``.
    t0
        Time of the first sample, set to ``0.0`` when not given.
        Mutually exclusive with ``time``.

    Attributes
    ----------
    names
        Driver names in column order.
    input_array
        Sample columns ``(num_samples, num_inputs)``.
    """

    samples: Mapping[str, FloatArray] = field(
        converter=_sample_converter, eq=False
    )
    time: Optional[FloatArray] = field(
        default=None, converter=_optional_time_converter, eq=False
    )
    driver_sample_period: Optional[float] = field(default=None)
    t0: Optional[float] = field(default=None)
    names: Tuple[str, ...] = field(init=False)
    input_array: FloatArray = field(
        init=False, eq=cmp_using(eq=array_equal)
    )

    def __attrs_post_init__(self):
        if not self.samples:
            raise ValueError("DriverSamples needs at least one driver.")
        columns = list(self.samples.values())
        if any(col.shape[0] != columns[0].shape[0] for col in columns):
            raise ValueError(
                "All forcing vectors must have the same length / be "
                "sampled on the same grid"
            )
        input_array = column_stack(columns)
        input_array.setflags(write=False)
        object.__setattr__(self, "names", tuple(self.samples))
        object.__setattr__(self, "input_array", input_array)
        period, t0 = self._resolve_time_base(input_array.shape[0])
        object.__setattr__(self, "driver_sample_period", period)
        object.__setattr__(self, "t0", t0)

    def _resolve_time_base(self, num_samples: int) -> Tuple[float, float]:
        """Return ``(driver_sample_period, t0)`` from the time base."""
        if self.time is None:
            if self.driver_sample_period is None:
                raise ValueError(
                    "Either a time array or driver_sample_period must be "
                    "provided."
                )
            period = float(self.driver_sample_period)
            t0 = 0.0 if self.t0 is None else float(self.t0)
        else:
            if self.driver_sample_period is not None or self.t0 is not None:
                raise ValueError(
                    "Only one of driver_sample_period or time should be "
                    "provided."
                )
            if self.time.shape[0] != num_samples:
                raise ValueError(
                    "Time array length must match the number of samples "
                    "in provided input vectors."
                )
            differences = diff(self.time)
            if np_any(differences <= 0.0):
                raise ValueError("Time array must be strictly increasing.")
            if not allclose(
                differences,
                full_like(differences, differences[0]),
                rtol=1e-6,
                atol=1e-6,
            ):
                raise ValueError("Time array must be uniformly spaced.")
            period = float(differences[0])
            t0 = float(self.time[0])
        if period <= 0.0:
            raise ValueError("driver_sample_period must be positive.")
        return period, t0

    def __getstate__(self) -> dict:
        """Return the pickled state with ``samples`` as a plain dict."""
        state = {
            fld.name: getattr(self, fld.name)
            for fld in fields(DriverSamples)
        }
        state["samples"] = dict(self.samples)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the state and rebuild the read-only samples view."""
        for name, value in state.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "samples", MappingProxyType(state["samples"])
        )

    def _cubie_canonical_(self) -> Tuple[Any, ...]:
        """Return canonical identity of names, time base, and count."""
        return (
            self.names,
            self.t0,
            self.driver_sample_period,
            self.num_samples,
        )

    @property
    def num_samples(self) -> int:
        """Samples per driver."""
        return int(self.input_array.shape[0])

    @property
    def num_inputs(self) -> int:
        """Number of drivers."""
        return int(self.input_array.shape[1])

    def ordered(self, names: Iterable[str]) -> "DriverSamples":
        """Return these samples with columns in the order of ``names``.

        Parameters
        ----------
        names
            Driver names defining the target column order.

        Returns
        -------
        DriverSamples
            Samples ordered by ``names`` (``self`` if already ordered).

        Raises
        ------
        ValueError
            If ``names`` do not match the sampled drivers.
        """
        names = tuple(names)
        if len(names) != len(self.names):
            raise ValueError(
                f"Number of sampled drivers ({len(self.names)}) does not "
                f"match number of drivers in system ({len(names)})."
            )
        if set(names) != set(self.names):
            raise ValueError(
                f"Sampled driver names ({set(self.names)}) do not match "
                f"drivers symbols in system ({set(names)})."
            )
        if names == self.names:
            return self
        # Pass the time base on as it was given.
        timed = self.time is not None
        return DriverSamples(
            {name: self.samples[name] for name in names},
            time=self.time,
            driver_sample_period=None if timed else self.driver_sample_period,
            t0=None if timed else self.t0,
        )


@frozen
class ArrayInterpolatorConfig(CUDAFactoryConfig):
    """Configuration describing an input-array interpolation problem.

    Attributes
    ----------
    precision : numpy.dtype
        Precision to be used when generating polynomial coefficients.
    order : int
        Polynomial order for the interpolation over each segment.
    wrap : bool
        Whether the vector should repeat or provide zero values
        outside of the sampled range.
    boundary_condition : str or None
        Boundary condition for the spline fit: ``"natural"``,
        ``"periodic"``, ``"clamped"``, or ``"not-a-knot"``. When
        ``None``, selects ``"periodic"`` if ``wrap`` is ``True`` and
        ``"clamped"`` otherwise.
    drivers : DriverSamples or None
        Sampled drivers, or ``None`` to interpolate nothing.
    n_drivers : int
        Length of the system's drivers buffer, which holds the drivers
        followed by the driver derivatives the equations read. The
        system supplies it.
    n_driver_derivatives : int
        Number of driver derivatives in the drivers buffer. The system
        supplies it.
    driver_derivatives : tuple of (int, int)
        The driver index and order of each driver derivative, in the
        order they follow the drivers in the buffer. The system
        supplies it.
    num_segments : int
        Polynomial segments in the table: samples minus one, plus two
        ghost segments for clamped non-wrapping inputs, zero with no
        inputs.
    """

    order: int = field(
        default=3,
        validator=gttype_validator(int, 0),
    )
    wrap: bool = field(
        default=True,
        validator=validators.instance_of(bool),
    )
    _boundary_condition: Optional[str] = field(
        default=None,
        validator=validators.optional(
            validators.in_({"natural", "periodic", "not-a-knot", "clamped"})
        ),
    )
    drivers: Optional[DriverSamples] = field(
        default=None,
        validator=validators.optional(
            validators.instance_of(DriverSamples)
        ),
    )
    n_drivers: int = field(default=0, validator=getype_validator(int, 0))
    n_driver_derivatives: int = field(
        default=0, validator=getype_validator(int, 0)
    )
    driver_derivatives: Tuple[Tuple[int, int], ...] = field(
        default=(),
        validator=validators.deep_iterable(
            validators.deep_iterable(
                validators.instance_of(int), validators.instance_of(tuple)
            ),
            validators.instance_of(tuple),
        ),
    )
    num_segments: int = field(default=0, init=False)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.num_inputs and self.num_samples < self.order + 1:
            raise ValueError(
                "At least order + 1 samples are required to construct"
                " splines.",
            )
        self._check_periodic(self.num_samples)
        self._check_derivative_orders()
        object.__setattr__(
            self, "num_segments", self._segment_count(self.num_samples)
        )

    def _check_derivative_orders(self) -> None:
        """Reject a driver derivative above the spline's order.

        Raises
        ------
        ValueError
            The system reads a driver derivative of higher order than
            the spline polynomial, which would make it zero
            everywhere.
        """
        for _, order in self.driver_derivatives:
            if order > self.order:
                raise ValueError(
                    f"The system reads the order-{order} time derivative "
                    f"of a driver, but an order-{self.order} spline "
                    f"supplies derivatives up to order {self.order}; "
                    f"set the interpolation order to at least {order}."
                )

    def _check_periodic(self, num_samples: int) -> None:
        """Reject periodic settings without wrap or matching ends."""
        if self.boundary_condition != "periodic":
            return
        if not self.wrap:
            raise ValueError(
                "Periodic boundary conditions require wrap=True so that "
                "the input repeats after the final segment."
            )
        if num_samples and not allclose(
            self.input_array[0], self.input_array[-1]
        ):
            raise ValueError(
                "Periodic boundary conditions require the first and "
                "last samples to match."
            )

    def _segment_count(self, num_samples: int) -> int:
        """Return the segment count the coefficient table holds."""
        if num_samples == 0:
            return 0
        pad_clamped = (not self.wrap) and (
            self.boundary_condition == "clamped"
        )
        return num_samples - 1 + (2 if pad_clamped else 0)

    @property
    def boundary_condition(self) -> str:
        """Boundary condition, derived from ``wrap`` when unset."""
        if self._boundary_condition is None:
            return "periodic" if self.wrap else "clamped"
        return self._boundary_condition

    @property
    def input_array(self) -> FloatArray:
        """Sample array of shape ``(num_samples, num_inputs)``.

        Empty ``(0, 0)`` array when no driver samples are set.
        """
        if self.drivers is None:
            return empty((0, 0))
        return self.drivers.input_array

    @property
    def num_samples(self) -> int:
        """Number of samples per input."""
        return int(self.input_array.shape[0])

    @property
    def num_inputs(self) -> int:
        """Number of sampled drivers, or 0 when no samples exist."""
        return int(self.input_array.shape[1])

    @property
    def t0(self) -> float:
        """Time of the first sample."""
        return 0.0 if self.drivers is None else self.drivers.t0

    @property
    def driver_sample_period(self) -> float:
        """Spacing between consecutive samples."""
        if self.drivers is None:
            return 1e-16
        return self.drivers.driver_sample_period


class ArrayInterpolator(CUDAFactory):
    """Factory emitting CUDA device functions for driver interpolation.

    Parameters
    ----------
    precision : ``PrecisionDType``
        Numerical precision for coefficients and evaluation.
    drivers : DriverSamples or None
        Sampled drivers, or ``None`` to interpolate nothing.
    memory_manager : :class:`~cubie.memory.mem_manager.MemoryManager`
        Memory manager used to allocate the pinned coefficients buffer.
    **settings
        ``order``, ``wrap``, ``boundary_condition``, the unroll and
        JIT flags, and the system inputs from :meth:`system_inputs`.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        drivers: Optional[DriverSamples] = None,
        memory_manager: "MemoryManager" = default_memmgr,
        **settings: Any,
    ) -> None:
        """Initialise the array interpolator."""
        super().__init__()
        self.setup_compile_settings(
            build_config(
                ArrayInterpolatorConfig,
                required={"precision": precision, "drivers": drivers},
                **settings,
            )
        )
        self._memory_manager = memory_manager

    @classmethod
    def system_inputs(cls, system: Any) -> Dict[str, Any]:
        """Return interpolator settings from a system object.

        Parameters
        ----------
        system
            ODE system providing precision, driver count, and
            driver-derivative layout.

        Returns
        -------
        dict
            The precision, the drivers-buffer length, the number of
            driver derivatives, and the driver index and order of each
            derivative.
        """
        return dict(
            precision=system.precision,
            n_drivers=system.sizes.drivers,
            n_driver_derivatives=system.sizes.driver_derivatives,
            driver_derivatives=system.driver_derivatives,
        )

    # --------------------------------------------------------------- #
    # Evaluation function machinery
    # --------------------------------------------------------------- #
    def build(self) -> InterpolatorCache:
        """Compute spline coefficients and compile device evaluators.

        Returns
        -------
        ``InterpolatorCache``
            Coefficients and evaluators, with evaluators set to
            ``None`` when there are no inputs.
        """
        coefficients = self._compute_coefficients()
        if self.num_inputs == 0:
            return InterpolatorCache(
                coefficients=coefficients,
                coefficients_shape=self.coefficients_shape,
            )
        precision = self.precision
        config = self.compile_settings
        jit_kwargs = self.jit_kwargs

        order = uint32(self.order)
        n_inputs = uint32(self.num_inputs)
        n_derivatives = uint32(config.n_driver_derivatives)
        has_derivatives = config.n_driver_derivatives > 0
        # Unroll the derivative loops fully to compile out unused
        # operations.
        always_unroll = (True, None)
        derivative_drivers = asarray(
            [driver for driver, _ in config.driver_derivatives],
            dtype=np_uint32,
        )
        resolution = precision(self.driver_sample_period)
        inv_resolution = precision(precision(1.0) / resolution)
        start_time = precision(self.t0)
        num_segments = int32(self.num_segments)
        wrap = self.wrap
        boundary_condition = self.boundary_condition
        pad_clamped = (not wrap) and (boundary_condition == "clamped")
        unroll_other_small = config.unroll.unroll_other_small
        zero_value = precision(0.0)
        evaluation_start = precision(
            start_time - (resolution if pad_clamped else precision(0.0))
        )

        def derivative_filler(
            coefficient_index, factor, is_leading_power, is_lower_power
        ):
            """Build a device function that writes driver derivatives.

            Write each driver derivative into the drivers buffer after
            the drivers.

            Parameters
            ----------
            coefficient_index, factor, is_leading_power, is_lower_power
                Horner's-rule terms from
                :meth:`_derivative_horner_terms`.

            Returns
            -------
            callable
                ``fill_derivatives(seg, tau, in_range, coefficients,
                out)``, evaluating every derivative on segment ``seg``
                at position ``tau``.
            """

            # no cover: start
            @cuda.jit(device=True, inline=True, **jit_kwargs)
            def fill_derivatives(seg, tau, in_range, coefficients, out):
                for derivative in unroll_if(
                    range(n_derivatives), always_unroll
                ):
                    driver = derivative_drivers[derivative]
                    acc = zero_value
                    for step in unroll_if(range(order + 1), always_unroll):
                        power = order - step
                        term = (
                            coefficients[
                                seg,
                                driver,
                                coefficient_index[derivative, power],
                            ]
                            * factor[derivative, power]
                        )
                        if is_leading_power[derivative, power]:
                            acc = term
                        elif is_lower_power[derivative, power]:
                            acc = acc * tau + term
                    out[n_inputs + derivative] = (
                        acc if in_range else zero_value
                    )

            # no cover: end
            return fill_derivatives

        fill_driver_derivatives = derivative_filler(
            *self._derivative_horner_terms(0)
        )
        fill_next_derivatives = derivative_filler(
            *self._derivative_horner_terms(1)
        )

        # no cover: start
        @cuda.jit(device=True, inline=True, **jit_kwargs)
        def locate(time):
            """Return segment, position, and in-range flag."""
            time = precision(time)
            scaled = (time - evaluation_start) * inv_resolution
            scaled_floor = precision(math.floor(scaled))
            # Keep the interval signed until we move it into the table,
            # because we get a negative one before the first sample.
            interval = int32(scaled_floor)
            if wrap:
                interval %= num_segments
                tau = precision(scaled - scaled_floor)
                in_range = True
            else:
                in_range = (scaled >= precision(0.0)) and (
                    scaled <= num_segments
                )
                interval = cuda.selp(interval < 0, int32(0), interval)
                interval = cuda.selp(
                    interval >= num_segments, num_segments - 1, interval
                )
                tau = precision(scaled - precision(interval))
            return uint32(interval), tau, in_range

        @cuda.jit(device=True, inline=True, **jit_kwargs)
        def evaluate_all(time, coefficients, out) -> None:
            """Fill the drivers buffer at ``time``.

            Parameters
            ----------
            time : float
                Query time.
            coefficients : device array
                Segment-major coefficients by trailing polynomial power.
            out : device array
                Drivers buffer to fill with the drivers followed by
                their derivatives.
            """
            seg, tau, in_range = locate(time)
            for input_index in unroll_if(
                range(n_inputs), unroll_other_small
            ):
                acc = coefficients[seg, input_index, order]
                # Horner's rule below the top power, down to 0.
                for step in unroll_if(range(order), unroll_other_small):
                    k = order - 1 - step
                    acc = acc * tau + coefficients[seg, input_index, k]
                out[input_index] = acc if in_range else zero_value
            if has_derivatives:
                fill_driver_derivatives(seg, tau, in_range, coefficients, out)

        @cuda.jit(device=True, inline=True, **jit_kwargs)
        def evaluate_time_derivative(time, coefficients, out) -> None:
            """Fill the time derivative of each drivers-buffer entry.

            Parameters
            ----------
            time : float
                Query time.
            coefficients : device array
                Segment-major coefficients by trailing polynomial power.
            out : device array
                Buffer to fill with the time derivatives of the drivers,
                followed by those of the driver derivatives, which are
                one order higher.
            """
            seg, tau, in_range = locate(time)
            for input_index in unroll_if(
                range(n_inputs), unroll_other_small
            ):
                acc = precision(order) * coefficients[seg, input_index, order]
                # Horner's rule below the top power, down to 1.
                for step in unroll_if(range(order - 1), unroll_other_small):
                    k = order - 1 - step
                    acc = acc * tau + precision(k) * (
                        coefficients[seg, input_index, k]
                    )
                out[input_index] = (
                    acc * inv_resolution if in_range else zero_value
                )
            if has_derivatives:
                fill_next_derivatives(seg, tau, in_range, coefficients, out)

        # no cover: end
        cache = InterpolatorCache(
            drivers_fn=evaluate_all,
            driver_derivative_fn=evaluate_time_derivative,
            coefficients=coefficients,
            coefficients_shape=self.coefficients_shape,
        )
        return cache

    @property
    def drivers_fn(self) -> Optional[Callable]:
        """Device evaluator for all inputs, or ``None`` if empty."""
        return self.get_cached_output("drivers_fn")

    @property
    def driver_derivative_fn(self) -> Optional[Callable]:
        """Device time-derivative evaluator, or ``None`` if empty."""
        return self.get_cached_output("driver_derivative_fn")

    @property
    def coefficients(self) -> FloatArray:
        """Host coefficient table matching the compiled evaluators."""
        return self.get_cached_output("coefficients")

    @property
    def coefficients_shape(self) -> Tuple[int, int, int]:
        """Coefficient layout captured by the device evaluators."""
        return (self.num_segments, self.num_inputs, self.order + 1)

    # --------------------------------------------------------------- #
    # Inspection interface
    # --------------------------------------------------------------- #
    def get_interpolated(
        self,
        eval_times: NDArray[floating],
    ) -> NDArray[floating]:
        """Evaluate the interpolated drivers on the device.

        Parameters
        ----------
        eval_times
            One-dimensional array of query times.

        Returns
        -------
        numpy.ndarray
            Interpolated driver values with shape ``(len(eval_times),
            num_inputs)``.

        Raises
        ------
        ValueError
            If ``eval_times`` is not one-dimensional.
        """

        times = asarray(eval_times, dtype=self.precision)
        if times.ndim != 1:
            raise ValueError("eval_times must be one-dimensional.")

        num_points = times.size
        if num_points == 0 or self.num_inputs == 0:
            return empty((num_points, self.num_inputs), dtype=self.precision)

        coefficients = self.coefficients
        device_eval = self.drivers_fn
        num_times = uint32(num_points)

        # no cover: start
        @cuda.jit(**self.jit_kwargs)
        def _evaluate_kernel(times_device, coefficients_device, out_device):
            idx = uint32(cuda.grid(1))
            if idx < num_times:
                device_eval(
                    times_device[idx],
                    coefficients_device,
                    out_device[idx],
                )

        # no cover: end

        stream = default_memmgr.get_group_stream()
        times_device = cuda.to_device(times, stream=stream)
        coefficients_device = cuda.to_device(coefficients, stream=stream)
        out_device = cuda.device_array(
            (num_points, self.compile_settings.n_drivers),
            dtype=self.precision,
            stream=stream,
        )

        threads_per_block = 128
        blocks_per_grid = (num_points + threads_per_block - 1) // (
            threads_per_block
        )
        _evaluate_kernel[blocks_per_grid, threads_per_block, stream](
            times_device,
            coefficients_device,
            out_device,
        )
        stream.synchronize()
        return out_device.copy_to_host()[:, : self.num_inputs]

    def plot_interpolated(
        self,
        eval_times: NDArray[floating],
    ) -> Tuple[Any, Any]:  # pragma: no cover - optional dependency
        """Plot interpolated drivers against the sampled input data.

        Parameters
        ----------
        eval_times
            One-dimensional array of times at which to evaluate the
            interpolated drivers.

        Returns
        -------
        tuple
            Matplotlib figure and axes containing the plot.

        Raises
        ------
        ImportError
            If ``matplotlib`` is not installed.
        ValueError
            If ``eval_times`` is not one-dimensional.
        """

        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Optional dependency matplotlib is required for plotting."
            ) from exc

        times = asarray(eval_times, dtype=self.precision)
        if times.ndim != 1:
            raise ValueError("eval_times must be one-dimensional.")

        interpolated = self.get_interpolated(times)

        sample_times = self.t0 + self.driver_sample_period * arange(
            self.num_samples,
            dtype=self.precision,
        )
        sample_values = self.input_array.astype(self.precision, copy=False)

        if self.wrap and times.size:
            period = self.driver_sample_period * self.num_samples
            min_eval = times.min()
            max_eval = times.max()
            repeats_before = int(
                math.ceil(max(0.0, (sample_times[0] - min_eval) / period))
            )
            repeats_after = int(
                math.ceil(max(0.0, (max_eval - sample_times[-1]) / period))
            )
            time_tiles = []
            value_tiles = []
            for step in range(repeats_before, 0, -1):
                time_tiles.append(sample_times - step * period)
                value_tiles.append(sample_values)
            time_tiles.append(sample_times)
            value_tiles.append(sample_values)
            for step in range(1, repeats_after + 1):
                time_tiles.append(sample_times + step * period)
                value_tiles.append(sample_values)
            marker_times = concatenate(time_tiles)
            marker_values = vstack(value_tiles)
        else:
            marker_times = sample_times
            marker_values = sample_values

        fig, ax = plt.subplots()
        for input_index in range(self.num_inputs):
            ax.plot(
                times,
                interpolated[:, input_index],
                label=f"Input {input_index}",
            )
            ax.plot(
                marker_times,
                marker_values[:, input_index],
                linestyle="None",
                marker="x",
            )

        ax.set_xlabel("Time")
        ax.set_ylabel("Driver value")
        if self.num_inputs > 1:
            ax.legend()
        plt.show()
        return fig, ax

    # --------------------------------------------------------------- #
    # Spline coefficient generation
    # --------------------------------------------------------------- #

    def _compute_coefficients(self) -> FloatArray:
        """Return spline coefficients respecting the requested boundary.

        Returns
        -------
        numpy.ndarray
            Fresh pinned ``(num_segments, num_inputs, order + 1)``
            array, or a zero-sized array when there are no inputs.

        Raises
        ------
        ValueError
            If the constraints do not form a square system.
        """
        boundary_condition = self.boundary_condition

        precision = self.precision
        num_inputs = self.num_inputs
        order = self.order
        if num_inputs == 0:
            return zeros((0, 0, order + 1), dtype=precision)
        base_inputs = self.input_array.astype(precision, copy=False)

        pad_with_zeros = (not self.wrap) and boundary_condition == "clamped"
        if pad_with_zeros:
            zero_row = zeros((1, num_inputs), dtype=precision)
            inputs = vstack((zero_row, base_inputs, zero_row))
        else:
            inputs = base_inputs

        num_segments = inputs.shape[0] - 1

        num_coeffs = num_segments * (order + 1)
        matrix = zeros((num_coeffs, num_coeffs), dtype=precision)
        rhs = zeros((num_coeffs, num_inputs), dtype=precision)
        row_index = 0

        def coeff_index(segment: int, power: int) -> int:
            """Return flattened coefficient index for ``segment``."""
            return segment * (order + 1) + power

        falling = zeros((order + 1, order + 1), dtype=precision)
        falling[:, 0] = precision(1.0)
        for derivative in range(1, order + 1):
            for power in range(derivative, order + 1):
                falling[power, derivative] = falling[
                    power, derivative - 1
                ] * precision(power - (derivative - 1))

        # Function value constraints at the left edge of each segment.
        for segment in range(num_segments):
            matrix[row_index, coeff_index(segment, 0)] = precision(1.0)
            rhs[row_index] = inputs[segment]
            row_index += 1

        # Function value constraints at the right edge of each segment.
        for segment in range(num_segments):
            base = coeff_index(segment, 0)
            for power in range(order + 1):
                matrix[row_index, base + power] = precision(1.0)
            rhs[row_index] = inputs[segment + 1]
            row_index += 1

        # Continuity of derivatives across interior knots.
        for segment in range(num_segments - 1):
            for derivative in range(1, order):
                base = coeff_index(segment, 0)
                for power in range(derivative, order + 1):
                    matrix[row_index, base + power] = falling[
                        power, derivative
                    ]
                next_index = coeff_index(segment + 1, derivative)
                matrix[row_index, next_index] -= falling[
                    derivative, derivative
                ]
                row_index += 1

        if boundary_condition == "natural":
            remaining = order - 1
            derivative = 2
            while remaining > 0 and derivative <= order:
                base_start = coeff_index(0, 0)
                matrix[row_index, base_start + derivative] = falling[
                    derivative, derivative
                ]
                row_index += 1
                remaining -= 1
                if remaining == 0:
                    break
                base_end = coeff_index(num_segments - 1, 0)
                for power in range(derivative, order + 1):
                    matrix[row_index, base_end + power] = falling[
                        power, derivative
                    ]
                row_index += 1
                remaining -= 1
                derivative += 1

        elif boundary_condition == "periodic":
            for derivative in range(1, order):
                base_last = coeff_index(num_segments - 1, 0)
                for power in range(derivative, order + 1):
                    matrix[row_index, base_last + power] = falling[
                        power, derivative
                    ]
                base_first = coeff_index(0, derivative)
                matrix[row_index, base_first] -= falling[
                    derivative, derivative
                ]
                row_index += 1

        elif boundary_condition == "clamped":
            remaining = order - 1
            derivative = 1
            while remaining > 0 and derivative <= order:
                base_start = coeff_index(0, 0)
                matrix[row_index, base_start + derivative] = falling[
                    derivative, derivative
                ]
                row_index += 1
                remaining -= 1
                if remaining == 0:
                    break
                base_end = coeff_index(num_segments - 1, 0)
                for power in range(derivative, order + 1):
                    matrix[row_index, base_end + power] = falling[
                        power, derivative
                    ]
                row_index += 1
                remaining -= 1
                derivative += 1

        elif boundary_condition == "not-a-knot":
            constraints_needed = order - 1
            constraints_added = 0
            highest_power = order
            for difference_order in range(1, order):
                if constraints_added >= constraints_needed:
                    break

                # Enforce vanishing forward difference at grid start.
                start_row = row_index
                for offset in range(difference_order + 1):
                    coefficient = (-1) ** (difference_order - offset)
                    coefficient *= math.comb(difference_order, offset)
                    segment = offset
                    matrix[start_row, coeff_index(segment, highest_power)] = (
                        precision(coefficient)
                    )
                row_index += 1
                constraints_added += 1
                if constraints_added >= constraints_needed:
                    break

                # Mirror the finite-difference constraint at the end.
                end_row = row_index
                for offset in range(difference_order + 1):
                    coefficient = (-1) ** (difference_order - offset)
                    coefficient *= math.comb(difference_order, offset)
                    segment = num_segments - 1 - (difference_order - offset)
                    matrix[end_row, coeff_index(segment, highest_power)] = (
                        precision(coefficient)
                    )
                row_index += 1
                constraints_added += 1

        if row_index != num_coeffs:
            raise ValueError(
                "Failed to assemble a square spline system; "
                "please verify boundary condition handling."
            )

        solution = np_solve(matrix, rhs)
        coefficients = solution.reshape(num_segments, order + 1, num_inputs)
        coefficients = np_transpose(coefficients, (0, 2, 1))
        # Fresh pinned buffer per build.
        buffer = self._memory_manager.create_host_array(
            coefficients.shape, precision, "pinned"
        )
        buffer[...] = coefficients
        return buffer

    def _derivative_horner_terms(
        self, extra_order: int
    ) -> Tuple[NDArray, ...]:
        """Return the Horner's-rule terms of each driver derivative.

        On one segment, a driver is the polynomial ``sum_j c_j s**j``,
        where ``s`` is the position in the segment measured in sample
        periods. Its order-``k`` time derivative is a polynomial in
        ``s`` whose coefficient of ``s**q`` is
        ``c_(q+k) * (q+k)!/q! / period**k``, for ``q`` from 0 up to
        ``order - k``. Evaluate it by Horner's rule, starting at the
        leading power ``order - k`` and working down to ``s**0``. The
        loop iterates over every power from ``order`` down so it
        unrolls to the same shape for every derivative, using the flags
        to start the sum at the leading power and skip higher powers.

        Parameters
        ----------
        extra_order
            Added to every derivative's order: 0 evaluates the
            driver derivatives, 1 their time derivatives.

        Returns
        -------
        coefficient_index
            A uint32 array of shape ``(derivatives, order + 1)`` giving
            the spline coefficient that power ``q`` of each derivative
            reads.
        factor
            An array of the same shape holding the factor
            ``(q+k)!/q! / period**k`` that multiplies that coefficient.
        is_leading_power
            A boolean array of the same shape, true at the power where
            Horner's rule starts.
        is_lower_power
            A boolean array of the same shape, true at the powers below
            the leading one.
        """
        precision = self.precision
        order = self.order
        derivatives = self.compile_settings.driver_derivatives
        rows = len(derivatives)
        inv_period = 1.0 / float(self.driver_sample_period)
        coefficient_index = zeros((rows, order + 1), dtype=np_uint32)
        factor = zeros((rows, order + 1), dtype=precision)
        is_leading_power = zeros((rows, order + 1), dtype=np_bool)
        is_lower_power = zeros((rows, order + 1), dtype=np_bool)
        for row, (_, derivative_order) in enumerate(derivatives):
            k = derivative_order + extra_order
            for q in range(order + 1):
                coefficient_index[row, q] = min(q + k, order)
                if q + k <= order:
                    factor[row, q] = math.perm(q + k, k) * inv_period**k
                is_leading_power[row, q] = q == order - k
                is_lower_power[row, q] = q < order - k
        return coefficient_index, factor, is_leading_power, is_lower_power

    # --------------------------------------------------------------- #
    # Getters and pass-through
    # --------------------------------------------------------------- #

    @property
    def num_inputs(self) -> int:
        """Number of sampled drivers."""
        return self.compile_settings.num_inputs

    @property
    def num_samples(self) -> int:
        """Number of samples available for interpolation."""
        return self.compile_settings.num_samples

    @property
    def input_array(self) -> FloatArray:
        """Normalised, read-only input array."""
        return self.compile_settings.input_array

    @property
    def order(self) -> int:
        """Interpolating polynomial order."""
        return self.compile_settings.order

    @property
    def wrap(self) -> bool:
        """Whether the input wraps past the final sample."""
        return self.compile_settings.wrap

    @property
    def boundary_condition(self) -> Optional[str]:
        """Active spline boundary condition."""
        return self.compile_settings.boundary_condition

    @property
    def num_segments(self) -> int:
        """Number of polynomial segments."""
        return self.compile_settings.num_segments

    @property
    def t0(self) -> float:
        """Start time of the input samples."""
        return self.compile_settings.t0

    @property
    def driver_sample_period(self) -> float:
        """Sample spacing."""
        return self.compile_settings.driver_sample_period

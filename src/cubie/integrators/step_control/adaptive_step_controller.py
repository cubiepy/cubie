"""Shared base classes and helpers for adaptive step-size controllers.

Published Classes
-----------------
:class:`AdaptiveStepControlConfig`
    Configuration shared by all adaptive step-size controllers.

    >>> from numpy import float32
    >>> config = AdaptiveStepControlConfig(precision=float32)
    >>> config.is_adaptive
    True

:class:`BaseAdaptiveStepController`
    Abstract factory base class for adaptive step-size controllers.

:class:`OrderDependentGain`
    Wrapper representing a controller gain as a function of algorithm
    order.

See Also
--------
:class:`~cubie.integrators.step_control.base_step_controller.BaseStepController`
    Abstract base class shared by all controllers.
:class:`~cubie.integrators.step_control.base_step_controller.BaseStepControllerConfig`
    Base configuration class shared by all controllers.
"""

from abc import abstractmethod
from inspect import getsource
from typing import Callable, Optional

from numpy import sqrt
from attrs import field, frozen

from cubie._utils import (
    clamp_factory,
    device_function_field,
    getype_validator,
    inrangetype_validator,
    PrecisionDType,
)
from cubie.integrators.norms import TwoRefMaskedScaledNorm
from cubie.integrators.step_control.base_step_controller import (
    BaseStepController,
    BaseStepControllerConfig,
    ControllerCache,
)


class OrderDependentGain:
    """Wrap a callable that computes a controller gain from step order.

    Cubie compares, hashes and caches instances by the callable's source
    text so equal gain functions reuse compiled controllers.

    Parameters
    ----------
    fn
        Pure callable taking the integer algorithm order and returning a
        numeric gain.
    """

    __slots__ = ("fn", "source")

    def __init__(self, fn: Callable[[int], float]) -> None:
        """Store the callable and capture its source text."""
        self.fn = fn
        self.source = getsource(fn)

    def __call__(self, order: int) -> float:
        """Evaluate the wrapped gain function at ``order``."""
        return float(self.fn(order))

    def __eq__(self, other) -> bool:
        """Return ``True`` when two wrappers share the same source."""
        if isinstance(other, OrderDependentGain):
            return self.source == other.source
        return NotImplemented

    def __hash__(self) -> int:
        """Return the hash of the wrapped callable's source text."""
        return hash(self.source)

    def __repr__(self) -> str:
        """Return a developer-readable representation of the wrapper."""
        return f"OrderDependentGain({self.fn!r})"

    def _cubie_canonical_(self) -> str:
        """Return the canonical source key for cache hashing."""
        return self.source


def gain_converter(value):
    """Convert a gain spec to a float or :class:`OrderDependentGain`.

    Parameters
    ----------
    value
        Numeric gain, callable of algorithm order, or an existing
        :class:`OrderDependentGain`.

    Returns
    -------
    float or OrderDependentGain
        Converted gain value ready to store on a controller config.
    """
    if isinstance(value, OrderDependentGain):
        return value
    if callable(value):
        return OrderDependentGain(value)
    return float(value)


DEFAULT_DT_MIN = 1e-9
"""Default minimum adaptive step size when ``dt_min`` is unset."""

DEFAULT_DT_MAX = 1.0
"""Default maximum adaptive step size when ``dt_max`` is unset."""


def default_starting_step(dt_min: float, dt_max: float) -> float:
    """Return the geometric mean of ``dt_min`` and ``dt_max``.

    Parameters
    ----------
    dt_min
        Minimum allowed step size.
    dt_max
        Maximum allowed step size.

    Returns
    -------
    float
        Geometric mean ``sqrt(dt_min * dt_max)``.
    """
    return float(sqrt(dt_min * dt_max))


@frozen
class AdaptiveStepControlConfig(BaseStepControllerConfig):
    """Configuration shared by all adaptive step-size controllers.

    Parameters
    ----------
    precision
        Floating-point dtype used for controller calculations.
    n_states
        Number of state variables controlled per step.
    dt
        Optional initial step size. When you leave ``dt`` as ``None``,
        cubie estimates a starting step for each run.
    dt_min
        Minimum allowed step size. Defaults to :data:`DEFAULT_DT_MIN`.
    dt_max
        Maximum allowed step size. Defaults to :data:`DEFAULT_DT_MAX`.
    atol
        Absolute error tolerance scalar or per-state array.
    rtol
        Relative error tolerance scalar or per-state array.
    mass_flags
        Per-state mass-matrix flags, ``True`` for a differential state.
        Defaults to all ``True``.
    algorithm_order
        Order of the integration algorithm used to scale step-size
        proposals.
    min_step_shrink
        Smallest factor by which cubie may shrink ``dt`` on a single
        step adjustment (in ``[0, 0.95]``).
    max_step_growth
        Largest factor by which cubie may grow ``dt`` on a single step
        adjustment (at least ``1.0``).
    safety
        Safety factor in ``[0, 1]`` multiplying every proposed
        step-size ratio.
    deadband_min
        Lower bound (in ``[0, 1.0]``) of the step-size ratio deadband.
        When a proposed accepted ratio falls between ``deadband_min``
        and ``deadband_max``, cubie keeps ``dt`` unchanged.
    deadband_max
        Upper bound (at least ``1.0``) of the step-size ratio deadband.
        Setting both bounds to ``1.0`` disables the deadband.
    timestep_memory_location
        Memory location for the controller history buffer (``"local"``
        or ``"shared"``).
    norm_fn
        Compiled device function returning the mean-squared scaled
        error norm.
    """

    _dt_min: float = field(
        default=DEFAULT_DT_MIN, validator=getype_validator(float, 0)
    )
    _dt_max: float = field(
        default=DEFAULT_DT_MAX, validator=getype_validator(float, 0)
    )
    #: Order of the integration algorithm.
    algorithm_order: int = field(default=1, validator=getype_validator(int, 1))
    _min_step_shrink: float = field(
        default=0.3,
        validator=inrangetype_validator(float, 0, 0.95),
    )
    _max_step_growth: float = field(
        default=2.0,
        validator=getype_validator(float, 1),
    )
    _safety: float = field(
        default=0.9,
        validator=inrangetype_validator(float, 0, 1),
    )
    _deadband_min: float = field(
        default=1.0,
        validator=inrangetype_validator(float, 0, 1.0),
    )
    _deadband_max: float = field(
        default=1.0,
        validator=getype_validator(float, 1.0),
    )
    #: Compiled CUDA device function evaluating the scaled error norm.
    norm_fn: Optional[Callable] = device_function_field()

    def __attrs_post_init__(self) -> None:
        """Check that ``dt_min``, ``dt`` and ``dt_max`` are ordered."""
        super().__attrs_post_init__()
        dt, dt_min, dt_max = self._dt, self._dt_min, self._dt_max
        if dt_max < dt_min:
            raise ValueError(
                f"dt_max ({dt_max}) < dt_min ({dt_min}). "
                f"Provide compatible bounds."
            )
        if dt is not None and dt < dt_min:
            raise ValueError(
                f"dt ({dt}) < dt_min ({dt_min}). "
                f"Provide a compatible dt or adjust dt_min."
            )
        if dt is not None and dt > dt_max:
            raise ValueError(
                f"dt ({dt}) > dt_max ({dt_max}). "
                f"Provide a compatible dt or adjust dt_max."
            )

    def _resolve_gain(self, gain) -> float:
        """Resolve a gain at ``algorithm_order`` in target precision."""
        if isinstance(gain, OrderDependentGain):
            gain = gain(self.algorithm_order)
        return self.precision(gain)

    @property
    def dt_min(self) -> float:
        """Return the minimum allowed step size."""
        return self.precision(self._dt_min)

    @property
    def dt_max(self) -> float:
        """Return the maximum allowed step size."""
        return self.precision(self._dt_max)

    @property
    def dt(self) -> Optional[float]:
        """Return the configured initial step, or ``None`` if unset."""
        if self._dt is None:
            return None
        return self.precision(self._dt)

    @property
    def is_adaptive(self) -> bool:
        """Return ``True`` because adaptive controllers vary ``dt``."""
        return True

    @property
    def min_step_shrink(self) -> float:
        """Return the smallest allowed step-size shrink factor."""
        return self.precision(self._min_step_shrink)

    @property
    def max_step_growth(self) -> float:
        """Return the largest allowed step-size growth factor."""
        return self.precision(self._max_step_growth)

    @property
    def safety(self) -> float:
        """Return the safety factor applied to proposed step ratios."""
        return self.precision(self._safety)

    @property
    def deadband_min(self) -> float:
        """Return the lower bound of the step-size ratio deadband."""

        return self.precision(self._deadband_min)

    @property
    def deadband_max(self) -> float:
        """Return the upper bound of the step-size ratio deadband."""

        return self.precision(self._deadband_max)



class BaseAdaptiveStepController(BaseStepController):
    """Abstract base class for adaptive step-size controllers.

    This base class creates and updates the
    :class:`~cubie.integrators.norms.TwoRefMaskedScaledNorm` error norm
    and forwards shared adaptive bounds and tolerances to
    :meth:`build_controller`.
    """

    _config_class = AdaptiveStepControlConfig

    def __init__(
        self,
        precision: PrecisionDType,
        dt: float = None,
        n_states: int = 1,
        **kwargs,
    ) -> None:
        """Initialise the adaptive controller and its error norm.

        Parameters
        ----------
        precision
            Floating-point dtype used for controller calculations.
        dt
            Optional initial step size. When you leave ``dt`` as
            ``None``, cubie estimates a starting step for each run.
        n_states
            Number of state variables controlled per step.
        **kwargs
            Additional keyword arguments forwarded to the controller's
            configuration class.
        """
        super().__init__(precision=precision, dt=dt, n_states=n_states, **kwargs)
        config = self.compile_settings
        self.norm = TwoRefMaskedScaledNorm(
            precision=config.precision,
            solver_width=config.n_states,
            n_states=config.n_states,
            atol=config.atol,
            rtol=config.rtol,
            mass_flags=config.mass_flags,
            jit_flags=config.jit_flags,
            unroll=config.unroll,
        )
        self.update_compile_settings(
            {"norm_fn": self.norm.device_function},
            silent=True,
        )

    def _update(self, updates: dict[str, object], silent: bool) -> set[str]:
        """Update the owned error norm, then update the controller.

        Parameters
        ----------
        updates
            Mapping of setting names to new values. Cubie adds the
            recompiled ``norm_fn`` before forwarding to the base update.
        silent
            When ``True``, suppress the warning for parameters belonging
            to other controller types.

        Returns
        -------
        set[str]
            Parameter names recognised by the controller.
        """
        norm_updates = dict(updates)
        if "n_states" in norm_updates:
            norm_updates["solver_width"] = norm_updates["n_states"]
        self.norm.update(norm_updates, silent=True)
        updates["norm_fn"] = self.norm.device_function
        return super()._update(updates, silent)

    def compile_controller(self) -> ControllerCache:
        """Compile the adaptive step-controller device function.

        Returns
        -------
        ControllerCache
            Cache holding the compiled adaptive controller device
            function.
        """
        return self.build_controller(
            precision=self.precision,
            clamp=clamp_factory(self.precision),
            min_step_shrink=self.min_step_shrink,
            max_step_growth=self.max_step_growth,
            dt_min=self.dt_min,
            dt_max=self.dt_max,
            algorithm_order=self.compile_settings.algorithm_order,
            safety=self.compile_settings.safety,
            error_norm=self.compile_settings.norm_fn,
        )

    @abstractmethod
    def build_controller(
        self,
        precision: PrecisionDType,
        clamp: Callable,
        min_step_shrink: float,
        max_step_growth: float,
        dt_min: float,
        dt_max: float,
        algorithm_order: int,
        safety: float,
        error_norm: Callable,
    ) -> ControllerCache:
        """Build the CUDA device function for an adaptive controller.

        Parameters
        ----------
        precision
            Floating-point dtype callable used to cast constants.
        clamp
            Device helper clamping a value between lower and upper
            bounds.
        min_step_shrink
            Smallest factor by which cubie may shrink ``dt`` on one
            adjustment.
        max_step_growth
            Largest factor by which cubie may grow ``dt`` on one
            adjustment.
        dt_min
            Minimum allowed step size.
        dt_max
            Maximum allowed step size.
        algorithm_order
            Order of the integration algorithm.
        safety
            Safety factor multiplying proposed step-size ratios.
        error_norm
            Device function ``(error, state, state_prev) -> nrm2``
            returning the mean-squared scaled error norm.

        Returns
        -------
        ControllerCache
            Cache holding the compiled controller device function.
        """
        raise NotImplementedError

    @property
    def min_step_shrink(self) -> float:
        """Return the smallest allowed step-size shrink factor."""

        return self.compile_settings.min_step_shrink

    @property
    def max_step_growth(self) -> float:
        """Return the largest allowed step-size growth factor."""

        return self.compile_settings.max_step_growth

    @property
    def safety(self) -> float:
        """Return the safety factor applied to proposed step ratios."""

        return self.compile_settings.safety

    @property
    def deadband_min(self) -> float:
        """Return the lower bound of the step-size ratio deadband."""

        return self.compile_settings.deadband_min

    @property
    def deadband_max(self) -> float:
        """Return the upper bound of the step-size ratio deadband."""

        return self.compile_settings.deadband_max

    @property
    def algorithm_order(self) -> int:
        """Return the integration algorithm order."""

        return int(self.compile_settings.algorithm_order)

    @property
    def norm_fn(self) -> Callable:
        """Return the compiled error-norm device function."""

        return self.compile_settings.norm_fn

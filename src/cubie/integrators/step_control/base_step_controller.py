"""Abstract base classes and helpers for step-size controllers.

Published Classes
-----------------
:class:`ControllerCache`
    Cache container holding a compiled controller device function and
    its step bounds and tolerances.

:class:`BaseStepControllerConfig`
    Abstract configuration shared by all step-size controllers.

:class:`BaseStepController`
    Abstract factory base class for compiling CUDA step-size
    controllers.

Constants
---------
:data:`ALL_STEP_CONTROLLER_PARAMETERS`
    Union of all keyword arguments accepted across controller types.

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactory`
    Parent factory providing compilation and cache management.
:mod:`cubie.integrators.step_control`
    Package entry point and controller registry.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Tuple, Union
import warnings

from attrs import (
    Converter,
    cmp_using,
    define,
    field,
    fields_dict,
    validators,
    frozen,
)
from numpy import array_equal, asarray, ndarray

from cubie.CUDAFactory import (
    CUDAFactory,
    CUDAFactoryConfig,
    CUDADispatcherCache,
    build_config,
)
from cubie._utils import (
    getype_validator,
    nonnegative_float_array_validator,
    opt_getype_validator,
    optional_tuple_converter,
    PrecisionDType,
    tol_converter,
)
from cubie.buffer_registry import buffer_registry

ALL_STEP_CONTROLLER_PARAMETERS = {
    "precision",
    "n_states",
    "step_controller",
    "dt",
    "dt_min",
    "dt_max",
    "atol",
    "rtol",
    "algorithm_order",
    "min_step_shrink",
    "max_step_growth",
    "safety",
    "integral_gain",
    "proportional_gain",
    "derivative_gain",
    "filter_coefficients",
    "deadband_min",
    "deadband_max",
    "newton_target_iters",
    "timestep_memory_location",
    "mass_flags",
}
"""All keyword arguments accepted across cubie's step controllers.

You can pass these options to
:class:`~cubie.batchsolving.solver.Solver`,
:func:`~cubie.batchsolving.solver.solve_ivp`,
:func:`~cubie.integrators.step_control.get_controller`, or a specific
controller constructor.

.. list-table:: Parameter Summary
   :header-rows: 1

   * - Parameter
     - Accepted By
     - Description
   * - ``precision``
     - :class:`BaseStepControllerConfig`
     - Floating-point dtype for controller calculations.
   * - ``n_states``
     - :class:`BaseStepControllerConfig`
     - Number of state variables controlled per step.
   * - ``step_controller``
     - :func:`~cubie.integrators.step_control.get_controller`
     - Controller name (``'fixed'``, ``'i'``, ``'pi'``, ``'pid'`` or
       ``'gustafsson'``).
   * - ``dt``
     - :class:`BaseStepControllerConfig`
     - Constant step size for fixed control, or initial step size for
       adaptive control.
   * - ``dt_min``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Minimum allowed step size.
   * - ``dt_max``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Maximum allowed step size.
   * - ``atol``
     - :class:`BaseStepControllerConfig`
     - Absolute error tolerance per state.
   * - ``rtol``
     - :class:`BaseStepControllerConfig`
     - Relative error tolerance per state.
   * - ``algorithm_order``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Order of the integration algorithm.
   * - ``min_step_shrink``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Smallest factor by which cubie may shrink the step on one
       adjustment.
   * - ``max_step_growth``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Largest factor by which cubie may grow the step on one
       adjustment.
   * - ``safety``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Safety factor multiplying every proposed step-size ratio.
   * - ``integral_gain``
     -
       :class:`~cubie.integrators.step_control.adaptive_I_controller.IStepControlConfig`
     - Integral gain on the current error ratio.
   * - ``proportional_gain``
     -
       :class:`~cubie.integrators.step_control.adaptive_PI_controller.PIStepControlConfig`
     - Proportional gain on the change in error ratio.
   * - ``derivative_gain``
     -
       :class:`~cubie.integrators.step_control.adaptive_PID_controller.PIDStepControlConfig`
     - Derivative gain damping rapid changes in error ratio.
   * - ``filter_coefficients``
     - :class:`BaseStepController`
     - Filter exponents ``(beta1, beta2, beta3)`` or a preset name,
       converted to gains with :func:`filter_coefficients_to_gains`.
   * - ``deadband_min``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Lower bound of the step-size ratio band cubie ignores.
   * - ``deadband_max``
     -
       :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
     - Upper bound of the step-size ratio band cubie ignores.
   * - ``newton_target_iters``
     -
       :class:`~cubie.integrators.step_control.gustafsson_controller.GustafssonStepControlConfig`
     - Reference Newton iteration count for the Gustafsson controller.
   * - ``timestep_memory_location``
     - :class:`BaseStepControllerConfig`
     - Memory location for the step history buffer (``'local'`` or
       ``'shared'``).
   * - ``mass_flags``
     - :class:`BaseStepControllerConfig`
     - Per-state mass-matrix flags. Cubie excludes algebraic
       (``False``) states from the adaptive error norm.
"""

CONTROLLER_GAIN_NAMES = (
    "integral_gain",
    "proportional_gain",
    "derivative_gain",
)
"""Gain keyword names for the ``i``, ``pi`` and ``pid`` controllers."""

CONTROLLER_GAIN_PARAMETERS = frozenset(
    {*CONTROLLER_GAIN_NAMES, "filter_coefficients"}
)
"""Gain and filter parameters excluded when swapping controllers."""

GAIN_CONTROLLER_CHAIN = ("i", "pi", "pid")
"""Ordered gain-based controllers, from fewest gains to most gains."""

FILTER_COEFFICIENT_PRESETS = {
    "basic": (1.0, 0.0, 0.0),
    "pi42": (0.6, -0.2, 0.0),
    "pi33": (2.0 / 3.0, -1.0 / 3.0, 0.0),
    "pi34": (0.7, -0.4, 0.0),
    "h211pi": (1.0 / 6.0, 1.0 / 6.0, 0.0),
    "h312pid": (1.0 / 18.0, 1.0 / 9.0, 1.0 / 18.0),
}
"""Named ``(beta1, beta2, beta3)`` presets.

Cubie matches preset names case-insensitively.
"""


def filter_coefficients_to_gains(value) -> dict[str, float]:
    """Convert filter exponents or a preset name into PID gain settings.

    Parameters
    ----------
    value
        A preset name from :data:`FILTER_COEFFICIENT_PRESETS` or a
        three-element ``(beta1, beta2, beta3)`` sequence.

    Returns
    -------
    dict[str, float]
        Mapping with ``"integral_gain"``, ``"proportional_gain"`` and
        ``"derivative_gain"`` entries reproducing the requested filter.

    Raises
    ------
    ValueError
        If the preset name is unknown or ``value`` does not unpack to
        three numbers.
    """
    if isinstance(value, str):
        try:
            value = FILTER_COEFFICIENT_PRESETS[value.lower()]
        except KeyError:
            known = ", ".join(sorted(FILTER_COEFFICIENT_PRESETS))
            raise ValueError(
                f"Unknown filter_coefficients preset {value!r}; "
                f"known presets: {known}."
            ) from None
    try:
        beta1, beta2, beta3 = (float(entry) for entry in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "filter_coefficients must be a preset name or a sequence "
            f"of three numbers (beta1, beta2, beta3); got {value!r}."
        ) from exc
    derivative_gain = beta3
    proportional_gain = -beta2 - 2.0 * beta3
    integral_gain = beta1 + beta2 + beta3
    return {
        "integral_gain": integral_gain,
        "proportional_gain": proportional_gain,
        "derivative_gain": derivative_gain,
    }


def minimal_gain_controller(settings) -> Optional[str]:
    """Return the simplest gain controller that uses the given gains.

    Check ``filter_coefficients`` and any explicit gain keys in
    ``settings``, and return ``"i"``, ``"pi"`` or ``"pid"``, or
    ``None`` when ``settings`` specifies no gains.

    Parameters
    ----------
    settings
        Mapping of gain keys or ``filter_coefficients``.

    Returns
    -------
    str or None
        Controller name (``"i"``, ``"pi"`` or ``"pid"``), or ``None``
        when ``settings`` specifies no gains.
    """
    gains = {}
    filter_value = settings.get("filter_coefficients")
    if filter_value is not None:
        gains.update(filter_coefficients_to_gains(filter_value))
    for name in CONTROLLER_GAIN_NAMES:
        value = settings.get(name)
        if value is not None:
            gains[name] = value
    if not gains:
        return None

    def nonzero(value) -> bool:
        return callable(value) or float(value) != 0.0

    if nonzero(gains.get("derivative_gain", 0.0)):
        return "pid"
    if nonzero(gains.get("proportional_gain", 0.0)):
        return "pi"
    return "i"


def promoted_gain_controller(current: str, settings) -> Optional[str]:
    """Return a replacement gain controller if ``current`` lacks a gain.

    When ``settings`` specifies gains that ``current`` does not support
    (for example, ``proportional_gain`` while ``current="i"``), return
    the simplest of ``"i"``, ``"pi"`` and ``"pid"`` that supports them.

    Parameters
    ----------
    current
        Name of the currently active controller.
    settings
        Mapping of gain keys or ``filter_coefficients``.

    Returns
    -------
    str or None
        Replacement controller name, or ``None`` when ``current``
        already supports every gain in ``settings``.
    """
    minimal = minimal_gain_controller(settings)
    if minimal is None:
        return None
    if current in GAIN_CONTROLLER_CHAIN and GAIN_CONTROLLER_CHAIN.index(
        current
    ) >= GAIN_CONTROLLER_CHAIN.index(minimal):
        return None
    return minimal


@define
class ControllerCache(CUDADispatcherCache):
    """Compiled step-controller device function and metadata.

    Parameters
    ----------
    step_controller_fn : Callable or int, default=-1
        Compiled CUDA device function, or ``-1`` before compilation.
    is_adaptive : bool, default=False
        ``True`` when the controller adapts its step size.
    dt : float, default=0.0
        Fixed step size, or initial step size (``None`` when
        estimated).
    dt_min : float, default=0.0
        Minimum allowed step size.
    dt_max : float, default=0.0
        Maximum allowed step size.
    atol : ndarray or None, default=None
        Per-state absolute error tolerances.
    rtol : ndarray or None, default=None
        Per-state relative error tolerances.
    norm_fn : Callable or None, default=None
        Compiled error-norm device function, or ``None`` for fixed
        steps.
    """

    step_controller_fn: Union[Callable, int] = field(default=-1)
    is_adaptive: bool = field(default=False)
    dt: float = field(default=0.0)
    dt_min: float = field(default=0.0)
    dt_max: float = field(default=0.0)
    atol: Optional[ndarray] = field(default=None)
    rtol: Optional[ndarray] = field(default=None)
    norm_fn: Optional[Callable] = field(default=None, eq=False)


@frozen
class BaseStepControllerConfig(CUDAFactoryConfig, ABC):
    """Abstract base configuration shared by all step-size controllers.

    Parameters
    ----------
    precision
        Floating-point dtype used for controller calculations.
    n_states
        Number of state variables controlled per step.
    dt
        Constant step size for fixed control, or initial step size for
        adaptive control. When you leave ``dt`` as ``None`` on an
        adaptive controller, cubie estimates a starting step for each
        run.
    atol
        Absolute tolerance scalar or per-state array. Adaptive
        controllers scale their error norms with ``atol``, and implicit
        algorithms also derive inner-solver tolerances from it.
    rtol
        Relative tolerance scalar or per-state array, used on the same
        terms as ``atol``.
    mass_flags
        Per-state mass-matrix flags, ``True`` for a differential state.
        Defaults to all ``True``.
    timestep_memory_location
        Memory location for the controller history buffer (``"local"``
        or ``"shared"``).
    """

    n_states: int = field(default=1, validator=getype_validator(int, 0))
    _mass_flags: Optional[Tuple[bool, ...]] = field(
        default=None,
        converter=optional_tuple_converter,
        validator=validators.optional(
            validators.deep_iterable(
                validators.instance_of(bool),
                validators.instance_of(tuple),
            )
        ),
    )
    _dt: Optional[float] = field(
        default=None, validator=opt_getype_validator(float, 0)
    )
    timestep_memory_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    atol: ndarray = field(
        default=asarray([1e-6]),
        validator=nonnegative_float_array_validator,
        converter=Converter(tol_converter, takes_self=True),
        eq=cmp_using(eq=array_equal),
    )
    rtol: ndarray = field(
        default=asarray([1e-6]),
        validator=nonnegative_float_array_validator,
        converter=Converter(tol_converter, takes_self=True),
        eq=cmp_using(eq=array_equal),
    )

    @property
    def tol_length(self) -> int:
        """Return the tolerance-array length for ``tol_converter``."""
        return self.n_states

    @property
    def mass_flags(self) -> Tuple[bool, ...]:
        """Return per-state mass flags, defaulting to all ``True``."""
        if self._mass_flags is None:
            return (True,) * self.n_states
        return self._mass_flags

    @property
    @abstractmethod
    def dt_min(self) -> float:
        """Return the minimum allowed step size."""

    @property
    @abstractmethod
    def dt_max(self) -> float:
        """Return the maximum allowed step size."""

    @property
    @abstractmethod
    def dt(self) -> Optional[float]:
        """Return the configured step size, or ``None`` when unset."""

    @property
    @abstractmethod
    def is_adaptive(self) -> bool:
        """Return ``True`` when the controller adapts its step size."""



class BaseStepController(CUDAFactory):
    """Abstract base class for step-size controller factories.

    When you write a custom step controller, subclass
    :class:`BaseStepController` (or
    :class:`~cubie.integrators.step_control.adaptive_step_controller.BaseAdaptiveStepController`
    for an adaptive controller), set ``_config_class``, and implement
    :meth:`compile_controller`.

    Cubie reads ``settings_keys`` (the frozenset of names in
    :data:`ALL_STEP_CONTROLLER_PARAMETERS`) to filter keyword arguments
    recognised across all step-controller types.
    """

    settings_keys = frozenset(ALL_STEP_CONTROLLER_PARAMETERS)

    _config_class = None  # Subclasses must override
    _timestep_buffer_elements = 0  # History slots; overridden per controller

    @classmethod
    def system_inputs(
        cls, system: Any, algorithm_order: int
    ) -> Dict[str, Any]:
        """Return controller settings derived from a system and order.

        Parameters
        ----------
        system
            ODE or DAE system supplying precision, state count and mass
            flags.
        algorithm_order
            Order of the integration algorithm.

        Returns
        -------
        dict[str, Any]
            Settings mapping ready to merge into controller
            construction or update calls.
        """
        return dict(
            precision=system.precision,
            n_states=system.sizes.states,
            mass_flags=system.mass_diagonal_flags,
            algorithm_order=algorithm_order,
        )

    def __init__(
        self,
        precision: PrecisionDType,
        dt: float = None,
        n_states: int = 1,
        **kwargs,
    ) -> None:
        """Initialise the step controller.

        Parameters
        ----------
        precision
            Floating-point dtype used for controller calculations.
        dt
            Fixed step size, or initial step size for an adaptive
            controller. When you leave ``dt`` as ``None`` on an
            adaptive controller, cubie estimates a starting step for
            each run.
        n_states
            Number of state variables controlled per step.
        **kwargs
            Additional keyword arguments forwarded to the controller's
            configuration class.
        """
        super().__init__()
        if dt is not None:
            kwargs["dt"] = dt
        self._apply_filter_coefficients(kwargs)
        config = build_config(
            self._config_class,
            required={"precision": precision, "n_states": n_states},
            **kwargs,
        )
        self.setup_compile_settings(config)
        self.register_buffers()

    @property
    def gain_names(self) -> tuple[str, ...]:
        """Return the PID gain names supported by this controller."""
        config_fields = fields_dict(self._config_class)
        return tuple(
            name for name in CONTROLLER_GAIN_NAMES
            if f"_{name}" in config_fields
        )

    def _apply_filter_coefficients(self, params: dict) -> set[str]:
        """Translate ``filter_coefficients`` in ``params`` into gains.

        Parameters
        ----------
        params
            Mutable settings mapping modified in place.

        Returns
        -------
        set[str]
            Names consumed from ``params``.

        Raises
        ------
        ValueError
            If ``filter_coefficients`` is combined with explicit gain
            arguments, or requires a gain this controller does not
            support.
        """
        gain_names = self.gain_names
        if "filter_coefficients" not in params or not gain_names:
            return set()
        value = params.pop("filter_coefficients")
        if value is None:
            return {"filter_coefficients"}
        gains = filter_coefficients_to_gains(value)
        # A None gain is not a conflict with the filter.
        for key in gains:
            if key in params and params[key] is None:
                del params[key]
        conflicts = set(gains) & set(params)
        if conflicts:
            conflict_str = ", ".join(sorted(conflicts))
            raise ValueError(
                "filter_coefficients cannot be combined with explicit "
                f"gain settings ({conflict_str}); provide one or the "
                "other."
            )
        for key, gain in gains.items():
            if key in gain_names:
                params[key] = gain
            elif gain != 0.0:
                raise ValueError(
                    f"filter_coefficients {value!r} requires a nonzero "
                    f"{key}, which {type(self).__name__} does not "
                    "support."
                )
        return {"filter_coefficients"}

    def register_buffers(self) -> None:
        """Register the controller's history buffer if it uses one.

        Register ``timestep_buffer`` with ``_timestep_buffer_elements``
        slots in ``compile_settings.timestep_memory_location``. When
        ``_timestep_buffer_elements`` is zero, register nothing.
        """
        size = self._timestep_buffer_elements
        if size == 0:
            return

        config = self.compile_settings
        buffer_registry.register(
            "timestep_buffer",
            self,
            size,
            config.timestep_memory_location,
            persistent=True,
        )

    @property
    def device_function(self) -> Callable:
        """Return the compiled step-controller device function."""
        return self.get_cached_output("step_controller_fn")

    def build(self) -> ControllerCache:
        """Compile the controller and populate its cache metadata.

        Returns
        -------
        ControllerCache
            Compiled controller cache with step bounds, tolerances and
            error-norm device function filled in.
        """
        cache = self.compile_controller()
        cache.is_adaptive = self.is_adaptive
        cache.dt = self.dt
        cache.dt_min = self.dt_min
        cache.dt_max = self.dt_max
        cache.atol = self.atol
        cache.rtol = self.rtol
        cache.norm_fn = self.norm_fn
        return cache

    @abstractmethod
    def compile_controller(self) -> ControllerCache:
        """Compile and return the controller device function.

        Returns
        -------
        ControllerCache
            Cache holding the compiled controller device function.
        """

    @property
    def n_states(self) -> int:
        """Return the number of controlled state variables."""

        return self.compile_settings.n_states

    @property
    def dt_min(self) -> float:
        """Return the minimum allowed step size."""

        return self.compile_settings.dt_min

    @property
    def dt_max(self) -> float:
        """Return the maximum allowed step size."""

        return self.compile_settings.dt_max

    @property
    def dt(self) -> Optional[float]:
        """Return the configured step size, or ``None`` when unset."""

        return self.compile_settings.dt

    @property
    def is_adaptive(self) -> bool:
        """Return ``True`` when the controller adapts its step size."""

        return self.compile_settings.is_adaptive

    @property
    def norm_fn(self) -> Optional[Callable]:
        """Return the error-norm function.

        Return ``None`` on a fixed-step controller.
        """

        return None

    @property
    def atol(self) -> ndarray:
        """Return the per-state absolute error tolerance vector."""

        return self.compile_settings.atol

    @property
    def rtol(self) -> ndarray:
        """Return the per-state relative error tolerance vector."""

        return self.compile_settings.rtol

    @property
    def mass_flags(self) -> Tuple[bool, ...]:
        """Return the per-state mass-matrix flags."""

        return self.compile_settings.mass_flags

    def _update(self, updates: dict[str, object], silent: bool) -> set[str]:
        """Apply updated settings and warn on unused controller options.

        Parameters
        ----------
        updates
            Mapping of setting names to new values.
        silent
            When ``True``, suppress the warning for parameters belonging
            to other controller types.

        Returns
        -------
        set[str]
            Recognised parameter names, including parameters for other
            controller types.

        Notes
        -----
        Cubie translates ``filter_coefficients`` into gains before
        updating compile settings. Cubie treats any remaining key in
        :data:`ALL_STEP_CONTROLLER_PARAMETERS` as recognised and issues
        a ``UserWarning`` unless ``silent`` is ``True``.
        """
        recognised = self._apply_filter_coefficients(updates)
        recognised |= self.update_compile_settings(updates, silent=True)

        # Treat parameters from other controllers as recognised, and
        # warn unless silenced.
        inapplicable = (
            set(updates) - recognised
        ) & ALL_STEP_CONTROLLER_PARAMETERS
        if inapplicable and not silent:
            controller_type = self.__class__.__name__
            params_str = ", ".join(sorted(inapplicable))
            warnings.warn(
                (
                    f"Parameters {{{params_str}}} are not recognized by "
                    f"{controller_type}; updates have been ignored."
                ),
                UserWarning,
                stacklevel=3,
            )

        self.register_buffers()
        return recognised | inapplicable

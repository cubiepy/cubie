"""Step-size controllers for ODE and DAE integration loops.

Published Classes
-----------------
:class:`FixedStepController`
    Controller that advances at a constant time step.
:class:`AdaptiveIController`
    Integral adaptive step-size controller.
:class:`AdaptivePIController`
    Proportional--integral adaptive step-size controller.
:class:`AdaptivePIDController`
    Proportional--integral--derivative adaptive step-size controller.
:class:`GustafssonController`
    Gustafsson predictive step-size controller.

Module-Level Functions
----------------------
:func:`get_controller`
    Build a controller instance from a settings mapping.

    >>> from numpy import float32
    >>> ctrl = get_controller(
    ...     precision=float32,
    ...     settings={"step_controller": "fixed", "dt": 0.01},
    ... )
    >>> ctrl.is_adaptive
    False

See Also
--------
:class:`~cubie.integrators.step_control.base_step_controller.BaseStepController`
    Abstract base class shared by all controllers.
:data:`~cubie.integrators.step_control.base_step_controller.ALL_STEP_CONTROLLER_PARAMETERS`
    Union of all keyword arguments accepted across controllers.
"""

from typing import Any, Dict, Mapping, Optional, Type

from cubie._utils import PrecisionDType

from .adaptive_I_controller import AdaptiveIController
from .adaptive_PI_controller import AdaptivePIController
from .adaptive_PID_controller import AdaptivePIDController
from .fixed_step_controller import FixedStepController
from .gustafsson_controller import GustafssonController
from .base_step_controller import (
    BaseStepController,
    CONTROLLER_GAIN_NAMES,
    CONTROLLER_GAIN_PARAMETERS,
    FILTER_COEFFICIENT_PRESETS,
    GAIN_CONTROLLER_CHAIN,
    filter_coefficients_to_gains,
    minimal_gain_controller,
    promoted_gain_controller,
)

__all__ = [
    "AdaptiveIController",
    "AdaptivePIController",
    "AdaptivePIDController",
    "GustafssonController",
    "FixedStepController",
    "get_controller",
    "CONTROLLER_GAIN_NAMES",
    "CONTROLLER_GAIN_PARAMETERS",
    "FILTER_COEFFICIENT_PRESETS",
    "GAIN_CONTROLLER_CHAIN",
    "filter_coefficients_to_gains",
    "minimal_gain_controller",
    "promoted_gain_controller",
    "_CONTROLLER_REGISTRY",
]

_CONTROLLER_REGISTRY: Dict[str, Type[BaseStepController]] = {
    "fixed": FixedStepController,
    "i": AdaptiveIController,
    "pi": AdaptivePIController,
    "pid": AdaptivePIDController,
    "gustafsson": GustafssonController,
}


def get_controller(
    precision: PrecisionDType,
    settings: Optional[Mapping[str, Any]] = None,
    warn_on_unused: bool = False,
    **kwargs: Any,
) -> BaseStepController:
    """Build and return a step controller from a settings mapping.

    Parameters
    ----------
    precision
        Floating-point dtype used when compiling the controller.
    settings
        Mapping of step-control keyword arguments. Pass
        ``"step_controller"`` (``"fixed"``, ``"i"``, ``"pi"``,
        ``"pid"`` or ``"gustafsson"``) in ``settings`` or ``kwargs``.
        When you pass a key in both, cubie uses the value from
        ``kwargs``.
    warn_on_unused
        Reserved flag accepted for interface compatibility.
    **kwargs
        Additional step-control keyword arguments. When you also pass a
        key in ``settings``, cubie uses the value given here.

    Returns
    -------
    BaseStepController
        Instance of the requested step controller.

    Raises
    ------
    ValueError
        If ``step_controller`` is missing or does not match a known
        controller name, or if the controller rejects the settings.
    """

    controller_settings = {}
    if settings is not None:
        controller_settings.update(settings)
    controller_settings.update(kwargs)

    step_controller_value = controller_settings.pop("step_controller", None)
    if step_controller_value is None:
        raise ValueError("No step controller specified")
    controller_key = step_controller_value.lower()

    try:
        controller_type = _CONTROLLER_REGISTRY[controller_key]
    except KeyError as exc:  # pragma: no cover - defensive guard
        raise ValueError(
            f"Unknown controller type: {step_controller_value}"
        ) from exc

    controller_settings["precision"] = precision

    # Pass all settings to controller __init__ which uses build_config
    # internally build_config filters to valid config fields and handles
    # defaults
    return controller_type(**controller_settings)

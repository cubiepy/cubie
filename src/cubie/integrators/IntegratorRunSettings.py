"""Compile settings for a single integrator run.

Published Classes
-----------------
:class:`IntegratorRunSettings`
    Frozen configuration holding the algorithm name, optional tableau,
    step-controller name, driver device functions, captured loop device
    function, and inherited precision and compile flags.

    >>> from numpy import float32
    >>> settings = IntegratorRunSettings(
    ...     precision=float32, algorithm="erk", step_controller="pid"
    ... )
    >>> settings.algorithm
    'erk'

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactoryConfig`
    Base class providing precision, compile flags, and Numba type
    conversion.
:class:`~cubie.integrators.SingleIntegratorRunCore.SingleIntegratorRunCore`
    Factory that reads these settings to build the algorithm step,
    step controller, and loop.
"""

from typing import Callable, Optional

import attrs
from attrs import field, validators

from cubie._utils import device_function_field
from cubie.CUDAFactory import CUDAFactoryConfig
from cubie.integrators.algorithms.base_algorithm_step import ButcherTableau


@attrs.frozen
class IntegratorRunSettings(CUDAFactoryConfig):
    """Store top-level compile settings for a single integrator run.

    Parameters
    ----------
    precision
        Floating-point precision used for integration.
    algorithm
        Name of the integration algorithm.
    tableau
        Custom
        :class:`~cubie.integrators.algorithms.base_algorithm_step.ButcherTableau`
        for a tableau-based algorithm, or ``None``.
    step_controller
        Name of the step-size controller.
    drivers_fn
        Device function evaluating time-dependent drivers, or ``None``
        when the system has no drivers.
    driver_derivative_fn
        Device function evaluating driver time derivatives, or ``None``
        when the algorithm does not use driver derivatives.
    loop_fn
        Compiled loop device function captured after each update.
    """

    algorithm: str = field(
        default="tsit5",
        converter=str.lower,
        validator=validators.instance_of(str),
    )
    tableau: Optional[ButcherTableau] = field(
        default=None,
        validator=validators.optional(
            validators.instance_of(ButcherTableau)
        ),
    )
    step_controller: str = field(
        default="fixed",
        converter=str.lower,
        validator=validators.instance_of(str),
    )
    drivers_fn: Optional[Callable] = device_function_field()
    driver_derivative_fn: Optional[Callable] = device_function_field()
    loop_fn: Optional[Callable] = device_function_field()

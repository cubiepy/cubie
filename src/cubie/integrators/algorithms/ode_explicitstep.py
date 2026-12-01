"""Base classes for explicit integration step implementations.

Published Classes
-----------------
:class:`ExplicitStepConfig`
    Configuration container for explicit ODE integration steps.

:class:`ODEExplicitStep`
    Abstract base for explicit algorithms. Implements
    :meth:`compile_step` by unpacking configuration and delegating to
    :meth:`build_step`.

See Also
--------
:class:`~cubie.integrators.algorithms.base_algorithm_step.BaseAlgorithmStep`
    Parent factory class.
:class:`~cubie.integrators.algorithms.base_algorithm_step.BaseStepConfig`
    Parent configuration class.
:class:`~cubie.integrators.algorithms.ode_implicitstep.ODEImplicitStep`
    Implicit counterpart.
"""

from abc import abstractmethod
from typing import Callable, Optional

from attrs import frozen

from cubie.integrators.algorithms.base_algorithm_step import (
    BaseAlgorithmStep,
    BaseStepConfig,
    StepCache,
)


@frozen
class ExplicitStepConfig(BaseStepConfig):
    """Configuration settings for explicit ODE integration steps."""
    pass


class ODEExplicitStep(BaseAlgorithmStep):
    """Abstract base class for explicit ODE integration steps."""

    def compile_step(self) -> StepCache:
        """Build and return the compiled explicit step cache.

        Returns
        -------
        StepCache
            Container holding the compiled step device function.
        """

        config = self.compile_settings
        dxdt_fn = config.dxdt_fn
        numba_precision = config.numba_precision
        n = config.n_states
        observables_fn = config.observables_fn
        drivers_fn = config.drivers_fn
        n_drivers = config.n_drivers
        cache = self.build_step(
            dxdt_fn,
            observables_fn,
            drivers_fn,
            numba_precision,
            n,
            n_drivers,
        )
        return cache

    @abstractmethod
    def build_step(
        self,
        dxdt_fn: Callable,
        observables_fn: Callable,
        drivers_fn: Optional[Callable],
        numba_precision: type,
        n: int,
        n_drivers: int,
    ) -> StepCache:
        """Build and return the explicit step device function.

        Parameters
        ----------
        dxdt_fn
            Device function evaluating the ODE right-hand side
            ``f(t, y)``.
        observables_fn
            Device function evaluating system observables.
        drivers_fn
            Optional device function evaluating drivers at a given time.
        numba_precision
            Numba floating-point type for compiled device buffers.
        n
            Number of state variables.
        n_drivers
            Number of external driver signals.

        Returns
        -------
        StepCache
            Container holding the compiled step device function.
        """
        raise NotImplementedError

    @property
    def is_implicit(self) -> bool:
        """Return ``False`` because this algorithm is explicit."""
        return False

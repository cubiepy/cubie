"""Buffer layout for a compiled ODE system.

Published Classes
-----------------
:class:`SystemLayout`
    Ordered variables for each solver buffer, together with the swept
    and fixed parameters.

    >>> from cubie.odesystems import (
    ...     Parameter,
    ...     ParameterSet,
    ...     SystemLayout,
    ...     Variable,
    ...     VariableSet,
    ... )
    >>> states = VariableSet.of(Variable, ["x", "y"])
    >>> declared = VariableSet.of(Parameter, {"k": 1.0})
    >>> params = ParameterSet.build(declared, ["k"])
    >>> layout = SystemLayout(states=states, parameters=params)
    >>> layout.dxdt_names
    ('dx', 'dy')
    >>> layout.swept_names
    ('k',)

See Also
--------
:mod:`cubie.odesystems.variables`
    Variable set classes stored on :class:`SystemLayout`.
"""

from typing import Tuple

from attrs import field, frozen
from attrs.validators import (
    deep_iterable as attrsval_deep_iterable,
    instance_of as attrsval_instance_of,
)

from cubie.odesystems.variables import ParameterSet, VariableSet


@frozen(cache_hash=True)
class SystemLayout:
    """Store the ordered variables for each solver buffer of a system.

    When you pass a parameter array directly to a solver, supply one
    row per swept parameter in the order of :attr:`swept_names`.

    Parameters
    ----------
    states
        State variables in state-buffer order.
    parameters
        All declared parameters, marked as swept or fixed, in system
        parameter order.
    observables
        Observable variables in observables-buffer order.
    drivers
        Driver variables in drivers-buffer order.
    driver_derivatives
        Pairs of ``(driver_index, order)`` for the driver derivatives
        the system uses. Cubie places these derivatives after the
        driver values in the drivers buffer, in this order.
    """

    #: State variables in state-buffer order.
    states: VariableSet = field(
        default=VariableSet(()), validator=attrsval_instance_of(VariableSet)
    )
    #: Declared parameters, marked as swept or fixed, in system order.
    parameters: ParameterSet = field(
        default=ParameterSet(()),
        validator=attrsval_instance_of(ParameterSet),
    )
    #: Observable variables in observables-buffer order.
    observables: VariableSet = field(
        default=VariableSet(()), validator=attrsval_instance_of(VariableSet)
    )
    #: Driver variables in drivers-buffer order.
    drivers: VariableSet = field(
        default=VariableSet(()), validator=attrsval_instance_of(VariableSet)
    )
    #: ``(driver_index, order)`` pairs placed after the driver values.
    driver_derivatives: Tuple[Tuple[int, int], ...] = field(
        default=(),
        converter=tuple,
        validator=attrsval_deep_iterable(
            attrsval_deep_iterable(
                attrsval_instance_of(int), attrsval_instance_of(tuple)
            ),
            attrsval_instance_of(tuple),
        ),
    )

    @property
    def state_names(self) -> Tuple[str, ...]:
        """Return the state names in state-buffer order."""
        return self.states.names

    @property
    def dxdt_names(self) -> Tuple[str, ...]:
        """Return the state derivative names in output-buffer order."""
        return tuple(f"d{name}" for name in self.states.names)

    @property
    def swept_names(self) -> Tuple[str, ...]:
        """Return the swept parameter names in parameter-array order."""
        return self.parameters.swept

    @property
    def observable_names(self) -> Tuple[str, ...]:
        """Return the observable names in observables-buffer order."""
        return self.observables.names

    @property
    def driver_names(self) -> Tuple[str, ...]:
        """Return the driver names in drivers-buffer order."""
        return self.drivers.names

    @property
    def num_drivers(self) -> int:
        """Return drivers-buffer length (drivers plus derivatives)."""
        return self.drivers.n + len(self.driver_derivatives)

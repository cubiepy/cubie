"""Containers for ODE system sizes and compile-time settings.

Published Classes
-----------------
:class:`SystemSizes`
    Frozen counts for each variable category in an ODE system.

    >>> from cubie.odesystems import SystemSizes
    >>> sizes = SystemSizes(states=4, observables=2, swept_parameters=3,
    ...                     drivers=1, driver_derivatives=0)
    >>> sizes.states
    4

:class:`ODEData`
    Compile settings for a :class:`~cubie.odesystems.baseODE.BaseODE`:
    precision, operation ordering and the hash of the generated source.

    >>> from numpy import float32
    >>> from cubie.odesystems import ODEData
    >>> data = ODEData(precision=float32, operation_ordering="kahn")
    >>> data.operation_ordering
    'kahn'

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactoryConfig`
    Parent class providing precision and hashing.
:class:`~cubie.odesystems.baseODE.BaseODE`
    Abstract ODE factory that owns an ``ODEData`` as compile settings.
"""

from attrs import Factory, field, frozen
from attrs.validators import (
    in_ as attrsval_in,
    instance_of as attrsval_instance_of,
)

from cubie._env import operation_ordering_default
from cubie.CUDAFactory import CUDAFactoryConfig
from cubie.odesystems.layout import SystemLayout


ALL_ODE_PARAMETERS = frozenset({"operation_ordering"})
OPERATION_ORDERINGS = ("kahn", "greedy", "dfs", "liveness_auto")


@frozen
class SystemSizes:
    """Store counts for each variable category in an ODE system.

    Parameters
    ----------
    states
        Number of state variables in the system.
    observables
        Number of observable variables in the system.
    swept_parameters
        Number of swept parameters.
    drivers
        Total length of the drivers buffer, including both drivers and
        driver derivatives.
    driver_derivatives
        Number of driver derivatives the system uses. Cubie places
        these derivatives after the driver values in the drivers buffer.

    Notes
    -----
    Cubie passes these counts to CUDA kernels to size device buffers
    and shared-memory allocations.
    """

    #: Number of state variables in the system.
    states: int = field(validator=attrsval_instance_of(int))
    #: Number of observable variables in the system.
    observables: int = field(validator=attrsval_instance_of(int))
    #: Number of parameters swept across runs.
    swept_parameters: int = field(validator=attrsval_instance_of(int))
    #: Total drivers-buffer length (drivers plus driver derivatives).
    drivers: int = field(validator=attrsval_instance_of(int))
    #: Number of driver derivatives placed after the drivers.
    driver_derivatives: int = field(validator=attrsval_instance_of(int))

    @classmethod
    def of_layout(cls, layout: SystemLayout) -> "SystemSizes":
        """Build a :class:`SystemSizes` from ``layout``.

        Parameters
        ----------
        layout
            Variable layout of a compiled system.

        Returns
        -------
        SystemSizes
            Variable counts matching every buffer in ``layout``.
        """
        return cls(
            states=layout.states.n,
            observables=layout.observables.n,
            swept_parameters=len(layout.swept_names),
            drivers=layout.num_drivers,
            driver_derivatives=len(layout.driver_derivatives),
        )


@frozen
class ODEData(CUDAFactoryConfig):
    """Compile settings for an ODE system.

    Parameters
    ----------
    precision
        NumPy floating-point data type for generated device functions.
    operation_ordering
        Ordering policy for generated operations: ``"kahn"``,
        ``"greedy"``, ``"dfs"`` or ``"liveness_auto"``.
    fn_hash
        Digest of the values compiled into the generated source. Cubie
        updates this digest from the specialiser whenever the compiled
        parameter set changes.
    """

    #: Operation ordering policy for generated CUDA code.
    operation_ordering: str = field(
        default=Factory(operation_ordering_default),
        validator=attrsval_in(OPERATION_ORDERINGS),
    )
    #: Digest of the values compiled into the generated source.
    fn_hash: str = field(default="", validator=attrsval_instance_of(str))

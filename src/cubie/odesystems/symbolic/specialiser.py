"""Specialise a parsed symbolic system for swept and fixed parameters.

Published Classes
-----------------
:class:`SpecialiserConfig`
    Compile settings for a :class:`SystemSpecialiser`.

:class:`SystemSpecialiser`
    Child factory of :class:`~cubie.odesystems.SymbolicODE` that cubie
    uses to fold fixed parameter values and simplify a parsed system.

    >>> from cubie.odesystems.symbolic.parsing import parse_system
    >>> from cubie.odesystems.symbolic.specialiser import (
    ...     SystemSpecialiser,
    ... )
    >>> from cubie.odesystems.variables import ParameterSet
    >>> parsed = parse_system(
    ...     dxdt=["dx = -k * x + c"],
    ...     states={"x": 1.0},
    ...     parameters={"k": 0.5, "c": 1.0},
    ... )
    >>> specialiser = SystemSpecialiser(
    ...     parsed,
    ...     ParameterSet.build(parsed.declared_parameters, ["k"]),
    ... )
    >>> specialiser.layout.swept_names
    ('k',)
    >>> specialiser.fixed_parameter_values
    {'c': 1.0}

See Also
--------
:class:`~cubie.odesystems.symbolic.parsing.parsed_system.ParsedSystem`
    Parsed system with every parameter kept as a symbol.
:class:`~cubie.odesystems.symbolic.parsing.assemble.SpecialisedSystem`
    Specialised system built and cached by :class:`SystemSpecialiser`.
"""

from typing import Any, Callable, Dict, Tuple

from attrs import field, frozen
from attrs.validators import instance_of as attrsval_instance_of

from cubie.CUDAFactory import CUDAFactory, _CubieConfigBase
from cubie.odesystems.layout import SystemLayout
from cubie.odesystems.ODEData import SystemSizes
from cubie.odesystems.symbolic.parsing.assemble import SpecialisedSystem
from cubie.odesystems.symbolic.parsing.parsed_system import ParsedSystem
from cubie.odesystems.variables import ParameterSet


@frozen
class SpecialiserConfig(_CubieConfigBase):
    """Compile settings for a :class:`SystemSpecialiser`.

    Parameters
    ----------
    compiled_parameters
        Every declared parameter, marked either as swept or as fixed at
        the value cubie compiles into the GPU code.
    """

    #: Swept parameter names and fixed parameter values to compile in.
    compiled_parameters: ParameterSet = field(
        validator=attrsval_instance_of(ParameterSet)
    )


class SystemSpecialiser(CUDAFactory):
    """Assemble a parsed system for the parameters you sweep or fix.

    Cubie attaches one :class:`SystemSpecialiser` to each
    :class:`~cubie.odesystems.SymbolicODE` so that when you change
    swept parameters or fixed parameter values, cubie re-specialises
    the parsed system without re-parsing it.

    Parameters
    ----------
    parsed_system
        Parsed system with every parameter left as a symbol.
    compiled_parameters
        Every declared parameter, marked either as swept or as fixed at
        the value cubie compiles into the GPU code.
    """

    def __init__(
        self,
        parsed_system: ParsedSystem,
        compiled_parameters: ParameterSet,
    ) -> None:
        """Initialise the specialiser for a parsed system and batch.

        Parameters
        ----------
        parsed_system
            Parsed system with every parameter left as a symbol.
        compiled_parameters
            Every declared parameter, marked either as swept or as
            fixed at the value cubie compiles into the GPU code.
        """
        super().__init__()
        self._parsed_system = parsed_system
        self.setup_compile_settings(
            SpecialiserConfig(compiled_parameters=compiled_parameters)
        )

    def build(self) -> SpecialisedSystem:
        """Fold fixed parameter values and simplify the parsed system.

        Returns
        -------
        SpecialisedSystem
            Specialised layout, equations, user callables, source hash
            and mass matrix.
        """
        return self._parsed_system.assemble(
            self.compile_settings.compiled_parameters
        )

    @property
    def compiled_parameters(self) -> ParameterSet:
        """Swept and fixed parameters compiled into this build."""
        return self.compile_settings.compiled_parameters

    @property
    def swept_parameters(self) -> Tuple[str, ...]:
        """Names of the swept parameters in device-array order."""
        return self.compiled_parameters.swept

    @property
    def fixed_parameter_values(self) -> Dict[str, float]:
        """Values cubie compiles in for fixed parameters."""
        return self.compiled_parameters.fixed

    @property
    def layout(self) -> SystemLayout:
        """Variable order for each device array in the build."""
        return self.get_cached_output("layout")

    @property
    def equations(self) -> Any:
        """Specialised equations with fixed parameter values folded."""
        return self.get_cached_output("equations")

    @property
    def functions(self) -> Dict[str, Callable]:
        """User callables cubie injects into generated modules."""
        return self.get_cached_output("functions")

    @property
    def fn_hash(self) -> str:
        """Hash of the specialised equations, layout and bindings."""
        return self.get_cached_output("fn_hash")

    @property
    def sizes(self) -> SystemSizes:
        """Element counts for each buffer in the specialised layout."""
        return self.get_cached_output("sizes")

    @property
    def mass(self) -> Any:
        """Diagonal mass matrix, or ``None`` for a plain ODE."""
        return self.get_cached_output("mass")

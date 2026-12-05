"""Variable records and sorted containers for ODE systems.

Published Classes
-----------------
:class:`Variable`
    Named, unitful quantity without a default value (an observable or a
    driver).

:class:`State`
    State variable with its default initial value.

:class:`Parameter`
    Parameter with its default value.

:class:`VariableSet`
    Ordered, immutable set of variables with name and index lookup.

    >>> from cubie.odesystems import Variable, VariableSet
    >>> observables = VariableSet.of(Variable, ["v", "w"])
    >>> observables.get_indices(["w"])
    array([1], dtype=int32)

:class:`ValuedSet`
    :class:`VariableSet` of states or parameters with default values.

    >>> from cubie.odesystems import State, VariableSet
    >>> states = VariableSet.of(State, {"x": 1.0, "y": 0.0})
    >>> states.defaults
    {'x': 1.0, 'y': 0.0}

:class:`CompiledParameter`
    Parameter marked as either swept across runs or fixed at a constant
    value.

:class:`ParameterSet`
    :class:`VariableSet` of :class:`CompiledParameter` records listing
    every swept parameter and the fixed value of every other parameter.

    >>> from cubie.odesystems import (
    ...     Parameter, ParameterSet, VariableSet,
    ... )
    >>> parameters = VariableSet.of(Parameter, {"a": 1.0, "b": 2.0})
    >>> batch = ParameterSet.build(parameters, ["b"], {"a": 3.0})
    >>> batch.swept, batch.fixed
    (('b',), {'a': 3.0})

See Also
--------
:class:`~cubie.odesystems.layout.SystemLayout`
    Ordered variables for each solver buffer.
"""

from collections.abc import Mapping
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

from attrs import evolve, field, frozen
from numpy import (
    arange as np_arange,
    array as np_array,
    asarray as np_asarray,
    int32 as np_int32,
    ndarray,
)

from cubie._utils import PrecisionDType

DIMENSIONLESS = "dimensionless"


@frozen
class Variable:
    """Represent a named, unitful variable such as an observable.

    Parameters
    ----------
    name
        Symbol name, unique within its :class:`VariableSet`.
    unit
        Unit string shown in result legends. Defaults to
        ``"dimensionless"``.
    """

    #: Symbol name, unique within its :class:`VariableSet`.
    name: str = field(converter=str)
    #: Unit string shown in result legends.
    unit: str = field(default=DIMENSIONLESS, converter=str)


@frozen
class State(Variable):
    """Represent a state variable and its default initial value.

    Parameters
    ----------
    name
        State name, unique within its :class:`ValuedSet`.
    unit
        Unit string shown in result legends.
    default
        Default initial value used when you do not pass an initial
        value for this state.
    """

    #: Default initial value for this state.
    default: float = field(default=0.0, converter=float)


@frozen
class Parameter(Variable):
    """Represent a system parameter and its default value.

    Parameters
    ----------
    name
        Parameter name, unique within its :class:`ValuedSet`.
    unit
        Unit string shown in result legends.
    default
        Default value used when you neither sweep this parameter nor
        override it with a fixed value.
    """

    #: Default value for this parameter.
    default: float = field(default=0.0, converter=float)


def _optional_float(value: Optional[float]) -> Optional[float]:
    """Return ``value`` as a float, leaving ``None`` unchanged."""
    return None if value is None else float(value)


@frozen
class CompiledParameter(Variable):
    """Represent a parameter as compiled for a batch: swept or fixed.

    Cubie reads each swept parameter from the parameters array during
    integration and compiles each fixed parameter's value directly into
    the GPU code. Set ``swept=True`` with ``value=None`` for a swept
    parameter, or ``swept=False`` with a numeric ``value`` for a fixed
    parameter.

    Parameters
    ----------
    name
        Parameter name.
    unit
        Unit string shown in result legends.
    swept
        ``True`` to read this parameter from the parameters array on
        each run, or ``False`` to compile ``value`` as a constant.
    value
        Constant value for a fixed parameter, or ``None`` for a swept
        parameter.

    Raises
    ------
    ValueError
        If a swept parameter is given a value, or a fixed parameter has
        ``value=None``.
    """

    #: Whether cubie reads this parameter from the parameters array.
    swept: bool = field(default=False, converter=bool)
    #: Fixed constant value, or ``None`` when swept.
    value: Optional[float] = field(default=None, converter=_optional_float)

    def __attrs_post_init__(self) -> None:
        if self.swept != (self.value is None):
            raise ValueError(
                f"Parameter '{self.name}' must be swept or have a value, "
                f"not both or neither."
            )


def _unique_entries(instance: Any, attribute: Any, entries: tuple) -> None:
    """Reject a set that names a variable twice."""
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        repeated = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"Variables {repeated} are declared more than once.")


@frozen(cache_hash=True)
class VariableSet:
    """An ordered, immutable set of variables.

    The order is the layout of every array that holds one value per
    variable, so a variable's index is its row in those arrays.

    Parameters
    ----------
    entries
        The variables, in array order.
    """

    #: Ordered tuple of variable records in array order.
    entries: Tuple[Variable, ...] = field(
        converter=tuple, validator=_unique_entries
    )
    _index: Dict[str, int] = field(init=False, eq=False, repr=False)

    def __attrs_post_init__(self) -> None:
        object.__setattr__(
            self,
            "_index",
            {entry.name: row for row, entry in enumerate(self.entries)},
        )

    @classmethod
    def of(
        cls,
        kind: Type[Variable],
        values: Union[Mapping[str, float], Iterable[str], None],
        units: Optional[Mapping[str, str]] = None,
    ) -> "VariableSet":
        """Build a set of ``kind`` records from names or defaults.

        Parameters
        ----------
        kind
            :class:`Variable`, :class:`State` or :class:`Parameter`.
        values
            Mapping of names to defaults, or an iterable of bare names,
            in array order. Bare names for :class:`State` or
            :class:`Parameter` default to ``0.0``.
        units
            Optional mapping of names to unit strings. Omitted names
            default to ``"dimensionless"``.

        Returns
        -------
        VariableSet
            A :class:`ValuedSet` when ``kind`` is :class:`State` or
            :class:`Parameter`, or a :class:`VariableSet` when ``kind``
            is :class:`Variable`.
        """
        units = units or {}
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            values = {str(name): 0.0 for name in values}
        entries = []
        for name, default in values.items():
            unit = units.get(str(name), DIMENSIONLESS)
            if kind is Variable:
                entries.append(Variable(name, unit))
            else:
                entries.append(kind(name, unit, float(default)))
        if kind is Variable:
            return VariableSet(entries)
        return ValuedSet(entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[Variable]:
        return iter(self.entries)

    def __contains__(self, name: object) -> bool:
        return name in self._index

    def __getitem__(self, key: Union[str, int]) -> Variable:
        """Return the variable named ``key``, or at row ``key``."""
        if isinstance(key, str):
            return self.entries[self.index(key)]
        return self.entries[key]

    @property
    def names(self) -> Tuple[str, ...]:
        """Return the variable names in array order."""
        return tuple(self._index)

    @property
    def n(self) -> int:
        """Return the number of variables in this set."""
        return len(self.entries)

    @property
    def empty(self) -> bool:
        """Return ``True`` when this set contains no variables."""
        return not self.entries

    @property
    def units(self) -> Dict[str, str]:
        """Return a mapping of variable names to unit strings."""
        return {entry.name: entry.unit for entry in self.entries}

    def subset(self, names: Iterable[str]) -> "VariableSet":
        """Return a set with only ``names``, keeping this set's order.

        Parameters
        ----------
        names
            Names of variables in this set, in any order.

        Returns
        -------
        VariableSet
            New set of the same type containing only ``names``.

        Raises
        ------
        KeyError
            If any name is not in this set.
        """
        names = set(names)
        unknown = names - set(self._index)
        if unknown:
            raise KeyError(
                f"{sorted(unknown)} are not variables of this set."
            )
        return type(self)(
            [entry for entry in self.entries if entry.name in names]
        )

    def without_values(self) -> "VariableSet":
        """Return names and units in a :class:`VariableSet`."""
        return VariableSet(
            [Variable(entry.name, entry.unit) for entry in self.entries]
        )

    def index(self, name: str) -> int:
        """Return the row index of the variable called ``name``.

        Parameters
        ----------
        name
            Variable name to look up.

        Returns
        -------
        int
            Zero-based row index of ``name``.

        Raises
        ------
        KeyError
            If no variable in this set has that name.
        """
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(
                f"'{name}' is not one of {list(self.names)}. Check that "
                f"you're looking in the right place (states, parameters "
                f"or observables)."
            ) from None

    def get_indices(
        self,
        keys_or_indices: Union[
            str, int, slice, List[Union[str, int]], ndarray
        ],
        silent: bool = False,
    ) -> ndarray:
        """Convert names, indices or a slice into an index array.

        Parameters
        ----------
        keys_or_indices
            A name, an index, a slice, or a sequence of names or of
            indices.
        silent
            Skip names that are not in the set instead of raising.

        Returns
        -------
        numpy.ndarray
            ``int32`` row indices.

        Raises
        ------
        KeyError
            If a name is not in the set and ``silent`` is ``False``.
        IndexError
            If any index is out of range.
        TypeError
            If ``keys_or_indices`` mixes names and indices or has an
            unsupported type.
        """
        if isinstance(keys_or_indices, (list, tuple)):
            if all(isinstance(item, str) for item in keys_or_indices):
                if silent:
                    rows = [
                        self._index[name]
                        for name in keys_or_indices
                        if name in self._index
                    ]
                else:
                    rows = [self.index(name) for name in keys_or_indices]
                indices = np_asarray(rows, dtype=np_int32)
            elif all(isinstance(item, int) for item in keys_or_indices):
                indices = np_asarray(keys_or_indices, dtype=np_int32)
            else:
                kinds = sorted(
                    {type(item).__name__ for item in keys_or_indices}
                )
                raise TypeError(
                    f"Give a list of str names or a list of int indices; "
                    f"this list holds {kinds}."
                )
        elif isinstance(keys_or_indices, str):
            indices = np_asarray(
                [self.index(keys_or_indices)], dtype=np_int32
            )
        elif isinstance(keys_or_indices, int):
            indices = np_asarray([keys_or_indices], dtype=np_int32)
        elif isinstance(keys_or_indices, slice):
            indices = np_arange(self.n)[keys_or_indices].astype(np_int32)
        elif isinstance(keys_or_indices, ndarray):
            indices = keys_or_indices.astype(np_int32)
        else:
            raise TypeError(
                "Give names or indices of variables, not a "
                f"{type(keys_or_indices).__name__}."
            )
        if any(index < 0 or index >= self.n for index in indices):
            raise IndexError(
                f"Indices must lie in 0 to {self.n - 1}; got "
                f"{indices.tolist()}."
            )
        return indices

    def get_labels(self, indices: Union[List[int], ndarray]) -> List[str]:
        """Return the variable names at ``indices``.

        Parameters
        ----------
        indices
            Row indices into this set.

        Returns
        -------
        list of str
            Variable name for each index, in the same order.
        """
        return [self.entries[int(index)].name for index in indices]


def _valued_entries(instance: Any, attribute: Any, entries: tuple) -> None:
    """Raise TypeError if an entry is not a State or Parameter."""
    valueless = [
        entry.name
        for entry in entries
        if not isinstance(entry, (State, Parameter))
    ]
    if valueless:
        raise TypeError(
            f"Variables {valueless} have no default; a ValuedSet holds "
            f"states or parameters."
        )


def _compiled_entries(
    instance: Any, attribute: Any, entries: tuple
) -> None:
    """Raise TypeError if an entry is not a CompiledParameter."""
    uncompiled = [
        entry.name
        for entry in entries
        if not isinstance(entry, CompiledParameter)
    ]
    if uncompiled:
        raise TypeError(
            f"Variables {uncompiled} are not compiled parameters; a "
            f"ParameterSet holds CompiledParameter records."
        )


@frozen(cache_hash=True)
class ValuedSet(VariableSet):
    """A set of states or parameters, with their defaults.

    Parameters
    ----------
    entries
        The :class:`State` or :class:`Parameter` records, in array
        order.
    """

    #: Ordered tuple of :class:`State` or :class:`Parameter` records.
    entries: Tuple[Variable, ...] = field(
        converter=tuple, validator=[_unique_entries, _valued_entries]
    )

    @property
    def defaults(self) -> Dict[str, float]:
        """Return a mapping of variable names to defaults in order."""
        return {entry.name: entry.default for entry in self.entries}

    def defaults_array(self, precision: PrecisionDType) -> ndarray:
        """Return the default values as a 1D array of ``precision``.

        Parameters
        ----------
        precision
            NumPy floating-point dtype for the returned array.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of defaults in row order.
        """
        return np_array(
            [entry.default for entry in self.entries], dtype=precision
        )

    def with_defaults(self, values: Mapping[str, float]) -> "ValuedSet":
        """Return a copy with updated defaults for ``values``.

        Parameters
        ----------
        values
            Mapping of variable names to new default values.

        Returns
        -------
        ValuedSet
            New set with the requested default values replaced.

        Raises
        ------
        KeyError
            If any name is not in this set.
        """
        unknown = [name for name in values if name not in self._index]
        if unknown:
            raise KeyError(
                f"{sorted(unknown)} are not variables of this set."
            )
        entries = tuple(
            evolve(entry, default=values[entry.name])
            if entry.name in values
            else entry
            for entry in self.entries
        )
        return evolve(self, entries=entries)


@frozen(cache_hash=True)
class ParameterSet(VariableSet):
    """Store the swept and fixed parameters of a compiled system.

    Contains one :class:`CompiledParameter` per declared parameter in
    system parameter order. When you pass a parameter array directly to
    a solver, supply one row per swept parameter in the order of
    :attr:`swept`.

    Parameters
    ----------
    entries
        One :class:`CompiledParameter` per parameter, in system order.
    """

    #: Ordered tuple of :class:`CompiledParameter` records.
    entries: Tuple[Variable, ...] = field(
        converter=tuple, validator=[_unique_entries, _compiled_entries]
    )

    @staticmethod
    def _resolve(
        parameters: ValuedSet,
        swept: Iterable[str],
        values: Optional[Mapping[str, float]],
    ) -> Tuple[Tuple[str, bool, Optional[float]], ...]:
        """Return ``(name, swept, value)`` tuples in parameter order.

        Raises
        ------
        KeyError
            If a name is not a parameter.
        ValueError
            If a swept name repeats or also has a value.
        """
        swept = tuple(swept)
        values = values or {}
        if len(set(swept)) != len(swept):
            raise ValueError(f"Swept parameters {list(swept)} repeat.")
        unknown = [
            name for name in (*swept, *values) if name not in parameters
        ]
        if unknown:
            raise KeyError(
                f"{sorted(unknown)} are not parameters of this system."
            )
        clashing = sorted(set(values) & set(swept))
        if clashing:
            raise ValueError(
                f"{clashing} are swept, so they have no fixed value."
            )
        swept = set(swept)
        return tuple(
            (entry.name, True, None)
            if entry.name in swept
            else (
                entry.name,
                False,
                float(values.get(entry.name, entry.default)),
            )
            for entry in parameters
        )

    @classmethod
    def build(
        cls,
        parameters: ValuedSet,
        swept: Iterable[str] = (),
        values: Optional[Mapping[str, float]] = None,
    ) -> "ParameterSet":
        """Return the set that sweeps ``swept`` and fixes the others.

        Parameters
        ----------
        parameters
            The declared parameters with their default values.
        swept
            Names of the parameters to sweep, in any order. Pass
            parameter arrays with one row per swept parameter, in the
            system's parameter order.
        values
            Fixed values for a subset of the other parameters.
            ``build`` fixes every parameter neither swept nor named
            here at its default value.

        Returns
        -------
        ParameterSet
            The swept and fixed parameters.

        Raises
        ------
        KeyError
            If any name is not a declared parameter.
        ValueError
            If a swept parameter name repeats or also appears in
            ``values``.
        """
        resolved = cls._resolve(parameters, swept, values)
        return cls(
            [
                CompiledParameter(name, parameters[name].unit, is_swept, value)
                for name, is_swept, value in resolved
            ]
        )

    @property
    def swept(self) -> Tuple[str, ...]:
        """Return the swept parameter names in parameter-array order."""
        return tuple(entry.name for entry in self.entries if entry.swept)

    @property
    def fixed(self) -> Dict[str, float]:
        """Return a mapping of fixed parameter names to their values."""
        return {
            entry.name: entry.value
            for entry in self.entries
            if not entry.swept
        }

"""Exceptions raised by structural simplification consistency checks.

Cubie models these exception types on StateSelection.jl (commit
74df007e, ``src/utils.jl``, ``InvalidSystemException``,
``ExtraVariablesSystemException`` and
``ExtraEquationsSystemException``).
"""

from typing import Sequence


class InvalidSystemError(ValueError):
    """Raised when a system is structurally singular or invalid."""


class ExtraVariablesSystemError(InvalidSystemError):
    """Raised when a system has more unknowns than equations.

    Cubie reports a best-effort list of unmatched variables. Which
    variables are truly underdetermined depends on your model.
    """


class ExtraEquationsSystemError(InvalidSystemError):
    """Raised when a system has more equations than unknowns.

    Cubie reports a best-effort list of unmatched equations. Which
    equations are truly redundant depends on your model.
    """


def raise_unmatched(
    summary: str,
    equations: Sequence[str],
    variables: Sequence[str],
) -> None:
    """Raise an error for equations and variables left unmatched.

    Cubie formats ``summary`` followed by any unmatched equations and
    variables, one per line. When both sequences are empty, cubie
    returns without raising.

    Parameters
    ----------
    summary
        Opening sentence describing the mismatch.
    equations
        Formatted equation strings left unmatched.
    variables
        Formatted variable names left unmatched.

    Raises
    ------
    InvalidSystemError
        When both ``equations`` and ``variables`` are non-empty.
    ExtraEquationsSystemError
        When only ``equations`` is non-empty.
    ExtraVariablesSystemError
        When only ``variables`` is non-empty.
    """

    message = summary
    if equations:
        message += "\nUnmatched equation(s):\n" + "\n".join(equations)
    if variables:
        message += "\nUnmatched variable(s):\n" + "\n".join(variables)
    if equations and variables:
        raise InvalidSystemError(message)
    if equations:
        raise ExtraEquationsSystemError(message)
    if variables:
        raise ExtraVariablesSystemError(message)

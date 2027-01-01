"""Add an option to ``cuda.jit`` that keeps 32-bit integers 32 bits wide.

Set ``integer32_arithmetic=True`` to get ``uint32`` results from ``+``,
``-``, ``*``, ``//``, ``%`` and ``range`` when you give every operand as
a ``uint32`` or as an integer literal that fits in one. You get
``int32`` results from ``int32`` operands in the same way.
"""

import operator

from numba_cuda_mlir import decorators as _decorators
from numba_cuda_mlir.extending import refresh_registries, typing_registry
from numba_cuda_mlir.lowering_utilities.context import (
    get_compilation_options,
)
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.typing.templates import (
    AbstractTemplate,
    signature,
)


_stock_get_schema = _decorators._get_schema


def _get_schema():
    """Return the ``cuda.jit`` options with ``integer32_arithmetic``."""
    return (
        *_stock_get_schema(),
        _decorators.MLIRJITOption(
            name="integer32_arithmetic",
            types=bool,
            default_value=False,
            help="Keep 32-bit integer arithmetic 32 bits wide",
        ),
    )


_decorators._get_schema = _get_schema


def _operand_type(args):
    """Return the 32-bit integer type of ``args``, or ``None``."""
    # Read the options of the function that the backend is compiling.
    if not get_compilation_options().get("integer32_arithmetic"):
        return None
    literals = {arg for arg in args if isinstance(arg, types.IntegerLiteral)}
    for candidate in (types.uint32, types.int32):
        if set(args) - literals == {candidate} and all(
            candidate.minval <= literal.literal_value <= candidate.maxval
            for literal in literals
        ):
            return candidate
    return None


class _Integer32Operator(AbstractTemplate):
    """Type an arithmetic operator on 32-bit integers."""

    # Numba tries "cuda" templates before the ones that widen.
    metadata = {"target": "cuda"}
    prefer_literal = True

    def generic(self, args, kws):
        """Return the 32-bit signature, or ``None`` for other types."""
        operand_type = _operand_type(args)
        if operand_type is None:
            return None
        return signature(operand_type, operand_type, operand_type)


class _Integer32Range(AbstractTemplate):
    """Type ``range`` over 32-bit integers."""

    key = range
    metadata = {"target": "cuda"}
    prefer_literal = True

    def generic(self, args, kws):
        """Return the 32-bit signature, or ``None`` for other types."""
        operand_type = _operand_type(args)
        if operand_type is None:
            return None
        return signature(
            types.RangeType(operand_type), *[operand_type] * len(args)
        )


for _operator in (
    operator.add,
    operator.iadd,
    operator.sub,
    operator.isub,
    operator.mul,
    operator.imul,
    operator.floordiv,
    operator.ifloordiv,
    operator.mod,
    operator.imod,
):
    _template = type(
        f"_Integer32_{_operator.__name__}",
        (_Integer32Operator,),
        {"key": _operator},
    )
    typing_registry.register_global(_operator, types.Function(_template))
typing_registry.register_global(range, types.Function(_Integer32Range))
refresh_registries(typing=True, target=False, include_uninitialized_cuda=False)

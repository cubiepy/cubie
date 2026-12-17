"""Cubie device intrinsics with ``numba-cuda-mlir`` typing and lowering.

Published Objects
-----------------
:func:`narrow_f64`
    Narrow a float64 to float32 without flushing subnormal results.
:func:`unroll_if`
    Control loop unrolling in device code. The AST pass in
    :mod:`cubie.backend._mlir_cubie_extensions` rewrites calls into
    ``cuda.experimental.unroll`` hints or plain loops based on
    ``flag`` and ``count``.
:data:`UnrollFlag`
    Type alias for an ``(unroll, count)`` loop-unrolling flag pair.
"""

from typing import Optional, Tuple

import numpy as np

from numba_cuda_mlir._mlir import ir as _ir
from numba_cuda_mlir._mlir.dialects import llvm as _llvm
from numba_cuda_mlir.extending import type_callable
from numba_cuda_mlir.lowering.builtins import lower as _lower, type_convert
from numba_cuda_mlir.lowering_utilities import try_extract_constant
from numba_cuda_mlir.numba_cuda import types


def narrow_f64(value):
    """Narrow a float64 to float32 without flushing subnormal results.

    Emit a round-to-nearest ``cvt.rn.f32.f64`` instruction on the GPU
    and fall back to :class:`numpy.float32` in Python.

    Parameters
    ----------
    value : float
        Double-precision value to narrow.

    Returns
    -------
    numpy.float32
        Narrowed single-precision value.
    """
    return np.float32(value)


@type_callable(narrow_f64)
def _type_narrow_f64(context):
    """Register ``narrow_f64`` typing from float64 to float32."""
    def typer(value):
        if value == types.float64:
            return types.float32

    return typer


@_lower(narrow_f64, types.Float)
def _lower_narrow_f64(builder, target, args, kwargs):
    """Lower ``narrow_f64`` to ``cvt.rn.f32.f64`` inline PTX."""
    value = builder.load_var(args[0])
    if (
        isinstance(value, _ir.Value)
        and isinstance(value.type, _ir.F64Type)
        and try_extract_constant(value) is None
    ):
        result = _llvm.inline_asm(
            _ir.F32Type.get(), [value], "cvt.rn.f32.f64 $0, $1;", "=f,d"
        )
        builder.store_var(target, result)
        return
    type_convert(builder, target, args, kwargs)


UnrollFlag = Tuple[bool, Optional[int]]
"""Type alias for a loop-unrolling flag pair ``(unroll, count)``."""


def unroll_if(iterable, flag, count=None):
    """Return ``iterable`` unchanged at runtime.

    During CUDA compilation, the ``unroll_if`` AST pass rewrites calls
    to this helper into ``cuda.experimental.unroll`` hints or plain
    loops based on ``flag`` and ``count``.

    Parameters
    ----------
    iterable : Iterable
        Loop iterable (typically ``range(n)``).
    flag : bool or UnrollFlag
        Loop-unrolling flag resolved at compile time from the closure.
    count : int, optional
        Explicit unroll count overriding the count in ``flag`` when
        unrolling is enabled.

    Returns
    -------
    Iterable
        ``iterable`` unchanged.
    """
    return iterable

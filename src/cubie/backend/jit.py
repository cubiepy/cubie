"""Keyword arguments for ``cuda.jit``.

Published Objects
-----------------
:data:`JIT_FLAG_DEFAULTS`
    Default ``cuda.jit`` fast-math and LTO flags.
:data:`compile_kwargs`
    Keyword arguments for import-time ``@cuda.jit`` decorators.
:func:`get_jit_kwargs`
    Build ``cuda.jit`` keyword arguments from a
    :class:`~cubie.CUDAFactory.JITFlags` instance.
"""

from types import MappingProxyType
from typing import Any, Mapping, Optional, Union

from cubie._env import lineinfo_default


# MLIR JIT options included in every compile.
_BACKEND_JIT_OPTIONS: Mapping[str, Any] = MappingProxyType(
    {"experimental_ast_transforms": True, "integer32_arithmetic": True}
)

JIT_FLAG_DEFAULTS: Mapping[str, bool] = MappingProxyType(
    {
        "nsz": True,
        "contract": True,
        "arcp": True,
        "afn": True,
        "reassoc": False,
        "ftz": True,
        "lto": True,
    }
)
"""Default ``cuda.jit`` fast-math and LTO flags.

Excludes ``lineinfo``, which defaults from the ``CUBIE_LINEINFO``
environment variable.
"""


def _render_jit_kwargs(lineinfo: bool) -> dict[str, Any]:
    """Return default ``cuda.jit`` keyword arguments for ``lineinfo``.

    Parameters
    ----------
    lineinfo : bool
        Whether to include source-line information in compiled kernels.

    Returns
    -------
    dict[str, Any]
        Keyword arguments containing ``fastmath``, ``lineinfo``,
        ``lto``, ``experimental_ast_transforms``, and
        ``integer32_arithmetic``.
    """
    return {
        "fastmath": {
            name for name, on in JIT_FLAG_DEFAULTS.items()
            if on and name != "lto"
        },
        "lineinfo": lineinfo,
        "lto": JIT_FLAG_DEFAULTS["lto"],
        **_BACKEND_JIT_OPTIONS,
    }


compile_kwargs: Mapping[str, Any] = MappingProxyType(
    _render_jit_kwargs(lineinfo_default())
)
"""Default ``cuda.jit`` keyword arguments for import-time device
functions.

Per-build factory compilations read
:attr:`~cubie.CUDAFactory.CUDAFactory.jit_kwargs` (or call
:func:`get_jit_kwargs`).
"""


def get_jit_kwargs(
    jit_flags: Optional[Union[Any, bool]] = None,
) -> dict[str, Any]:
    """Return per-build ``cuda.jit`` keyword arguments.

    Parameters
    ----------
    jit_flags : :class:`~cubie.CUDAFactory.JITFlags` or bool or None
        A :class:`~cubie.CUDAFactory.JITFlags` instance (or any object
        exposing ``fastmath``, ``lineinfo``, and ``lto`` attributes), a
        ``bool`` to override ``lineinfo`` on top of the defaults, or
        ``None`` to use the defaults.

    Returns
    -------
    dict[str, Any]
        Keyword arguments containing ``fastmath``, ``lineinfo``,
        ``lto``, ``experimental_ast_transforms``, and
        ``integer32_arithmetic``.
    """
    if jit_flags is None:
        return _render_jit_kwargs(lineinfo_default())
    if isinstance(jit_flags, bool):
        return _render_jit_kwargs(jit_flags)
    return {
        "fastmath": jit_flags.fastmath,
        "lineinfo": jit_flags.lineinfo,
        "lto": jit_flags.lto,
        **_BACKEND_JIT_OPTIONS,
    }


__all__ = ["JIT_FLAG_DEFAULTS", "compile_kwargs", "get_jit_kwargs"]

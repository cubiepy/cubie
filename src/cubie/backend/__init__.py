"""CUDA backend shims, compilation defaults, and hardware queries.

Provide ``numba-cuda-mlir`` compatibility shims, ``cuda.jit`` keyword
defaults, device hardware queries, MLIR lowering for device
intrinsics, and the typed-IR block scheduler. Importing this package
has no side effects; cubie imports the shim modules directly from
``cubie/__init__.py``.
"""

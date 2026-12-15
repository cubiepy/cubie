JIT keyword arguments
=====================

.. module:: cubie.backend.jit

In :mod:`cubie.backend.jit`, cubie defines the default ``cuda.jit``
compilation flags and builds keyword dictionaries for import-time and
factory-compiled CUDA functions.

.. autodata:: JIT_FLAG_DEFAULTS

.. autodata:: compile_kwargs

.. autofunction:: get_jit_kwargs

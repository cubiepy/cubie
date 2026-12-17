JIT keyword arguments
=====================

.. module:: cubie.backend.jit

In :mod:`cubie.backend.jit`, cubie defines the default ``cuda.jit``
compilation flags and builds keyword dictionaries for import-time device
functions and per-build factory compilations. When you implement a
:class:`~cubie.CUDAFactory.CUDAFactory`, read its
:attr:`~cubie.CUDAFactory.CUDAFactory.jit_kwargs` property rather than
calling :func:`get_jit_kwargs` directly.

.. autodata:: JIT_FLAG_DEFAULTS

.. autodata:: compile_kwargs

.. autofunction:: get_jit_kwargs

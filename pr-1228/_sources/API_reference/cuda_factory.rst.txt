CUDA factories
==============

.. module:: cubie.CUDAFactory

In :mod:`cubie.CUDAFactory`, cubie provides the cached-compilation base
classes and frozen settings containers that every CUDA-generating component
builds on. You subclass :class:`CUDAFactory` and :class:`CUDAFactoryConfig`
(or their multiple-instance counterparts) to compile device functions lazily
and invalidate them when compile settings change.

.. autoclass:: CUDAFactory
   :members:
   :show-inheritance:

.. autoclass:: CUDAFactoryConfig
   :members:
   :show-inheritance:

.. autoclass:: CUDADispatcherCache
   :members:
   :show-inheritance:

.. autoclass:: MultipleInstanceCUDAFactory
   :members:
   :show-inheritance:

.. autoclass:: MultipleInstanceCUDAFactoryConfig
   :members:
   :show-inheritance:

.. autoclass:: FrozenSettings
   :members:
   :show-inheritance:

.. autoclass:: DerivedValues
   :members:
   :show-inheritance:

.. autoclass:: JITFlags
   :members:
   :show-inheritance:

.. autoclass:: UnrollFlags
   :members:
   :show-inheritance:

.. autoclass:: UnrollChoice
   :members:
   :show-inheritance:

.. autofunction:: build_config

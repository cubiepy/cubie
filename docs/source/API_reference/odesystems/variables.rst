Variables
=========

.. currentmodule:: cubie.odesystems.variables

When you create a system, cubie stores its states, parameters,
observables and drivers in :class:`VariableSet` containers sorted
alphabetically by name. For states and parameters, cubie records their
default values in a :class:`ValuedSet`. When you solve a batch, cubie
builds a :class:`ParameterSet` recording which parameters vary across
runs and which stay fixed at a single value compiled into the GPU code.

.. autoclass:: Variable
    :members:

.. autoclass:: State
    :members:
    :show-inheritance:

.. autoclass:: Parameter
    :members:
    :show-inheritance:

.. autoclass:: CompiledParameter
    :members:
    :show-inheritance:

.. autoclass:: VariableSet
    :members:

.. autoclass:: ValuedSet
    :members:
    :show-inheritance:

.. autoclass:: ParameterSet
    :members:
    :show-inheritance:

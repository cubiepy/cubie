ODEData
=======

.. currentmodule:: cubie.odesystems

.. autoclass:: ODEData
    :members:
    :show-inheritance:

.. py:data:: cubie.odesystems.ODEData.OPERATION_ORDERINGS
   :type: tuple[str, ...]

   Valid ``operation_ordering`` policies accepted by :class:`ODEData`:
   ``("kahn", "greedy", "dfs", "liveness_auto")``.

.. py:data:: cubie.odesystems.ODEData.ALL_ODE_PARAMETERS
   :type: frozenset[str]

   Compile-setting names recognised by :class:`ODEData`
   (``frozenset({"operation_ordering"})``).

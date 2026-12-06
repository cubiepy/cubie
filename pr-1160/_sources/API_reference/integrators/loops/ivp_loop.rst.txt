IVPLoop
=======

.. currentmodule:: cubie.integrators.loops.ode_loop

.. autoclass:: IVPLoop
    :members:
    :show-inheritance:

.. autoclass:: IVPLoopCache
    :members:
    :show-inheritance:

.. py:data:: ALL_LOOP_SETTINGS
   :type: set[str]

   Compile-critical loop setting names accepted by :class:`IVPLoop`.

   You can pass these setting names as keyword arguments to
   :class:`IVPLoop` or :meth:`IVPLoop.update`. Parent factories filter
   forwarded keyword arguments against this set. Along with the
   loop-specific parameters below, this set includes all unroll settings
   from :data:`~cubie.CUDAFactory.ALL_UNROLL_PARAMETERS` and JIT compiler
   flags from :data:`~cubie.CUDAFactory.ALL_JIT_PARAMETERS`.

   .. list-table:: Parameter Summary
      :header-rows: 1

      * - Parameter
        - Accepted By
        - Description
      * - ``save_every``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Interval between regularly saved state snapshots.
      * - ``summarise_every``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Summary window length, or ``None`` for a single end-of-run
          summary.
      * - ``sample_summaries_every``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Interval between summary samples.
      * - ``dt``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Initial step size.
      * - ``is_adaptive``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Whether cubie runs the loop with an adaptive step controller.
      * - ``save_last``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Whether cubie saves the final state regardless of interval
          alignment.
      * - ``save_regularly``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Whether cubie saves snapshots at ``save_every`` intervals.
      * - ``summarise_last``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Whether cubie writes one summary at the end of the run.
      * - ``summarise_regularly``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Whether cubie writes a summary at the end of each
          ``summarise_every`` window.
      * - ``state_location`` … ``proposed_counters_location``
        - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        - Memory location (``"local"`` or ``"shared"``) for each buffer.

Troubleshooting
===============

CUDA Not Found
--------------

If cubie cannot find a GPU, it raises an error such as
``NoCudaDeviceError`` the first time you build or run a solver.

1. Check that your computer has an NVIDIA GPU and driver by running
   ``nvidia-smi`` in a terminal. You should see your GPU and the newest
   CUDA version your driver supports in its output. If the command is
   missing, install the NVIDIA driver.
2. Then either install a CUDA toolkit yourself, or reinstall cubie with a
   toolkit included: ``pip install cubie[cuda13]``, or
   ``pip install cubie[cuda12]`` if you see a CUDA version below 13 in the
   ``nvidia-smi`` output.

Failed Runs
-----------

When a run fails, cubie stops integrating it, fills its output with NaN,
and records why in ``result.status_messages``. You can look up the failed
run's index in that dict to see the status codes cubie set for it. Cubie
can set more than one status code for a run. In an adaptive solve, cubie
retries a failed implicit solve with a smaller step, so you will usually
see the Newton and linear-solver codes together with ``STEP_TOO_SMALL``.
In a fixed-step solve, cubie ends the run at the first failed step.

``STEP_TOO_SMALL``
~~~~~~~~~~~~~~~~~~

Cubie needed a step smaller than ``dt_min`` to meet your tolerances.

- Lower ``dt_min`` if it is not much smaller than the fastest change in
  your system (see :doc:`/user_guide/using_the_solver/timing`).
- Try a method suited to how stiff your problem is (see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`).
- Loosen ``rtol`` and ``atol`` (see
  :doc:`/user_guide/using_the_solver/configuration`).
- If your tolerances are much below ``1e-6``, switch to double precision.
  In single precision, cubie works with about seven significant digits, so it
  cannot meet tighter tolerances. Pass ``precision=np.float64`` to
  ``create_ODE_system``, or to ``solve_ivp`` when you give it the equations
  directly.

``STAGNATION``
~~~~~~~~~~~~~~

Cubie took steps too small to move time forward. Try the same fixes as for
``STEP_TOO_SMALL``.

``MAX_NEWTON_ITERATIONS_EXCEEDED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not converge the Newton iteration of an implicit method within
``newton_max_iters`` iterations.

- Try a method suited to how stiff your problem is (see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`).
- In a fixed-step solve, lower ``dt`` (see
  :doc:`/user_guide/using_the_solver/timing`).
- Raise ``newton_max_iters`` (see
  :doc:`/user_guide/using_the_solver/configuration`).

``NEWTON_DIVERGENCE``
~~~~~~~~~~~~~~~~~~~~~

Cubie moved further from the solution with each Newton update of an
implicit method, instead of closer.

- Try a method suited to how stiff your problem is (see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`).
- In a fixed-step solve, lower ``dt`` (see
  :doc:`/user_guide/using_the_solver/timing`).
- Double-check that your equations and starting values match what you
  intended.

``MAX_LINEAR_ITERATIONS_EXCEEDED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not converge an iterative linear solve within
``krylov_max_iters`` iterations. See
:doc:`/user_guide/using_the_solver/configuration` for each of these
settings.

- Switch to the direct solver with ``linear_correction_type="lu"``.
- Try a different ``preconditioner_type`` or ``preconditioner_order``.
- Raise ``krylov_max_iters``.

``BICGSTAB_BREAKDOWN``
~~~~~~~~~~~~~~~~~~~~~~

Cubie stopped a BiCGSTAB linear solve before it converged, because of a
numerical breakdown in BiCGSTAB. Switch to a different
``linear_correction_type``, such as ``"lu"`` (see
:doc:`/user_guide/using_the_solver/configuration`).

``DAE_INITIALISATION_FAILED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not make the algebraic states of a DAE consistent with the
equations at the start of the run, so cubie ended the run at ``t0`` with
your starting values. See :doc:`/user_guide/using_the_solver/configuration`.

- Give starting values for the algebraic states that are closer to
  consistent.
- Try ``dae_initialisation="shampine"`` so cubie can adjust both
  differential and algebraic starting values, or
  ``dae_initialisation="none"`` to skip initialisation when your starting
  values are already consistent.

Running Out of GPU Memory
-------------------------

Cubie splits large batches into chunks automatically, so out-of-memory
errors usually happen when another process is sharing the GPU or when you
still have older :class:`~cubie.batchsolving.solver.Solver` instances open
that have not released their GPU memory.

- Call :meth:`~cubie.batchsolving.solver.Solver.close` (or use
  ``with Solver(...) as solver:``) when you finish with a solver to
  release its GPU memory immediately.
- Switch the shared memory manager to active limiting
  (``default_memmgr.set_limit_mode("active")`` after importing
  ``default_memmgr`` from ``cubie``) and lower ``mem_proportion`` (for
  example, ``mem_proportion=0.5``) if other processes share the GPU. When
  you enable active mode, cubie enforces that limit across every solver
  sharing ``default_memmgr`` (see :doc:`/user_guide/advanced/memory`).
- Reduce the output size per run with ``save_variables``, a larger
  ``save_every``, or summary metrics instead of full trajectories (see
  :doc:`/user_guide/using_the_solver/results`).

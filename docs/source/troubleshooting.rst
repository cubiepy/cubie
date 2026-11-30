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
and records why in ``result.status_messages``. Look up the failed run's
index in that dict to see the status codes cubie set for it; cubie can
set more than one for a run. In an adaptive solve, cubie retries a failed
implicit solve with a smaller step, so you will usually see the Newton and
linear-solver codes together with ``STEP_TOO_SMALL``. In a fixed-step
solve, cubie ends the run at the first failed step.

``STEP_TOO_SMALL``
~~~~~~~~~~~~~~~~~~

Cubie needed a step smaller than ``dt_min`` to meet your tolerances.

- You can lower ``dt_min`` if it is not much smaller than the fastest change
  in your system; see :doc:`/user_guide/using_the_solver/timing`.
- You can choose a method that suits how stiff your problem is; see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`.
- You can loosen ``rtol`` and ``atol``; see
  :doc:`/user_guide/using_the_solver/configuration`.
- For tolerances much below ``1e-6``, you can switch to double precision.
  In single precision, cubie works with about seven significant digits, so it
  cannot meet tighter tolerances. You can pass ``precision=np.float64`` to
  ``create_ODE_system``, or to ``solve_ivp`` when you give it the equations
  directly.

``STAGNATION``
~~~~~~~~~~~~~~

Cubie took steps too small to move time forward. You can try the same fixes
as for ``STEP_TOO_SMALL``.

``MAX_NEWTON_ITERATIONS_EXCEEDED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not converge the Newton iteration of an implicit method within
``newton_max_iters`` iterations.

- You can choose a method that suits how stiff your problem is; see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`.
- In a fixed-step solve, you can lower ``dt``; see
  :doc:`/user_guide/using_the_solver/timing`.
- You can raise ``newton_max_iters``; see
  :doc:`/user_guide/using_the_solver/configuration`.

``NEWTON_DIVERGENCE``
~~~~~~~~~~~~~~~~~~~~~

Cubie moved further from the solution with each Newton update of an
implicit method, instead of closer.

- You can choose a method that suits how stiff your problem is; see
  :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`.
- In a fixed-step solve, you can lower ``dt``; see
  :doc:`/user_guide/using_the_solver/timing`.
- You can double-check that your equations and starting values match what
  you intended.

``MAX_LINEAR_ITERATIONS_EXCEEDED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not converge an iterative linear solve within
``krylov_max_iters`` iterations. See
:doc:`/user_guide/using_the_solver/configuration` for each of these
settings.

- You can switch to the direct solver with ``linear_correction_type="lu"``.
- You can try a different ``preconditioner_type`` or
  ``preconditioner_order``.
- You can raise ``krylov_max_iters``.

``BICGSTAB_BREAKDOWN``
~~~~~~~~~~~~~~~~~~~~~~

Cubie stopped a BiCGSTAB linear solve before it converged, because of a
numerical breakdown in BiCGSTAB. You can switch to a different
``linear_correction_type``, such as ``"lu"``; see
:doc:`/user_guide/using_the_solver/configuration`.

``DAE_INITIALISATION_FAILED``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie could not make the algebraic states of a DAE consistent with the
equations at the start of the run, so cubie ended the run at ``t0`` with
your starting values. See :doc:`/user_guide/using_the_solver/configuration`.

- You can give starting values for the algebraic states that are closer to
  consistent.
- You can set ``dae_initialisation="shampine"`` to use the other
  initialisation method, or ``"none"`` to skip it.

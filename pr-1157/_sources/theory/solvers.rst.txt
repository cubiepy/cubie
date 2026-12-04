Nonlinear Solvers
=================

When you choose an implicit integration method (backward Euler,
Crank--Nicolson, DIRK or FIRK), cubie solves a system of nonlinear
equations on every time step. When you choose a Rosenbrock-W method,
cubie solves linear systems directly without Newton iteration. This page
explains how cubie solves those nonlinear and linear systems on the GPU.

Why Implicit Methods Need a Solver
----------------------------------

With an explicit method, you know the state at the start of a step, so
cubie can evaluate the derivative directly and advance the solution.
With an implicit method, the slope at a new point depends on the unknown
state at that same point. For an implicit Runge--Kutta stage, the stage
slope :math:`k_i` appears on both sides of the equation:

.. math::

   k_i = f\!\Bigl(t_n + c_i h,\; x_n + h \sum_j a_{ij}\, k_j\Bigr)

Because you cannot evaluate :math:`k_i` directly from known values,
cubie rewrites the stage equations as a root-finding problem:

.. math::

   G(K) = K - F(K) = 0

where :math:`K` is the combined vector of stage slopes and :math:`F(K)`
is the right-hand side evaluated at the corresponding intermediate
states. Cubie then searches for the :math:`K` that makes the residual
:math:`G(K)` close to zero.

Newton Iteration
----------------

With Newton's method, cubie turns a nonlinear root-finding problem into
a short sequence of linear equations. Starting from an initial guess
:math:`K^{(0)}` (which cubie extrapolates from the previous step when
the method supports stage prediction), cubie linearises :math:`G` around
the current guess, solves for a correction :math:`\Delta K`, and adds
that correction to the guess:

.. math::

   M\, \Delta K = -G(K^{(m)}), \qquad K^{(m+1)} = K^{(m)} + \Delta K

Here :math:`M \approx \partial G / \partial K` is built from the
Jacobian of :math:`f`, the step size, and the method's tableau
coefficients.

On most DIRK and FIRK methods, cubie uses *inexact* (simplified) Newton
by default (``inexact_newton=True``), evaluating the Jacobian once at
the start of the step and reusing the same matrix across every Newton
iteration. When your equations are strongly nonlinear and a frozen
Jacobian converges slowly, you can set ``inexact_newton=False`` so cubie
updates the Jacobian on every iteration.

After each update, cubie checks how quickly the corrections are
shrinking relative to your ``newton_atol`` and ``newton_rtol``
tolerances. If the updates stop shrinking or diverge, or if cubie
reaches ``newton_max_iters`` without converging, cubie rejects the step.
Under an adaptive step controller, cubie retries the step with a smaller
step size :math:`h`.

Linear Solvers
--------------

Every Newton update—and every stage of a Rosenbrock-W method—requires
cubie to solve a linear system :math:`M \Delta K = r`. For an
:math:`s`-stage coupled method on an :math:`n`-state system, this linear
system has :math:`s \times n` unknowns. Storing a dense matrix per
trajectory across thousands of parallel GPU runs would exhaust device
memory quickly.

Cubie avoids dense matrices by giving you two kinds of linear solver,
chosen with ``linear_correction_type`` (see
:doc:`/user_guide/using_the_solver/configuration`):

**Direct sparse LU (``"lu"``)**
   When cubie compiles your equations, it inspects their sparsity
   pattern and builds a sparse LU factorisation tailored to that
   pattern. Cubie solves each linear system directly without iterating.
   When you combine ``"lu"`` with ``inexact_newton=True`` and
   ``prefactored=True``, cubie factorises the frozen matrix once per
   step and reuses those factors across every Newton update. Direct LU
   is cubie's default for every DAE and for most DIRK, FIRK, and
   Rosenbrock-W methods (see
   :doc:`/user_guide/using_the_solver/configuration` for per-method
   defaults), and is usually the most reliable choice for stiff
   systems.

**Matrix-free iterative solvers (``"minimal_residual"``, ``"steepest_descent"``, ``"bicgstab"``)**
   Instead of storing :math:`M`, cubie evaluates only the action of
   :math:`M` on a vector :math:`v`—applying the Jacobian :math:`J` to
   each stage vector and combining the stages with the tableau weights
   :math:`A`:

   .. math::

      v \mapsto M\, v = v - h\, (A \otimes I)\, (I \otimes J)\, v

   Cubie generates the Jacobian--vector product :math:`J\, v`
   symbolically from your equations (see :doc:`jacobians`), so cubie
   stores only a handful of vectors per trajectory. You can choose
   ``"minimal_residual"`` or ``"steepest_descent"`` for one operator
   application per iteration on mild problems, or ``"bicgstab"`` for two
   operator applications per iteration when you need a more robust
   iterative solver on non-symmetric or stiffer linear systems.

   Cubie stops an iterative linear solve once the scaled residual drops
   below ``krylov_residual_floor + krylov_residual_reduction * ||b||``,
   where ``||b||`` is the scaled norm of the initial right-hand side.
   With that relative term, cubie avoids solving early Newton updates
   more tightly than the outer Newton iteration needs.

Preconditioning
^^^^^^^^^^^^^^^

An iterative linear solver can take many iterations when a system is
stiff or when its variables span wide scales. With a preconditioner, you
ask cubie to solve an easier equivalent system
:math:`P^{-1} M x = P^{-1} b`, where :math:`P` approximates :math:`M`
and cubie can apply :math:`P^{-1}` cheaply.

Cubie builds :math:`P^{-1}` without factorising a matrix by splitting
:math:`M = D - N` and truncating a power series:

.. math::

   P^{-1} \approx \left(I + G + G^2 + \cdots + G^k\right) D^{-1},
   \qquad G = D^{-1} N

Each term in the series needs only a vector product, so cubie applies
the preconditioner using the same matrix-free products. You select the
splitting with ``preconditioner_type`` and the truncation order
:math:`k` with ``preconditioner_order``:

- With ``"jacobi"`` (the default), cubie sets :math:`D` to the diagonal
  of :math:`M`. At ``preconditioner_order=0``, cubie performs a plain
  diagonal scaling. On single-stage linear systems, when you increase
  ``preconditioner_order``, cubie adds more series terms to capture
  off-diagonal coupling. On coupled FIRK methods, cubie supports only
  ``preconditioner_order=0`` with ``"jacobi"``. Because cubie keeps the
  mass matrix in :math:`D`, you can use ``"jacobi"`` on DAEs as well as
  ODEs.
- With ``"neumann"``, cubie sets :math:`D = I` and places the entire
  scaled Jacobian in :math:`N`, so you need ``preconditioner_order`` of
  at least ``1``. Cubie rejects ``"neumann"`` on DAEs.
- With ``"none"``, cubie skips preconditioning altogether, which is
  often fastest on non-stiff or weakly coupled problems.

Because :math:`P^{-1} M = I - G^{k+1}`, adding terms helps only when
powers of :math:`G` shrink (:math:`\rho(G) < 1`)—meaning small
off-diagonal coupling for ``"jacobi"``, or a small scaled Jacobian
overall for ``"neumann"``. If your system is strongly coupled or very
stiff, keep ``preconditioner_order`` low or switch to
``linear_correction_type="lu"``.

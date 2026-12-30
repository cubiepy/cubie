Jacobians and Symbolic Differentiation
======================================

When you solve a system with an implicit method, cubie needs derivatives
of your equations with respect to the states, and some implicit methods
also need derivatives with respect to time. This page explains what
those derivatives are, why cubie needs them for implicit solves, and why
cubie computes them symbolically instead of numerically.

Why Cubie Needs the Jacobian
----------------------------

When you solve a system :math:`dx/dt = f(t, x)` with an implicit method,
cubie has to find a new state that satisfies a nonlinear equation at
every step (see :doc:`solvers`). To steer its Newton iterations toward
the solution, cubie needs to know how a small nudge in each state
changes every rate of change. Cubie collects those partial sensitivities
in the *Jacobian matrix* :math:`J`, whose entry in row :math:`i` and
column :math:`j` is:

.. math::

   J_{ij} = \frac{\partial f_i}{\partial x_j}

You can read entry :math:`J_{ij}` as how strongly the rate of change of
state :math:`i` responds when you perturb state :math:`j`. If state
:math:`j` does not appear in the equation for state :math:`i`, then
:math:`J_{ij} = 0`. In large scientific models, most entries of :math:`J`
are zero.

Why Symbolic Differentiation
----------------------------

Many ODE solvers approximate :math:`J` numerically with finite
differences, perturbing each state by a tiny amount :math:`\epsilon` and
re-evaluating :math:`f`. On stiff systems, and especially in single
precision (``float32``), finite differences are fragile: if you pick
:math:`\epsilon` too large you get truncation error, and if you pick
:math:`\epsilon` too small you lose digits to cancellation. A
finite-difference solver also has to evaluate :math:`f` :math:`n` extra
times for an :math:`n`-state system.

Because you give cubie your equations in symbolic form (as a Python
function, equation strings, SymPy expressions or a CellML file), cubie
differentiates them *symbolically* before compiling GPU code. You get
exact derivatives with no finite-difference step size to tune and no
cancellation noise, and you do not have to derive or maintain a Jacobian
by hand. If you call a custom CUDA device function in your equations,
you supply its derivative through ``user_function_derivatives`` so cubie
can include it in the chain rule (see
:doc:`/user_guide/defining_systems/userfunctions`).

How Cubie Uses the Jacobian
---------------------------

How cubie turns those symbolic derivatives into GPU code depends on the
linear solver you choose with ``linear_correction_type`` (see
:doc:`solvers`):

- **Matrix-free iterative solvers** (``"minimal_residual"``,
  ``"steepest_descent"``, ``"bicgstab"``): cubie never needs the entries
  of :math:`J` individually, only the product :math:`J\, v` of the
  Jacobian with a direction vector :math:`v` (a *Jacobian--vector
  product*, or JVP). Cubie generates a compiled function that evaluates
  :math:`(t, x, v) \mapsto J\, v` directly from your equations without
  forming or storing the matrix :math:`J`.
- **Direct sparse LU** (``"lu"``): cubie inspects which entries of
  :math:`J` are non-zero at code-generation time and compiles a sparse
  LU factorisation for that exact sparsity pattern, avoiding storage for
  structural zeros.

Time Derivatives for Rosenbrock-W Methods
-----------------------------------------

With a Rosenbrock-W method, cubie linearises your equations in both
state and time at the start of each step, without running Newton
iterations. When your equations depend directly on time :math:`t` or on
time-varying drivers :math:`d_i(t)`, the right-hand side shifts over the
step even if the states stay fixed. To account for that shift, cubie
also differentiates :math:`f` symbolically with respect to time:

.. math::

   \frac{\partial f}{\partial t}
   + \sum_i \frac{\partial f}{\partial d_i}\, \dot{d}_i

where :math:`\dot{d}_i` is the time derivative of each driver, which
cubie evaluates on the GPU from the driver's interpolating spline. For
an autonomous system with no explicit :math:`t` and no drivers, this
term is zero.

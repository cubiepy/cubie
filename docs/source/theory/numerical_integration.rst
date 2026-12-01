Numerical Integration
=====================

This page explains the mathematical ideas behind the ODE integration
methods in cubie. If you already know the mathematics and want to pick a
method for your problem, see
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`.

Euler's Method
--------------

When you know the current state :math:`x_n` and its rate of change
:math:`f(t_n, x_n)`, the simplest way to move forward by a step
:math:`h` is to assume the slope stays constant over the whole step.
That is forward Euler:

.. math::

   x_{n+1} = x_n + h\, f(t_n, x_n)

Forward Euler is a first-order method: if you halve the step size
:math:`h`, you halve the error accumulated over a fixed interval. It is
easy to compute, but you usually have to take very small steps to get
useful accuracy.

Runge--Kutta Methods
--------------------

Runge--Kutta (RK) methods get much higher accuracy from the same step
size by sampling the derivative :math:`f` at several intermediate points
across the step and combining those slopes into a weighted average. For
an :math:`s`-stage method, you compute the stage slopes:

.. math::

   k_i = f\!\Bigl(t_n + c_i h,\; x_n + h \sum_{j=1}^{s} a_{ij}\, k_j\Bigr),
   \qquad i = 1, \dots, s

and combine them to advance the state:

.. math::

   x_{n+1} = x_n + h \sum_{i=1}^{s} b_i\, k_i.

Numerical analysts collect the coefficients :math:`a_{ij}`, :math:`b_i`
and :math:`c_i` in a *Butcher tableau*:

.. math::

   \begin{array}{c|c}
   \mathbf{c} & A \\
   \hline
              & \mathbf{b}^T
   \end{array}

The *order* of a method tells you how quickly its error shrinks as you
reduce :math:`h`. For an order-:math:`p` method, halving :math:`h`
reduces the global error by roughly a factor of :math:`2^p` (the error
of a single step scales as :math:`h^{p+1}`).

Embedded Error Pairs
^^^^^^^^^^^^^^^^^^^^

To adjust the step size automatically, cubie needs an estimate of how
much error each step introduced. Many Runge--Kutta methods include a
second set of weights :math:`\hat{b}_i` that combines the same stage
slopes into a lower-order solution. Cubie compares the two solutions to
estimate the local error without extra right-hand-side evaluations. For
example, with Dormand--Prince 5(4), cubie computes a fifth-order
solution and a fourth-order solution from the same stages and uses their
difference to guide the next step size.

Explicit vs Implicit Methods
----------------------------

In an *explicit* method, the matrix :math:`A` is strictly
lower-triangular: each stage depends only on earlier stages, so cubie
evaluates them one after another directly.

In an *implicit* method, :math:`A` has nonzero entries on or above the
diagonal, so each stage depends on itself or on later stages. To advance
one step, cubie has to solve a system of nonlinear equations (see
:doc:`solvers`). That extra work per step pays off on *stiff* systems
because implicit methods stay stable at much larger step sizes.

Stiffness
^^^^^^^^^

A system is *stiff* when some components change much faster than others.
Even after the fast components have settled down, an explicit method
still has to keep its step size tiny or the numerical solution blows up.
In mathematical terms, the Jacobian :math:`\partial f / \partial x` has
eigenvalues with large negative real parts that fall outside an explicit
method's stability region. Implicit methods remain stable far into the
left half of the complex plane, so cubie can choose the step size for
accuracy rather than stability.

Algorithm Groups in Cubie
-------------------------

**ERK (Explicit Runge--Kutta)**
   Strictly lower-triangular :math:`A`. Fast per step and best suited to
   non-stiff problems. Cubie includes Tsitouras 5(4), Dormand--Prince
   5(4) and 8(5,3), Bogacki--Shampine 3(2), Verner 7(6) and others.

**DIRK (Diagonally Implicit Runge--Kutta)**
   Lower-triangular :math:`A` with nonzero entries on the diagonal. For
   each implicit stage, cubie solves one nonlinear system of size
   :math:`n` (the number of states), offering a middle ground between
   stability and cost per step.

**FIRK (Fully Implicit Runge--Kutta)**
   Full :math:`s \times s` matrix :math:`A`. Because all stages are
   coupled, cubie solves a single nonlinear system of size
   :math:`s \times n` per step. Cubie includes Gauss--Legendre and Radau
   IIA methods, which reach high order and strong stability for very
   stiff problems.

**Rosenbrock-W**
   Linearly implicit methods that replace Newton iteration with one
   linear solve per stage. Cubie evaluates the Jacobian :math:`J` and
   the time derivative :math:`\partial f / \partial t`, avoiding the
   iterative nonlinear loop. These methods work well on mildly to
   moderately stiff problems.

Adaptive Stepping
-----------------

With an adaptive method, cubie adjusts :math:`h` after every step to
keep the estimated local error within the tolerances you choose. Cubie
measures the scaled error as:

.. math::

   \text{err} = \left\|
       \frac{x^{(p)} - x^{(q)}}
            {\text{atol} + \text{rtol} \cdot \max(|x_n|, |x^{(p)}|)}
   \right\|

where :math:`x^{(p)}` and :math:`x^{(q)}` are the higher- and
lower-order solutions from the embedded pair.

Cubie feeds this error estimate into a step-size *controller* to choose
the next step size. You can pick from integral (``"i"``), PI (``"pi"``),
PID (``"pid"``) and Gustafsson (``"gustafsson"``) controllers to balance
how quickly cubie reacts to changes in error against how smoothly the
step size varies. See
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms` for
practical guidance.

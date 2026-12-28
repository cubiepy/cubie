Creating a System of Differential Equations
===========================================

From a Python function
----------------------

The default way to define a system is to write the right-hand side as a
Python function, in the same shape that ``scipy.integrate.solve_ivp`` uses:
time first, then the state, then a container of named values. Here is the
Lotka--Volterra predator-prey system, a common example of a nonlinear ODE
system:

.. code-block:: python
   :caption: Creating a system of ODEs from a Python function.

   from cubie import create_ODE_system

   def lotka_volterra(t, y, p):
       dx = p.a * y.x - p.b * y.x * y.y
       dy = -p.c * y.y + p.d * y.x * y.y
       return [dx, dy]

   LV = create_ODE_system(
       lotka_volterra,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       name="LotkaVolterra",
   )
   print(LV)

Cubie saves the values you assign to each parameter and state as the
system's defaults. When you solve the system, you can leave out initial
states or parameters that stay constant across your batch, and cubie
fills them in from those defaults.

Cubie never runs your Python function directly. It reads the source,
converts the arithmetic into symbolic equations, and compiles those to
CUDA, so the function body must use plain arithmetic on the arguments
(plus the maths functions cubie knows, such as ``np.sin``, ``exp`` and
friends) rather than arbitrary Python.

You can read a state by attribute (``y.x``), by name (``y["x"]``), or by
index, where ``y[0]`` is the first state you list in ``states``. You can
read a parameter by attribute (``p.a``) or by name (``p["a"]``), but not by
index. You can return the derivatives as a list or tuple in ``states``
order, or as a dict keyed by state name.

From equation strings
---------------------

If your model already exists as equations on paper, you can hand cubie the
equations directly as strings. When you write each derivative as
``d<name> = ...``, cubie treats ``x`` as a state because you gave a
``dx`` equation for it:

.. code-block:: python
   :caption: Creating a system of ODEs from equation strings.

   from cubie import create_ODE_system

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       name="LotkaVolterra",
   )
   print(LV)

In equation strings, you can also write implicit equations, which you
cannot express in a Python function. You can put an expression on the
left-hand side, such as ``C*dx = ...``, write higher-order derivatives
such as ``d(d(x, t), t) = ...``, or add an algebraic constraint as
``0 = ...``. Cubie simplifies the system automatically, eliminating
algebraic variables it can solve symbolically and reducing higher-index
constraints. When coupled algebraic constraints remain, solve the system
with an implicit algorithm. If you want to record an eliminated
variable, list it in ``observables``. If you want to control which
variables cubie keeps as states, you can pass ``state_priority`` or
``irreducible`` to :func:`~cubie.odesystems.create_ODE_system`.

States, parameters, and observables
-----------------------------------

If you omit ``parameters`` or ``states``, cubie infers them from your
equations. In equation strings, cubie treats any variable with a
``d<name>`` equation as a state, and any other right-hand-side variable as
a parameter. In a Python function, cubie takes the states from the keys of
a returned dict, or names them ``y0``, ``y1`` and so on when you index
``y[0]``, ``y[1]``. If you use a parameter in your function, such as
``p.a``, without listing it in ``parameters``, cubie adds it as a
parameter. Whenever you leave out default values—either by omitting a
variable or by passing names instead of a dict—cubie defaults those values
to ``0``. If you have ``qtpy`` and a Qt binding installed, you can also
inspect and edit a system's default parameters or initial states
interactively by calling ``LV.parameters_gui()`` or ``LV.states_gui()``.

You may want to record intermediate values that aren't states. To do this,
declare them in ``observables``:

.. code-block:: python
   :caption: An observable computed on the way to the derivatives.

   from cubie import create_ODE_system

   def lotka_volterra(t, y, p):
       predator_death_rate = p.c * y.y
       dx = p.a * y.x - p.b * y.x * y.y
       dy = -predator_death_rate + p.d * y.x * y.y
       return [dx, dy]

   LV = create_ODE_system(
       lotka_volterra,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       observables=["predator_death_rate"],
       name="LotkaVolterra",
   )
   print(LV)

Cubie still evaluates any intermediate variable you leave out of
``observables``, but it does not record that variable's trajectory. You
can do the same in equation strings by writing
``predator_death_rate = c*y`` as its own line and listing it in
``observables``.

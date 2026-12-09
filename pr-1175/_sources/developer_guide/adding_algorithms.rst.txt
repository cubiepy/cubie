Adding Algorithms
=================

You can extend cubie with new integration methods either by adding a
Butcher tableau to an existing algorithm group or by writing a new
step-function factory.

Adding an ERK Tableau
---------------------

To add an explicit Runge--Kutta method, register an
:class:`~cubie.integrators.algorithms.generic_erk_tableaus.ERKTableau`
in ``ERK_TABLEAU_REGISTRY`` in
``src/cubie/integrators/algorithms/generic_erk_tableaus.py``:

.. code-block:: python

   from cubie.integrators.algorithms.generic_erk_tableaus import (
       ERK_TABLEAU_REGISTRY,
       ERKTableau,
   )

   ERK_TABLEAU_REGISTRY["heun_euler_21"] = ERKTableau(
       a=((0.0, 0.0), (1.0, 0.0)),  # Butcher A matrix (lower-triangular)
       b=(0.5, 0.5),                # solution weights
       b_hat=(1.0, 0.0),            # embedded weights (or None if fixed-step)
       c=(0.0, 1.0),                # stage nodes
       order=2,
       embedded_order=1,            # order of b_hat (required with b_hat)
   )

Once registered in ``generic_erk_tableaus.py``, users can select the
method with ``Solver(system, algorithm="heun_euler_21")``. Users can
also pass an unregistered tableau directly with
``Solver(system, algorithm=my_tableau)``, or with
``algorithm="erk", tableau=my_tableau``.

Adding a DIRK, FIRK or Rosenbrock Tableau
-----------------------------------------

You follow the same pattern for the other tableau-driven algorithms,
adding an entry to the corresponding registry and tableau dataclass:

- ``DIRK_TABLEAU_REGISTRY`` and ``DIRKTableau`` in
  ``generic_dirk_tableaus.py``
- ``FIRK_TABLEAU_REGISTRY`` and ``FIRKTableau`` (or
  ``RadauIIATableau``) in ``generic_firk_tableaus.py``
- ``ROSENBROCK_TABLEAUS`` and ``RosenbrockTableau`` in
  ``generic_rosenbrockw_tableaus.py``

Adding a New Algorithm Class
----------------------------

To implement an algorithm that does not fit one of the existing tableau
factories:

1. **Subclass** :class:`~cubie.integrators.algorithms.ode_explicitstep.ODEExplicitStep`
   or :class:`~cubie.integrators.algorithms.ode_implicitstep.ODEImplicitStep`
   in ``src/cubie/integrators/algorithms/``.

2. **Implement** ``build_step()`` to return a
   :class:`~cubie.integrators.algorithms.base_algorithm_step.StepCache`
   holding a compiled CUDA device function that advances one integration
   step.

3. **Register buffers** in ``register_buffers()`` through the buffer
   registry for any working arrays your step function needs (see
   :doc:`buffer_registry`).

4. **Register** your class in ``_ALGORITHM_REGISTRY`` in
   ``src/cubie/integrators/algorithms/__init__.py`` and add any new
   keyword arguments to ``ALL_ALGORITHM_STEP_PARAMETERS`` in
   ``base_algorithm_step.py``.

5. **Declare defaults** by implementing ``family_defaults(cls, tableau=None)``
   and passing an
   :class:`~cubie.integrators.algorithms.base_algorithm_step.AlgorithmDefaults`
   instance to the base constructor. When you set ``defaults`` on a
   tableau, cubie overlays them on top of the class defaults.

Implicit Helpers
^^^^^^^^^^^^^^^^

When you write an implicit algorithm, you request Jacobian--vector
products, residuals, preconditioners or direct LU solvers from the ODE
system. Override ``build_implicit_helpers()`` and call
``self.compile_settings.get_solver_helper_fn`` with a role name and
variant keyword arguments:

.. code-block:: python

   get_fn = self.compile_settings.get_solver_helper_fn
   result = get_fn("linear_operator", jacobian_at="step")

Request a preconditioner using
``self.compile_settings.preconditioner_type``. See
:doc:`/API_reference/odesystems/solver_helpers` for the request fields
and :class:`~cubie.odesystems.solver_helpers.HelperResult` metadata.

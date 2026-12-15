CellML Models
=============

`CellML <https://www.cellml.org/>`__ is an XML format for describing
mathematical models of biological systems. Cubie imports CellML 1.0 and
1.1 files directly into :class:`~cubie.odesystems.SymbolicODE` objects.

Loading a CellML Model
----------------------

Call :func:`~cubie.odesystems.load_cellml_model` with the path to your
``.cellml`` file:

.. code-block:: python

   from cubie import load_cellml_model

   system = load_cellml_model(
       "path/to/model.cellml",
       observables=["sodium_current_i_Na"],
   )

Cubie turns every variable with a differential equation into a state,
using the initial values defined in the model. Among the remaining
algebraic variables, cubie turns plain numeric constants into parameters.
For algebraic variables defined by expressions, cubie evaluates them
internally as needed, and records their trajectories only when you list
them in ``observables``. Because CellML separates component and variable
names with ``$`` (such as ``sodium_current$i_Na``), cubie replaces ``$``
with ``_`` in the loaded system, so you pass the sanitised names in
``observables``.

You can also pass these optional arguments to
:func:`~cubie.odesystems.load_cellml_model`:

``precision``
   By default, cubie compiles the system in single precision
   (``np.float32``). You can pass ``np.float64`` for double precision.

``name``
   By default, cubie names the system after the CellML filename without
   its extension. You can pass ``name`` to give the system a custom
   name.

``fix_singularities`` (default ``True``)
   By default, cubie rewrites removable Goldman–Hodgkin–Katz
   singularities of the form ``U / (exp(U) - 1)`` before building the
   system. Without this rewrite, cubie can hit ``0 / 0`` during an
   implicit solve and fail to converge, especially in single precision.

``voltage_variable``
   When rewriting singularities, cubie automatically detects the
   membrane-voltage state from the model's names and skips the rewrite
   with a warning if none matches. If your model uses a different
   voltage name, you can pass its CellML name (such as
   ``"membrane$V"``).

``show_gui`` (default ``False``)
   When you pass ``show_gui=True``, cubie opens an interactive editor so
   you can inspect and adjust the model's parameters and initial values
   before building the system. You need ``qtpy`` and a Qt binding
   installed to use the editor.

``swept_parameters``
   If you plan to sweep specific parameters across a batch, you can pass
   their names here so cubie builds the system for those swept
   parameters up front rather than rebuilding on your first solve.

Limitations
-----------

- Cubie supports CellML 1.0 and 1.1 models, and may not parse every
  CellML 2.0 feature.
- The first time you load a large CellML model (hundreds of states),
  cubie may take a few seconds to parse and simplify it. After that,
  cubie loads the same file and settings from an on-disk cache.

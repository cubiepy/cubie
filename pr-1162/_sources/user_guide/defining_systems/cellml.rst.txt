CellML Models
=============

`CellML <https://www.cellml.org/>`__ is an XML format for describing
mathematical models of biological systems. Cubie imports CellML 1.0 and
1.1 files into :class:`~cubie.odesystems.SymbolicODE` objects using a
bundled copy of ``cellmlmanip``, so you don't need to install any extra
packages.

Loading a CellML Model
----------------------

Call :func:`~cubie.odesystems.load_cellml_model` with the path to your
``.cellml`` file:

.. code-block:: python

   import cubie as qb

   system = qb.load_cellml_model(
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
with ``_`` in the loaded system, so list the sanitised names in
``observables``.

You can also pass these optional arguments to
:func:`~cubie.odesystems.load_cellml_model`:

``precision``
   Choose ``np.float32`` (default) for single precision or ``np.float64``
   for double precision.

``name``
   Set a custom name for the system. If you leave this out, cubie uses
   the CellML filename without its extension.

``fix_singularities`` (default ``True``)
   By default, cubie rewrites removable Goldman–Hodgkin–Katz
   singularities of the form ``U / (exp(U) - 1)`` before building the
   system. Without this rewrite, cubie can hit ``0 / 0`` during an
   implicit solve and fail to converge, especially in single precision.

``voltage_variable``
   Name the membrane-voltage variable (using its CellML name, such as
   ``"membrane$V"``) that cubie should use when rewriting singularities.
   If you omit it, cubie tries to detect the voltage state from the
   model's names, and skips the rewrite with a warning if it can't find
   one.

``show_gui`` (default ``False``)
   When you pass ``show_gui=True``, cubie opens an interactive editor so
   you can inspect and adjust the model's parameters and initial values
   before building the system. You need ``qtpy`` and a Qt binding
   installed to use the editor.

Limitations
-----------

- Cubie supports CellML 1.0 and 1.1 models; cubie may not parse every
  CellML 2.0 feature.
- The first time you load a large CellML model (hundreds of states),
  cubie may take a few seconds to parse and differentiate it. After that,
  cubie loads the same file and settings from an on-disk cache.

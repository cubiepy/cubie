GUI editors
===========

``cubie.gui``
-------------

.. currentmodule:: cubie.gui

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   parameters_editor
   states_editor
   pre_parse_editor

In :mod:`cubie.gui`, cubie provides optional Qt editors for inspecting and
editing ODE system parameters and initial states. You need ``qtpy`` and a Qt
binding (PyQt6, PyQt5, PySide6, or PySide2) installed to use them.

For most scripts, call
:meth:`~cubie.odesystems.symbolic.SymbolicODE.parameters_gui` or
:meth:`~cubie.odesystems.symbolic.SymbolicODE.states_gui` on your system, or
pass ``show_gui=True`` to :func:`~cubie.odesystems.load_cellml_model`. Use
the classes and helpers below when you want to embed or launch the dialogs
directly. You use :doc:`ParametersEditor <parameters_editor>` and
:doc:`StatesEditor <states_editor>` to edit defaults on a system you have
already built, and :doc:`PreParseEditor <pre_parse_editor>` to edit
parameter and initial-state dictionaries before cubie builds the system.

Editors
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ParametersEditor <parameters_editor>`
     - Qt dialog and helper for editing default parameters on an ODE system.
   * - :doc:`StatesEditor <states_editor>`
     - Qt dialog and helper for editing default initial states on an ODE
       system.
   * - :doc:`PreParseEditor <pre_parse_editor>`
     - Qt dialog and helper for editing parameter and initial-state
       dictionaries before building a system.

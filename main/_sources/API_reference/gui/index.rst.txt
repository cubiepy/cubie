GUI Editors
===========

.. currentmodule:: cubie.gui

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   parameters_editor
   states_editor
   pre_parse_editor

In :mod:`cubie.gui`, cubie provides optional Qt-based editors for managing
ODE system parameters and initial states before and after construction.

Editors
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ParametersEditor <parameters_editor>`
     - Qt editor widget and helper for editing ODE system parameters.
   * - :doc:`StatesEditor <states_editor>`
     - Qt editor widget and helper for editing ODE system initial states.
   * - :doc:`PreParseEditor <pre_parse_editor>`
     - Qt editor widget and helper for editing pre-parse value
       dictionaries.

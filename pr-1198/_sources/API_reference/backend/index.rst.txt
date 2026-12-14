Backend
=======

``cubie.backend``
-----------------

.. currentmodule:: cubie.backend

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   jit
   utils

In :mod:`cubie.backend`, cubie holds the CUDA compilation defaults and
hardware query utilities it uses when building and launching kernels.

Modules
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`JIT keyword arguments <jit>`
     - Default ``cuda.jit`` flags and per-build compilation keyword
       arguments.
   * - :doc:`Driver and kernel utilities <utils>`
     - Device hardware queries, occupancy helpers, and compiled kernel
       resource inspection.

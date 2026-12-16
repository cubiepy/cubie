Cubie documentation
===================

Cubie provides GPU-accelerated tools for integrating large batches of initial
value problems. You can browse the source code on `GitHub
<https://github.com/cubiepy/cubie>`__. If you're just getting started, check out
:doc:`Getting Started <getting_started/index>` and the rest of the
:doc:`User Manual <user_guide/index>`. If you need details about a specific
function or class, go to the :doc:`Reference Manual <API_reference/index>`.

Features
--------

* GPU-accelerated batch integration of non-stiff and stiff ODEs and DAEs
* Explicit, implicit, and semi-implicit Runge-Kutta methods
* Rosenbrock-W methods
* Adaptive time-stepping
* Interpolation of arbitrary time-domain inputs (forcing terms)
* Automatic symbolic differentiation for implicit methods and structural simplification for DAEs

Requirements
------------

* Python >= 3.11
* NumPy >= 2.0
* cubie-numba-cuda-mlir
* attrs
* SymPy >= 1.13.0
* lxml, networkx, Pint >= 0.24 and rdflib, for CellML import

pip installs all of these with cubie.

Optional Dependencies
---------------------

* Pandas: For DataFrame output support
* Matplotlib: For plotting an interpolated driver as a sanity check (see
  :doc:`Drivers </user_guide/defining_systems/drivers>`), and generally useful
  for visualising your results.
* qtpy with a Qt binding: For the interactive parameter and initial-state
  editors (:doc:`GUI editors </API_reference/gui/index>`) and the CellML
  setup editor (``show_gui=True``).

GPU Requirements
~~~~~~~~~~~~~~~~

Cubie requires an NVIDIA GPU with compute capability 6.0 or higher and an up-to-date NVIDIA driver.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Contents

   getting_started/index
   user_guide/index
   troubleshooting
   developer_guide/index
   API_reference/index

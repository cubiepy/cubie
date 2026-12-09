Arrays
======

``cubie.batchsolving.arrays``
-----------------------------

.. currentmodule:: cubie.batchsolving.arrays

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   array_container
   base_array_manager
   managed_array
   input_array_container
   input_arrays
   output_array_container
   active_outputs
   output_arrays

You do not construct the classes in ``cubie.batchsolving.arrays``
directly. Cubie creates an :class:`~BatchInputArrays.InputArrays`
manager and an :class:`~BatchOutputArrays.OutputArrays` manager for each
solver to hold the arrays you pass in and the arrays cubie returns.

How cubie handles your arrays
-----------------------------

* **Host input arrays:** When you pass a C-contiguous NumPy array in the
  solver's expected shape and precision for initial values, parameters,
  or driver coefficients, cubie reads from it directly without making a
  copy. If the dtype, memory layout, or shape does not match, cubie
  copies or casts the array before solving. Because cubie reads your
  attached input arrays when you run a solve, if you modify an array you
  already passed, cubie uses the updated values on the next solve.
* **Device input arrays:** When you pass a CUDA device array for initial
  values or parameters that already matches the solver's expected shape
  and precision, cubie runs on it directly on the GPU without copying
  from the host. You can use device inputs only when your batch fits on
  the GPU in a single chunk.
* **Output arrays and lifetime:** After a host solve completes, cubie
  hands the host output arrays to the returned
  :class:`~cubie.batchsolving.solveresult.SolveResult`. Those arrays
  remain intact for as long as you keep that result, so cubie will not
  overwrite data you are still using on a later solve.
* **Large batches and device-only runs:** If your batch is too large to
  fit on the GPU at once, cubie splits it along the run axis
  automatically. When you run a solve with ``on_device=True``, cubie
  keeps the outputs on the GPU and skips allocating host output arrays.

Input arrays
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`InputArrays <input_arrays>`
     - Host and device input array manager cubie uses to hold solver
       inputs and transfer them to the GPU before each solve.
   * - :doc:`InputArrayContainer <input_array_container>`
     - Container for the initial-value, parameter, and
       driver-coefficient array slots on host or device.

Output arrays
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputArrays <output_arrays>`
     - Host and device output array manager cubie uses to hold solver
       outputs, transfer requested results back to the host, and hand
       host arrays to each
       :class:`~cubie.batchsolving.solveresult.SolveResult`.
   * - :doc:`OutputArrayContainer <output_array_container>`
     - Container for the state, observable, summary, status-code, and
       iteration-counter array slots on host or device.
   * - :doc:`ActiveOutputs <active_outputs>`
     - Flags indicating which outputs and summaries cubie records for a
       solver.

Base utilities
--------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`BaseArrayManager <base_array_manager>`
     - Abstract base class shared by :class:`~BatchInputArrays.InputArrays`
       and :class:`~BatchOutputArrays.OutputArrays`.
   * - :doc:`ArrayContainer <array_container>`
     - Base container shared by input and output array containers.
   * - :doc:`ManagedArray <managed_array>`
     - Container for one array reference alongside its shape, dtype,
       axis order, and chunk metadata.

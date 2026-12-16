Testing Guide
=============

Cubie uses ``pytest`` with custom markers and shared fixtures.

Running Tests
-------------

.. code-block:: bash

   # Real GPU suite
   python -m pytest -m "not specific_algos and not sim_only"

   # CPU-only tests (CUDASIM mode)
   export NUMBA_ENABLE_CUDASIM=1
   python -m pytest -m "not nocudasim and not specific_algos"

   # Specific module
   python -m pytest tests/integrators/

   # Specific test pattern
   python -m pytest -k test_solver

Test Markers
------------

``nocudasim``
   Marks a test that requires a real GPU. Skip these tests in CUDASIM mode.

``slow``
   Marks a long-running test. Pass ``-m "not slow"`` for quicker runs.

``sim_only``
   Marks a test that runs only in CUDASIM mode.

``specific_algos``
   Marks a test targeting a specific algorithm, skipped during broad sweeps.

CUDASIM Mode
------------

When you set ``NUMBA_ENABLE_CUDASIM=1`` before importing cubie, cubie runs
in a simulated CUDA environment on the CPU. CI pipelines without GPUs use
this mode. Because CUDASIM runs single-threaded and much more slowly than a
GPU, keep CUDASIM-compatible tests lightweight.

Fixture Patterns
----------------

In ``tests/conftest.py``, cubie provides shared fixtures for ODE systems,
solver instances, and common parameter sets. Use these fixtures instead of
constructing test objects manually.

Key fixtures include pre-built ODE systems (Lotka--Volterra, van der Pol,
linear test systems) and solver factories parameterised by algorithm.

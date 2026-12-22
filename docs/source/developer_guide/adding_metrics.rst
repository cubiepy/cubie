Adding Summary Metrics
======================

You can add a custom summary metric to cubie by subclassing
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric` and
decorating your class with
:func:`~cubie.outputhandling.summarymetrics.register_metric`. You can
register a metric in your own script before creating a solver, or add
it as a built-in module under
``src/cubie/outputhandling/summarymetrics/`` and open a pull request.

Defining and registering a metric
---------------------------------

To define a metric, subclass ``SummaryMetric``, pass its metadata to
``super().__init__``, and decorate the class with
``@register_metric(summary_metrics)``. When your class definition runs,
cubie instantiates it with the registry's current precision and
registers it under ``name``:

.. code-block:: python

   from cubie._cudasim_extensions import cuda
   from cubie.outputhandling.summarymetrics import (
       register_metric,
       summary_metrics,
   )
   from cubie.outputhandling.summarymetrics.metrics import (
       MetricFuncCache,
       SummaryMetric,
   )

   @register_metric(summary_metrics)
   class MyCustomMetric(SummaryMetric):
       def __init__(self, precision) -> None:
           super().__init__(
               name="my_custom",
               precision=precision,
               buffer_size=2,
               output_size=1,
               unit_modification="[unit]",
           )

       def build(self) -> MetricFuncCache:
           ...

``__init__`` arguments
~~~~~~~~~~~~~~~~~~~~~~

``buffer_size``
   Number of per-variable working slots your metric needs while
   accumulating samples. Pass an ``int``, or a callable ``f(n)`` for a
   parameterised metric requested as ``"name[n]"`` (for example,
   ``lambda n: 3 + n`` for ``"peaks[5]"``).

``output_size``
   Number of per-variable values your metric writes at the end of each
   window. Pass an ``int`` or a callable ``f(n)`` matching the same
   parameter ``n``.

``name``
   String identifier users pass in ``output_types``.

``precision``
   Floating-point dtype (``np.float32`` or ``np.float64``). Define
   ``__init__(self, precision)`` with ``precision`` as its sole
   argument and forward it to ``super().__init__``. Cubie updates
   every registered metric's precision and ``sample_summaries_every``
   automatically before compiling a solver.

``unit_modification``
   Optional legend unit template, defaulting to ``"[unit]"``. Cubie
   replaces ``"unit"`` with the summarised variable's unit (for example,
   ``"[unit]*s^-1"``).

``sample_summaries_every``
   Optional default sampling interval stored on the metric's
   :class:`~cubie.outputhandling.summarymetrics.metrics.MetricConfig`
   (defaults to ``0.01``). If your metric scales results by the
   sampling interval, read
   ``self.compile_settings.sample_summaries_every`` inside ``build()``.

``output_names``
   Optional list of column headings for multi-output metrics (such as
   ``["max", "min"]``), matching ``output_size`` in length. When you
   leave ``output_names`` as ``None``, cubie uses ``name`` for a
   single-output metric and ``f"{name}_{i + 1}"`` for multi-output
   metrics.

Implementing ``build()``
------------------------

In ``build()``, compile and return a
:class:`~cubie.outputhandling.summarymetrics.metrics.MetricFuncCache`
with two CUDA device functions, ``update_fn`` and ``save_fn``, each
decorated with ``@cuda.jit(device=True, inline=True, **self.jit_kwargs)``.
Import ``cuda`` from ``cubie._cudasim_extensions`` so cubie can run your
metric on both the GPU and the CUDA simulator.

Cubie slices the working and output arrays per variable before calling
your functions, so always index ``buffer`` and ``output_array`` from
``0``.

``update(value, buffer, current_index, customisable_variable)``
   Cubie calls ``update`` once at each summary sample point.

   - ``value``: the sampled state or observable value.
   - ``buffer``: this metric's per-variable working slice.
   - ``current_index``: 0-based global summary-sample counter. Cubie
     increments this counter across the whole recorded integration
     without resetting it at window boundaries.
   - ``customisable_variable``: the integer ``n`` parsed from
     ``"name[n]"``, or ``0`` for fixed-size metrics.

``save(buffer, output_array, summarise_every, customisable_variable)``
   Cubie calls ``save`` once at the end of each summary window, and
   once before stepping (with ``summarise_every=1``) to seed initial
   buffer sentinels.

   - ``buffer``: this metric's per-variable working slice.
   - ``output_array``: this metric's per-variable output slice.
   - ``summarise_every``: integer number of samples collected in the
     completed window.
   - ``customisable_variable``: the same parsed integer parameter as in
     ``update``.

   In ``save``, write the window's final results to ``output_array``
   and reset any per-window accumulator slots in ``buffer`` to their
   sentinel values (such as ``precision(0.0)`` for sums or
   ``precision(-1.0e30)`` for maxima). Cast literal constants through
   ``precision = self.compile_settings.precision`` so cubie keeps the
   device arithmetic in the solver's precision.

Complete example: counting samples
----------------------------------

In this example, you register a ``"sample_count"`` metric to count how
many samples cubie takes in each summary window, then run it on a linear
ODE:

.. code-block:: python

   from cubie import create_ODE_system, solve_ivp
   from cubie._cudasim_extensions import cuda
   from cubie.outputhandling.summarymetrics import (
       register_metric,
       summary_metrics,
   )
   from cubie.outputhandling.summarymetrics.metrics import (
       MetricFuncCache,
       SummaryMetric,
   )

   @register_metric(summary_metrics)
   class SampleCount(SummaryMetric):
       def __init__(self, precision) -> None:
           super().__init__(
               name="sample_count",
               precision=precision,
               buffer_size=1,
               output_size=1,
               unit_modification="[count]",
           )

       def build(self) -> MetricFuncCache:
           precision = self.compile_settings.precision

           @cuda.jit(device=True, inline=True, **self.jit_kwargs)
           def update(value, buffer, current_index, customisable_variable):
               buffer[0] += precision(1.0)

           @cuda.jit(device=True, inline=True, **self.jit_kwargs)
           def save(buffer, output_array, summarise_every, customisable_variable):
               output_array[0] = buffer[0]
               buffer[0] = precision(0.0)

           return MetricFuncCache(update_fn=update, save_fn=save)

   system = create_ODE_system("dx = 1.0", states={"x": 0.0})
   result = solve_ivp(
       system,
       duration=10.0,
       summarise_every=5.0,
       sample_summaries_every=1.0,
       output_types=["sample_count"],
   )
   print(result.as_numpy_per_summary["sample_count"][:, 0, 0])  # [5. 5.]

Contributing a built-in metric
------------------------------

To add a new metric to cubie itself:

1. Place the metric class in its own module under
   ``src/cubie/outputhandling/summarymetrics/``.
2. Import that module in
   ``src/cubie/outputhandling/summarymetrics/__init__.py`` so cubie
   registers it when the package loads.
3. If you can share buffer space or computation across metrics that
   users request together, add a combined ``SummaryMetric`` subclass
   (with ``output_names`` set to the individual metric names) and
   register the ``frozenset`` of individual names in
   ``SummaryMetrics._combined_metrics`` (in
   ``src/cubie/outputhandling/summarymetrics/metrics.py``).
4. For user-facing built-in metrics, add an API reference page under
   ``docs/source/API_reference/outputhandling/summarymetrics/metrics/``
   and list it in
   ``docs/source/API_reference/outputhandling/summarymetrics.rst``.

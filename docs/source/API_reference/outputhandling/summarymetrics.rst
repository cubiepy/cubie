Summary metrics
===============

``cubie.outputhandling.summarymetrics``
---------------------------------------

.. currentmodule:: cubie.outputhandling.summarymetrics

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   summary_metrics
   register_metric
   summarymetrics/metrics/summary_metric
   summarymetrics/metrics/summary_metrics
   summarymetrics/metrics/metric_config
   summarymetrics/metrics/metric_func_cache
   summarymetrics/metrics/mean
   summarymetrics/metrics/max
   summarymetrics/metrics/min
   summarymetrics/metrics/rms
   summarymetrics/metrics/std
   summarymetrics/metrics/max_magnitude
   summarymetrics/metrics/peaks
   summarymetrics/metrics/negative_peaks
   summarymetrics/metrics/dxdt_max
   summarymetrics/metrics/dxdt_min
   summarymetrics/metrics/d2xdt2_max
   summarymetrics/metrics/d2xdt2_min
   summarymetrics/metrics/extrema
   summarymetrics/metrics/mean_std
   summarymetrics/metrics/std_rms
   summarymetrics/metrics/mean_std_rms
   summarymetrics/metrics/dxdt_extrema
   summarymetrics/metrics/d2xdt2_extrema

Cubie uses ``cubie.outputhandling.summarymetrics`` to register, size, and
compile the CUDA device functions that compute summary statistics during
integration. When you import the package, cubie creates the shared
:data:`summary_metrics` registry and registers the 12 built-in metrics
along with their internal combined implementations. You can add custom
metrics by subclassing
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric` and
decorating the class with :func:`register_metric` (see
:doc:`/developer_guide/adding_metrics`).

Public interface
----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`summary_metrics <summary_metrics>`
     - Shared registry instance for metric factories and compiled device
       functions.
   * - :doc:`register_metric <register_metric>`
     - Decorator for instantiating and registering a metric class.
   * - :doc:`SummaryMetric <summarymetrics/metrics/summary_metric>`
     - Abstract base class for summary metrics.
   * - :doc:`SummaryMetrics <summarymetrics/metrics/summary_metrics>`
     - Registry and dispatcher for buffer sizing, legends, and compiled
       callbacks.
   * - :doc:`MetricConfig <summarymetrics/metrics/metric_config>`
     - Compile configuration for a metric's precision and sampling
       interval.
   * - :doc:`MetricFuncCache <summarymetrics/metrics/metric_func_cache>`
     - Cache container for a metric's compiled ``update_fn`` and
       ``save_fn``.

Built-in metrics
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Mean <summarymetrics/metrics/mean>`
     - Arithmetic mean.
   * - :doc:`Max <summarymetrics/metrics/max>`
     - Maximum value.
   * - :doc:`Min <summarymetrics/metrics/min>`
     - Minimum value.
   * - :doc:`RMS <summarymetrics/metrics/rms>`
     - Root-mean-square.
   * - :doc:`Std <summarymetrics/metrics/std>`
     - Population standard deviation.
   * - :doc:`MaxMagnitude <summarymetrics/metrics/max_magnitude>`
     - Maximum absolute value.
   * - :doc:`Peaks <summarymetrics/metrics/peaks>`
     - Positive peak sample indices.
   * - :doc:`NegativePeaks <summarymetrics/metrics/negative_peaks>`
     - Negative peak sample indices.
   * - :doc:`DxdtMax <summarymetrics/metrics/dxdt_max>`
     - Maximum first derivative (finite difference).
   * - :doc:`DxdtMin <summarymetrics/metrics/dxdt_min>`
     - Minimum first derivative (finite difference).
   * - :doc:`D2xdt2Max <summarymetrics/metrics/d2xdt2_max>`
     - Maximum second derivative (central finite difference).
   * - :doc:`D2xdt2Min <summarymetrics/metrics/d2xdt2_min>`
     - Minimum second derivative (central finite difference).

Combined metric implementations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cubie substitutes these internal classes automatically when you request
their matching individual metrics together so they share buffer space and
run in one pass. You don't request them directly.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Extrema <summarymetrics/metrics/extrema>`
     - ``max`` and ``min``.
   * - :doc:`MeanStd <summarymetrics/metrics/mean_std>`
     - ``mean`` and ``std``.
   * - :doc:`StdRms <summarymetrics/metrics/std_rms>`
     - ``std`` and ``rms``.
   * - :doc:`MeanStdRms <summarymetrics/metrics/mean_std_rms>`
     - ``mean``, ``std``, and ``rms``.
   * - :doc:`DxdtExtrema <summarymetrics/metrics/dxdt_extrema>`
     - ``dxdt_max`` and ``dxdt_min``.
   * - :doc:`D2xdt2Extrema <summarymetrics/metrics/d2xdt2_extrema>`
     - ``d2xdt2_max`` and ``d2xdt2_min``.

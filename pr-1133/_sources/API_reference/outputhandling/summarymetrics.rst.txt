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
   summarymetrics/metrics/extrema
   summarymetrics/metrics/peaks
   summarymetrics/metrics/negative_peaks
   summarymetrics/metrics/mean_std
   summarymetrics/metrics/std_rms
   summarymetrics/metrics/mean_std_rms
   summarymetrics/metrics/dxdt_max
   summarymetrics/metrics/dxdt_min
   summarymetrics/metrics/dxdt_extrema
   summarymetrics/metrics/d2xdt2_max
   summarymetrics/metrics/d2xdt2_min
   summarymetrics/metrics/d2xdt2_extrema

Cubie uses ``cubie.outputhandling.summarymetrics`` to register, size, and
compile the CUDA device functions that compute summary statistics during
integration. When you import the package, cubie creates the shared
:data:`summary_metrics` registry and registers all 18 built-in metrics.
You can add custom metrics by subclassing
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric` and
decorating the class with :func:`register_metric`; see
:doc:`/developer_guide/adding_metrics`.

Public interface
----------------

* :doc:`summary_metrics <summary_metrics>` – shared registry instance storing metric factories and compiled device functions.
* :doc:`register_metric <register_metric>` – decorator that instantiates and registers a metric class.
* :doc:`SummaryMetric <summarymetrics/metrics/summary_metric>` – abstract base class for summary metrics.
* :doc:`SummaryMetrics <summarymetrics/metrics/summary_metrics>` – registry and dispatcher for buffer sizing, legends, and compiled callbacks.
* :doc:`MetricConfig <summarymetrics/metrics/metric_config>` – compile configuration storing precision and sampling interval for a metric.
* :doc:`MetricFuncCache <summarymetrics/metrics/metric_func_cache>` – cache container for a metric's compiled ``update_fn`` and ``save_fn``.

Built-in metrics
~~~~~~~~~~~~~~~~

* :doc:`Mean <summarymetrics/metrics/mean>` – arithmetic mean.
* :doc:`Max <summarymetrics/metrics/max>` – maximum value.
* :doc:`Min <summarymetrics/metrics/min>` – minimum value.
* :doc:`RMS <summarymetrics/metrics/rms>` – root-mean-square.
* :doc:`Std <summarymetrics/metrics/std>` – population standard deviation.
* :doc:`MaxMagnitude <summarymetrics/metrics/max_magnitude>` – maximum absolute value.
* :doc:`Extrema <summarymetrics/metrics/extrema>` – combined maximum and minimum.
* :doc:`Peaks <summarymetrics/metrics/peaks>` – local maxima sample indices.
* :doc:`NegativePeaks <summarymetrics/metrics/negative_peaks>` – local minima sample indices.
* :doc:`MeanStd <summarymetrics/metrics/mean_std>` – combined mean and standard deviation.
* :doc:`StdRms <summarymetrics/metrics/std_rms>` – combined standard deviation and RMS.
* :doc:`MeanStdRms <summarymetrics/metrics/mean_std_rms>` – combined mean, standard deviation, and RMS.
* :doc:`DxdtMax <summarymetrics/metrics/dxdt_max>` – maximum first derivative (finite difference).
* :doc:`DxdtMin <summarymetrics/metrics/dxdt_min>` – minimum first derivative (finite difference).
* :doc:`DxdtExtrema <summarymetrics/metrics/dxdt_extrema>` – combined maximum and minimum first derivative.
* :doc:`D2xdt2Max <summarymetrics/metrics/d2xdt2_max>` – maximum second derivative (central finite difference).
* :doc:`D2xdt2Min <summarymetrics/metrics/d2xdt2_min>` – minimum second derivative (central finite difference).
* :doc:`D2xdt2Extrema <summarymetrics/metrics/d2xdt2_extrema>` – combined maximum and minimum second derivative.

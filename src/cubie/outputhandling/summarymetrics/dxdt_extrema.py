"""Combined maximum and minimum first derivative via finite differences.

Published Classes
-----------------
:class:`DxdtExtrema`
    Combined maximum and minimum first derivative via finite
    differences.

See Also
--------
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric`
    Abstract base class for summary metrics.
:data:`~cubie.outputhandling.summarymetrics.summary_metrics`
    Global registry where this metric is registered.
"""

from cubie._cudasim_extensions import cuda

from cubie.outputhandling.summarymetrics import summary_metrics
from cubie.outputhandling.summarymetrics.metrics import (
    SummaryMetric,
    register_metric,
    MetricFuncCache,
)


@register_metric(summary_metrics)
class DxdtExtrema(SummaryMetric):
    """Track maximum and minimum first derivative in one pass.

    Request this metric with ``output_types=["dxdt_extrema"]``, or
    request both ``"dxdt_max"`` and ``"dxdt_min"`` and cubie
    substitutes it automatically. Outputs ``[dxdt_max, dxdt_min]``
    under those headings.

    Notes
    -----
    Uses three buffer slots per variable: ``[prev_value, max_unscaled,
    min_unscaled]``. Keeps ``prev_value`` across window boundaries.
    """

    def __init__(self, precision) -> None:
        """Initialise the DxdtExtrema combined metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="dxdt_extrema",
            precision=precision,
            buffer_size=3,
            output_size=2,
            unit_modification="[unit]*s^-1",
            output_names=["dxdt_max", "dxdt_min"],
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for first-derivative extrema.

        Returns
        -------
        MetricFuncCache
            Container with compiled ``update_fn`` and ``save_fn``.
        """

        sample_summaries_every = self.compile_settings.sample_summaries_every
        precision = self.compile_settings.precision

        # no cover: start
        @cuda.jit(
            # [
            #     "float32, float32[::1], int32, int32",
            #     "float64, float64[::1], int32, int32",
            # ],
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def update(
            value,
            buffer,
            current_index,
            customisable_variable,
        ):
            """Update running maximum and minimum unscaled differences.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[prev_value, max_unscaled, min_unscaled]``.
            current_index
                0-based global summary-sample counter; skips the first
                sample until one prior sample exists.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            derivative_unscaled = value - buffer[0]
            history_primed = current_index >= 1
            update_max = (
                derivative_unscaled > buffer[1]
            ) and history_primed
            update_min = (
                derivative_unscaled < buffer[2]
            ) and history_primed
            buffer[1] = cuda.selp(update_max, derivative_unscaled, buffer[1])
            buffer[2] = cuda.selp(update_min, derivative_unscaled, buffer[2])
            buffer[0] = value

        @cuda.jit(
            # [
            #     "float32[::1], float32[::1], int32, int32",
            #     "float64[::1], float64[::1], int32, int32",
            # ],
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def save(
            buffer,
            output_array,
            summarise_every,
            customisable_variable,
        ):
            """Write scaled derivative extrema and reset extremum slots.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[prev_value, max_unscaled, min_unscaled]``.
            output_array
                Per-variable output slice for
                ``[dxdt_max, dxdt_min]``.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).

            Notes
            -----
            Divides ``buffer[1:3]`` by ``sample_summaries_every`` and
            resets ``buffer[1]`` and ``buffer[2]`` to their sentinels,
            leaving ``buffer[0]`` intact for the next window.
            """
            output_array[0] = buffer[1] / precision(sample_summaries_every)
            output_array[1] = buffer[2] / precision(sample_summaries_every)
            buffer[1] = precision(-1.0e30)
            buffer[2] = precision(1.0e30)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

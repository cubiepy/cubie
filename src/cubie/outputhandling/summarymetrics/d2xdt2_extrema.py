"""Combined second-derivative extrema via central finite differences.

Published Classes
-----------------
:class:`D2xdt2Extrema`
    Combined maximum and minimum second derivative via central
    finite differences.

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
class D2xdt2Extrema(SummaryMetric):
    """Track maximum and minimum second derivative in one pass.

    Request this metric with ``output_types=["d2xdt2_extrema"]``, or
    request both ``"d2xdt2_max"`` and ``"d2xdt2_min"`` and cubie
    substitutes it automatically. Outputs
    ``[d2xdt2_max, d2xdt2_min]`` under those headings.

    Notes
    -----
    Uses four buffer slots per variable: ``[prev_value,
    prev_prev_value, max_unscaled, min_unscaled]``. Keeps history slots
    across window boundaries.
    """

    def __init__(self, precision) -> None:
        """Initialise the D2xdt2Extrema combined metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="d2xdt2_extrema",
            precision=precision,
            buffer_size=4,
            output_size=2,
            unit_modification="[unit]*s^-2",
            output_names=["d2xdt2_max", "d2xdt2_min"],
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for second-derivative extrema.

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
            """Update running maximum and minimum second differences.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[prev_value, prev_prev_value, max_unscaled,
                min_unscaled]``.
            current_index
                0-based global summary-sample counter; skips the first
                two samples until two prior samples exist.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            second_derivative_unscaled = (
                value - precision(2.0) * buffer[0] + buffer[1]
            )
            history_primed = current_index >= 2
            update_max = (
                second_derivative_unscaled > buffer[2]
            ) and history_primed
            update_min = (
                second_derivative_unscaled < buffer[3]
            ) and history_primed
            buffer[2] = cuda.selp(
                update_max, second_derivative_unscaled, buffer[2]
            )
            buffer[3] = cuda.selp(
                update_min, second_derivative_unscaled, buffer[3]
            )
            buffer[1] = buffer[0]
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
            """Write scaled second-derivative extrema and reset slots.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[prev_value, prev_prev_value, max_unscaled,
                min_unscaled]``.
            output_array
                Per-variable output slice for
                ``[d2xdt2_max, d2xdt2_min]``.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).

            Notes
            -----
            Divides ``buffer[2:4]`` by ``sample_summaries_every**2``
            and resets ``buffer[2]`` and ``buffer[3]`` to their
            sentinels, leaving ``buffer[0:2]`` intact for the next
            window.
            """
            sample_interval_sq = (precision(sample_summaries_every)
                                  * precision(sample_summaries_every))
            output_array[0] = buffer[2] / sample_interval_sq
            output_array[1] = buffer[3] / sample_interval_sq
            buffer[2] = precision(-1.0e30)
            buffer[3] = precision(1.0e30)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

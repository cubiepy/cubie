"""Maximum second derivative via central finite differences.

Published Classes
-----------------
:class:`D2xdt2Max`
    Maximum second derivative via central finite differences.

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
class D2xdt2Max(SummaryMetric):
    """Track the maximum finite-difference second derivative per window.

    You can request this metric by including ``"d2xdt2_max"`` in
    ``output_types``. Cubie estimates ``d²x/dt²`` using the central
    difference
    ``(x[k] - 2*x[k-1] + x[k-2]) / sample_summaries_every**2``.

    Notes
    -----
    Uses three buffer slots per variable: ``[prev_value,
    prev_prev_value, max_unscaled]``. Keeps history slots across window
    boundaries and resets ``max_unscaled`` to ``-1.0e30``.
    """

    def __init__(self, precision) -> None:
        """Initialise the D2xdt2Max summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="d2xdt2_max",
            precision=precision,
            buffer_size=3,
            output_size=1,
            unit_modification="[unit]*s^-2",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for maximum second derivative.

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
            """Update the running maximum unscaled second difference.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[prev_value, prev_prev_value, max_unscaled]``.
            current_index
                0-based global summary-sample counter; skips the first
                two samples until two prior samples exist.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            second_derivative_unscaled = (
                value - precision(2.0) * buffer[0] + buffer[1]
            )
            update_flag = (second_derivative_unscaled > buffer[2]) and (
                current_index >= 2
            )
            buffer[2] = cuda.selp(
                update_flag, second_derivative_unscaled, buffer[2]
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
            """Write the scaled maximum second derivative and reset.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[prev_value, prev_prev_value, max_unscaled]``.
            output_array
                Per-variable output slice for the maximum second
                derivative.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).

            Notes
            -----
            Divides ``buffer[2]`` by ``sample_summaries_every**2`` and
            resets ``buffer[2]`` to ``-1.0e30``, leaving ``buffer[0:2]``
            intact for the next window.
            """
            sample_interval_sq = (precision(sample_summaries_every)
                                  * precision(sample_summaries_every))
            output_array[0] = buffer[2] / sample_interval_sq
            buffer[2] = precision(-1.0e30)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

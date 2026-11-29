"""Maximum first derivative via finite differences.

Published Classes
-----------------
:class:`DxdtMax`
    Maximum first derivative via finite differences.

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
class DxdtMax(SummaryMetric):
    """Track the maximum finite-difference first derivative per window.

    You can request this metric by including ``"dxdt_max"`` in
    ``output_types``. Cubie estimates ``dx/dt`` from consecutive
    summary samples divided by ``sample_summaries_every``.

    Notes
    -----
    Uses two buffer slots per variable: ``[prev_value, max_unscaled]``.
    Keeps ``prev_value`` across window boundaries and resets
    ``max_unscaled`` to ``-1.0e30`` after each window.
    """

    def __init__(self, precision) -> None:
        """Initialise the DxdtMax summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="dxdt_max",
            precision=precision,
            buffer_size=2,
            output_size=1,
            unit_modification="[unit]*s^-1",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for maximum first derivative.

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
            """Update the running maximum unscaled first difference.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[prev_value, max_unscaled]``.
            current_index
                0-based global summary-sample counter; skips the first
                sample until one prior sample exists.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            derivative_unscaled = value - buffer[0]
            update_flag = (derivative_unscaled > buffer[1]) and (
                current_index >= 1
            )
            buffer[1] = cuda.selp(update_flag, derivative_unscaled, buffer[1])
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
            """Write the scaled maximum derivative and reset its slot.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[prev_value, max_unscaled]``.
            output_array
                Per-variable output slice for the maximum derivative.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).

            Notes
            -----
            Divides ``buffer[1]`` by ``sample_summaries_every`` and
            resets ``buffer[1]`` to ``-1.0e30``, leaving ``buffer[0]``
            intact for the next window.
            """
            output_array[0] = buffer[1] / precision(sample_summaries_every)
            buffer[1] = precision(-1.0e30)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

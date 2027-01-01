"""Maximum absolute value over a summary interval.

Published Classes
-----------------
:class:`MaxMagnitude`
    Maximum absolute value over a summary interval.

See Also
--------
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric`
    Abstract base class for summary metrics.
:data:`~cubie.outputhandling.summarymetrics.summary_metrics`
    Global registry where this metric is registered.
"""

from cubie._cudasim_extensions import cuda

from math import fabs

from cubie.outputhandling.summarymetrics import summary_metrics
from cubie.outputhandling.summarymetrics.metrics import (
    SummaryMetric,
    register_metric,
    MetricFuncCache,
)


@register_metric(summary_metrics)
class MaxMagnitude(SummaryMetric):
    """Track the maximum absolute value in each summary window.

    You can request this metric by including ``"max_magnitude"`` in
    ``output_types``.

    Notes
    -----
    Uses one buffer slot per variable and resets it to ``0.0`` after
    each window.
    """

    def __init__(self, precision) -> None:
        """Initialise the MaxMagnitude summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="max_magnitude",
            precision=precision,
            buffer_size=1,
            output_size=1,
            unit_modification="[unit]",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for maximum magnitude.

        Returns
        -------
        MetricFuncCache
            Container with compiled ``update_fn`` and ``save_fn``.
        """

        precision = self.compile_settings.precision

        # no cover: start
        @cuda.jit(
            # [
            #     "float32, float32[::1], uint32, uint32",
            #     "float64, float64[::1], uint32, uint32",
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
            """Update the running maximum magnitude with a new sample.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[running_max_abs]``.
            current_index
                0-based global summary-sample counter (unused).
            customisable_variable
                Metric parameter placeholder (unused).
            """
            abs_value = fabs(value)
            if abs_value > buffer[0]:
                buffer[0] = abs_value

        @cuda.jit(
            # [
            #     "float32[::1], float32[::1], uint32, uint32",
            #     "float64[::1], float64[::1], uint32, uint32",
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
            """Write the maximum magnitude and reset the buffer.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[running_max_abs]``.
            output_array
                Per-variable output slice for the maximum magnitude.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).
            """
            output_array[0] = buffer[0]
            buffer[0] = precision(0.0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

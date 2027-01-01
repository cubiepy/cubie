"""Arithmetic mean over a summary interval.

Published Classes
-----------------
:class:`Mean`
    Arithmetic mean over a summary interval.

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
class Mean(SummaryMetric):
    """Compute the arithmetic mean of sampled values in each window.

    You can request this metric by including ``"mean"`` in
    ``output_types``.

    Notes
    -----
    Uses one buffer slot per variable to accumulate the running sum,
    then divides by the sample count when saving each window.
    """

    def __init__(self, precision) -> None:
        """Initialise the Mean summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="mean",
            precision=precision,
            buffer_size=1,
            output_size=1,
            unit_modification="[unit]",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for the arithmetic mean.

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
            """Add a sample value to the running sum.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing ``[running_sum]``.
            current_index
                0-based global summary-sample counter (unused).
            customisable_variable
                Metric parameter placeholder (unused).
            """
            buffer[0] += value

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
            """Write the window mean and reset the running sum.

            Parameters
            ----------
            buffer
                Per-variable working slice storing ``[running_sum]``.
            output_array
                Per-variable output slice for the mean.
            summarise_every
                Number of samples collected in the window.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            output_array[0] = buffer[0] / summarise_every
            buffer[0] = precision(0.0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

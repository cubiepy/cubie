"""Root mean square over a summary interval.

Published Classes
-----------------
:class:`RMS`
    Root mean square over a summary interval.

See Also
--------
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric`
    Abstract base class for summary metrics.
:data:`~cubie.outputhandling.summarymetrics.summary_metrics`
    Global registry where this metric is registered.
"""

from cubie._cudasim_extensions import cuda
from math import sqrt

from cubie.outputhandling.summarymetrics import summary_metrics
from cubie.outputhandling.summarymetrics.metrics import (
    SummaryMetric,
    register_metric,
    MetricFuncCache,
)


@register_metric(summary_metrics)
class RMS(SummaryMetric):
    """Compute the root mean square of sampled values in each window.

    You can request this metric by including ``"rms"`` in
    ``output_types``.

    Notes
    -----
    Uses one buffer slot per variable to accumulate the sum of squares,
    then evaluates ``sqrt(sum_of_squares / summarise_every)`` when
    saving each window.
    """

    def __init__(self, precision) -> None:
        """Initialise the RMS summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="rms",
            precision=precision,
            buffer_size=1,
            output_size=1,
            unit_modification="[unit]",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for the root mean square.

        Returns
        -------
        MetricFuncCache
            Container with compiled ``update_fn`` and ``save_fn``.
        """

        precision = self.compile_settings.precision
        jit_kwargs = self.jit_kwargs

        # no cover: start
        @cuda.jit(
            # [
            #     "float32, float32[::1], uint32, uint32",
            #     "float64, float64[::1], uint32, uint32",
            # ],
            device=True,
            inline=True,
            **jit_kwargs,
        )
        def update(
            value,
            buffer,
            current_index,
            customisable_variable,
        ):
            """Add a squared sample to the running sum of squares.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[sum_of_squares]``.
            current_index
                0-based global summary-sample counter; zeroes the
                accumulator on sample ``0``.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            sum_of_squares = buffer[0]
            if current_index == 0:
                sum_of_squares = precision(0.0)
            sum_of_squares += value * value
            buffer[0] = sum_of_squares

        @cuda.jit(
            # [
            #     "float32[::1], float32[::1], uint32, uint32",
            #     "float64[::1], float64[::1], uint32, uint32",
            # ],
            device=True,
            inline=True,
            **jit_kwargs,
        )
        def save(
            buffer,
            output_array,
            summarise_every,
            customisable_variable,
        ):
            """Write the window RMS and reset the sum of squares.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[sum_of_squares]``.
            output_array
                Per-variable output slice for the RMS value.
            summarise_every
                Number of samples collected in the window.
            customisable_variable
                Metric parameter placeholder (unused).
            """

            output_array[0] = sqrt(buffer[0] / summarise_every)
            buffer[0] = precision(0.0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

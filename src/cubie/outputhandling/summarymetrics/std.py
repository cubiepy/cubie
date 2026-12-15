"""Standard deviation over a summary interval.

Published Classes
-----------------
:class:`Std`
    Standard deviation over a summary interval.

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
class Std(SummaryMetric):
    """Compute the population standard deviation in each summary window.

    You can request this metric by including ``"std"`` in
    ``output_types``.

    Notes
    -----
    Uses three buffer slots per variable: ``[shift, sum_shifted,
    sum_sq_shifted]``. Subtracting a shift before accumulating sums
    reduces cancellation error in the variance calculation.
    """

    def __init__(self, precision) -> None:
        """Initialise the Std summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="std",
            precision=precision,
            buffer_size=3,
            output_size=1,
            unit_modification="[unit]",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for standard deviation.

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
            #     "float32, float32[::1], int32, int32",
            #     "float64, float64[::1], int32, int32",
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
            """Accumulate shifted sum and sum of squares for a sample.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[shift, sum_shifted, sum_sq_shifted]``.
            current_index
                0-based global summary-sample counter. On sample
                ``0``, ``update`` sets the first window's shift.
            customisable_variable
                Metric parameter placeholder (unused).
            """
            # Take each window's first sample as its shift; save
            # marks a new window with a negative sum of squares.
            if current_index == 0 or buffer[2] < precision(0.0):
                buffer[0] = value  # Store shift value
                buffer[1] = precision(0.0)    # Reset sum
                buffer[2] = precision(0.0)    # Reset sum of squares

            shifted_value = value - buffer[0]
            buffer[1] += shifted_value
            buffer[2] += shifted_value * shifted_value

        @cuda.jit(
            # [
            #     "float32[::1], float32[::1], int32, int32",
            #     "float64[::1], float64[::1], int32, int32",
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
            """Write the population standard deviation and reset sums.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[shift, sum_shifted, sum_sq_shifted]``.
            output_array
                Per-variable output slice for the standard deviation.
            summarise_every
                Number of samples collected in the window.
            customisable_variable
                Metric parameter placeholder (unused).

            Notes
            -----
            Zeroes ``buffer[1]`` and sets ``buffer[2]`` to ``-1`` so
            that ``update`` takes the next sample as the shift for
            the next window.
            """
            mean_shifted = buffer[1] / summarise_every
            mean_of_squares_shifted = buffer[2] / summarise_every
            variance = mean_of_squares_shifted - (mean_shifted * mean_shifted)
            output_array[0] = sqrt(variance)
            buffer[1] = precision(0.0)
            buffer[2] = precision(-1.0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

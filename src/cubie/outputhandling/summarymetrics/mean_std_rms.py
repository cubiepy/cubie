"""Combined mean, standard deviation, and RMS from shared running sums.

Published Classes
-----------------
:class:`MeanStdRms`
    Combined mean, standard deviation, and RMS from shared running sums.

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
class MeanStdRms(SummaryMetric):
    """Internal combined implementation for mean, std, and RMS.

    Substituted automatically when ``"mean"``, ``"std"``, and ``"rms"``
    are requested together, sharing the shifted-data buffer and writing
    ``[mean, std, rms]`` under those headings.

    Notes
    -----
    Uses three buffer slots per variable: ``[shift, sum_shifted,
    sum_sq_shifted]``.
    """

    def __init__(self, precision) -> None:
        """Initialise the MeanStdRms combined metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="mean_std_rms",
            precision=precision,
            buffer_size=3,
            output_size=3,
            unit_modification="[unit]",
            output_names=["mean", "std", "rms"],
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for mean, std, and RMS.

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
                buffer[0] = value
                buffer[1] = precision(0.0)
                buffer[2] = precision(0.0)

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
            """Write mean, standard deviation, and RMS, then reset sums.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[shift, sum_shifted, sum_sq_shifted]``.
            output_array
                Per-variable output slice for ``[mean, std, rms]``.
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
            shift = buffer[0]
            mean_shifted = buffer[1] / summarise_every
            mean_of_squares_shifted = buffer[2] / summarise_every

            # Mean: shift back to original scale
            mean = shift + mean_shifted

            # Variance: using shifted values
            variance = mean_of_squares_shifted - (mean_shifted * mean_shifted)
            std = sqrt(variance)

            # RMS: E[X^2] = E[(X-shift)^2] + 2*shift*E[X-shift] + shift^2
            # = mean_of_squares_shifted + 2*shift*mean_shifted + shift^2
            mean_of_squares = (
                mean_of_squares_shifted
                + precision(2.0) * shift * mean_shifted
                + shift * shift
            )
            rms = sqrt(mean_of_squares)

            output_array[0] = mean
            output_array[1] = std
            output_array[2] = rms

            buffer[1] = precision(0.0)
            buffer[2] = precision(-1.0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

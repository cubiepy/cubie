"""Combined maximum and minimum over a summary interval.

Published Classes
-----------------
:class:`Extrema`
    Combined maximum and minimum over a summary interval.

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
class Extrema(SummaryMetric):
    """Track both maximum and minimum sampled values in one pass.

    Request this metric with ``output_types=["extrema"]``, or request
    both ``"max"`` and ``"min"`` and cubie substitutes it
    automatically. Outputs ``[max, min]`` under the headings ``"max"``
    and ``"min"``.

    Notes
    -----
    Uses two buffer slots per variable: ``[running_max, running_min]``.
    """

    def __init__(self, precision) -> None:
        """Initialise the Extrema summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="extrema",
            precision=precision,
            buffer_size=2,
            output_size=2,
            unit_modification="[unit]",
            output_names=["max", "min"],
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for combined extrema.

        Returns
        -------
        MetricFuncCache
            Container with compiled ``update_fn`` and ``save_fn``.
        """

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
            """Update the running maximum and minimum with a sample.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[running_max, running_min]``.
            current_index
                0-based global summary-sample counter (unused).
            customisable_variable
                Metric parameter placeholder (unused).
            """
            if value > buffer[0]:
                buffer[0] = value
            if value < buffer[1]:
                buffer[1] = value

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
            """Write the window extrema and reset both sentinels.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[running_max, running_min]``.
            output_array
                Per-variable output slice for ``[max, min]``.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Metric parameter placeholder (unused).
            """
            output_array[0] = buffer[0]
            output_array[1] = buffer[1]
            buffer[0] = precision(-1.0e30)
            buffer[1] = precision(1.0e30)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

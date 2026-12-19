"""Negative peak (local minimum) detection over a summary interval.

Published Classes
-----------------
:class:`NegativePeaks`
    Negative peak (local minimum) detection over a summary interval.

See Also
--------
:class:`~cubie.outputhandling.summarymetrics.metrics.SummaryMetric`
    Abstract base class for summary metrics.
:data:`~cubie.outputhandling.summarymetrics.summary_metrics`
    Global registry where this metric is registered.
"""

from numpy import dtype as np_dtype, int32 as np_int32

from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda

from cubie.outputhandling.summarymetrics import summary_metrics
from cubie.outputhandling.summarymetrics.metrics import (
    SummaryMetric,
    register_metric,
    MetricFuncCache,
)


@register_metric(summary_metrics)
class NegativePeaks(SummaryMetric):
    """Record the sample indices of up to ``n`` local minima per window.

    Request this metric by passing the maximum number of negative peaks
    per window in square brackets, such as
    ``output_types=["negative_peaks[5]"]``. Outputs ``n`` columns per
    variable (``"negative_peaks"`` when ``n == 1``, or
    ``"negative_peaks_1"`` through ``"negative_peaks_n"`` when
    ``n > 1``), with ``0`` in unused slots.

    Notes
    -----
    Uses ``3 + n`` buffer slots per variable: ``[prev, last_different,
    peak_counter, peak_1, ..., peak_n]``. History slots ``prev`` and
    ``last_different`` are kept across window boundaries.
    """

    def __init__(self, precision) -> None:
        """Initialise the NegativePeaks summary metric.

        Parameters
        ----------
        precision
            Floating-point dtype for metric calculations.
        """
        super().__init__(
            name="negative_peaks",
            precision=precision,
            buffer_size=lambda n: 3 + n,
            output_size=lambda n: n,
            unit_modification="[sample]",
        )

    def build(self) -> MetricFuncCache:
        """Compile CUDA device functions for negative peak detection.

        Returns
        -------
        MetricFuncCache
            Container with compiled ``update_fn`` and ``save_fn``.
        """

        precision = self.compile_settings.precision
        jit_kwargs = self.jit_kwargs
        # The counter and peak-index slots hold integers; use an
        # int32 view when the elements are wide enough to hold one.
        use_int_view = np_dtype(precision).itemsize >= 4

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
            """Check for a local minimum and record its sample index.

            Parameters
            ----------
            value
                Sampled state or observable value.
            buffer
                Per-variable working slice storing
                ``[prev, last_different, counter, indices...]``.
            current_index
                0-based global summary-sample counter.
            customisable_variable
                Maximum number of negative peaks to record per window.

            Notes
            -----
            Records ``current_index - 1`` when the previous sample is
            strictly less than both ``value`` and the last different
            sample before it.
            """
            npeaks = customisable_variable
            # Fill both history slots with the first sample, so we
            # record no trough until we have seen a different earlier
            # sample.
            first_sample = current_index == int32(0)
            prev = cuda.selp(first_sample, value, buffer[0])
            prev_prev = cuda.selp(first_sample, value, buffer[1])
            if use_int_view:
                int_slots = buffer[2:].view(np_int32)
            else:
                int_slots = buffer[2:]
            peak_counter = int32(int_slots[0])

            if peak_counter < npeaks:
                if prev < value and prev_prev > prev:
                    int_slots[1 + peak_counter] = current_index - int32(1)
                    int_slots[0] = peak_counter + int32(1)
            buffer[0] = value
            # A repeated value keeps the value before the plateau.
            buffer[1] = cuda.selp(value != prev, prev, prev_prev)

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
            """Write detected negative peak indices and clear slots.

            Parameters
            ----------
            buffer
                Per-variable working slice storing
                ``[prev, last_different, counter, indices...]``.
            output_array
                Per-variable output slice receiving ``n`` peak indices.
            summarise_every
                Number of samples collected in the window (unused).
            customisable_variable
                Maximum number of negative peaks to write per window.

            Notes
            -----
            Zeroes the peak counter and recorded peak slots while
            leaving the history slots ``buffer[0:2]`` intact for the
            next window.
            """
            n_peaks = int32(customisable_variable)
            if use_int_view:
                int_slots = buffer[2:].view(np_int32)
            else:
                int_slots = buffer[2:]
            for p in range(n_peaks):
                output_array[p] = precision(int_slots[1 + p])
                int_slots[1 + p] = int32(0)
            int_slots[0] = int32(0)

        # no cover: end
        return MetricFuncCache(update_fn=update, save_fn=save)

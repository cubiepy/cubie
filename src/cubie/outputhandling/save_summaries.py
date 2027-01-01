"""Factory for CUDA device functions for writing summary metrics.

Published Functions
-------------------
:func:`save_summary_factory`
    Build a CUDA device function that writes accumulated summary
    metrics from working buffers into output arrays.

:func:`chain_metrics`
    Recursively compose metric save functions into a single device
    callable (internal).

See Also
--------
:func:`~cubie.outputhandling.update_summaries.update_summary_factory`
    Companion factory for accumulating summary metrics during
    integration.
:class:`~cubie.outputhandling.output_functions.OutputFunctions`
    Factory that calls this helper during compilation.

Notes
-----
Metric save functions are composed as a recursive closure chain
(adapted from https://github.com/numba/numba/issues/3405) so
JIT-compiled device functions execute in sequence without iterating
over a Python collection.
"""

from typing import Callable, Optional, Sequence, Union

from numba_cuda_mlir.types import uint32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if, UnrollFlag
from numpy.typing import ArrayLike

from cubie.backend.jit import compile_kwargs, get_jit_kwargs
from cubie.outputhandling.summarymetrics import summary_metrics


# no cover: start
@cuda.jit(
    device=True,
    inline=True,
    **compile_kwargs,
)
def do_nothing(
    buffer,
    output,
    summarise_every,
):
    """Provide a no-op device function for empty metric chains.

    Parameters
    ----------
    buffer
        Device array slice of accumulated metric values (unused).
    output
        Device array slice for saved summary results (unused).
    summarise_every
        Number of samples collected in the completed window (unused).

    Notes
    -----
    Serves as the base case for the recursive chain when no summary
    metrics are configured.
    """
    pass
# no cover: end


def chain_metrics(
    metric_functions: Sequence[Callable],
    buffer_offsets: Sequence[int],
    buffer_sizes: Sequence[int],
    output_offsets: Sequence[int],
    output_sizes: Sequence[int],
    function_params: Sequence[object],
    inner_chain: Callable = do_nothing,
    lineinfo: Optional[bool] = None,
) -> Callable:
    """Compose summary metric save functions into one device callable.

    Wrap each metric save function around the preceding chain so every
    requested metric finalises and writes in order through a single
    compiled device callable.

    Parameters
    ----------
    metric_functions
        CUDA device functions for saving individual summary metrics.
    buffer_offsets
        Starting offsets into the per-variable working buffer for each
        metric.
    buffer_sizes
        Number of working buffer slots for each metric.
    output_offsets
        Starting offsets into the per-variable output slice for each
        metric.
    output_sizes
        Number of output slots for each metric.
    function_params
        Per-metric integer parameters parsed from parameterised metric
        names.
    inner_chain
        Device callable executed before the current metric. The default
        is ``do_nothing``.
    lineinfo
        Whether to compile with source-line correlation data. When
        ``None``, falls back to the ``CUBIE_LINEINFO`` environment
        variable.

    Returns
    -------
    Callable
        Compiled CUDA device function that runs every chained metric
        save callback in declaration order.
    """
    if len(metric_functions) == 0:
        return do_nothing
    current_metric_fn = metric_functions[0]
    current_buffer_offset = uint32(buffer_offsets[0])
    current_buffer_size = uint32(buffer_sizes[0])
    current_output_offset = uint32(output_offsets[0])
    current_output_size = uint32(output_sizes[0])
    current_metric_param = uint32(function_params[0])

    remaining_metric_fns = metric_functions[1:]
    remaining_buffer_offsets = buffer_offsets[1:]
    remaining_buffer_sizes = buffer_sizes[1:]
    remaining_output_offsets = output_offsets[1:]
    remaining_output_sizes = output_sizes[1:]
    remaining_metric_params = function_params[1:]

    # no cover: start
    @cuda.jit(
        device=True,
        inline=True,
        **get_jit_kwargs(lineinfo),
    )
    def wrapper(
        buffer,
        output,
        summarise_every,
    ):
        """Run the inner metric chain and then the current metric.

        Parameters
        ----------
        buffer
            Device array slice of accumulated metric state for one
            variable.
        output
            Device array slice populated in place with saved summary
            results.
        summarise_every
            Number of samples collected in the completed window.
        """
        inner_chain(
            buffer,
            output,
            summarise_every,
        )
        current_metric_fn(
            buffer[
                current_buffer_offset : current_buffer_offset
                + current_buffer_size
            ],
            output[
                current_output_offset : current_output_offset
                + current_output_size
            ],
            summarise_every,
            current_metric_param,
        )

    if remaining_metric_fns:
        return chain_metrics(
            remaining_metric_fns,
            remaining_buffer_offsets,
            remaining_buffer_sizes,
            remaining_output_offsets,
            remaining_output_sizes,
            remaining_metric_params,
            wrapper,
            lineinfo=lineinfo,
        )
    else:
        return wrapper
    # no cover: stop


def save_summary_factory(
    summaries_buffer_height_per_var: int,
    summarised_state_indices: Union[Sequence[int], ArrayLike],
    summarised_observable_indices: Union[Sequence[int], ArrayLike],
    summaries_list: Sequence[str],
    lineinfo: Optional[bool] = None,
    unroll: UnrollFlag = (True, None),
) -> Callable:
    """Build a CUDA device function for saving summary metrics.

    Chain the save callbacks for the requested metrics and compile a
    device function that finalises and writes the results for every
    selected state and observable at the end of each summary window.

    Parameters
    ----------
    summaries_buffer_height_per_var
        Number of working buffer slots reserved for each summarised
        variable.
    summarised_state_indices
        Indices of state variables to include in summary calculations.
    summarised_observable_indices
        Indices of observable variables to include in summary
        calculations.
    summaries_list
        Ordered summary metric names registered in
        :mod:`cubie.outputhandling.summarymetrics`.
    lineinfo
        Whether to compile with source-line correlation data. When
        ``None``, falls back to the ``CUBIE_LINEINFO`` environment
        variable.
    unroll
        Loop unroll setting for the per-variable loops.

    Returns
    -------
    Callable
        Compiled CUDA device function that writes summary results and
        resets window buffers at the end of each summary window.
    """
    num_summarised_states = uint32(len(summarised_state_indices))
    num_summarised_observables = uint32(len(summarised_observable_indices))

    save_functions = summary_metrics.save_functions(summaries_list)

    total_buffer_size = uint32(summaries_buffer_height_per_var)
    total_output_size = uint32(summary_metrics.summaries_output_height(
        summaries_list))

    buffer_offsets = summary_metrics.buffer_offsets(summaries_list)
    buffer_sizes_list = summary_metrics.buffer_sizes(summaries_list)
    output_offsets = summary_metrics.output_offsets(summaries_list)
    output_sizes = summary_metrics.output_sizes(summaries_list)
    params = summary_metrics.params(summaries_list)
    num_summary_metrics = len(output_offsets)

    summarise_states = (num_summarised_states > 0) and (
        num_summary_metrics > 0
    )
    summarise_observables = (num_summarised_observables > 0) and (
        num_summary_metrics > 0
    )

    summary_metric_chain = chain_metrics(
        save_functions,
        buffer_offsets,
        buffer_sizes_list,
        output_offsets,
        output_sizes,
        params,
        lineinfo=lineinfo,
    )

    # no cover: start
    @cuda.jit(
        device=True,
        inline=True,
        **get_jit_kwargs(lineinfo),
    )
    def save_summaries_fn(
        buffer_state_summaries,
        buffer_observable_summaries,
        output_state_summaries,
        output_observable_summaries,
        summarise_every,
        summary_idx,
        run_index,
    ):
        """Write summary metrics from working buffers to one output row.

        Parameters
        ----------
        buffer_state_summaries
            Device array slice of accumulated state summary values.
        buffer_observable_summaries
            Device array slice of accumulated observable summary
            values.
        output_state_summaries
            Device array of state summaries, with shape
            ``(windows, summaries, runs)``.
        output_observable_summaries
            Device array of observable summaries, with the same axes.
        summarise_every
            Number of samples collected in the completed window.
        summary_idx
            Row of each output array to write.
        run_index
            Run of each output array to write.

        Notes
        -----
        Runs the chained metric save callback once for each selected
        state and observable, writing each variable's results into its
        contiguous segment of the output row.
        """
        if summarise_states:
            output_row = output_state_summaries[summary_idx, :, run_index]
            for state_index in unroll_if(
                range(num_summarised_states), unroll
            ):
                buffer_array_slice_start = state_index * total_buffer_size
                out_array_slice_start = state_index * total_output_size

                summary_metric_chain(
                    buffer_state_summaries[
                        buffer_array_slice_start : buffer_array_slice_start
                        + total_buffer_size
                    ],
                    output_row[
                        out_array_slice_start : out_array_slice_start
                        + total_output_size
                    ],
                    summarise_every,
                )

        if summarise_observables:
            output_row = output_observable_summaries[
                summary_idx, :, run_index
            ]
            for observable_index in unroll_if(
                range(num_summarised_observables), unroll
            ):
                buffer_array_slice_start = observable_index * total_buffer_size
                out_array_slice_start = observable_index * total_output_size

                summary_metric_chain(
                    buffer_observable_summaries[
                        buffer_array_slice_start : buffer_array_slice_start
                        + total_buffer_size
                    ],
                    output_row[
                        out_array_slice_start : out_array_slice_start
                        + total_output_size
                    ],
                    summarise_every,
                )

    # no cover: stop
    return save_summaries_fn

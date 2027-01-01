"""Factory for CUDA device functions for accumulating summary metrics.

Published Functions
-------------------
:func:`update_summary_factory`
    Build a CUDA device function that accumulates summary metrics from
    each sample into working buffers.

:func:`chain_metrics`
    Recursively compose metric update functions into a single device
    callable (internal).

See Also
--------
:func:`~cubie.outputhandling.save_summaries.save_summary_factory`
    Companion factory for writing accumulated metrics to output arrays.
:class:`~cubie.outputhandling.output_functions.OutputFunctions`
    Factory that calls this helper during compilation.

Notes
-----
Metric update functions are composed as a recursive closure chain
(adapted from https://github.com/numba/numba/issues/3405) so
JIT-compiled device functions execute in sequence without iterating
over a Python collection.
"""

from typing import Callable, Optional, Sequence, Union

from numba_cuda_mlir.types import uint32
from numpy import asarray, uint32 as np_uint32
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
    values,
    buffer,
    current_step,
):
    """Provide a no-op device function for empty metric chains.

    Parameters
    ----------
    values
        Sampled scalar value (unused).
    buffer
        Device array slice reserved for summary accumulation (unused).
    current_step
        Integer summary-sample counter (unused).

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
    function_params: Sequence[object],
    inner_chain: Callable = do_nothing,
    lineinfo: Optional[bool] = None,
) -> Callable:
    """Compose summary metric update functions into one device callable.

    Wrap each metric update function around the preceding chain so
    every requested metric updates in order through a single compiled
    device callable.

    Parameters
    ----------
    metric_functions
        CUDA device functions for updating individual summary metrics.
    buffer_offsets
        Starting offsets into the per-variable working buffer for each
        metric.
    buffer_sizes
        Number of working buffer slots for each metric.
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
        update in declaration order.
    """
    if len(metric_functions) == 0:
        return do_nothing

    current_fn = metric_functions[0]
    current_offset = uint32(buffer_offsets[0])
    current_size = uint32(buffer_sizes[0])
    current_param = uint32(function_params[0])

    remaining_functions = metric_functions[1:]
    remaining_offsets = buffer_offsets[1:]
    remaining_sizes = buffer_sizes[1:]
    remaining_params = function_params[1:]

    # no cover: start
    @cuda.jit(
        device=True,
        inline=True,
        **get_jit_kwargs(lineinfo),
    )
    def wrapper(
        value,
        buffer,
        current_step,
    ):
        """Run the inner metric chain and then the current metric.

        Parameters
        ----------
        value
            Scalar state or observable sample being summarised.
        buffer
            Device array slice of working storage for one variable.
        current_step
            Integer summary-sample counter passed through the chain.
        """
        inner_chain(value, buffer, current_step)
        current_fn(
            value,
            buffer[current_offset : current_offset + current_size],
            current_step,
            current_param,
        )

    if remaining_functions:
        return chain_metrics(
            remaining_functions,
            remaining_offsets,
            remaining_sizes,
            remaining_params,
            wrapper,
            lineinfo=lineinfo,
        )
    else:
        return wrapper
    # no cover: stop


def update_summary_factory(
    summaries_buffer_height_per_var: int,
    summarised_state_indices: Union[Sequence[int], ArrayLike],
    summarised_observable_indices: Union[Sequence[int], ArrayLike],
    summaries_list: Sequence[str],
    lineinfo: Optional[bool] = None,
    unroll: UnrollFlag = (True, None),
) -> Callable:
    """Build a CUDA device function for updating summary metrics.

    Chain the update callbacks for the requested metrics and compile a
    device function that applies them to every selected state and
    observable variable at each summary sample point.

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
        Compiled CUDA device function that updates the working buffers
        in place at each summary sample point.
    """
    summarised_state_indices = asarray(
        summarised_state_indices, dtype=np_uint32
    )
    summarised_observable_indices = asarray(
        summarised_observable_indices, dtype=np_uint32
    )
    num_summarised_states = uint32(len(summarised_state_indices))
    num_summarised_observables = uint32(len(summarised_observable_indices))
    total_buffer_size = uint32(summaries_buffer_height_per_var)
    buffer_offsets = summary_metrics.buffer_offsets(summaries_list)
    num_metrics = len(buffer_offsets)

    summarise_states = (num_summarised_states > 0) and (num_metrics > 0)
    summarise_observables = (num_summarised_observables > 0) and (
        num_metrics > 0
    )

    update_fns = summary_metrics.update_functions(summaries_list)
    buffer_sizes_list = summary_metrics.buffer_sizes(summaries_list)
    params = summary_metrics.params(summaries_list)
    chain_fn = chain_metrics(
        update_fns, buffer_offsets, buffer_sizes_list, params,
        lineinfo=lineinfo,
    )

    # no cover: start
    @cuda.jit(
        device=True,
        inline=True,
        **get_jit_kwargs(lineinfo),
    )
    def update_summary_metrics_func(
        current_state,
        current_observables,
        state_summary_buffer,
        observable_summary_buffer,
        current_step,
    ):
        """Accumulate summary metrics from the current state sample.

        Parameters
        ----------
        current_state
            Device array of the latest integrator state values.
        current_observables
            Device array of the latest observable values.
        state_summary_buffer
            Device array slice updated in place with state summary
            working values.
        observable_summary_buffer
            Device array slice updated in place with observable summary
            working values.
        current_step
            Integer summary-sample counter for the current sample.

        Notes
        -----
        Runs the chained metric update callback once for each selected
        state and observable, slicing into that variable's contiguous
        segment of the working buffer.
        """
        if summarise_states:
            for idx in unroll_if(range(num_summarised_states), unroll):
                start = idx * total_buffer_size
                end = start + total_buffer_size
                chain_fn(
                    current_state[summarised_state_indices[idx]],
                    state_summary_buffer[start:end],
                    current_step,
                )

        if summarise_observables:
            for idx in unroll_if(range(num_summarised_observables), unroll):
                start = idx * total_buffer_size
                end = start + total_buffer_size
                chain_fn(
                    current_observables[summarised_observable_indices[idx]],
                    observable_summary_buffer[start:end],
                    current_step,
                )

    # no cover: stop
    return update_summary_metrics_func

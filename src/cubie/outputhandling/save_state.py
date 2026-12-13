"""Factory for CUDA device functions for saving solver state.

Published Functions
-------------------
:func:`save_state_factory`
    Build a CUDA device function that copies selected state,
    observable, time, and counter values into output buffers during
    integration.

See Also
--------
:class:`~cubie.outputhandling.output_functions.OutputFunctions`
    Factory that calls this helper during compilation.
:func:`~cubie.outputhandling.update_summaries.update_summary_factory`
    Companion factory for accumulating summary metrics.
"""

from typing import Callable, Optional, Sequence, Union

from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if, UnrollFlag
from numpy.typing import ArrayLike

from cubie.backend.jit import get_jit_kwargs


def save_state_factory(
    saved_state_indices: Union[Sequence[int], ArrayLike],
    saved_observable_indices: Union[Sequence[int], ArrayLike],
    save_state: bool,
    save_observables: bool,
    save_time: bool,
    save_counters: bool = False,
    lineinfo: Optional[bool] = None,
    unroll: UnrollFlag = (True, None),
) -> Callable:
    """Build a CUDA device function for saving state and observables.

    Parameters
    ----------
    saved_state_indices
        Indices of state variables to write into the state output
        slice.
    saved_observable_indices
        Indices of observable variables to write into the observable
        output slice.
    save_state
        When ``True``, the generated device function copies the
        selected states.
    save_observables
        When ``True``, the generated device function copies the
        selected observables.
    save_time
        When ``True``, the generated device function writes the current
        step time immediately after the saved state slots.
    save_counters
        When ``True``, the generated device function copies the four
        iteration counters.
    lineinfo
        Whether to compile with source-line correlation data. When
        ``None``, falls back to the ``CUBIE_LINEINFO`` environment
        variable.
    unroll
        Loop unroll setting for the copy loops.

    Returns
    -------
    Callable
        Compiled CUDA device function that writes states, observables,
        timestamps, and counters at each save point.

    Notes
    -----
    Call the compiled device function with ``(current_state,
    current_observables, current_counters, current_step,
    output_states_slice, output_observables_slice,
    output_counters_slice)``. The function writes into
    ``output_states_slice``, ``output_observables_slice``, and
    ``output_counters_slice`` in place using write-through stores.
    """
    # Extract sizes from heights object
    nobs = int32(len(saved_observable_indices))
    nstates = int32(len(saved_state_indices))
    ncounters = int32(4)

    # no cover: start
    @cuda.jit(
        device=True,
        inline=True,
        **get_jit_kwargs(lineinfo),
    )
    def save_state_fn(
        current_state,
        current_observables,
        current_counters,
        current_step,
        output_states_slice,
        output_observables_slice,
        output_counters_slice,
    ):
        """Write selected state, observable, time, and counter values.

        Parameters
        ----------
        current_state
            Device array of the latest integrator state values.
        current_observables
            Device array of the latest observable values.
        current_counters
            Device array of the four iteration counter values.
        current_step
            Scalar time value for the current save point.
        output_states_slice
            Device array slice populated in place with saved state and
            optional timestamp values.
        output_observables_slice
            Device array slice populated in place with saved observable
            values.
        output_counters_slice
            Device array slice populated in place with iteration
            counter values.

        Notes
        -----
        When ``save_time`` is ``True``, writes ``current_step`` at
        index ``len(saved_state_indices)`` immediately after the copied
        state entries.
        """
        if save_state:
            for k in unroll_if(range(nstates), unroll):
                cuda.stwt(
                    output_states_slice,
                    k,
                    current_state[saved_state_indices[k]],
                )
        if save_time:
            # Append time at the end of the state output
            cuda.stwt(output_states_slice, nstates, current_step)
        if save_observables:
            for m in unroll_if(range(nobs), unroll):
                cuda.stwt(
                    output_observables_slice,
                    m,
                    current_observables[saved_observable_indices[m]],
                )
        if save_counters:
            for i in unroll_if(range(ncounters), unroll):
                cuda.stwt(output_counters_slice, i, current_counters[i])
        # no cover: stop

    return save_state_fn

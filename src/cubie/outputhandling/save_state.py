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

from numba_cuda_mlir.types import uint32
from numpy import asarray, uint32 as np_uint32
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
    output_states, output_observables, output_counters, save_idx,
    run_index)``. The function writes row ``save_idx`` of run
    ``run_index`` in each enabled output with write-through stores.
    """
    saved_state_indices = asarray(saved_state_indices, dtype=np_uint32)
    saved_observable_indices = asarray(
        saved_observable_indices, dtype=np_uint32
    )
    nobs = uint32(len(saved_observable_indices))
    nstates = uint32(len(saved_state_indices))
    ncounters = uint32(4)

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
        output_states,
        output_observables,
        output_counters,
        save_idx,
        run_index,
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
        output_states
            Device array of saved states and optional timestamps, with
            shape ``(saves, variables, runs)``.
        output_observables
            Device array of saved observables, with the same axes.
        output_counters
            Device array of saved iteration counters, with the same
            axes.
        save_idx
            Row of each output array to write.
        run_index
            Run of each output array to write.

        Notes
        -----
        When ``save_time`` is ``True``, writes ``current_step`` at
        index ``len(saved_state_indices)`` immediately after the copied
        state entries.
        """
        if save_state or save_time:
            state_row = output_states[save_idx, :, run_index]
        if save_state:
            for k in unroll_if(range(nstates), unroll):
                cuda.stwt(
                    state_row,
                    k,
                    current_state[saved_state_indices[k]],
                )
        if save_time:
            # Append time at the end of the state output
            cuda.stwt(state_row, nstates, current_step)
        if save_observables:
            observable_row = output_observables[save_idx, :, run_index]
            for m in unroll_if(range(nobs), unroll):
                cuda.stwt(
                    observable_row,
                    m,
                    current_observables[saved_observable_indices[m]],
                )
        if save_counters:
            counter_row = output_counters[save_idx, :, run_index]
            for i in unroll_if(range(ncounters), unroll):
                cuda.stwt(counter_row, i, current_counters[i])
        # no cover: stop

    return save_state_fn

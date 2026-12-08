"""Integration loop factory for single-trajectory CUDA runs.

Published Classes
-----------------
:class:`IVPLoopCache`
    Cache container holding the compiled loop device function.

:class:`IVPLoop`
    :class:`~cubie.CUDAFactory.CUDAFactory` that registers loop buffers
    and compiles the per-thread CUDA device function coordinating step,
    controller, initialisation, starting-step, save, and summary
    callbacks.

    >>> from numpy import float32
    >>> from cubie.outputhandling import OutputCompileFlags
    >>> loop = IVPLoop(
    ...     precision=float32,
    ...     n_states=4,
    ...     compile_flags=OutputCompileFlags(),
    ... )
    >>> loop.save_every is None
    True

Constants
---------
:data:`ALL_LOOP_SETTINGS`
    Set of recognised loop setting names accepted by :class:`IVPLoop`
    and forwarded through ``**kwargs``.

See Also
--------
:class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
    Configuration container used by this factory.
:class:`~cubie.integrators.SingleIntegratorRunCore.SingleIntegratorRunCore`
    Parent factory that wires and configures the loop.
:class:`~cubie.CUDAFactory.CUDAFactory`
    Base factory class providing compilation and caching.
"""

from typing import Callable, Optional, Set

from attrs import define, field
from numpy import finfo as np_finfo, int32 as np_int32
from numba_cuda_mlir.types import boolean as bool_, float32, float64, int32
from cubie._cudasim_extensions import cuda, fmax, fmin
from cubie.backend.intrinsics import narrow_f64, unroll_if

from cubie.CUDAFactory import (
    ALL_JIT_PARAMETERS,
    ALL_UNROLL_PARAMETERS,
    CUDAFactory,
    CUDADispatcherCache,
    build_config,
)
from cubie.buffer_registry import buffer_registry
from cubie.result_codes import CUBIE_RESULT_CODES
from cubie._utils import PrecisionDType
from cubie.integrators.loops.ode_loop_config import ODELoopConfig
from cubie.outputhandling import OutputCompileFlags


@define
class IVPLoopCache(CUDADispatcherCache):
    """Cache container holding a compiled integration loop function.

    Parameters
    ----------
    loop_fn : Callable
        Compiled CUDA device function that runs one trajectory.
    """

    loop_fn: Callable = field()


ALL_LOOP_SETTINGS = {
    "save_every",
    "summarise_every",
    "sample_summaries_every",
    "dt",
    "is_adaptive",
    "save_last",
    "save_regularly",
    "summarise_last",
    "summarise_regularly",
    "state_location",
    "proposed_state_location",
    "parameters_location",
    "drivers_location",
    "proposed_drivers_location",
    "observables_location",
    "proposed_observables_location",
    "error_location",
    "counters_location",
    "state_summary_location",
    "observable_summary_location",
    "dt_location",
    "save_row_location",
    "accept_step_location",
    "proposed_counters_location",
} | ALL_UNROLL_PARAMETERS | ALL_JIT_PARAMETERS
"""Compile-critical loop setting names accepted by :class:`IVPLoop`.

You can pass these setting names as keyword arguments to
:class:`IVPLoop` or :meth:`IVPLoop.update`. Cubie filters forwarded
keyword arguments against this set. In addition to the loop-specific
parameters below, this set includes all unroll settings from
:data:`~cubie.CUDAFactory.ALL_UNROLL_PARAMETERS` and JIT compiler flags
from :data:`~cubie.CUDAFactory.ALL_JIT_PARAMETERS`.

.. list-table:: Parameter Summary
   :header-rows: 1

   * - Parameter
     - Accepted By
     - Description
   * - ``save_every``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Interval between regularly saved state snapshots.
   * - ``summarise_every``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Summary window length, or ``None`` for a single end-of-run
       summary.
   * - ``sample_summaries_every``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Interval between summary samples.
   * - ``dt``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Initial step size.
   * - ``is_adaptive``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Whether cubie runs the loop with an adaptive step controller.
   * - ``save_last``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Whether cubie saves the final state regardless of interval
       alignment.
   * - ``save_regularly``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Whether cubie saves snapshots at ``save_every`` intervals.
   * - ``summarise_last``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Whether cubie writes one summary at the end of the run.
   * - ``summarise_regularly``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Whether cubie writes a summary at the end of each
       ``summarise_every`` window.
   * - ``state_location`` … ``proposed_counters_location``
     - :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
     - Memory location (``"local"`` or ``"shared"``) for each buffer.
"""


class IVPLoop(CUDAFactory):
    """Factory for the CUDA device loop that integrates one trajectory.

    Cubie registers the loop's working buffers and compiles a CUDA
    device function that initialises the state, steps through time with
    the configured algorithm and controller, and writes scheduled state
    snapshots and summary metrics.

    Parameters
    ----------
    precision
        Floating-point precision used for state and observable updates.
    n_states
        Number of state variables.
    compile_flags
        Output flags selecting which time-domain and summary arrays
        cubie writes.
    n_parameters
        Number of parameters.
    n_drivers
        Number of driver variables.
    n_observables
        Number of observable variables.
    n_error
        Number of error elements (typically equal to ``n_states`` for
        adaptive methods).
    n_counters
        Number of iteration counter elements per save row.
    state_summaries_buffer_height
        Number of elements in the per-thread state summary buffer.
    observable_summaries_buffer_height
        Number of elements in the per-thread observable summary buffer.
    save_every
        Simulation-time interval between regular snapshot saves, or
        ``None`` when regular saving is disabled.
    summarise_every
        Length of each regular summary window in simulation time units,
        or ``None`` when cubie writes one summary at the end of the run.
    sample_summaries_every
        Simulation-time interval between summary samples. When
        ``summarise_regularly`` is enabled, ``summarise_every`` must be
        an integer multiple of this interval.
    save_state_fn
        Device function that writes state, observable, and counter
        snapshots.
    update_summaries_fn
        Device function that updates running summary buffers from one
        sample.
    save_summaries_fn
        Device function that finalises summary buffers into output
        arrays and resets them for the next window.
    step_controller_fn
        Device function that evaluates step acceptance and selects the
        next step size.
    step_fn
        Device function that advances the system by one candidate step.
    drivers_fn
        Device function that evaluates driver signals at a given time.
    observables_fn
        Device function that computes observables from the state,
        parameters, drivers, and time.
    **kwargs
        Optional fields accepted by
        :class:`~cubie.integrators.loops.ode_loop_config.ODELoopConfig`
        (such as ``dt``, ``is_adaptive``, ``save_last``,
        ``save_regularly``, ``summarise_last``,
        ``summarise_regularly``, ``initialise_state_fn``,
        ``starting_step_fn``, buffer ``*_location`` settings, and
        unroll or JIT options). ``None`` values are ignored.
    """

    settings_keys = frozenset(ALL_LOOP_SETTINGS)

    def __init__(
        self,
        precision: PrecisionDType,
        n_states: int,
        compile_flags: OutputCompileFlags,
        n_parameters: int = 0,
        n_drivers: int = 0,
        n_observables: int = 0,
        n_error: int = 0,
        n_counters: int = 0,
        state_summaries_buffer_height: int = 0,
        observable_summaries_buffer_height: int = 0,
        save_every: Optional[float] = None,
        summarise_every: Optional[float] = None,
        sample_summaries_every: Optional[float] = None,
        save_state_fn: Optional[Callable] = None,
        update_summaries_fn: Optional[Callable] = None,
        save_summaries_fn: Optional[Callable] = None,
        step_controller_fn: Optional[Callable] = None,
        step_fn: Optional[Callable] = None,
        drivers_fn: Optional[Callable] = None,
        observables_fn: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        """Initialise the loop config and register its buffers."""
        super().__init__()

        config = build_config(
            ODELoopConfig,
            required={
                "n_states": n_states,
                "n_parameters": n_parameters,
                "n_drivers": n_drivers,
                "n_observables": n_observables,
                "n_error": n_error,
                "n_counters": n_counters,
                "state_summaries_buffer_height": state_summaries_buffer_height,
                "observable_summaries_buffer_height": (
                    observable_summaries_buffer_height
                ),
                "precision": precision,
                "compile_flags": compile_flags,
                "save_every": save_every,
                "summarise_every": summarise_every,
                "sample_summaries_every": sample_summaries_every,
                "save_state_fn": save_state_fn,
                "update_summaries_fn": update_summaries_fn,
                "save_summaries_fn": save_summaries_fn,
                "step_controller_fn": step_controller_fn,
                "step_fn": step_fn,
                "drivers_fn": drivers_fn,
                "observables_fn": observables_fn,
            },
            **kwargs,
        )
        self.setup_compile_settings(config)
        self.register_buffers()

    def register_buffers(self) -> None:
        """Register the loop buffers with the buffer registry."""
        config = self.compile_settings
        n_states = config.n_states
        n_parameters = config.n_parameters
        n_drivers = config.n_drivers
        n_observables = config.n_observables
        n_error = config.n_error
        n_counters = config.n_counters
        state_summaries_buffer_height = config.state_summaries_buffer_height
        observable_summaries_buffer_height = (
            config.observable_summaries_buffer_height
        )

        # Register all loop buffers with central registry

        buffer_registry.register(
            "state", self, n_states, config.state_location
        )
        buffer_registry.register(
            "proposed_state",
            self,
            n_states,
            config.proposed_state_location,
        )
        buffer_registry.register(
            "parameters",
            self,
            n_parameters,
            config.parameters_location,
        )
        buffer_registry.register(
            "drivers",
            self,
            n_drivers,
            config.drivers_location,
        )
        buffer_registry.register(
            "proposed_drivers",
            self,
            n_drivers,
            config.proposed_drivers_location,
        )
        buffer_registry.register(
            "observables",
            self,
            n_observables,
            config.observables_location,
        )
        buffer_registry.register(
            "proposed_observables",
            self,
            n_observables,
            config.proposed_observables_location,
        )
        buffer_registry.register(
            "error", self, n_error, config.error_location
        )
        buffer_registry.register(
            "counters",
            self,
            n_counters,
            config.counters_location,
            dtype=np_int32,
        )
        buffer_registry.register(
            "state_summary",
            self,
            state_summaries_buffer_height,
            config.state_summary_location,
        )
        buffer_registry.register(
            "observable_summary",
            self,
            observable_summaries_buffer_height,
            config.observable_summary_location,
        )
        buffer_registry.register(
            "dt", self, 1, config.dt_location
        )
        buffer_registry.register(
            "save_row",
            self,
            1,
            config.save_row_location,
            dtype=np_int32,
        )
        buffer_registry.register(
            "accept_step",
            self,
            1,
            config.accept_step_location,
            dtype=np_int32,
        )
        buffer_registry.register(
            "proposed_counters",
            self,
            2,
            config.proposed_counters_location,
            dtype=np_int32,
        )

    def build(self) -> IVPLoopCache:
        """Compile and return the CUDA integration loop device function.

        Returns
        -------
        IVPLoopCache
            Cache container holding the compiled loop device function.
        """
        config = self.compile_settings

        precision = config.numba_precision
        # narrow_f64 skips the ftz subnormal guard on the t narrowing.
        narrow_time = narrow_f64 if precision == float32 else precision

        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        step_too_small = int32(CUBIE_RESULT_CODES.STEP_TOO_SMALL)
        stagnation = int32(CUBIE_RESULT_CODES.STAGNATION)

        save_state = config.save_state_fn
        update_summaries = config.update_summaries_fn
        save_summaries = config.save_summaries_fn
        step_controller = config.step_controller_fn
        step_fn = config.step_fn
        drivers_fn = config.drivers_fn
        observables_fn = config.observables_fn
        initialise_state_fn = config.initialise_state_fn
        starting_step_fn = config.starting_step_fn

        flags = config.compile_flags
        save_obs_bool = flags.save_observables
        save_state_bool = flags.save_state
        summarise_obs_bool = flags.summarise_observables
        summarise_state_bool = flags.summarise_state
        summarise = summarise_obs_bool or summarise_state_bool
        save_counters_bool = flags.save_counters

        # Get allocators from buffer registry
        getalloc = buffer_registry.get_allocator
        alloc_state = getalloc("state", self, zero=True)
        alloc_proposed_state = getalloc("proposed_state", self, zero=True)
        alloc_parameters = getalloc("parameters", self, zero=True)
        alloc_drivers = getalloc("drivers", self, zero=True)
        alloc_proposed_drivers = getalloc("proposed_drivers", self, zero=True)
        alloc_observables = getalloc("observables", self, zero=True)
        alloc_proposed_observables = getalloc(
            "proposed_observables", self, zero=True
        )
        alloc_error = getalloc("error", self, zero=True)
        alloc_counters = getalloc("counters", self, zero=True)
        alloc_state_summary = getalloc("state_summary", self, zero=True)
        alloc_observable_summary = getalloc(
            "observable_summary", self, zero=True
        )
        alloc_algo_shared = getalloc("algorithm_shared", self, zero=True)
        alloc_algo_persistent = getalloc(
            "algorithm_persistent", self, zero=True
        )
        alloc_controller_shared = getalloc(
            "controller_shared", self, zero=True
        )
        alloc_controller_persistent = getalloc(
            "controller_persistent", self, zero=True
        )
        alloc_dt = getalloc("dt", self, zero=True)
        alloc_save_row = getalloc("save_row", self, zero=True)
        alloc_accept_step = getalloc("accept_step", self, zero=True)
        alloc_proposed_counters = getalloc("proposed_counters", self)
        alloc_initialiser_shared = getalloc(
            "initialiser_shared", self, zero=True
        )
        alloc_initialiser_persistent = getalloc(
            "initialiser_persistent", self, zero=True
        )
        alloc_starting_step_shared = getalloc(
            "starting_step_shared", self, zero=True
        )
        alloc_starting_step_persistent = getalloc(
            "starting_step_persistent", self, zero=True
        )

        # Timing values
        initial_dt = config.dt
        typed_zero = precision(0.0)
        typed_one = precision(1.0)
        save_every = config.save_every
        sample_summaries_every = config.sample_summaries_every
        # Count a step as reaching an event when it ends on the
        # representable time just before the event. Adding a fraction
        # of a time rounds to the next representable time when the
        # fraction is above eps / 2, the half-spacing at the bottom of a
        # binade, and below 3 * eps / 4, one and a half spacings at the
        # top. 0.6 * eps sits between the two bounds.
        due_slack = precision(0.6 * np_finfo(config.precision).eps)
        samples_per_summary = int32(config.samples_per_summary)

        # Boolean control-flow constants
        save_last = config.save_last
        save_regularly = config.save_regularly
        summarise_last = config.summarise_last
        summarise_regularly = config.summarise_regularly
        # Write the first row of a save-last run at the output start.
        # With summaries compiled, schedule that row as a save event;
        # without them, step to the output start as if it were the end
        # time.
        save_scheduled = save_regularly or (save_last and summarise)
        retarget_end = save_last and not summarise

        # Loop sizes from config (sizes also used for iteration bounds)
        n_states = int32(config.n_states)
        unroll_step_element = config.unroll.unroll_step_element
        unroll_other_small = config.unroll.unroll_other_small
        n_parameters = int32(config.n_parameters)
        n_observables = int32(config.n_observables)
        n_drivers = int32(config.n_drivers)
        n_counters = int32(config.n_counters)
        n_error = int32(config.n_error)

        fixed_mode = not config.is_adaptive

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def event_time(
            output_start, intervals, interval, end_time, is_last
        ):  # pragma: no cover - CUDA fns not marked in coverage
            """Return the time of a scheduled event.

            Parameters
            ----------
            output_start
                Time of the first output row.
            intervals
                Whole number of intervals between the output start and
                the event, as a float.
            interval
                Spacing between events.
            end_time
                End time of the run.
            is_last
                Whether the event is the last one of its schedule.

            Returns
            -------
            float
                ``output_start + intervals * interval``, capped at
                ``end_time``. The last event of a schedule also returns
                ``end_time`` from the representable time just before it.
            """
            scheduled = output_start + intervals * interval
            reach = scheduled + abs(scheduled) * due_slack
            at_end_time = is_last & bool_(reach >= end_time)
            return cuda.selp(
                at_end_time, end_time, fmin(scheduled, end_time)
            )

        # no cover: end

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def loop_fn(
            initial_states,
            parameters,
            driver_coefficients,
            shared_scratch,
            persistent_local,
            state_output,
            observables_output,
            state_summaries_output,
            observable_summaries_output,
            iteration_counters_output,
            duration,
            settling_time,
            t0,
            save_count,
            summary_count,
        ):  # pragma: no cover - CUDA fns not marked in coverage
            """Integrate a single trajectory inside the CUDA loop.

            Cubie exits once it completes every enabled output schedule,
            or stops early on an irrecoverable step failure, step-size
            underflow, or stagnation.

            Parameters
            ----------
            initial_states
                1D device array containing the initial state vector.
            parameters
                1D device array containing static parameters.
            driver_coefficients
                3D device array containing precomputed spline
                coefficients.
            shared_scratch
                1D device array providing shared-memory work buffers.
            persistent_local
                1D device array providing persistent local-memory
                buffers.
            state_output
                2D device array storing accepted state snapshots.
            observables_output
                2D device array storing accepted observable snapshots.
            state_summaries_output
                2D device array storing finalised state summaries.
            observable_summaries_output
                2D device array storing finalised observable summaries.
            iteration_counters_output
                2D device array storing per-save iteration counters.
            duration
                Recorded integration duration after ``settling_time``.
            settling_time
                Lead-in duration before cubie begins recording output.
            t0
                Initial integration time.
            save_count
                Number of scheduled save rows, including the initial
                save (:meth:`SingleIntegratorRun.save_event_count`), as
                a float in the run precision.
            summary_count
                Number of scheduled summary samples
                (:meth:`SingleIntegratorRun.summary_sample_count`).

            Returns
            -------
            int
                Bit-flag status word from
                :class:`~cubie.result_codes.CUBIE_RESULT_CODES`
                indicating success or the failure condition.
            """
            t = float64(t0)
            t_prec = narrow_time(t)
            t_end = precision(settling_time + t0 + duration)
            # Fixed mode keeps f64 copies of the event times.
            if fixed_mode:
                t_end64 = float64(t_end)

            # ------------------------------------------------------- #
            # Allocate buffers using registry allocators
            # ------------------------------------------------------- #
            state_buffer = alloc_state(shared_scratch, persistent_local)
            state_proposal_buffer = alloc_proposed_state(
                shared_scratch, persistent_local
            )
            observables_buffer = alloc_observables(
                shared_scratch, persistent_local
            )
            observables_proposal_buffer = alloc_proposed_observables(
                shared_scratch, persistent_local
            )
            parameters_buffer = alloc_parameters(
                shared_scratch, persistent_local
            )
            drivers_buffer = alloc_drivers(shared_scratch, persistent_local)
            drivers_proposal_buffer = alloc_proposed_drivers(
                shared_scratch, persistent_local
            )
            state_summary_buffer = alloc_state_summary(
                shared_scratch, persistent_local
            )
            observable_summary_buffer = alloc_observable_summary(
                shared_scratch, persistent_local
            )
            counters_since_save = alloc_counters(
                shared_scratch, persistent_local
            )
            error = alloc_error(shared_scratch, persistent_local)

            # Allocate child buffers for algorithm step
            algo_shared = alloc_algo_shared(shared_scratch, persistent_local)
            algo_persistent = alloc_algo_persistent(
                shared_scratch, persistent_local
            )
            ctrl_shared = alloc_controller_shared(
                shared_scratch, persistent_local
            )
            ctrl_persistent = alloc_controller_persistent(
                shared_scratch, persistent_local
            )
            dt = alloc_dt(shared_scratch, persistent_local)
            save_row = alloc_save_row(shared_scratch, persistent_local)
            accept_step = alloc_accept_step(shared_scratch, persistent_local)

            proposed_counters = alloc_proposed_counters(
                shared_scratch, persistent_local
            )
            initialiser_shared = alloc_initialiser_shared(
                shared_scratch, persistent_local
            )
            initialiser_persistent = alloc_initialiser_persistent(
                shared_scratch, persistent_local
            )
            starting_step_shared = alloc_starting_step_shared(
                shared_scratch, persistent_local
            )
            starting_step_persistent = alloc_starting_step_persistent(
                shared_scratch, persistent_local
            )
            # ------------------------------------------------------- #

            first_step_flag = True
            prev_step_accepted_flag = True
            stagnant_counts = int32(0)
            summary_idx = int32(0)
            update_idx = int32(0)
            # Derive every event time from its interval count, counted
            # from the output start.
            output_start = precision(settling_time + t0)
            next_save = output_start
            next_update_summary = output_start
            save_intervals = typed_zero
            sample_intervals = typed_zero
            if retarget_end:
                final_time = t_end
                if settling_time > 0.0:
                    t_end = output_start
                    if fixed_mode:
                        t_end64 = float64(t_end)
            if fixed_mode:
                next_save64 = float64(next_save)
                next_summary64 = float64(next_update_summary)
            # ------------------------------------------------------- #
            #                     Seed t=0 values                     #
            # ------------------------------------------------------- #
            for k in unroll_if(range(n_states), unroll_other_small):
                state_buffer[k] = initial_states[k]
            for k in unroll_if(range(n_parameters), unroll_other_small):
                parameters_buffer[k] = parameters[k]

            # Evaluate initial drivers at t0.
            if drivers_fn is not None and n_drivers > int32(0):
                drivers_fn(
                    t_prec,
                    driver_coefficients,
                    drivers_buffer,
                )

            # Solve for a consistent DAE start before the t0 save.
            proposed_counters[0] = int32(0)
            proposed_counters[1] = int32(0)
            init_status = initialise_state_fn(
                state_buffer,
                parameters_buffer,
                drivers_buffer,
                t_prec,
                initialiser_shared,
                initialiser_persistent,
                proposed_counters,
            )
            init_failed = bool_(init_status != int32(0))

            # The initialiser's iterations land in the t0 save row.
            if save_counters_bool:
                for i in unroll_if(range(n_counters), unroll_other_small):
                    if i < int32(2):
                        counters_since_save[i] += proposed_counters[i]

            if n_observables > int32(0):
                observables_fn(
                    state_buffer,
                    parameters_buffer,
                    drivers_buffer,
                    observables_buffer,
                    t_prec,
                )

            # Set next save for `settling_time`, or save first value if
            # starting at t0
            if settling_time == 0.0:
                # Save at t0, then advance to the first interval save.
                save_intervals = typed_one
                if save_regularly:
                    next_save = event_time(
                        output_start,
                        save_intervals,
                        save_every,
                        t_end,
                        bool_(save_intervals + typed_one >= save_count),
                    )
                    if fixed_mode:
                        next_save64 = float64(next_save)

                save_state(
                    state_buffer,
                    observables_buffer,
                    counters_since_save,
                    t_prec,
                    state_output[int32(0), :],
                    observables_output[int32(0), :],
                    iteration_counters_output[int32(0), :],
                )
                save_row[0] = int32(1)

            # Take the first summary sample one interval after the output
            # start, so that every window ends on a sample.
            if summarise:
                sample_intervals = typed_one
                next_update_summary = event_time(
                    output_start,
                    sample_intervals,
                    sample_summaries_every,
                    t_end,
                    bool_(summary_count <= int32(1)),
                )
                if fixed_mode:
                    next_summary64 = float64(next_update_summary)

            # Reset the summary accumulators before stepping (divisor
            # unused).
            if summarise:
                statesumm_idx = summary_idx * summarise_state_bool
                obsumm_idx = summary_idx * summarise_obs_bool
                save_summaries(
                    state_summary_buffer,
                    observable_summary_buffer,
                    state_summaries_output[statesumm_idx, :],
                    observable_summaries_output[obsumm_idx, :],
                    int32(1),
                )

            status = int32(success | init_status)
            iteration_status = int32(0)
            # Estimate this run's starting step. Reuse the proposal and
            # error buffers as scratch since the first step overwrites
            # them before reading.
            if starting_step_fn is None:
                dt_raw = initial_dt
            else:
                dt_raw = starting_step_fn(
                    state_buffer,
                    state_proposal_buffer,
                    parameters_buffer,
                    driver_coefficients,
                    drivers_buffer,
                    drivers_proposal_buffer,
                    observables_buffer,
                    observables_proposal_buffer,
                    error,
                    t_prec,
                    starting_step_shared,
                    starting_step_persistent,
                )
            dt[0] = dt_raw
            accept_step[0] = int32(0)
            # Time an unclamped step would reach.
            t_next64 = t + float64(dt_raw)
            t_next = narrow_time(t_next64)

            # Initialize iteration counters
            for i in unroll_if(range(n_counters), unroll_other_small):
                counters_since_save[i] = int32(0)
                if i < int32(2):
                    proposed_counters[i] = int32(0)

            mask = cuda.activemask()
            # A failed initialisation ends the run at the t0 save.
            irrecoverable = init_failed
            at_end = False
            save_finished = False
            summary_finished = False
            # ------------------------------------------------------- #
            #                        Main Loop                        #
            # ------------------------------------------------------- #
            while True:
                # --------------------------------------------------- #
                #           Events due - end, update, save            #
                # --------------------------------------------------- #
                if save_scheduled or summarise:
                    # Keep stepping until every schedule finishes.
                    finished = True
                    if save_scheduled:
                        save_finished = bool_(save_intervals >= save_count)
                        finished &= save_finished
                    if summarise:
                        summary_finished = bool_(
                            update_idx >= summary_count
                        )
                        finished &= summary_finished
                else:
                    # Without regular schedules, finish once time
                    # reaches t_end. Use >= so a step landing on t_end
                    # still enters the save_last branch below.
                    finished = bool_(t_next >= t_end)

                if save_last or summarise_last:
                    # Keep stepping until a step reaches t_end.
                    reaches_end = bool_(t_next >= t_end)
                    at_end = bool_(t_prec < t_end) & finished & reaches_end
                    finished = finished & bool_(t_prec >= t_end)

                finished = finished or irrecoverable

                if cuda.all_sync(mask, finished):
                    return status

                if not finished:
                    # Determine output actions for this step
                    # Compile-time constants enable branch elimination
                    if save_scheduled or summarise:
                        t_reach = t_next + abs(t_next) * due_slack
                    if save_scheduled:
                        do_save = (
                            bool_(t_reach >= next_save) & ~save_finished
                        )
                    else:
                        do_save = False

                    if summarise:
                        do_update_summary = (
                            bool_(t_reach >= next_update_summary)
                            & ~summary_finished
                        )
                    else:
                        do_update_summary = False
                    do_final_summary = False

                    # Clamp to the nearest due event, treating at_end
                    # as due at t_end.
                    dt_eff = dt_raw
                    truncated = False
                    # Start the fixed-mode event and f64 copy at t_end.
                    if fixed_mode:
                        next_event = t_end
                        next_event64 = t_end64
                    # If an event is due
                    if do_save or do_update_summary or at_end:
                        # Start the adaptive-mode event at t_end here.
                        if not fixed_mode:
                            next_event = t_end
                        # Pull the event time back to a due save.
                        if do_save and save_scheduled:
                            next_event = fmin(next_event, next_save)
                            # Keep the f64 copy aligned with f32.
                            if fixed_mode:
                                next_event64 = cuda.selp(
                                    next_event == next_save,
                                    next_save64,
                                    next_event64,
                                )
                        # Pull the event time back to a due summary.
                        if do_update_summary and summarise:
                            next_event = fmin(
                                next_event, next_update_summary
                            )
                            if fixed_mode:
                                next_event64 = cuda.selp(
                                    next_event == next_update_summary,
                                    next_summary64,
                                    next_event64,
                                )
                        # Shorten the step to hit next_event without
                        # lengthening dt_raw.
                        gap = precision(next_event - t_prec)
                        dt_eff = fmin(gap, dt_raw)
                        truncated = bool_(dt_eff != dt_raw)
                        # Fire only the events at the time a clamped
                        # step lands on.
                        if truncated:
                            event_reach = (
                                next_event + abs(next_event) * due_slack
                            )
                            if save_scheduled:
                                do_save &= bool_(next_save <= event_reach)
                            if summarise:
                                do_update_summary &= bool_(
                                    next_update_summary <= event_reach
                                )
                        if save_last or summarise_last:
                            # Mark a due t_end event as the end step.
                            at_end |= bool_(next_event == t_end)

                    if save_last:
                        do_save |= at_end
                    if summarise_last:
                        do_final_summary |= at_end

                    # An unclamped step ends at t_next.
                    t_proposal = t_next64
                    t_prec_proposal = t_next
                    # A clamped step lands on the event time:
                    if truncated:
                        # fixed mode commits the f64 copy,
                        if fixed_mode:
                            t_proposal = next_event64
                            t_prec_proposal = next_event
                        # adaptive mode adds the clamped step to t.
                        else:
                            t_proposal = t + float64(dt_eff)
                            t_prec_proposal = narrow_time(t_proposal)
                    # Land the final at_end step exactly on t_end.
                    if save_last or summarise_last:
                        t_prec_proposal = cuda.selp(
                            at_end, t_end, t_prec_proposal
                        )
                    time_advances = bool_(dt_eff > typed_zero)
                    # Fixed control's next dt is already known.
                    if fixed_mode:
                        t_next64 = t_proposal + float64(dt_raw)
                        t_next = narrow_time(t_next64)

                    # Take a step
                    proposed_counters[0] = int32(0)
                    proposed_counters[1] = int32(0)
                    step_status = int32(
                        step_fn(
                            state_buffer,
                            state_proposal_buffer,
                            parameters_buffer,
                            driver_coefficients,
                            drivers_buffer,
                            drivers_proposal_buffer,
                            observables_buffer,
                            observables_proposal_buffer,
                            error,
                            dt_eff,
                            t_prec,
                            first_step_flag,
                            prev_step_accepted_flag,
                            algo_shared,
                            algo_persistent,
                            proposed_counters,
                        )
                    )

                    first_step_flag = False
                    niters = proposed_counters[0]
                    iteration_status = int32(iteration_status | step_status)

                    # Reject failed steps in adaptive mode, or abort
                    # in fixed mode.
                    step_failed = bool_(step_status != int32(0))
                    irrecoverable = bool_(
                        irrecoverable or (fixed_mode and step_failed)
                    )
                    for i in unroll_if(range(n_error), unroll_other_small):
                        error[i] = cuda.selp(
                            step_failed, precision(1e16), error[i]
                        )

                    # Adjust dt based on calculated error if adaptive
                    if not fixed_mode:
                        controller_status = step_controller(
                            dt,
                            state_proposal_buffer,
                            state_buffer,
                            error,
                            niters,
                            truncated,
                            accept_step,
                            ctrl_shared,
                            ctrl_persistent,
                        )

                        accept = bool_(accept_step[0] != int32(0))
                        accept = bool_(accept and (not step_failed))
                        iteration_status = int32(
                            iteration_status | controller_status
                        )

                        # Abort if the controller signals
                        # STEP_TOO_SMALL.
                        irrecoverable = bool_(
                            irrecoverable
                            or ((controller_status & step_too_small)
                                != success)
                        )
                    else:
                        accept = bool_(not step_failed)

                    dt_raw = dt[0]

                    # Accumulate iteration counters if active
                    if save_counters_bool:
                        for i in unroll_if(
                            range(n_counters), unroll_other_small
                        ):
                            if i < int32(2):
                                # Add Newton and Krylov counts.
                                counters_since_save[i] += proposed_counters[i]
                            elif i == int32(2):
                                # Increment total steps counter
                                counters_since_save[i] += int32(1)
                            elif not accept:
                                # Increment rejected steps counter
                                counters_since_save[i] += int32(1)

                    # Allow one boundary clamp that leaves t unchanged,
                    # and mark two consecutive non-advancing steps as
                    # stagnant.
                    stagnant_counts = cuda.selp(
                        time_advances,
                        int32(0),
                        int32(stagnant_counts + int32(1)),
                    )

                    stagnant = bool_(stagnant_counts >= int32(2))
                    iteration_status = cuda.selp(
                        stagnant,
                        int32(iteration_status | stagnation),
                        iteration_status,
                    )
                    irrecoverable = bool_(irrecoverable or stagnant)

                    # Commit iteration_status to status before clearing
                    # on accept, so transient bits from recovered
                    # rejections never reach the caller.
                    status = cuda.selp(
                        irrecoverable,
                        int32(status | iteration_status),
                        status,
                    )
                    if accept:
                        iteration_status = int32(0)

                    t = cuda.selp(accept, t_proposal, t)
                    t_prec = cuda.selp(accept, t_prec_proposal, t_prec)
                    # Compute the next unclamped step target from the
                    # updated dt_raw.
                    if not fixed_mode:
                        t_next64 = t + float64(dt_raw)
                        t_next = narrow_time(t_next64)

                    for i in unroll_if(range(n_states), unroll_step_element):
                        newv = state_proposal_buffer[i]
                        oldv = state_buffer[i]
                        state_buffer[i] = cuda.selp(accept, newv, oldv)

                    for i in unroll_if(range(n_drivers), unroll_step_element):
                        new_drv = drivers_proposal_buffer[i]
                        old_drv = drivers_buffer[i]
                        drivers_buffer[i] = cuda.selp(accept, new_drv, old_drv)

                    for i in unroll_if(
                        range(n_observables), unroll_step_element
                    ):
                        new_obs = observables_proposal_buffer[i]
                        old_obs = observables_buffer[i]
                        observables_buffer[i] = cuda.selp(
                            accept, new_obs, old_obs
                        )

                    prev_step_accepted_flag = cuda.selp(
                        accept,
                        int32(1),
                        int32(0),
                    )

                    # Outputs fire only on accepted steps.
                    do_save &= accept
                    do_update_summary &= accept
                    do_final_summary &= accept

                    if do_save:
                        # Stamp a save that fired within roundoff of
                        # its scheduled time with that time.
                        save_time = fmax(t_prec, next_save)
                        # Read the row index from its buffer, so that
                        # the interval count is the only save counter
                        # held in a register across a step.
                        row = save_row[0]
                        save_row[0] = row + int32(1)
                        save_intervals = save_intervals + typed_one
                        # Advance the save schedule,
                        if save_regularly:
                            next_save = event_time(
                                output_start,
                                save_intervals,
                                save_every,
                                t_end,
                                bool_(
                                    save_intervals + typed_one >= save_count
                                ),
                            )
                            # and refresh its f64 copy in fixed mode.
                            if fixed_mode:
                                next_save64 = float64(next_save)

                        save_state(
                            state_buffer,
                            observables_buffer,
                            counters_since_save,
                            save_time,
                            state_output[row * save_state_bool, :],
                            observables_output[row * save_obs_bool, :],
                            iteration_counters_output[
                                row * save_counters_bool, :
                            ],
                        )
                        # Step on to the end of the run.
                        if retarget_end:
                            t_end = final_time
                            if fixed_mode:
                                t_end64 = float64(t_end)

                        # Reset iteration counters after save
                        if save_counters_bool:
                            for i in unroll_if(
                                range(n_counters), unroll_other_small
                            ):
                                counters_since_save[i] = int32(0)

                    if do_update_summary:
                        # Advance the summary schedule the same way.
                        if summarise:
                            sample_intervals = sample_intervals + typed_one
                            next_update_summary = event_time(
                                output_start,
                                sample_intervals,
                                sample_summaries_every,
                                t_end,
                                bool_(
                                    update_idx + int32(2) >= summary_count
                                ),
                            )
                            if fixed_mode:
                                next_summary64 = float64(
                                    next_update_summary
                                )

                        if summarise:
                            update_summaries(
                                state_buffer,
                                observables_buffer,
                                state_summary_buffer,
                                observable_summary_buffer,
                                update_idx,
                            )
                        update_idx += int32(1)

                        if summarise_regularly:
                            # Flush once enough samples accumulate.
                            if update_idx % samples_per_summary == int32(0):
                                statesumm_idx = (
                                    summary_idx * summarise_state_bool
                                )
                                obssumm_idx = summary_idx * summarise_obs_bool
                                save_summaries(
                                    state_summary_buffer,
                                    observable_summary_buffer,
                                    state_summaries_output[statesumm_idx, :],
                                    observable_summaries_output[
                                        obssumm_idx, :
                                    ],
                                    samples_per_summary,
                                )
                                summary_idx += int32(1)

                    if do_final_summary:
                        statesumm_idx = summary_idx * summarise_state_bool
                        obssumm_idx = summary_idx * summarise_obs_bool
                        save_summaries(
                            state_summary_buffer,
                            observable_summary_buffer,
                            state_summaries_output[statesumm_idx, :],
                            observable_summaries_output[obssumm_idx, :],
                            update_idx,
                        )
                        summary_idx += int32(1)

        # no cover: end
        return IVPLoopCache(loop_fn=loop_fn)

    @property
    def save_every(self) -> Optional[float]:
        """Return the save interval in run precision, or ``None``."""
        return self.compile_settings.save_every

    @property
    def summarise_every(self) -> Optional[float]:
        """Return the summary window in run precision, or ``None``."""
        return self.compile_settings.summarise_every

    @property
    def sample_summaries_every(self) -> Optional[float]:
        """Return the summary sample interval, or ``None``."""
        return self.compile_settings.sample_summaries_every

    @property
    def compile_flags(self) -> OutputCompileFlags:
        """Return the output compile flags for the loop."""
        return self.compile_settings.compile_flags

    @property
    def device_function(self):
        """Return the compiled CUDA integration loop device function.

        Returns
        -------
        callable
            Compiled CUDA device function.
        """
        return self.get_cached_output("loop_fn")

    @property
    def save_state_fn(self) -> Optional[Callable]:
        """Return the configured state-saving device function."""
        return self.compile_settings.save_state_fn

    @property
    def update_summaries_fn(self) -> Optional[Callable]:
        """Return the configured summary-update device function."""
        return self.compile_settings.update_summaries_fn

    @property
    def save_summaries_fn(self) -> Optional[Callable]:
        """Return the configured summary-saving device function."""
        return self.compile_settings.save_summaries_fn

    @property
    def step_controller_fn(self) -> Optional[Callable]:
        """Return the configured step-controller device function."""
        return self.compile_settings.step_controller_fn

    @property
    def step_fn(self) -> Optional[Callable]:
        """Return the configured algorithm step device function."""
        return self.compile_settings.step_fn

    @property
    def drivers_fn(self) -> Optional[Callable]:
        """Return the configured driver-evaluation device function."""
        return self.compile_settings.drivers_fn

    @property
    def observables_fn(self) -> Optional[Callable]:
        """Return the configured observables device function."""
        return self.compile_settings.observables_fn

    @property
    def dt(self) -> Optional[float]:
        """Return the initial step size, or ``None``."""
        return self.compile_settings.dt

    @property
    def is_adaptive(self) -> Optional[bool]:
        """Return whether cubie runs the loop in adaptive mode."""
        return self.compile_settings.is_adaptive

    def _update(self, updates: dict[str, object], silent: bool) -> Set[str]:
        """Apply the loop settings and the buffer locations.

        Parameters
        ----------
        updates
            Setting names to new values.
        silent
            Whether :meth:`update` ignores unrecognised names.

        Returns
        -------
        set[str]
            Names the loop settings and the buffer registry recognised.
        """
        recognised = self.update_compile_settings(updates, silent=True)
        recognised |= buffer_registry.update(self, updates, silent=True)
        self.register_buffers()
        return recognised

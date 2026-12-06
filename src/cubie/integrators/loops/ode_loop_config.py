"""Configuration container for CUDA integration loops.

Published Classes
-----------------
:class:`ODELoopConfig`
    Frozen configuration holding system sizes, buffer locations, output
    flags, timing intervals, and device function references for
    compiling an :class:`~cubie.integrators.loops.ode_loop.IVPLoop`.

    >>> from numpy import float32
    >>> from cubie.outputhandling import OutputCompileFlags
    >>> config = ODELoopConfig(
    ...     precision=float32,
    ...     n_states=4,
    ...     compile_flags=OutputCompileFlags(),
    ... )
    >>> config.n_states
    4

See Also
--------
:class:`~cubie.integrators.loops.ode_loop.IVPLoop`
    Loop factory that builds from this configuration.
:class:`~cubie.CUDAFactory.CUDAFactoryConfig`
    Base configuration class providing precision and hashing.
:class:`~cubie.outputhandling.output_config.OutputCompileFlags`
    Compile flags selecting which outputs cubie records.
"""

from typing import Callable, Optional

from attrs import field, validators, frozen
from cubie.CUDAFactory import CUDAFactoryConfig
from warnings import warn

from cubie._utils import (
    device_function_field,
    getype_validator,
    opt_gttype_validator,
)
from cubie.outputhandling.output_config import OutputCompileFlags


@frozen
class ODELoopConfig(CUDAFactoryConfig):
    """Compile-critical settings for a CUDA integration loop.

    Cubie stores the system dimensions, per-buffer memory locations,
    output flags, save and summary intervals, and compiled device
    callbacks here for
    :class:`~cubie.integrators.loops.ode_loop.IVPLoop` to build a
    trajectory loop.

    Parameters
    ----------
    n_states
        Number of state variables.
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
    compile_flags
        Output flags selecting which time-domain and summary arrays
        cubie writes.
    save_every
        Simulation-time interval between regular snapshot saves, or
        ``None`` when regular saving is disabled.
    summarise_every
        Length of each regular summary window in simulation time units,
        or ``None`` when cubie writes one summary at the end of the run.
    sample_summaries_every
        Simulation-time interval between summary samples.
    save_last
        When ``True``, cubie saves the final state at the end of the
        run regardless of ``save_every`` alignment.
    save_regularly
        When ``True``, cubie saves snapshots at ``save_every``
        intervals.
    summarise_last
        When ``True``, cubie writes one summary at the end of the run.
    summarise_regularly
        When ``True``, cubie writes a summary at the end of each
        ``summarise_every`` window.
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
    initialise_state_fn
        Device function that solves for consistent DAE initial states
        at ``t0``, or a no-op returning ``0`` for non-DAE systems.
    starting_step_fn
        Device function that estimates each run's starting step size,
        or ``None`` to start every run from ``dt``.
    dt
        Initial step size before controller updates, or ``None`` when
        ``starting_step_fn`` estimates it.
    is_adaptive
        Whether cubie runs the loop with an adaptive step controller
        instead of stepping at a fixed size.
    state_location, proposed_state_location, parameters_location, \
    drivers_location, proposed_drivers_location, observables_location, \
    proposed_observables_location, error_location, counters_location, \
    state_summary_location, observable_summary_location, dt_location, \
    accept_step_location, proposed_counters_location
        Memory location (``"local"`` or ``"shared"``) for each loop
        buffer.
    """

    # System size parameters
    #: Number of state variables.
    n_states: int = field(default=0, validator=getype_validator(int, 0))
    #: Number of system parameters.
    n_parameters: int = field(default=0, validator=getype_validator(int, 0))
    #: Number of driver signals.
    n_drivers: int = field(default=0, validator=getype_validator(int, 0))
    #: Number of observable variables.
    n_observables: int = field(default=0, validator=getype_validator(int, 0))
    #: Number of error-estimate entries.
    n_error: int = field(default=0, validator=getype_validator(int, 0))
    #: Number of iteration counters per save row.
    n_counters: int = field(default=0, validator=getype_validator(int, 0))

    # Array sizes
    #: Number of elements in the state summary buffer.
    state_summaries_buffer_height: int = field(
        default=0, validator=getype_validator(int, 0)
    )
    #: Number of elements in the observable summary buffer.
    observable_summaries_buffer_height: int = field(
        default=0, validator=getype_validator(int, 0)
    )

    # Buffer location settings
    #: Memory location for the state buffer ("local" or "shared").
    state_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the proposed state buffer.
    proposed_state_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the parameters buffer.
    parameters_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the drivers buffer.
    drivers_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the proposed drivers buffer.
    proposed_drivers_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the observables buffer.
    observables_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the proposed observables buffer.
    proposed_observables_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the error buffer.
    error_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the iteration counters buffer.
    counters_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the state summary buffer.
    state_summary_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the observable summary buffer.
    observable_summary_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the step-size buffer.
    dt_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the step-acceptance flag buffer.
    accept_step_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )
    #: Memory location for the per-step counters buffer.
    proposed_counters_location: str = field(
        default="local", validator=validators.in_(["shared", "local"])
    )

    #: Output flags selecting which arrays cubie writes.
    compile_flags: OutputCompileFlags = field(
        factory=OutputCompileFlags,
        validator=validators.instance_of(OutputCompileFlags),
    )

    # Loop timing parameters
    _save_every: Optional[float] = field(
        default=None, validator=opt_gttype_validator(float, 0)
    )
    _summarise_every: Optional[float] = field(
        default=None, validator=opt_gttype_validator(float, 0)
    )
    _sample_summaries_every: Optional[float] = field(
        default=None, validator=opt_gttype_validator(float, 0)
    )

    # Flags for end-of-run behavior
    #: Whether cubie saves the state at the end of the run.
    save_last: bool = field(
        default=False, validator=validators.instance_of(bool)
    )
    #: Whether cubie saves snapshots at ``save_every`` intervals.
    save_regularly: bool = field(
        default=False, validator=validators.instance_of(bool)
    )
    #: Whether cubie writes one summary at the end of the run.
    summarise_last: bool = field(
        default=False, validator=validators.instance_of(bool)
    )
    #: Whether cubie writes summaries at ``summarise_every`` intervals.
    summarise_regularly: bool = field(
        default=False, validator=validators.instance_of(bool)
    )

    #: Device function that writes state, observable, and counter rows.
    save_state_fn: Optional[Callable] = device_function_field()
    #: Device function that updates running summary buffers.
    update_summaries_fn: Optional[Callable] = device_function_field()
    #: Device function that finalises and resets summary buffers.
    save_summaries_fn: Optional[Callable] = device_function_field()
    #: Device function that accepts steps and picks the next step size.
    step_controller_fn: Optional[Callable] = device_function_field()
    #: Device function that computes one candidate integration step.
    step_fn: Optional[Callable] = device_function_field()
    #: Device function that evaluates driver signals at a time.
    drivers_fn: Optional[Callable] = device_function_field()
    #: Device function that computes observables from the state.
    observables_fn: Optional[Callable] = device_function_field()
    #: Device function that computes consistent DAE states at ``t0``.
    initialise_state_fn: Optional[Callable] = device_function_field()
    #: Device function that estimates each run's starting step size.
    starting_step_fn: Optional[Callable] = device_function_field()
    _dt: Optional[float] = field(
        default=0.01,
        validator=opt_gttype_validator(float, 0),
    )
    #: Whether cubie runs with an adaptive step controller.
    is_adaptive: Optional[bool] = field(
        default=False,
        validator=validators.optional(validators.instance_of(bool)),
    )

    def __attrs_post_init__(self):
        """Validate base configuration fields after initialisation."""
        super().__attrs_post_init__()

    @property
    def samples_per_summary(self):
        """Return the number of samples in each regular summary window.

        When ``summarise_regularly`` is ``True``, cubie divides
        ``summarise_every`` by ``sample_summaries_every``, adjusts tiny
        floating-point rounding differences with a warning, and raises
        ``ValueError`` if ``summarise_every`` is not an integer multiple
        of ``sample_summaries_every``.

        Returns
        -------
        int
            Number of samples per summary window, or ``0`` when
            ``summarise_regularly`` is ``False``.

        Raises
        ------
        ValueError
            If ``summarise_every`` is not an integer multiple of
            ``sample_summaries_every``.
        """
        summarise_every = self.summarise_every
        sample_summaries_every = self.sample_summaries_every

        if not self.summarise_regularly:
            return 0

        raw_ratio = summarise_every / sample_summaries_every
        samples_per_summary = int(round(raw_ratio))

        # Warn on float rounding drift and reject non-multiples.
        deviation = abs(raw_ratio - samples_per_summary)
        if deviation <= 0.01:
            adjusted = samples_per_summary * self.sample_summaries_every
            if adjusted != self._summarise_every:
                warn(
                    f"summarise_every adjusted from "
                    f"{self._summarise_every} to {adjusted}, the nearest "
                    f" integer multiple of sample_summaries_every "
                    f"({self.sample_summaries_every})"
                )
            return samples_per_summary
        else:
            raise ValueError(
                f"summarise_every ({self._summarise_every}) must be an "
                f"integer multiple of sample_summaries_every "
                f"({self.sample_summaries_every}). Under these "
                f"settings, summaries are calculated every "
                f"{raw_ratio:.2f} updates, and the calculation can't run "
                f"between samples."
            )

    @property
    def save_every(self) -> Optional[float]:
        """Return the save interval in run precision, or ``None``."""
        if self._save_every is None:
            return None
        return self.precision(self._save_every)

    @property
    def summarise_every(self) -> Optional[float]:
        """Return the summary window in run precision, or ``None``."""
        if self._summarise_every is None:
            return None
        return self.precision(self._summarise_every)

    @property
    def sample_summaries_every(self) -> Optional[float]:
        """Return the summary sample interval, or ``None``."""
        if self._sample_summaries_every is None:
            return None
        return self.precision(self._sample_summaries_every)

    @property
    def dt(self) -> Optional[float]:
        """Return the initial step size, or ``None``."""
        if self._dt is None:
            return None
        return self.precision(self._dt)

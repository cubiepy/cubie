"""Read-only interface for inspecting a single-trajectory integrator.

Published Classes
-----------------
:class:`SingleIntegratorRun`
    Subclass of
    :class:`~cubie.integrators.SingleIntegratorRunCore.SingleIntegratorRunCore`
    that exposes compiled loop artifacts, memory sizing, controller
    settings, and output metadata as read-only properties.

See Also
--------
:class:`~cubie.integrators.SingleIntegratorRunCore.SingleIntegratorRunCore`
    Base class providing component wiring, updates, and compilation.
:class:`~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel`
    Batch kernel factory that consumes these properties.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from numpy import (
    dtype as np_dtype,
    finfo as np_finfo,
    float64 as np_float64,
    floor as np_floor,
)

from cubie.integrators.SingleIntegratorRunCore import (
    SingleIntegratorRunCore,
)
from cubie.odesystems.ODEData import SystemSizes


if TYPE_CHECKING:  # pragma: no cover - type checking import only
    from cubie.odesystems.baseODE import BaseODE


def regular_event_count(
    duration: float, interval: float, precision: type
) -> int:
    """Count scheduled events of ``interval`` within ``duration``.

    An event that falls within four units of ``precision`` roundoff
    past the end of ``duration`` counts, and the loop writes it at the
    end time.

    Parameters
    ----------
    duration
        Integration duration in simulation time units.
    interval
        Spacing between scheduled events in simulation time units.
    precision
        Working floating-point dtype of the run.

    Returns
    -------
    int
        Number of scheduled events, excluding the initial sample.
    """
    total_events = np_float64(duration) / np_float64(interval)
    allowance = min(
        4.0 * float(np_finfo(precision).eps) * total_events, 0.49
    )
    return int(np_floor(total_events + allowance))


class SingleIntegratorRun(SingleIntegratorRunCore):
    """Build a single-trajectory integrator and expose its metadata.

    This class inherits component assembly, setting updates, and
    compilation from :class:`SingleIntegratorRunCore` and adds
    read-only properties for memory sizing, step bounds, tolerances,
    and output layout.
    """

    # ------------------------------------------------------------------
    # Compile settings
    # ------------------------------------------------------------------
    @property
    def algorithm(self) -> str:
        """Return the configured algorithm name."""

        return self.compile_settings.algorithm

    @property
    def step_controller(self) -> str:
        """Return the configured step-controller name."""

        return self.compile_settings.step_controller

    @property
    def solver_diagnostics(self) -> Dict[str, Any]:
        """Return the algorithm step's diagnostic settings."""

        return self._algo_step.solver_diagnostics

    # ------------------------------------------------------------------
    # Aggregated memory usage
    # ------------------------------------------------------------------
    @property
    def shared_memory_elements(self) -> int:
        """Return total shared-memory elements required by the loop."""
        return self._loop.shared_buffer_size

    @property
    def shared_memory_bytes(self) -> int:
        """Return total shared-memory usage in bytes."""

        element_count = self.shared_memory_elements
        itemsize = np_dtype(self.precision).itemsize
        return element_count * itemsize

    @property
    def persistent_local_elements(self) -> int:
        """Return persistent local-memory elements for the loop."""
        return self._loop.persistent_local_buffer_size

    @property
    def dt_min(self) -> float:
        """Return the minimum allowable step size."""

        return self._step_controller.dt_min

    @property
    def dt_max(self) -> float:
        """Return the maximum allowable step size."""

        return self._step_controller.dt_max

    @property
    def is_adaptive(self) -> bool:
        """Return whether adaptive stepping is active."""

        return self._step_controller.is_adaptive

    @property
    def system(self) -> "BaseODE":
        """Return the underlying ODE system."""

        return self._system

    @property
    def system_sizes(self) -> SystemSizes:
        """Return the size descriptor for the ODE system."""

        return self._system.sizes

    @property
    def dxdt_fn(self) -> Callable:
        """Return the derivative device function for the step."""

        return self._algo_step.dxdt_fn

    # ------------------------------------------------------------------
    # Loop properties
    # ------------------------------------------------------------------
    @property
    def save_every(self) -> Optional[float]:
        """Return the save interval, or ``None`` if unset."""

        return self._loop.save_every

    @property
    def summarise_every(self) -> Optional[float]:
        """Return the summary window length, or ``None`` if unset."""

        return self._loop.summarise_every

    @property
    def sample_summaries_every(self) -> Optional[float]:
        """Return the summary sample interval, or ``None`` if unset."""

        return self._loop.sample_summaries_every

    @property
    def save_last(self) -> bool:
        """Return ``True`` when cubie saves the end-of-run state."""
        return self._loop.compile_settings.save_last

    @property
    def save_regularly(self) -> bool:
        """Return ``True`` if cubie saves every ``save_every`` units."""
        return self._loop.compile_settings.save_regularly

    @property
    def summarise_last(self) -> bool:
        """Return ``True`` when cubie writes one summary for the run."""
        return self._loop.compile_settings.summarise_last

    @property
    def summarise_regularly(self) -> bool:
        """Return ``True`` when cubie writes a summary each window."""
        return self._loop.compile_settings.summarise_regularly

    @property
    def _save_interval(self) -> Optional[float]:
        """Return the save interval as given, or ``None`` if unset."""
        return self._loop.compile_settings.save_every_unrounded

    @property
    def _sample_interval(self) -> Optional[float]:
        """Return the sample interval as given, or ``None`` if unset."""
        return self._loop.compile_settings.sample_summaries_every_unrounded

    def output_length(self, duration: float) -> int:
        """Calculate the number of time-domain rows for ``duration``.

        Parameters
        ----------
        duration
            Integration duration in simulation time units.

        Returns
        -------
        int
            Number of saved time points, including the initial point
            and the final point when ``save_last`` is enabled.
        """
        regular_samples = 0
        final_samples = 1 if self.save_last else 0
        initial_sample = 1
        if self.save_regularly:
            regular_samples = regular_event_count(
                duration, self._save_interval, self.precision
            )
        return regular_samples + initial_sample + final_samples

    def save_event_count(self, duration: float) -> int:
        """Return the number of scheduled saves, including ``t0``."""
        if not self.save_regularly:
            return 1
        return regular_event_count(
            duration, self._save_interval, self.precision
        ) + 1

    def summary_sample_count(self, duration: float) -> int:
        """Return the number of scheduled summary samples."""
        if not (self.summarise_regularly or self.summarise_last):
            return 0
        return regular_event_count(
            duration, self._sample_interval, self.precision
        )

    def summaries_length(self, duration: float) -> int:
        """Calculate the number of summary output rows for ``duration``.

        When ``summarise_last`` is ``True``, this method returns ``1``.
        Otherwise, it counts scheduled summary samples with
        :func:`regular_event_count` and returns one row for each
        complete window of ``samples_per_summary`` samples.

        Parameters
        ----------
        duration
            Integration duration in simulation time units.

        Returns
        -------
        int
            Number of summary rows written over ``duration``.
        """
        if self.summarise_last:
            return 1

        regular_summaries = 0
        if self.summarise_regularly:
            updates = regular_event_count(
                duration, self._sample_interval, self.precision
            )
            samples_per_summary = (
                self._loop.compile_settings.samples_per_summary
            )
            regular_summaries = updates // max(samples_per_summary, 1)
        return regular_summaries

    @property
    def compile_flags(self) -> Any:
        """Return the loop compile flags."""

        return self._loop.compile_flags

    # ------------------------------------------------------------------
    # Step controller properties
    # ------------------------------------------------------------------
    @property
    def atol(self) -> Optional[Any]:
        """Return the absolute tolerance array, or ``None``."""

        controller = self._step_controller
        return controller.atol if hasattr(controller, "atol") else None

    @property
    def rtol(self) -> Optional[Any]:
        """Return the relative tolerance array, or ``None``."""

        controller = self._step_controller
        return controller.rtol if hasattr(controller, "rtol") else None

    @property
    def dt(self) -> Optional[float]:
        """Return the step size, or ``None`` when cubie estimates it."""
        return self._step_controller.dt

    # ------------------------------------------------------------------
    # Algorithm step properties
    # ------------------------------------------------------------------
    @property
    def threads_per_step(self) -> int:
        """Return the thread count required by the step function."""

        return self._algo_step.threads_per_step

    # ------------------------------------------------------------------
    # Output function properties
    # ------------------------------------------------------------------
    @property
    def save_state_fn(self) -> Callable:
        """Return the compiled state saving function."""

        return self._output_functions.save_state_fn

    @property
    def update_summaries_fn(self) -> Callable:
        """Return the compiled summary update function."""

        return self._output_functions.update_summaries_fn

    @property
    def save_summaries_fn(self) -> Callable:
        """Return the compiled summary saving function."""

        return self._output_functions.save_summaries_fn

    @property
    def output_types(self) -> Any:
        """Return the configured output types."""

        return self._output_functions.output_types

    @property
    def output_compile_flags(self) -> Any:
        """Return the output compile flags."""

        return self._output_functions.compile_flags

    @property
    def save_time(self) -> bool:
        """Return whether time saving is enabled."""

        return self._output_functions.save_time

    @property
    def save_counters(self) -> bool:
        """Return whether iteration-counter saving is enabled."""

        return self._output_functions.save_counters

    @property
    def saved_state_indices(self) -> Any:
        """Return the saved state indices."""

        return self._output_functions.saved_state_indices

    @property
    def saved_observable_indices(self) -> Any:
        """Return the saved observable indices."""

        return self._output_functions.saved_observable_indices

    @property
    def summarised_state_indices(self) -> Any:
        """Return the summarised state indices."""

        return self._output_functions.summarised_state_indices

    @property
    def summarised_observable_indices(self) -> Any:
        """Return the summarised observable indices."""

        return self._output_functions.summarised_observable_indices

    @property
    def output_array_heights(self) -> Any:
        """Return the output array height descriptor."""

        return self._output_functions.output_array_heights

    @property
    def summary_legend_per_variable(self) -> Any:
        """Return the summary legend per variable."""

        return self._output_functions.summary_legend_per_variable

    @property
    def summary_unit_modifications(self) -> Any:
        """Return the summary unit modifications."""

        return self._output_functions.summary_unit_modifications


__all__ = ["SingleIntegratorRun"]

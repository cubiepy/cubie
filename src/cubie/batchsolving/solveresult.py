"""Batch solver run specifications and result containers.

This module exposes :class:`SolveSpec` to describe solver configuration
and :class:`SolveResult` to own the output arrays, legends, and metadata
of one completed batch integration.

Published Classes
-----------------
:class:`SolveSpec`
    Frozen attrs dataclass describing the configuration used for a solver run.

:class:`SolveResult`
    Owns the solve's host output buffers and derives every user-facing
    representation from them lazily.

:class:`DeviceSolveResult`
    Holds device-array handles to the solve's output buffers plus the
    CUDA stream the solve ran on, without copying data to the host.

See Also
--------
:class:`~cubie.batchsolving.solver.Solver`
    User-facing solver whose :meth:`~Solver.solve` returns a
    :class:`SolveResult`.
:func:`~cubie.batchsolving.solver.solve_ivp`
    Convenience wrapper returning a :class:`SolveResult`.
"""

from typing import Dict, Optional, TYPE_CHECKING, Union, List, Any, Tuple
from warnings import warn

if TYPE_CHECKING:
    from cubie.batchsolving.solver import Solver
    from cubie.integrators.SingleIntegratorRun import (
        SingleIntegratorRun,
    )

from attrs import (
    cmp_using as attrs_cmp_using,
    define,
    Factory as attrsFactory,
    field,
)
from attrs.validators import (
    instance_of as attrsval_instance_of,
    optional as attrsval_optional,
    or_ as attrsval_or,
)
from numpy import (
    amax as np_amax,
    array as np_array,
    array_equal as np_array_equal,
    concatenate as np_concatenate,
    nan as np_nan,
    ndarray,
    squeeze as np_squeeze,
    flatnonzero as np_flatnonzero,
)
from numpy.typing import NDArray
from cubie.batchsolving.BatchSolverConfig import ActiveOutputs
from cubie.batchsolving import ArrayTypes
from cubie._cudasim_extensions import DeviceNDArrayBase, Stream
from cubie.result_codes import decode_status_codes
from cubie._utils import (
    slice_variable_dimension,
    opt_gttype_validator,
    opt_getype_validator,
    getype_validator,
    gttype_validator,
    PrecisionDType,
)


# Correction types ordered from least to most robust.
_CORRECTION_ROBUSTNESS = (
    "steepest_descent",
    "minimal_residual",
    "bicgstab",
    "lu",
)


def _failure_remedies(diagnostics: Dict[str, Any]) -> List[str]:
    """Return the settings changes that make failed runs less likely."""
    remedies = []
    if diagnostics.get("inexact_newton"):
        remedies.append("inexact_newton=False")
    if diagnostics.get("smoothed_error_capable") and not diagnostics.get(
        "use_smoothed_error"
    ):
        remedies.append("use_smoothed_error=True")
    correction = diagnostics.get("linear_correction_type")
    if correction in _CORRECTION_ROBUSTNESS:
        tougher = _CORRECTION_ROBUSTNESS[
            _CORRECTION_ROBUSTNESS.index(correction) + 1:
        ]
        if tougher:
            options = " or ".join(repr(name) for name in tougher)
            remedies.append(f"linear_correction_type={options}")
    return remedies


def _failed_run_message(
    status_codes: NDArray,
    diagnostics: Dict[str, Any],
) -> str:
    """Describe masked failed runs, the solver settings, and remedies."""
    failures = decode_status_codes(status_codes)
    counts = {}
    for flags in failures.values():
        for flag in flags:
            counts[flag] = counts.get(flag, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: -item[1])
    flag_text = ", ".join(f"{name} ({count})" for name, count in ranked)
    failed = f"{len(failures)} of {len(status_codes)} runs failed"
    lines = [f"{failed} and were set to NaN."]
    if flag_text:
        lines.append(f"Result codes: {flag_text}.")
    if diagnostics:
        settings = ", ".join(
            f"{key}={value!r}" for key, value in diagnostics.items()
        )
        lines.append(f"Solver settings: {settings}.")
    remedies = _failure_remedies(diagnostics)
    if remedies:
        lines.append(f"Try: {'; '.join(remedies)}.")
    return " ".join(lines)


def _release_spill_arrays(memory_manager, arrays) -> None:
    """Release each spill mapping once."""
    cleanups = set()
    for array in arrays:
        owner = array
        while isinstance(owner, ndarray):
            cleanup = getattr(owner, "_cubie_spill_cleanup", None)
            if cleanup is not None and id(cleanup) not in cleanups:
                cleanups.add(id(cleanup))
                memory_manager.release_host_array(owner)
            owner = getattr(owner, "base", None)


@define
class SolveSpec:
    """Describe the configuration of a solver run.

    Attributes
    ----------
    dt
        First step, or ``None`` when each run estimates it.
    dt_min
        Minimum time step size.
    dt_max
        Maximum time step size.
    save_every
        Interval at which state values are stored.
    summarise_every
        Interval for computing summary outputs.
    sample_summaries_every
        Interval for sampling summary metric updates.
    atol
        Absolute error tolerance when configured.
    rtol
        Relative error tolerance when configured.
    duration
        Total integration time.
    warmup
        Initial warm-up period prior to recording outputs.
    t0
        Initial integration time supplied to the solver.
    algorithm
        Name of the integration algorithm.
    saved_states
        Labels of states saved verbatim or ``None`` when disabled.
    saved_observables
        Labels of observables saved verbatim or ``None`` when disabled.
    summarised_states
        Labels of states with summaries computed or ``None`` when disabled.
    summarised_observables
        Labels of observables with summaries computed or ``None`` when
        disabled.
    output_types
        Types of output arrays generated during the run or ``None``.
    precision
        Floating-point precision factory used for host conversions.
    """

    dt: Optional[float] = field(validator=opt_gttype_validator(float, 0.0))
    dt_min: float = field(validator=gttype_validator(float, 0.0))
    dt_max: float = field(validator=gttype_validator(float, 0.0))
    save_every: Optional[float] = field(
        validator=opt_gttype_validator(float, 0.0)
    )
    summarise_every: Optional[float] = field(
        validator=opt_getype_validator(float, 0.0)
    )
    sample_summaries_every: Optional[float] = field(
        validator=opt_getype_validator(float, 0.0)
    )
    # ndarray first: a failing float validator reprs the whole array.
    atol: Optional[float] = field(
        validator=attrsval_or(
            attrsval_instance_of(ndarray), opt_gttype_validator(float, 0.0)
        ),
    )
    rtol: Optional[float] = field(
        validator=attrsval_or(
            attrsval_instance_of(ndarray), opt_gttype_validator(float, 0.0)
        ),
    )
    duration: float = field(validator=gttype_validator(float, 0.0))
    warmup: float = field(validator=getype_validator(float, 0.0))
    t0: float = field(validator=getype_validator(float, float("-inf")))
    algorithm: str = field(validator=attrsval_instance_of(str))
    saved_states: Optional[List[str]] = field()
    saved_observables: Optional[List[str]] = field()
    summarised_states: Optional[List[str]] = field()
    summarised_observables: Optional[List[str]] = field()
    output_types: Optional[List[str]] = field()
    precision: PrecisionDType = field()


@define
class SolveResult:
    """Hold the outputs of one solve.

    Expose the saved :attr:`state`, :attr:`time`, :attr:`observables`,
    :attr:`state_summaries`, :attr:`observable_summaries`,
    :attr:`status_codes`, and :attr:`iteration_counters` arrays. Build
    combined arrays (:attr:`time_domain_array`,
    :attr:`summaries_array`) and in-RAM copies (:attr:`as_numpy`,
    :attr:`as_numpy_per_summary`, :attr:`as_pandas`) on first access.
    When outputs are backed by disk files because they exceed RAM,
    delete those files on :meth:`close` or when exiting a ``with``
    block.

    Parameters
    ----------
    state
        Saved state trajectories for the solve.
    observables
        Saved observable trajectories for the solve.
    state_summaries
        State summary array for the solve.
    observable_summaries
        Observable summary array for the solve.
    status_codes
        Per-run status codes, shape ``(n_runs,)``, dtype int32.
    iteration_counters
        Per-save iteration counters when requested.
    time_domain_legend
        Mapping from column index in :attr:`time_domain_array` to its
        label, including ``"time"`` when time saving is enabled.
    summaries_legend
        Mapping from summary indices to labels.
    summarised_variable_legend
        Mapping from summarised variable indices to labels with units.
    parameter_legend
        Mapping from parameter array indices to labels: each swept
        parameter's name, with its unit in brackets unless it is
        dimensionless.
    fixed_parameter_values
        Values for each fixed parameter used in the solve.
    solve_settings
        Solver run configuration snapshot.
    stream
        CUDA stream for the solve, used to order follow-up GPU work
        after the solve.
    singlevar_summary_legend
        Mapping from summary offsets to legend labels.
    active_outputs
        :class:`ActiveOutputs` flags indicating which outputs are
        enabled for the solve.
    stride_order
        Order of axes in the host arrays.
    save_time
        Whether time samples were saved for the solve.
    memory_manager
        Manager used to release disk-backed buffers.
    """

    _state: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    _observables: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    _state_summaries: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    _observable_summaries: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    status_codes: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    _iteration_counters: Optional[NDArray] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(ndarray)),
        eq=attrs_cmp_using(eq=np_array_equal),
    )
    time_domain_legend: Optional[dict[int, str]] = field(
        default=attrsFactory(dict),
        validator=attrsval_optional(attrsval_instance_of(dict)),
    )
    summaries_legend: Optional[dict[int, str]] = field(
        default=attrsFactory(dict),
        validator=attrsval_optional(attrsval_instance_of(dict)),
    )
    summarised_variable_legend: dict[int, str] = field(
        default=attrsFactory(dict),
        validator=attrsval_instance_of(dict),
    )
    parameter_legend: dict[int, str] = field(
        default=attrsFactory(dict),
        validator=attrsval_instance_of(dict),
    )
    fixed_parameter_values: dict[str, float] = field(
        default=attrsFactory(dict),
        validator=attrsval_instance_of(dict),
    )
    solve_settings: Optional[SolveSpec] = field(
        default=None,
        validator=attrsval_optional(attrsval_instance_of(SolveSpec)),
    )
    # A Stream, or 0 for the legacy default stream.
    stream: Optional[Union[Stream, int]] = field(default=None, eq=False)
    _singlevar_summary_legend: Optional[dict[int, str]] = field(
        default=attrsFactory(dict),
        validator=attrsval_optional(attrsval_instance_of(dict)),
    )
    _active_outputs: Optional[ActiveOutputs] = field(
        default=attrsFactory(ActiveOutputs)
    )
    _stride_order: Union[tuple[str, ...], list[str]] = field(
        default=("time", "variable", "run")
    )
    _save_time: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    _memory_manager: Optional[Any] = field(
        default=None, repr=False, eq=False
    )
    _closed: bool = field(default=False, init=False, repr=False, eq=False)
    _time_domain_cache: Optional[NDArray] = field(
        default=None, init=False, repr=False, eq=False
    )
    _summaries_cache: Optional[NDArray] = field(
        default=None, init=False, repr=False, eq=False
    )

    @classmethod
    def from_solver(
        cls,
        solver: "Solver",
        nan_error_trajectories: bool = True,
    ) -> "SolveResult":
        """Create a :class:`SolveResult` from the solver's last solve.

        Parameters
        ----------
        solver
            Object providing access to output arrays and metadata.
        nan_error_trajectories
            When ``True`` (default), overwrite trajectories with
            nonzero status codes with NaN in place and warn with the
            failure summary. When ``False``, return all trajectories
            unchanged.

        Returns
        -------
        SolveResult
            Result holding the solve's output arrays.
        """
        outputs = solver.kernel.output_arrays
        # Buffers loaned to an already-collected result come back to
        # their slots here, so a second from_solver call after the
        # first result died hands over the same solve's data.
        outputs.reclaim_or_release_loan()
        result = cls(
            state=outputs.state,
            observables=outputs.observables,
            state_summaries=outputs.state_summaries,
            observable_summaries=outputs.observable_summaries,
            status_codes=outputs.status_codes,
            iteration_counters=outputs.iteration_counters,
            time_domain_legend=cls.time_domain_legend_from_solver(solver),
            summaries_legend=cls.summary_legend_from_solver(solver),
            summarised_variable_legend=dict(
                solver.kernel.summarised_variable_legend
            ),
            parameter_legend=solver.parameter_legend,
            fixed_parameter_values=solver.fixed_parameter_values,
            solve_settings=solver.solve_info,
            stream=solver.kernel.stream,
            singlevar_summary_legend=solver.summary_legend_per_variable,
            active_outputs=solver.active_outputs,
            stride_order=outputs.host.state.stride_order,
            save_time=bool(solver.save_time),
            memory_manager=solver.kernel.memory_manager,
        )
        outputs.loan_host_arrays(result)
        if nan_error_trajectories:
            result.mask_error_runs(solver.kernel.single_integrator)
        return result

    def mask_error_runs(self, integrator: "SingleIntegratorRun") -> None:
        """Overwrite the runs with nonzero status codes with NaN and warn.

        Call this method after you synchronize the solve's stream.

        Parameters
        ----------
        integrator
            The ``SingleIntegratorRun`` that ran the solve. This method
            reports its solver diagnostics in the warning.
        """
        error_runs = self._error_run_indices()
        if error_runs.size > 0:
            self._mask_error_runs(error_runs)
            warn(
                _failed_run_message(
                    self.status_codes, integrator.solver_diagnostics
                )
            )

    def _error_run_indices(self) -> NDArray:
        """Return the indices of runs with nonzero status codes."""
        codes = self.status_codes
        if codes is None or codes.size == 0:
            return np_array([], dtype=int)
        return np_flatnonzero(codes)

    def _mask_error_runs(self, error_runs: NDArray) -> None:
        """NaN the given runs, keeping the state buffer's time column."""
        run_index = self._stride_order.index("run")
        targets = []
        if self._active_outputs.state:
            targets.append(self._state_less_time)
        if self._active_outputs.observables:
            targets.append(self._observables)
        if self._active_outputs.state_summaries:
            targets.append(self._state_summaries)
        if self._active_outputs.observable_summaries:
            targets.append(self._observable_summaries)
        for array in targets:
            if array is None or array.size == 0:
                continue
            if run_index == 0:
                array[error_runs, :, :] = np_nan
            elif run_index == 1:
                array[:, error_runs, :] = np_nan
            else:
                array[:, :, error_runs] = np_nan

    @property
    def _state_less_time(self) -> Optional[NDArray]:
        """State buffer view without the trailing time column."""
        if self._state is None:
            return None
        if not self._save_time:
            return self._state
        var_index = self._stride_order.index("variable")
        state_slice = slice_variable_dimension(
            slice(None, -1), var_index, self._state.ndim
        )
        return self._state[state_slice]

    @property
    def state(self) -> Optional[NDArray]:
        """Return the saved state trajectories, or ``None``.

        Returns
        -------
        NDArray or None
            Saved state trajectories, or ``None`` when ``"state"`` is
            not in ``output_types``.
        """
        if self._active_outputs.state:
            return self._state_less_time
        return None

    @property
    def observables(self) -> Optional[NDArray]:
        """Return saved observable trajectories, or ``None``."""
        if self._active_outputs.observables:
            return self._observables
        return None

    @property
    def state_summaries(self) -> Optional[NDArray]:
        """Return state summaries, or ``None`` when not summarised."""
        if self._active_outputs.state_summaries:
            return self._state_summaries
        return None

    @property
    def observable_summaries(self) -> Optional[NDArray]:
        """Return observable summaries, or ``None``."""
        if self._active_outputs.observable_summaries:
            return self._observable_summaries
        return None

    @property
    def iteration_counters(self) -> Optional[NDArray]:
        """Return iteration counters, or ``None`` when not requested."""
        if self._active_outputs.iteration_counters:
            return self._iteration_counters
        return None

    @property
    def time(self) -> Optional[NDArray]:
        """Return the saved time points, or ``None``.

        Returns
        -------
        NDArray or None
            2-D array indexed by time and run in the default axis
            order, or ``None`` when ``"time"`` is not in
            ``output_types``.
        """
        if not self._save_time or self._state is None:
            return None
        var_index = self._stride_order.index("variable")
        time_slice = slice_variable_dimension(
            slice(-1, None, None), var_index, self._state.ndim
        )
        return np_squeeze(self._state[time_slice], axis=var_index)

    @property
    def time_domain_array(self) -> NDArray:
        """Return saved states, times, and observables in one array.

        Place saved states first along the variable axis, then saved
        times when ``"time"`` is in ``output_types``, and then saved
        observables. See :attr:`time_domain_legend` for the label of
        each column index.

        Returns
        -------
        NDArray
            Combined time-domain output array, or an empty array when
            no time-domain outputs are saved.
        """
        if self._time_domain_cache is None:
            self._time_domain_cache = self._combine_active(
                (
                    self._state
                    if self._active_outputs.state or self._save_time
                    else None
                ),
                (
                    self._observables
                    if self._active_outputs.observables
                    else None
                ),
            )
        return self._time_domain_cache

    @property
    def summaries_array(self) -> NDArray:
        """Return saved state and observable summaries in one array."""
        if self._summaries_cache is None:
            self._summaries_cache = self._combine_active(
                (
                    self._state_summaries
                    if self._active_outputs.state_summaries
                    else None
                ),
                (
                    self._observable_summaries
                    if self._active_outputs.observable_summaries
                    else None
                ),
            )
        return self._summaries_cache

    @staticmethod
    def _combine_active(
        first: Optional[NDArray], second: Optional[NDArray]
    ) -> NDArray:
        """Combine up to two active buffers along the variable axis."""
        active = [
            array
            for array in (first, second)
            if array is not None and array.size > 0
        ]
        if not active:
            return np_array([])
        if len(active) == 1:
            return active[0]
        return np_concatenate(active, axis=1)

    def close(self) -> None:
        """Delete disk files backing this result and drop its arrays."""
        if self._closed:
            return
        arrays = (
            self._state,
            self._observables,
            self._state_summaries,
            self._observable_summaries,
            self.status_codes,
            self._iteration_counters,
            self._time_domain_cache,
            self._summaries_cache,
        )
        if self._memory_manager is not None:
            _release_spill_arrays(self._memory_manager, arrays)
        self._state = None
        self._observables = None
        self._state_summaries = None
        self._observable_summaries = None
        self.status_codes = None
        self._iteration_counters = None
        self._time_domain_cache = None
        self._summaries_cache = None
        self._closed = True

    def __enter__(self) -> "SolveResult":
        """Return this result."""
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Delete disk files backing this result on context exit."""
        self.close()

    @property
    def as_pandas(self) -> dict[str, Any]:
        """Convert the results to pandas DataFrames.

        Returns
        -------
        dict
            ``time_domain`` and ``summaries`` DataFrames (empty when
            that output is inactive), and a ``fixed_parameter_values``
            Series of the values for each fixed parameter used in the
            solve.

        Raises
        ------
        ImportError
            Raised when pandas is not available.

        Notes
        -----
        Pandas is an optional dependency that is imported lazily.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "Pandas is required to convert SolveResult to DataFrames. "
                "Pandas is an optional dependency- it's only used here "
                "to make analysis of data easier. Install Pandas to "
                "use this feature."
            )

        run_index = self._stride_order.index("run")
        ndim = len(self._stride_order)

        def per_run_frame(array, headings):
            # _combine_active returns an empty array for inactive outputs
            if array.size == 0:
                return pd.DataFrame()
            frames = []
            for run in range(array.shape[run_index]):
                run_slice = slice_variable_dimension(
                    slice(run, run + 1, None), run_index, ndim
                )
                singlerun_array = np_array(
                    np_squeeze(array[run_slice], axis=run_index),
                    copy=True,
                    subok=False,
                )
                df = pd.DataFrame(singlerun_array, columns=headings)
                # Put the run number in the first column level
                df.columns = pd.MultiIndex.from_product(
                    [[f"run_{run}"], df.columns]
                )
                frames.append(df)
            return pd.concat(frames, axis=1)

        time_domain_df = per_run_frame(
            self.time_domain_array, list(self.time_domain_legend.values())
        )
        summaries_df = per_run_frame(
            self.summaries_array, list(self.summaries_legend.values())
        )

        # Set the index after concat because pandas raises when it
        # aligns frames on duplicated float32 times. Every run saves at
        # the same times, so cubie indexes the frame with the first
        # run's times.
        if self.time is not None and not time_domain_df.empty:
            time_domain_df.index = np_array(
                self.time[:, 0], copy=True, subok=False
            )

        return {
            "time_domain": time_domain_df,
            "summaries": summaries_df,
            "fixed_parameter_values": pd.Series(
                self.fixed_parameter_values, dtype=float
            ),
        }

    @property
    def as_numpy(self) -> dict[str, Any]:
        """
        Return the results as in-RAM copies of NumPy arrays.

        Returns
        -------
        dict[str, Any]
            Dictionary containing copies of ``time``,
            ``time_domain_array``, ``summaries_array``,
            ``time_domain_legend``, ``summaries_legend``,
            ``parameter_legend``, ``fixed_parameter_values``, and
            ``iteration_counters``.
        """
        counters = self.iteration_counters
        return {
            "time": (
                np_array(self.time, copy=True, subok=False)
                if self.time is not None
                else None
            ),
            "time_domain_array": np_array(
                self.time_domain_array, copy=True, subok=False
            ),
            "summaries_array": np_array(
                self.summaries_array, copy=True, subok=False
            ),
            "time_domain_legend": self.time_domain_legend.copy(),
            "summaries_legend": self.summaries_legend.copy(),
            "parameter_legend": self.parameter_legend.copy(),
            "fixed_parameter_values": self.fixed_parameter_values.copy(),
            "iteration_counters": (
                np_array(counters, copy=True, subok=False)
                if counters is not None
                else None
            ),
        }

    @property
    def as_numpy_per_summary(self) -> dict[str, Any]:
        """
        Return the results as separate NumPy arrays per summary type.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``time``, ``time_domain_array``,
            ``time_domain_legend``, ``iteration_counters``, individual
            summary arrays, and ``summary_legend`` (mapping each
            summarised variable index to its label with units when
            summaries are active).
        """
        counters = self.iteration_counters
        arrays = {
            "time": (
                np_array(self.time, copy=True, subok=False)
                if self.time is not None
                else None
            ),
            "time_domain_array": np_array(
                self.time_domain_array, copy=True, subok=False
            ),
            "time_domain_legend": self.time_domain_legend.copy(),
            "iteration_counters": (
                np_array(counters, copy=True, subok=False)
                if counters is not None
                else None
            ),
        }
        arrays.update(**self.per_summary_arrays)

        return arrays

    @property
    def per_summary_arrays(self) -> dict[str, Any]:
        """Split summaries_array into separate arrays by summary metric.

        Returns
        -------
        dict[str, Any]
            Mapping from each summary metric name to its NumPy array,
            plus ``"summary_legend"`` mapping each variable index to its
            summarised variable label with units.
        """
        if (
            self._active_outputs.state_summaries is False
            and self._active_outputs.observable_summaries is False
        ):
            return {}

        variable_index = self._stride_order.index("variable")

        # Split summaries_array by type
        variable_legend = self.summarised_variable_legend
        singlevar_legend = self._singlevar_summary_legend
        indices_per_var = np_amax([k for k in singlevar_legend.keys()]) + 1
        per_summary_arrays = {}

        for offset, label in singlevar_legend.items():
            summ_slice = slice(offset, None, indices_per_var)
            summ_slice = slice_variable_dimension(
                summ_slice, variable_index, len(self._stride_order)
            )
            per_summary_arrays[label] = np_array(
                self.summaries_array[summ_slice], copy=True, subok=False
            )
        per_summary_arrays["summary_legend"] = variable_legend

        return per_summary_arrays

    @property
    def active_outputs(self) -> ActiveOutputs:
        """Return the active output flags."""
        return self._active_outputs

    @property
    def status_messages(self) -> dict[int, List[str]]:
        """Decode nonzero run status codes into named result flags.

        Returns
        -------
        dict[int, list[str]]
            Mapping from run index to the list of
            :class:`~cubie.result_codes.CUBIE_RESULT_CODES` member names set
            in that run's status word. Runs that completed successfully
            (status ``0``) are omitted, so an empty mapping means every run
            succeeded.
        """
        return decode_status_codes(self.status_codes)

    @staticmethod
    def cleave_time(
        state: ArrayTypes,
        time_saved: bool = False,
        stride_order: Optional[Tuple[str, ...]] = None,
    ) -> tuple[Optional[NDArray], NDArray]:
        """Remove time from the state array when present.

        Parameters
        ----------
        state
            State array potentially containing a time column.
        time_saved
            Flag indicating if time is saved in the state array.
        stride_order
            Optional order of dimensions in the array. Defaults to
            ``["time", "variable", "run"]`` when ``None``.

        Returns
        -------
        tuple[Optional[NDArray], NDArray]
            Pair containing the time array (or ``None``) and the state array
            with time removed.
        """
        if stride_order is None:
            stride_order = ["time", "variable", "run"]
        if time_saved:
            var_index = stride_order.index("variable")
            ndim = len(state.shape)

            time_slice = slice_variable_dimension(
                slice(-1, None, None), var_index, ndim
            )
            state_slice = slice_variable_dimension(
                slice(None, -1), var_index, ndim
            )

            time = np_squeeze(state[time_slice], axis=var_index)
            state_less_time = state[state_slice]
            return time, state_less_time
        else:
            return None, state

    @staticmethod
    def summary_legend_from_solver(solver: "Solver") -> dict[int, str]:
        """Return a copy of the kernel build's summaries legend."""
        return dict(solver.kernel.summaries_legend)

    @staticmethod
    def time_domain_legend_from_solver(solver: "Solver") -> dict[int, str]:
        """Return a copy of the kernel build's time-domain legend."""
        return dict(solver.kernel.time_domain_legend)


@define(eq=False)
class DeviceSolveResult:
    """Hold device-array views of one solve's outputs.

    Returned by :meth:`~cubie.batchsolving.solver.Solver.solve` when
    ``on_device=True``, without copying outputs to the host. Expose
    device views of :attr:`state`, :attr:`time`, :attr:`observables`,
    :attr:`state_summaries`, :attr:`observable_summaries`,
    :attr:`iteration_counters`, and :attr:`status_codes`, together with
    the CUDA :attr:`stream` used for the solve.

    Attributes
    ----------
    status_codes
        Device array of per-run integration status codes.
    stream
        CUDA stream used for the solve.
    parameter_legend
        Mapping from parameter array indices to labels: each swept
        parameter's name, with its unit in brackets unless it is
        dimensionless.
    fixed_parameter_values
        Values for each fixed parameter used in the solve.

    Notes
    -----
    :meth:`~cubie.batchsolving.solver.Solver.solve` returns without
    waiting for the GPU to finish. Queue follow-up GPU work on
    :attr:`stream` immediately, or call ``result.stream.synchronize()``
    before copying any array to the host. Cubie reuses the solver's
    device memory on the next ``solve()`` call on the same solver, so
    copy any device array you want to keep across solves.
    """

    _state: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    _observables: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    _state_summaries: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    _observable_summaries: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    _iteration_counters: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    status_codes: Optional[DeviceNDArrayBase] = field(
        default=None,
        validator=attrsval_optional(
            attrsval_instance_of(DeviceNDArrayBase)
        ),
    )
    # See SolveResult.stream for why this field is unvalidated.
    stream: Optional[Union[Stream, int]] = field(default=None)
    _active_outputs: Optional[ActiveOutputs] = field(
        default=attrsFactory(ActiveOutputs)
    )
    _stride_order: Union[tuple[str, ...], list[str]] = field(
        default=("time", "variable", "run")
    )
    _save_time: bool = field(
        default=False, validator=attrsval_instance_of(bool)
    )
    parameter_legend: dict[int, str] = field(
        default=attrsFactory(dict),
        validator=attrsval_instance_of(dict),
    )
    fixed_parameter_values: dict[str, float] = field(
        default=attrsFactory(dict),
        validator=attrsval_instance_of(dict),
    )

    @classmethod
    def from_solver(cls, solver: "Solver") -> "DeviceSolveResult":
        """Create a :class:`DeviceSolveResult` from the solver's buffers.

        Parameters
        ----------
        solver
            Solver whose kernel ran the solve.

        Returns
        -------
        DeviceSolveResult
            Handles to the solver's device output buffers and the
            stream the solve ran on.
        """
        kernel = solver.kernel
        return cls(
            state=kernel.device_state,
            observables=kernel.device_observables,
            state_summaries=kernel.device_state_summaries,
            observable_summaries=kernel.device_observable_summaries,
            iteration_counters=kernel.device_iteration_counters,
            status_codes=kernel.device_status_codes,
            stream=kernel.stream,
            active_outputs=solver.active_outputs,
            stride_order=kernel.output_arrays.host.state.stride_order,
            save_time=bool(solver.save_time),
            parameter_legend=solver.parameter_legend,
            fixed_parameter_values=solver.fixed_parameter_values,
        )

    @property
    def state(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of the saved states, or ``None``.

        Returns
        -------
        DeviceNDArrayBase or None
            Device view of the saved states, or ``None`` when
            ``"state"`` is not in ``output_types``.
        """
        if not self._active_outputs.state:
            return None
        if not self._save_time:
            return self._state
        var_index = self._stride_order.index("variable")
        state_slice = slice_variable_dimension(
            slice(None, -1), var_index, len(self._stride_order)
        )
        return self._state[state_slice]

    @property
    def time(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of the saved times, or ``None``.

        Returns
        -------
        DeviceNDArrayBase or None
            Device view of the saved time points without a variable
            axis (shape ``(time, run)`` in the default axis order), or
            ``None`` when ``"time"`` is not in ``output_types``.
        """
        if not self._save_time or self._state is None:
            return None
        var_index = self._stride_order.index("variable")
        time_index = [slice(None)] * len(self._stride_order)
        time_index[var_index] = self._state.shape[var_index] - 1
        return self._state[tuple(time_index)]

    @property
    def observables(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of saved observables, or ``None``."""
        if self._active_outputs.observables:
            return self._observables
        return None

    @property
    def state_summaries(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of state summaries, or ``None``."""
        if self._active_outputs.state_summaries:
            return self._state_summaries
        return None

    @property
    def observable_summaries(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of observable summaries, or ``None``."""
        if self._active_outputs.observable_summaries:
            return self._observable_summaries
        return None

    @property
    def iteration_counters(self) -> Optional[DeviceNDArrayBase]:
        """Return a device view of iteration counters, or ``None``."""
        if self._active_outputs.iteration_counters:
            return self._iteration_counters
        return None

    @property
    def active_outputs(self) -> ActiveOutputs:
        """Return the active output flags."""
        return self._active_outputs

    @property
    def stride_order(self) -> Union[tuple[str, ...], list[str]]:
        """Return the axis order of the device output arrays."""
        return self._stride_order

    @property
    def save_time(self) -> bool:
        """Return whether time samples were saved for this solve."""
        return self._save_time

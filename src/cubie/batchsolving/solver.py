"""High level batch-solver interface.

Solve batches of initial value problems on the GPU with :class:`Solver`
or the one-call wrapper :func:`solve_ivp`.

Published Classes
-----------------
:class:`Solver`
    User-facing class for configuring and executing batch ODE solves.

Module-Level Functions
----------------------
:func:`solve_ivp`
    Create a :class:`Solver` and run a single batch solve in one call.

Notes
-----
When GPU memory is insufficient for the full batch, cubie chunks arrays
automatically along the run axis.

See Also
--------
:class:`~cubie.batchsolving.solveresult.SolveResult`
    Result container returned by :meth:`Solver.solve`.
:class:`~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel`
    Kernel factory used internally by the solver.
:class:`~cubie.batchsolving.BatchInputHandler.BatchInputHandler`
    Grid builder used for dict-based inputs.
"""

from pathlib import Path
from functools import partial
from weakref import finalize
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from numpy import asarray, ndarray

from cubie.outputhandling.output_config import OutputCompileFlags
from cubie._utils import PrecisionDType
from cubie.CUDAFactory import DerivedValues
from cubie.result_codes import decode_status_codes
from cubie.batchsolving.BatchSolverConfig import ActiveOutputs
from cubie.batchsolving.BatchInputHandler import BatchInputHandler
from cubie.batchsolving.BatchSolverKernel import BatchSolverKernel
from cubie.batchsolving.calibration import (
    CalibrationResult,
    run_calibration,
)
from cubie.batchsolving.optimize import (
    OptimizeResult,
    run_optimization,
)
from cubie.batchsolving.resolve_defaults import check_duration, resolve
from cubie.batchsolving.solveresult import (
    DeviceSolveResult,
    SolveResult,
    SolveSpec,
)
from cubie.batchsolving.SystemInterface import SystemInterface
from cubie.integrators.algorithms.base_algorithm_step import ButcherTableau
from cubie.odesystems.baseODE import BaseODE
from cubie.odesystems.symbolic import create_ODE_system
from cubie.array_interpolator import ArrayInterpolator, DriverSamples
from cubie._utils import unpack_dict_values
from cubie.batchsolving.solver_settings import SolverSettings
from cubie.time_logger import default_timelogger

# Register module-level events
default_timelogger.register_event(
    "solve_ivp", "runtime", "Wall-clock time for solve_ivp()"
)


def _close_abandoned_kernel(kernel: BatchSolverKernel) -> None:
    """Best-effort close for a collected solver's kernel."""
    try:
        kernel.close()
    except Exception:  # pragma: no cover - context already gone
        pass


def _finalize_solver(kernel: BatchSolverKernel) -> None:
    """Record an abandoned solver's teardown for the GC finalizer.

    GC can fire inside any allocation — including while the memory
    registry is being iterated — so cubie closes the kernel at the
    memory manager's next entry point rather than here. See
    :meth:`MemoryManager.defer_teardown`.
    """
    kernel.memory_manager.defer_teardown(
        partial(_close_abandoned_kernel, kernel)
    )


default_timelogger.register_event(
    "solver_solve", "runtime", "Wall-clock time for Solver.solve()"
)


def _unknown_names_error(system: BaseODE, unknown: Set[str]) -> KeyError:
    """Return the error for keyword arguments that are not settings."""
    message = f"Unrecognized keyword arguments: {sorted(unknown)}."
    parameters = sorted(unknown & set(system.parameters.names))
    if parameters:
        message += (
            f" {parameters} are parameters. Pass their values in the "
            "parameters argument."
        )
    return KeyError(message)


def _system_from_equations(
    dxdt: Union[str, Callable, Iterable[str]],
    y0: Optional[Union[ndarray, Dict[str, object]]],
    parameters: Optional[Union[ndarray, Dict[str, object]]],
    drivers: Optional[DriverSamples],
    precision: Optional[PrecisionDType] = None,
) -> BaseODE:
    """Build a :class:`~cubie.odesystems.SymbolicODE` from equations.

    Parameters
    ----------
    dxdt
        Equations as a callable, an equation string, or an iterable of
        equation strings.
    y0
        Initial-value input. When you pass a dict, cubie takes state
        names and default initial values from it. When you pass an
        array or ``None``, cubie infers the states from the equations.
    parameters
        Parameter input. When you pass a dict, cubie takes parameter
        names and default values (the first value of each entry) from
        it. Cubie rejects arrays because they have no names to declare.
    drivers
        Sampled drivers from whose keys cubie declares the system's
        drivers.
    precision
        Optional precision override for the created system.

    Returns
    -------
    BaseODE
        System constructed from the supplied equations.

    Raises
    ------
    TypeError
        If ``parameters`` is a non-dict sequence (array, list, or
        tuple), because it has no names to declare parameters.
    """
    if parameters is not None and not isinstance(parameters, dict):
        raise TypeError(
            "When equations are supplied directly to solve_ivp, "
            "parameters must be a dict mapping names to values so the "
            "system's parameters can be declared."
        )
    states = None
    if isinstance(y0, dict):
        states = {
            name: float(asarray(values).flat[0])
            for name, values in y0.items()
        }
    parameter_defaults = None
    if isinstance(parameters, dict):
        parameter_defaults = {
            name: float(asarray(values).flat[0])
            for name, values in parameters.items()
        }
    create_kwargs = {}
    if precision is not None:
        create_kwargs["precision"] = precision
    return create_ODE_system(
        dxdt=dxdt,
        states=states,
        parameters=parameter_defaults,
        drivers=None if drivers is None else list(drivers.names),
        **create_kwargs,
    )


def solve_ivp(
    system: Union[BaseODE, str, Callable, Iterable[str]],
    y0: Optional[Union[ndarray, Dict[str, ndarray]]] = None,
    parameters: Optional[Union[ndarray, Dict[str, ndarray]]] = None,
    drivers: Optional[DriverSamples] = None,
    method: Union[str, ButcherTableau] = "tsit5",
    duration: float = 1.0,
    settling_time: float = 0.0,
    t0: float = 0.0,
    save_variables: Optional[List[str]] = None,
    summarise_variables: Optional[List[str]] = None,
    grid_type: str = "combinatorial",
    time_logging_level: Optional[str] = None,
    nan_error_trajectories: bool = True,
    fix_constant_parameters: bool = True,
    **kwargs: Any,
) -> SolveResult:
    """Solve a batch initial value problem.

    Parameters
    ----------
    system
        System model defining the differential equations. You can pass a
        prebuilt :class:`~cubie.odesystems.baseODE.BaseODE`, or raw
        equations as a Python callable, an equation string, or an
        iterable of equation strings. When you pass raw equations, cubie
        builds the system with
        :func:`~cubie.odesystems.symbolic.symbolicODE.create_ODE_system`,
        taking state and parameter names from ``y0`` and ``parameters``
        dicts (or inferring ``d``-prefixed derivatives from the
        equations when ``y0`` is omitted or an array). For repeated
        solves of the same system, build it once with
        ``create_ODE_system`` and reuse a :class:`Solver`.
    y0
        Initial state values for each run as arrays or dictionaries
        mapping labels to arrays. When ``None``, cubie starts every run
        from the system's default initial values.
    parameters
        Parameter values for each run, as a dict mapping parameter
        names to values or as an array. Cubie uses the default value
        of every parameter you leave out of a dict. An array may have
        one row per parameter in the system, or one row per swept
        parameter in alphabetical order by name (compiling every other
        parameter at its default). For a dict or a full-height array,
        cubie compiles any constant parameter directly into the GPU
        code (see ``fix_constant_parameters``). With ``None``, an empty
        dict, or an empty 1D array, cubie uses the default parameters
        for all runs.
    drivers
        The :class:`~cubie.array_interpolator.DriverSamples` to
        interpolate during integration.
    method
        Integration algorithm name or
        :class:`~cubie.integrators.algorithms.base_algorithm_step.ButcherTableau`
        instance. Default is ``"tsit5"``.
    duration
        Total integration time. Default is ``1.0``.
    settling_time
        Warm-up period prior to storing outputs. Default is ``0.0``.
    t0
        Initial integration time supplied to the solver. Default is
        ``0.0``.
    save_variables : list of str, optional
        Variable names (states or observables) to save in time-domain
        output. When ``None`` (default), cubie saves all states and
        observables. When ``[]``, cubie saves none. When you pass both
        ``save_variables`` and index parameters
        (``saved_state_indices``, ``saved_observable_indices``), cubie
        saves their union.
    summarise_variables : list of str, optional
        Variable names (states or observables) to include in summary
        calculations. When ``None`` (default), cubie summarises the
        saved variables. When ``[]``, cubie summarises none. When you
        pass both ``summarise_variables`` and index parameters, cubie
        summarises their union.
    grid_type
        Grid strategy for dict inputs. With ``"combinatorial"``
        (default), cubie solves every combination of values. With
        ``"verbatim"``, cubie pairs them run for run.
    time_logging_level : str or None, default=None
        Time logging verbosity level: ``"silent"``, ``"default"``,
        ``"verbose"``, ``"debug"``, ``None``, or ``"None"`` to disable
        timing.
    nan_error_trajectories : bool, default=True
        When ``True`` (default), cubie overwrites the output of runs
        with nonzero status codes with NaN. When ``False``, all
        trajectories are returned unchanged.
    fix_constant_parameters : bool, default=True
        When ``True`` (default), cubie compiles parameters that stay
        constant across a batch directly into the GPU code so the
        solve runs faster. When ``False``, cubie keeps them in the GPU
        parameter array instead, avoiding recompilation when a
        constant value changes frequently between batches.
    **kwargs
        Additional keyword arguments passed to :class:`Solver`. If you
        pass a system parameter as a keyword argument instead of in
        ``parameters``, cubie raises ``KeyError``.

    Returns
    -------
    SolveResult
        ``SolveResult`` holding the solve's output arrays. When you
        access ``as_numpy``, ``as_numpy_per_summary``, or ``as_pandas``,
        cubie builds copies in RAM on demand.
    """
    if not isinstance(system, BaseODE):
        system = _system_from_equations(
            system,
            y0,
            parameters,
            drivers,
            precision=kwargs.pop("precision", None),
        )

    if save_variables is not None:
        kwargs.setdefault("save_variables", save_variables)
    if summarise_variables is not None:
        kwargs.setdefault("summarise_variables", summarise_variables)

    # Solve-time options go to solve(); the rest configure the Solver.
    solve_option_keys = ("blocksize",)
    solve_options = {
        key: kwargs.pop(key) for key in solve_option_keys if key in kwargs
    }

    solver = Solver(
        system,
        algorithm=method,
        time_logging_level=time_logging_level,
        **kwargs,
    )

    # Start wall-clock timing
    default_timelogger.start_event("solve_ivp")

    try:
        results = solver.solve(
            y0,
            parameters,
            drivers=drivers,
            duration=duration,
            settling_time=settling_time,
            t0=t0,
            grid_type=grid_type,
            nan_error_trajectories=nan_error_trajectories,
            fix_constant_parameters=fix_constant_parameters,
            **solve_options,
        )
        default_timelogger.stop_event("solve_ivp")
        default_timelogger.print_summary()
    finally:
        solver.close()

    return results


class Solver(DerivedValues):
    """User-facing interface for solving batches of ODE systems.

    Parameters
    ----------
    system
        System model containing the ODEs to integrate.
    algorithm
        Integration algorithm name or
        :class:`~cubie.integrators.algorithms.base_algorithm_step.ButcherTableau`
        instance. Defaults to ``"tsit5"``.
    lineinfo
        Compile all kernels and device functions with source-line
        correlation data for profilers such as Nsight Compute. When
        ``None``, cubie reads the ``CUBIE_LINEINFO`` environment
        variable (default off). When you change it later via
        :meth:`update`, cubie rebuilds the solver.
    step_control_settings
        Explicit controller configuration overriding solver defaults.
    algorithm_settings
        Explicit algorithm configuration overriding solver defaults.
    system_settings
        Explicit system configuration. You can also pass any key as a
        keyword argument.
    output_settings
        Explicit output configuration overriding solver defaults.
        Individual selectors such as ``save_variables`` or index-based
        parameters may also be supplied as keyword arguments.
    memory_settings
        Memory configuration. You can also pass any key as a keyword
        argument. Host result arrays too large for RAM are backed by
        temporary files in the cache root. When another solver needs
        VRAM, cubie frees an idle solver's completed device buffers and
        reallocates them on its next solve.
    loop_settings
        Explicit loop configuration overriding solver defaults. Keys
        such as ``save_every`` and ``summarise_every`` may also be
        supplied as keyword arguments.
    time_logging_level : str or None, default=None
        Time logging verbosity level: ``"silent"``, ``"default"``,
        ``"verbose"``, ``"debug"``, ``None``, or ``"None"`` to disable
        timing.
    auto_performance : bool, default=True
        When ``True`` (default), cubie chooses buffer locations, loop
        unrolling and launch residency automatically for your system
        and GPU. Cubie never overrides explicit ``unroll_*``,
        ``*_location`` or ``blocksize`` arguments. Turning this off
        returns those settings to their declared defaults.
    **kwargs
        Any setting named in
        :class:`~cubie.batchsolving.solver_settings.SolverSettings`.

    Attributes
    ----------
    given
        Settings that you explicitly set, as a
        :class:`~cubie.batchsolving.solver_settings.SolverSettings`.
    effective
        Settings that cubie uses to solve, including ``given`` and the
        settings cubie resolved from it, as an
        :class:`~cubie.batchsolving.solver_settings.EffectiveSettings`.

    Notes
    -----
    When specifying variables:

    - ``None`` means "use all" (default behavior for both states and
      observables)
    - ``[]`` (empty list) means "explicitly no variables"
    - When both labels and indices are provided, their union is used
    """

    def __init__(
        self,
        system: BaseODE,
        algorithm: Optional[Union[str, ButcherTableau]] = None,
        lineinfo: Optional[bool] = None,
        step_control_settings: Optional[Dict[str, object]] = None,
        algorithm_settings: Optional[Dict[str, object]] = None,
        system_settings: Optional[Dict[str, object]] = None,
        output_settings: Optional[Dict[str, object]] = None,
        memory_settings: Optional[Dict[str, object]] = None,
        loop_settings: Optional[Dict[str, object]] = None,
        time_logging_level: Optional[str] = None,
        auto_performance: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        settings = {
            "step_control_settings": step_control_settings,
            "algorithm_settings": algorithm_settings,
            "system_settings": system_settings,
            "output_settings": output_settings,
            "memory_settings": memory_settings,
            "loop_settings": loop_settings,
            "algorithm": algorithm,
            "lineinfo": lineinfo,
            "auto_performance": auto_performance,
            "time_logging_level": time_logging_level,
            **kwargs,
        }
        settings = {
            key: value for key, value in settings.items() if value is not None
        }
        settings, _ = unpack_dict_values(settings)
        given, recognised, _ = SolverSettings().update(settings)
        unknown = set(settings) - recognised
        if unknown:
            raise _unknown_names_error(system, unknown)
        # Set global time logging level
        default_timelogger.set_verbosity(time_logging_level)
        self.given = given
        self.system_interface = SystemInterface(system)
        # Update the system first: the chain reads its precision.
        system.update(settings, silent=True)
        self.effective = resolve(self.given, system, self.system_interface)
        self.kernel = BatchSolverKernel(system, **self.effective.as_kwargs())
        self._finalizer = finalize(self, _finalize_solver, self.kernel)
        self.input_handler = BatchInputHandler(
            system, memory_manager=self.kernel.memory_manager
        )

    def close(self, shutdown_timeout: Optional[float] = None) -> None:
        """Release GPU resources after pending transfers finish.

        Parameters
        ----------
        shutdown_timeout
            Maximum seconds to wait. When ``None``, cubie waits until
            transfers finish.
        """
        kernel = getattr(self, "kernel", None)
        if kernel is not None:
            kernel.close(shutdown_timeout=shutdown_timeout)
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def settings_dict(
        self, for_new_process: bool = False
    ) -> Dict[str, Any]:
        """Return the given settings with the logger's current level.

        Parameters
        ----------
        for_new_process
            Leave out this process's memory manager.
        """
        settings = self.given.as_kwargs()
        settings["time_logging_level"] = default_timelogger.verbosity
        if for_new_process:
            settings.pop("memory_manager", None)
        return settings

    def is_given(self, name: str) -> bool:
        """Return whether the setting ``name`` was given."""
        return self.given.is_given(name)

    def optimisation_candidates(
        self, force: bool = False
    ) -> Tuple[Dict[str, Any], ...]:
        """Return optimisation candidates.

        When ``force`` is ``True``, cubie will overwrite settings you've
        set explicitly.
        """
        candidates = []
        for combo in self.kernel.single_integrator.optimisation_candidates:
            free = {
                key: value
                for key, value in combo.items()
                if force or not self.is_given(key)
            }
            if free not in candidates:
                candidates.append(free)
        return tuple(candidates)

    def copy(self) -> "Solver":
        """Return a copy: same given settings, current log level."""
        return type(self)(self.system.copy(), **self.settings_dict())

    def __enter__(self) -> "Solver":
        """Return self for context-manager use."""
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Release GPU resources on exit from a ``with`` block."""
        self.close()

    def convert_output_labels(
        self,
        output_settings: Dict[str, Any],
    ) -> None:
        """Convert variable labels to indices.

        Parameters
        ----------
        output_settings
            Output configuration kwargs. Entries used are
            ``save_variables``, ``summarise_variables``,
            ``saved_state_indices``, ``saved_observable_indices``,
            ``summarised_state_indices``, and
            ``summarised_observable_indices``.

        Raises
        ------
        ValueError
            If variable labels are not recognized by the system.
        """
        self.system_interface.merge_variable_labels_and_idxs(output_settings)

    @property
    def driver_interpolator(self) -> ArrayInterpolator:
        """Return the solver's driver interpolator."""
        return self.kernel.driver_interpolator

    def solve(
        self,
        initial_values: Union[
            None, ndarray, Dict[str, Union[float, ndarray]]
        ] = None,
        parameters: Union[
            None, ndarray, Dict[str, Union[float, ndarray]]
        ] = None,
        drivers: Optional[DriverSamples] = None,
        duration: float = 1.0,
        settling_time: float = 0.0,
        t0: float = 0.0,
        blocksize: Optional[int] = None,
        grid_type: str = "combinatorial",
        nan_error_trajectories: bool = True,
        on_device: bool = False,
        fix_constant_parameters: bool = True,
        **kwargs: Any,
    ) -> Union[SolveResult, DeviceSolveResult]:
        """Solve a batch initial value problem.

        Parameters
        ----------
        initial_values
            Initial state values for each integration run. You can pass
            a dictionary mapping state names to values for grid
            construction, or a pre-built array in ``(n_states, n_runs)``
            format for fast-path execution. Cubie uses device arrays
            (CuPy or Numba) in place without host-to-device transfer,
            and they must already match the system precision. When
            ``None``, cubie starts every run from the system's default
            initial values.
        parameters
            Parameter values for each run, as a dict mapping parameter
            names to values or as an array with one row per parameter
            or one row per swept parameter (in alphabetical order by
            name). Cubie uses the default of every parameter you leave
            out and compiles in each parameter given one value. See
            ``fix_constant_parameters``. When sweeping one parameter,
            you can pass its values as a 1D array.
        drivers
            :class:`~cubie.array_interpolator.DriverSamples`
            replacing the solver's configured samples.
        duration
            Total integration time. Default is ``1.0``.
        settling_time
            Warm-up period before recording outputs. Default ``0.0``.
        t0
            Initial integration time. Default ``0.0``.
        blocksize
            CUDA block size for this launch, or ``None`` to let cubie
            choose.
        grid_type
            Grid strategy for dict inputs. With ``"combinatorial"``
            (default), cubie solves every combination of values. With
            ``"verbatim"``, cubie pairs them run for run.
        nan_error_trajectories
            When ``True`` (default), cubie overwrites runs with nonzero
            status codes with NaN. When ``False``, cubie returns all
            trajectories unchanged. Cubie ignores this option when
            ``on_device=True``.
        on_device
            When ``True``, cubie skips the device-to-host copy of the
            output arrays and returns a
            :class:`~cubie.batchsolving.solveresult.DeviceSolveResult`
            holding the solver's device output buffers plus the CUDA
            stream the solve ran on. See Notes. Default ``False``.
        fix_constant_parameters
            When ``True`` (default), cubie compiles parameters that
            stay constant across a batch directly into the GPU code so
            the solve runs faster. When ``False``, cubie keeps them in
            the GPU parameter array instead.
        **kwargs
            Additional options forwarded to :meth:`update`. See
            :doc:`/user_guide/using_the_solver/configuration` for all
            options. If you pass a system parameter as a keyword
            argument, cubie raises ``KeyError``. Pass system parameters
            in ``parameters`` instead.

        Returns
        -------
        SolveResult or DeviceSolveResult
            ``SolveResult`` holding the solve's output arrays, or
            ``DeviceSolveResult`` when ``on_device`` is ``True``. When
            you access ``as_numpy``, ``as_numpy_per_summary``, or
            ``as_pandas``, cubie builds copies in RAM on demand. Cubie
            overwrites a result's arrays on the next ``solve()`` call
            on the same solver, so copy any array you want to keep
            across solves (for example with ``result.state.copy()`` or
            ``result.as_numpy``).

        Notes
        -----
        Cubie handles inputs according to their type:

        - For dictionary inputs, cubie builds a grid via
          :class:`~cubie.batchsolving.BatchInputHandler.BatchInputHandler`.
        - For pre-built NumPy arrays with matching shapes, cubie skips
          grid construction.
        - For device arrays, cubie uses them in place without grid
          construction or host-to-device transfer.
        - With :attr:`device_initial_values` and
          :attr:`device_parameters`, cubie re-runs the previous solve's
          inputs without uploading new data.

        When GPU memory is insufficient for the full batch, cubie
        splits arrays along the run axis automatically.

        When ``on_device=True``, cubie returns without synchronizing.
        You can read the buffer contents once you synchronize the
        returned stream, and cubie overwrites them on the next
        ``solve()`` call on this solver. If the batch requires chunking,
        cubie raises ``ValueError``.
        """
        if drivers is not None:
            kwargs["drivers"] = drivers
        if kwargs or self.kernel.system_config_stale:
            self.update(**kwargs)
        self._check_duration(duration)

        # Start wall-clock timing for solve
        default_timelogger.start_event("solver_solve")

        inits, params = self.input_handler(
            initial_values,
            parameters,
            kind=grid_type,
            fix_constant_parameters=fix_constant_parameters,
        )
        self.update()
        self.kernel.run(
            inits=inits,
            params=params,
            duration=duration,
            warmup=settling_time,
            t0=t0,
            blocksize=blocksize,
            transfer_outputs=not on_device,
        )

        if on_device:
            # Return device results without synchronizing; the caller
            # orders further work on the returned stream.
            default_timelogger.stop_event("solver_solve")
            default_timelogger.print_summary()
            return DeviceSolveResult.from_solver(self)

        return self._host_result(nan_error_trajectories)

    def _host_result(self, nan_error_trajectories: bool) -> SolveResult:
        """Wait for the launched host solve and return its result.

        Parameters
        ----------
        nan_error_trajectories
            Overwrite the runs with nonzero status codes with NaN.

        Returns
        -------
        SolveResult
            Result holding the solve's output arrays.
        """
        # Build the result while the kernel runs.
        result = SolveResult.from_solver(self, nan_error_trajectories=False)
        # Wait for the stream, and for the writeback of a chunked run.
        self.kernel.synchronize()
        self.kernel.wait_for_writeback()
        self.kernel.memory_manager.release_idle_memory()

        default_timelogger.stop_event("solver_solve")
        default_timelogger.print_summary()
        if nan_error_trajectories:
            result.mask_error_runs(self.kernel.single_integrator)
        return result

    def _check_duration(self, duration: float) -> None:
        """Raise ``ValueError`` if cubie would save nothing.

        Cubie raises ``ValueError`` if it would save nothing within
        ``duration``.

        Parameters
        ----------
        duration
            Integration time of the solve.
        """
        effective = self.effective
        precision = self.precision
        self._derived(
            "duration_check",
            (effective, duration, precision),
            lambda: check_duration(effective, duration, precision),
        )

    def compile(
        self,
        parameters: Union[
            None, ndarray, Dict[str, Union[float, ndarray]]
        ] = None,
        fix_constant_parameters: bool = True,
        optimize_candidates: bool = False,
        max_parallel: int = 4,
        **kwargs: Any,
    ) -> None:
        """Apply settings and compile the kernel for these parameters.

        Parameters
        ----------
        parameters
            Parameter values as in :meth:`solve`. Cubie compiles the
            kernel that a solve with the same parameters would use.
        fix_constant_parameters
            When ``True`` (default), cubie compiles constant parameters
            directly into the GPU code. When ``False``, cubie keeps
            them in the GPU parameter array instead.
        optimize_candidates
            When ``True``, cubie also compiles the candidate kernels
            for :meth:`optimize`.
        max_parallel
            Maximum compilations to run in parallel.
        **kwargs
            Options forwarded to :meth:`update`.
        """
        self.update(**kwargs)
        self.input_handler.set_swept_parameters(
            parameters, fix_constant_parameters
        )
        self.update()

        if optimize_candidates:
            run_optimization(
                self,
                None,
                None,
                compile_only=True,
                max_parallel=max_parallel,
            )

        self.kernel.compile()

    def prepare_grid_arrays(
        self,
        initial_values: Union[
            None, ndarray, Dict[str, Union[float, ndarray]]
        ] = None,
        parameters: Union[
            None, ndarray, Dict[str, Union[float, ndarray]]
        ] = None,
        grid_type: str = "combinatorial",
    ) -> Tuple[ndarray, ndarray]:
        """Build state and parameter arrays to pass to :meth:`solve`.

        Parameters
        ----------
        initial_values
            Initial state values as dictionaries mapping state names
            to value sequences, or arrays in (n_states, n_runs) format.
        parameters
            Parameter values for each run, as a dict mapping parameter
            names to values, or as an array. Every parameter you name
            gets a row, and a parameter given a single number gets a
            row with that number in every run. Every parameter you
            leave out uses its default value, so set a value as the
            default to compile it in.
        grid_type
            Grid strategy for dict inputs. With ``"combinatorial"``
            (default), cubie builds every combination of values. With
            ``"verbatim"``, cubie pairs them run for run.

        Returns
        -------
        Tuple[ndarray, ndarray]
            The (n_states, n_runs) initial values and the (n_given,
            n_runs) parameter values, one row per parameter given, in
            parameter name order.

        Examples
        --------
        >>> inits, params = solver.prepare_grid_arrays(
        ...     {"x": [1, 2, 3]},
        ...     {"p": [0.1, 0.2]},
        ...     grid_type="combinatorial",
        ... )
        >>> result = solver.solve(inits, params)  # Uses fast path
        """
        inits, params = self.input_handler(
            initial_values,
            parameters,
            kind=grid_type,
            fix_constant_parameters=False,
        )
        self.update()
        return inits, params

    def set_swept_parameters(self, names: Sequence[str]) -> None:
        """Set which parameters will change over the runs of a batch.

        You can call this before passing :meth:`solve` an array that
        holds only the varying parameters. When you pass a dict or a
        full-height array, cubie sets the swept parameters
        automatically. Names can be in any order, but the array you pass
        must have its rows in parameter-name order. Cubie compiles every
        other parameter in at its default.

        Parameters
        ----------
        names
            Names of the parameters that vary over the runs of a batch.

        Raises
        ------
        KeyError
            If a name is not a parameter of the system.
        ValueError
            If a name repeats.
        """
        self.system.set_swept_parameters(names)
        self.update()

    def calibrate(
        self,
        initial_values: Union[None, ndarray, Dict[str, Any]] = None,
        parameters: Union[None, ndarray, Dict[str, Any]] = None,
        drivers: Optional[DriverSamples] = None,
        duration: float = 1.0,
        settling_time: float = 0.0,
        t0: float = 0.0,
        grid_type: str = "combinatorial",
        apply: bool = True,
        verbose: bool = True,
        auto_size: bool = True,
        waves: int = 5,
        target_ms: float = 20.0,
        max_parallel: int = 4,
        fix_constant_parameters: bool = True,
    ) -> CalibrationResult:
        """Race solver configurations and pick the fastest.

        Cubie compares a range of integration algorithms and settings
        (preconditioners, solver types, smoothed error and prediction),
        returning a winner and a ranked list based on solve time and
        solver-failure count. On large systems, cubie can spend up to an
        hour calibrating, saving you manual trial and error. Cubie
        applies this solver's tolerances and output configuration to
        every candidate.

        Parameters
        ----------
        initial_values
            Representative initial state values for the batch, as
            accepted by :meth:`solve`. When ``None``, cubie starts every
            run from the system's default initial values.
        parameters
            Parameter values for each run, as in :meth:`solve`.
        drivers
            :class:`~cubie.array_interpolator.DriverSamples`
            replacing the solver's configured samples.
        duration
            Total integration time. Default is ``1.0``.
        settling_time
            Warm-up period before recording outputs. Default ``0.0``.
        t0
            Initial integration time. Default ``0.0``.
        grid_type
            Strategy for constructing the integration grid from
            inputs. Only used when dict inputs trigger grid
            construction.
        apply
            When ``True`` (default), cubie applies the winner's
            configuration to this solver. When ``False``, cubie returns
            the report without modifying the solver.
        verbose
            When ``True`` (default), cubie prints per-candidate
            progress lines.
        auto_size
            When ``True`` (default), cubie races a batch sized for
            ``target_ms`` solves at your duration. When ``False``, cubie
            races your batch.
        waves
            Waves of the most concurrent candidate the batch starts
            at. Default ``5``.
        target_ms
            Kernel milliseconds per timed solve the batch is sized
            for. Default ``20.0``.
        max_parallel
            Maximum compilations to run in parallel.
        fix_constant_parameters
            When ``True`` (default), cubie compiles in every dict entry
            and every row of a full-height parameter array that holds
            one value, as :meth:`solve` does, so the candidates race
            the kernel your solves use.

        Returns
        -------
        CalibrationResult
            Winner, ranking, and every candidate measurement. A
            candidate that fails to build or integrate is reported
            as dropped with its error message.

        Raises
        ------
        ValueError
            If a driven system has no driver samples, ``waves`` is under
            1, or ``target_ms`` is under 10 or not finite.
        """
        return run_calibration(
            self,
            initial_values,
            parameters,
            drivers=drivers,
            duration=duration,
            settling_time=settling_time,
            t0=t0,
            grid_type=grid_type,
            apply=apply,
            verbose=verbose,
            auto_size=auto_size,
            waves=waves,
            target_ms=target_ms,
            max_parallel=max_parallel,
            fix_constant_parameters=fix_constant_parameters,
        )

    def optimize(
        self,
        initial_values: Union[None, ndarray, Dict[str, Any]] = None,
        parameters: Union[None, ndarray, Dict[str, Any]] = None,
        drivers: Optional[DriverSamples] = None,
        duration: float = 1.0,
        settling_time: float = 0.0,
        t0: float = 0.0,
        grid_type: str = "combinatorial",
        apply: bool = True,
        verbose: bool = True,
        force: bool = False,
        auto_size: bool = True,
        waves: int = 5,
        target_ms: float = 20.0,
        max_parallel: int = 4,
        fix_constant_parameters: bool = True,
    ) -> OptimizeResult:
        """Time placement, unrolling and launch options for this solver.

        Cubie keeps any settings you set explicitly—and any settings an
        earlier :meth:`optimize` call applied—unless you pass
        ``force=True``.

        Parameters
        ----------
        initial_values
            Dict of state names to values, or an ``(n_states, n_runs)``
            array. When ``None``, cubie starts every run from the
            system's default initial values.
        parameters
            Parameter values for each run, as in :meth:`solve`.
        drivers
            :class:`~cubie.array_interpolator.DriverSamples`
            replacing the solver's configured samples.
        duration
            Integration time of your solves. Default ``1.0``.
        settling_time
            Warm-up period before outputs are recorded. Default ``0.0``.
        t0
            Initial integration time. Default ``0.0``.
        grid_type
            Grid strategy when dict inputs build a grid.
        apply
            When ``True`` (default), cubie applies the fastest settings
            to this solver.
        verbose
            When ``True`` (default), cubie prints per-launch progress
            lines.
        force
            When ``True``, cubie also varies the settings you gave or
            applied earlier.
        auto_size
            When ``True`` (default), cubie optimizes at an automatically
            selected batch size and duration to reduce runtime. When
            ``False``, cubie optimizes at your given batch size and
            duration.
        waves
            Waves of the launch with the most concurrent runs the
            ``auto_size`` batch starts at. Default ``5``.
        target_ms
            Kernel milliseconds per timed solve ``auto_size`` aims for.
            Default ``20.0``.
        max_parallel
            Maximum compilations to run in parallel.
        fix_constant_parameters
            When ``True`` (default), cubie compiles in every dict entry
            and every row of a full-height parameter array that holds
            one value, as :meth:`solve` does, so the candidates race
            the kernel your solves use.

        Returns
        -------
        OptimizeResult
            Every launch, the best one, and the applied settings.

        Raises
        ------
        ValueError
            ``waves`` under 1, or ``target_ms`` under 10 or not finite.
        """
        return run_optimization(
            self,
            initial_values,
            parameters,
            drivers=drivers,
            duration=duration,
            settling_time=settling_time,
            t0=t0,
            grid_type=grid_type,
            apply=apply,
            verbose=verbose,
            force=force,
            auto_size=auto_size,
            waves=waves,
            target_ms=target_ms,
            max_parallel=max_parallel,
            fix_constant_parameters=fix_constant_parameters,
        )

    def update(
        self,
        updates_dict: Optional[Dict[str, Any]] = None,
        silent: bool = False,
        **kwargs: Any,
    ) -> Set[str]:
        """Record given settings, resolve them, and update the kernel.

        When you pass ``None`` for a setting, cubie clears your
        override and restores its default.

        Parameters
        ----------
        updates_dict
            Mapping of setting names to new values, or to nested dicts
            for settings groups.
        silent
            When ``True``, cubie ignores unknown setting names instead
            of raising an error.
        **kwargs
            Further updates.

        Returns
        -------
        Set[str]
            The recognised names.

        Raises
        ------
        KeyError
            Unknown names when not ``silent``.
        """
        updates = {**(updates_dict or {}), **kwargs}
        if not updates and not self.kernel.system_config_stale:
            return set()
        updates, groups = unpack_dict_values(updates)
        given, recognised, changed = self.given.update(updates)
        unknown = set(updates) - recognised
        if unknown and not silent:
            raise _unknown_names_error(self.system, unknown)
        manager = updates.get("memory_manager")
        if manager is not None and manager is not self.kernel.memory_manager:
            raise ValueError(
                "A registered instance cannot change memory manager."
            )
        system = self.system
        rebuild = bool(changed)
        effective = self.effective
        # Resolve before committing; a rejected update changes nothing.
        if rebuild:
            effective = resolve(given, system, self.system_interface)
        if "time_logging_level" in updates:
            default_timelogger.set_verbosity(updates["time_logging_level"])
        self.given = given
        if (
            not changed
            and updates.keys() <= recognised
            and not self.kernel.system_config_stale
        ):
            return recognised | groups
        recognised |= system.update(
            {
                key: val
                for key, val in updates.items()
                if val is not None or key in recognised
            },
            silent=True,
        )
        recognised |= groups
        if not rebuild and self.kernel.system_config_stale:
            rebuild = True
            effective = resolve(given, system, self.system_interface)
        if not rebuild:
            return recognised

        self.effective = effective
        self.kernel.update(effective.as_kwargs(), silent=True)
        return recognised

    def update_memory_settings(
        self,
        updates_dict: Optional[Dict[str, Any]] = None,
        silent: bool = False,
        **kwargs: Any,
    ) -> Set[str]:
        """Update the memory settings.

        Parameters
        ----------
        updates_dict
            Mapping of memory setting names to new values. When you pass
            ``mem_proportion=None``, cubie chooses the memory limit
            automatically.
        silent
            When ``True``, cubie ignores unknown setting names instead
            of raising an error.
        **kwargs
            Further updates.

        Returns
        -------
        Set[str]
            The recognised names.

        Raises
        ------
        KeyError
            Unknown names when not ``silent``.
        """
        return self.update(updates_dict, silent=silent, **kwargs)

    def get_state_indices(
        self, state_labels: Optional[List[str]] = None
    ) -> ndarray:
        """Return indices for the specified state variables.

        Parameters
        ----------
        state_labels
            Labels of states to query. When ``None``, cubie returns
            indices for all states.

        Returns
        -------
        ndarray
            Integer indices corresponding to the requested states.
        """
        return self.system_interface.state_indices(state_labels)

    def get_observable_indices(
        self, observable_labels: Optional[List[str]] = None
    ) -> ndarray:
        """Return indices for the specified observables.

        Parameters
        ----------
        observable_labels
            Labels of observables to query. When ``None``, cubie
            returns indices for all observables.

        Returns
        -------
        ndarray
            Integer indices corresponding to the requested observables.
        """
        return self.system_interface.observable_indices(observable_labels)

    @property
    def precision(self) -> PrecisionDType:
        """Expose the kernel precision."""
        return self.kernel.precision

    @property
    def compile_flags(self) -> OutputCompileFlags:
        """Expose output compile flags from the kernel."""
        return self.kernel.compile_flags

    @property
    def active_outputs(self) -> ActiveOutputs:
        """Expose active outputs from the kernel."""
        return self.kernel.active_outputs

    @property
    def system_sizes(self):
        """Expose cached system size metadata."""
        return self.kernel.system_sizes

    @property
    def output_array_heights(self):
        """Expose output array heights from the kernel."""
        return self.kernel.output_array_heights

    @property
    def num_runs(self):
        """Expose the number of runs in the last solve."""
        return self.kernel.num_runs

    @property
    def output_length(self):
        """Expose the flattened output length."""
        return self.kernel.output_length

    @property
    def summaries_length(self):
        """Expose the flattened summary length."""
        return self.kernel.summaries_length

    @property
    def summary_legend_per_variable(self) -> dict[int, str]:
        """Expose summary legends keyed by variable index."""
        return self.kernel.summary_legend_per_variable

    @property
    def summary_unit_modifications(self) -> dict[int, str]:
        """Expose summary unit modifications keyed by variable index."""
        return self.kernel.summary_unit_modifications

    @property
    def saved_state_indices(self):
        """Expose saved state indices."""
        return self.kernel.saved_state_indices

    @property
    def saved_states(self):
        """List saved state labels."""
        return self.system_interface.state_labels(self.saved_state_indices)

    @property
    def saved_observable_indices(self):
        """Expose saved observable indices."""
        return self.kernel.saved_observable_indices

    @property
    def saved_observables(self):
        """List saved observable labels."""
        return self.system_interface.observable_labels(
            self.saved_observable_indices
        )

    @property
    def summarised_state_indices(self):
        """Expose summarised state indices."""
        return self.kernel.summarised_state_indices

    @property
    def summarised_states(self):
        """List summarised state labels."""
        return self.system_interface.state_labels(
            self.summarised_state_indices
        )

    @property
    def summarised_observable_indices(self):
        """Expose summarised observable indices."""
        return self.kernel.summarised_observable_indices

    @property
    def summarised_observables(self):
        """List summarised observable labels."""
        return self.system_interface.observable_labels(
            self.summarised_observable_indices
        )

    @property
    def state(self):
        """Expose latest state outputs."""
        return self.kernel.state

    @property
    def observables(self):
        """Expose latest observable outputs."""
        return self.kernel.observables

    @property
    def state_summaries(self):
        """Expose state summary outputs."""
        return self.kernel.state_summaries

    @property
    def observable_summaries(self):
        """Expose observable summary outputs."""
        return self.kernel.observable_summaries

    @property
    def iteration_counters(self):
        """Expose iteration counters at each save point."""
        return self.kernel.iteration_counters

    @property
    def status_codes(self):
        """Expose integration status codes."""
        return self.kernel.status_codes

    @property
    def device_state(self):
        """Expose the device buffer of state outputs."""
        return self.kernel.device_state

    @property
    def device_observables(self):
        """Expose the device buffer of observable outputs."""
        return self.kernel.device_observables

    @property
    def device_state_summaries(self):
        """Expose the device buffer of state summaries."""
        return self.kernel.device_state_summaries

    @property
    def device_observable_summaries(self):
        """Expose the device buffer of observable summaries."""
        return self.kernel.device_observable_summaries

    @property
    def device_status_codes(self):
        """Expose the device buffer of status codes."""
        return self.kernel.device_status_codes

    @property
    def device_iteration_counters(self):
        """Expose the device buffer of iteration counters."""
        return self.kernel.device_iteration_counters

    @property
    def status_messages(self):
        """Decode nonzero run status codes into named result flags.

        Returns
        -------
        dict[int, list[str]]
            Mapping from run index to the ``CUBIE_RESULT_CODES`` member
            names set in that run's status word. Cubie omits successful
            runs.
        """
        return decode_status_codes(self.status_codes)

    @property
    def parameters(self):
        """Expose parameter array used in the last run."""
        return self.kernel.parameters

    @property
    def parameter_legend(self) -> Dict[int, str]:
        """Label of each row of the parameters array."""
        return self.system_interface.parameter_legend

    @property
    def fixed_parameter_values(self) -> Dict[str, float]:
        """Values compiled into the kernel, keyed by parameter name."""
        return self.system.fixed_parameter_values

    @property
    def swept_parameters(self) -> Tuple[str, ...]:
        """Names of the swept parameters, sorted by name.

        Pass a parameters array with one row per name, in this order.
        """
        return self.system.swept_parameters

    @property
    def initial_values(self):
        """Expose initial values array used in the last run."""
        return self.kernel.initial_values

    @property
    def device_initial_values(self):
        """Return device initial values of the last run.

        Cubie raises ``ValueError`` when the last run was chunked.
        """
        return self.kernel.device_initial_values

    @property
    def device_parameters(self):
        """Return device parameters of the last run.

        Cubie raises ``ValueError`` when the last run was chunked.
        """
        return self.kernel.device_parameters

    @property
    def driver_coefficients(self):
        """Expose driver interpolation coefficients."""
        return self.kernel.driver_coefficients

    @property
    def save_time(self) -> bool:
        """Return whether time points are saved."""
        return self.kernel.save_time

    @property
    def save_counters(self) -> bool:
        """Return whether iteration counters are saved."""
        return self.kernel.save_counters

    @property
    def output_types(self) -> List[str]:
        """List active output types."""
        return self.kernel.output_types

    @property
    def input_variables(self) -> List[str]:
        """List all input variable labels."""
        return self.system_interface.all_input_labels

    @property
    def output_variables(self) -> List[str]:
        """List all output variable labels."""
        return self.system_interface.all_output_labels

    @property
    def chunks(self):
        """Return the number of chunks used in the last run."""
        return self.kernel.chunks

    @property
    def memory_manager(self):
        """Return the associated memory manager instance."""
        return self.kernel.memory_manager

    @property
    def stream_group(self):
        """Return the CUDA stream group assigned to this solver."""
        return self.kernel.stream_group

    @property
    def stream(self):
        """Return the CUDA stream used by this solver."""
        return self.kernel.stream

    @property
    def mem_proportion(self):
        """Return the proportion of global memory allocated."""
        return self.kernel.mem_proportion

    @property
    def system(self) -> "BaseODE":
        """Return the underlying ODE system instance."""
        return self.kernel.system

    # Pass-through properties for solve_info components
    @property
    def dt(self) -> Optional[float]:
        """Return the initial step size.

        Cubie returns ``None`` when it estimates the initial step size
        per run.
        """
        return self.kernel.dt

    @property
    def dt_min(self) -> Optional[float]:
        """Return the minimum step size for adaptive controllers."""
        return self.kernel.dt_min

    @property
    def dt_max(self) -> Optional[float]:
        """Return the maximum step size for adaptive controllers."""
        return self.kernel.dt_max

    @property
    def save_every(self) -> Optional[float]:
        """Return the interval between saved time-domain outputs."""
        return self.effective.save_every

    @property
    def summarise_every(self) -> Optional[float]:
        """Return the summary interval.

        Cubie returns ``None`` when it summarises once across the full
        run.
        """
        return self.effective.summarise_every

    @property
    def sample_summaries_every(self) -> Optional[float]:
        """Return the interval between summary metric samples."""
        return self.effective.sample_summaries_every

    @property
    def duration(self):
        """Return the requested integration duration."""
        return self.kernel.duration

    @property
    def warmup(self):
        """Return the warm-up period length."""
        return self.kernel.warmup

    @property
    def t0(self) -> float:
        """Return the starting integration time."""

        return self.kernel.t0

    @property
    def atol(self) -> Optional[float]:
        """Return the absolute tolerance for adaptive controllers."""
        return self.kernel.atol

    @property
    def rtol(self) -> Optional[float]:
        """Return the relative tolerance for adaptive controllers."""
        return self.kernel.rtol

    @property
    def algorithm(self):
        """Return the configured algorithm name."""
        return self.kernel.algorithm

    @property
    def cache_enabled(self) -> bool:
        """Whether file-based caching is enabled."""
        return self.kernel.compile_settings.cache.cache_enabled

    @property
    def cache_dir(self) -> Optional[Path]:
        """Custom cache directory, or None for default location."""
        return self.kernel.compile_settings.cache.cache_dir

    def set_cache_dir(self, path: Union[str, Path]) -> None:
        """Set a custom cache directory for compiled kernels.

        Parameters
        ----------
        path
            New cache directory path. Can be absolute or relative.

        Notes
        -----
        Cubie invalidates the current cache and rebuilds on next access.
        """
        self.update(cache_dir=Path(path))

    def set_verbosity(self, verbosity: Optional[str]) -> None:
        """Set the time logging verbosity level.

        Parameters
        ----------
        verbosity : str or None
            New verbosity level: ``"silent"``, ``"default"``,
            ``"verbose"``, ``"debug"``, ``None``, or ``"None"``.

        Notes
        -----
        Cubie updates the global time logger verbosity across the
        package.
        """
        self.update(time_logging_level=verbosity)

    @property
    def solve_info(self) -> SolveSpec:
        """SolveSpec for the current settings."""
        inputs = (self.effective, self.duration, self.warmup, self.t0)
        return self._derived("solve_info", inputs, self._solve_spec)

    def _solve_spec(self) -> SolveSpec:
        """Return a SolveSpec built from the current settings."""
        return SolveSpec(
            dt=self.dt,
            dt_min=self.dt_min,
            dt_max=self.dt_max,
            save_every=self.save_every,
            summarise_every=self.summarise_every,
            sample_summaries_every=self.sample_summaries_every,
            duration=self.duration,
            warmup=self.warmup,
            t0=self.t0,
            atol=self.atol,
            rtol=self.rtol,
            algorithm=self.algorithm,
            saved_states=self.saved_states,
            saved_observables=self.saved_observables,
            summarised_states=self.summarised_states,
            summarised_observables=self.summarised_observables,
            output_types=self.output_types,
            precision=self.precision,
        )

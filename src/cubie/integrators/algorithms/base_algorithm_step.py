"""Base classes and shared configuration for integration step factories.

Published Classes
-----------------
:class:`ButcherTableau`
    Container for Butcher tableau coefficients and typed array
    accessors.

:class:`AlgorithmDefaults`
    Default controller and solver settings for an integration algorithm.

:class:`BaseStepConfig`
    Abstract configuration shared by explicit and implicit steps.

:class:`StepCache`
    Cache container holding compiled step and optional nonlinear solver
    device functions together with step metadata.

:class:`BaseAlgorithmStep`
    Abstract :class:`~cubie.CUDAFactory.CUDAFactory` base for all
    integration step implementations.

Constants
---------
:data:`ALL_ALGORITHM_STEP_PARAMETERS`
    Set of keyword arguments accepted across all algorithm types.
:data:`LINEAR_SOLVER_VARIANT_PARAMETERS`
    Newton-variant settings tied to an algorithm's default linear
    solver.

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactory`
    Parent factory class.
:class:`~cubie.integrators.algorithms.ode_explicitstep.ODEExplicitStep`
    Explicit step intermediate base.
:class:`~cubie.integrators.algorithms.ode_implicitstep.ODEImplicitStep`
    Implicit step intermediate base.
"""

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional, Set, Any, Tuple, Sequence
import warnings

from attrs import (
    define,
    field,
    validators,
    frozen,
)
from numpy import (
    array as np_array,
    ascontiguousarray as np_ascontiguousarray,
    dtype as np_dtype,
    float16 as np_float16,
    float32 as np_float32,
    int32 as np_int32,
    ndarray as np_ndarray,
    sum as np_sum,
    tril as np_tril,
    zeros as np_zeros,
)

from cubie._utils import (
    device_function_field,
    getype_validator,
    is_device_validator,
    opt_getype_validator,
    optional_tuple_converter,
    precision_converter,
    PrecisionDType,
)
from cubie.backend.utils import (
    SHARED_SKEW_BYTES,
    device_hardware,
    shared_keeps_occupancy,
)
from cubie.buffer_registry import buffer_registry
from cubie.CUDAFactory import (
    CUDAFactory,
    CUDAFactoryConfig,
    CUDADispatcherCache,
)

ALL_ALGORITHM_STEP_PARAMETERS = {
    "algorithm",
    "precision",
    "n_states",
    "mass_flags",
    "attempt_dense_prediction",
    "dxdt_fn",
    "observables_fn",
    "drivers_fn",
    "get_solver_helper_fn",
    "driver_derivative_fn",
    "operator_beta",
    "operator_gamma",
    "preconditioner_order",
    "preconditioner_type",
    "krylov_atol",
    "krylov_rtol",
    "krylov_max_iters",
    "krylov_residual_reduction",
    "krylov_residual_floor",
    "error_atol",
    "error_rtol",
    "error_max_iters",
    "error_residual_reduction",
    "error_residual_floor",
    "linear_correction_type",
    "newton_atol",
    "newton_rtol",
    "newton_max_iters",
    "use_smoothed_error",
    "inexact_newton",
    "prefactored",
    "dae_initialisation",
    "n_drivers",
    # DIRK buffer location parameters
    "stage_increment_location",
    "stage_increment_history_location",
    "stage_base_location",
    "accumulator_location",
    # Dense stage predictor buffer location parameters
    "previous_step_size_location",
    "predictor_transform_location",
    "predictor_previous_values_location",
    # ERK buffer location parameters
    "stage_rhs_location",
    "stage_accumulator_location",
    # FIRK buffer location parameters
    "stage_driver_stack_location",
    "stage_state_location",
    # Rosenbrock buffer location parameters
    "stage_store_location",
    "cached_auxiliaries_location",
    # BackwardsEuler buffer location parameters
    "increment_cache_location",
    # CrankNicolson buffer location parameters
    "dxdt_location",
    # MR/SD solver buffer location parameters
    "preconditioned_vec_location",
    "temp_location",
    # BiCGSTAB solver buffer location parameters
    "r0_hat_location",
    "p_location",
    "v_location",
    "tmp_location",
    "s_hat_location",
    # LU solver buffer location parameters
    "lu_factor_location",
    "delta_location",
    "residual_location",
    # Newton-Krylov buffer location parameters
    "krylov_iters_local_location",
    "prev_theta_location",
    # Rosenbrock int32 buffer location parameters
    "base_state_placeholder_location",
    "krylov_iters_out_location",
}
"""Keyword arguments accepted by integration step constructors.

You can pass these parameters to any :class:`BaseAlgorithmStep`
subclass or to :func:`~cubie.integrators.algorithms.get_algorithm_step`.
Cubie uses this set to filter keyword arguments before forwarding them
to step factories.

.. list-table:: Parameter Summary
   :header-rows: 1

   * - Parameter
     - Accepted By
     - Description
   * - ``algorithm``
     - :func:`~cubie.integrators.algorithms.get_algorithm_step`
     - Algorithm name or :class:`ButcherTableau` instance.
   * - ``precision``
     - :class:`BaseStepConfig`
     - Floating-point dtype for CUDA computations.
   * - ``n_states``
     - :class:`BaseStepConfig`
     - Number of state variables.
   * - ``n_drivers``
     - :class:`BaseStepConfig`
     - Number of external driver signals.
   * - ``dxdt_fn``
     - :class:`BaseStepConfig`
     - Device function evaluating the ODE right-hand side.
   * - ``observables_fn``
     - :class:`BaseStepConfig`
     - Device function evaluating observables.
   * - ``drivers_fn``
     - :class:`BaseStepConfig`
     - Device function evaluating drivers at a given time.
   * - ``get_solver_helper_fn``
     - :class:`BaseStepConfig`
     - Callable returning device helpers for solver construction.
   * - ``driver_derivative_fn``
     - Rosenbrock algorithms
     - Device function evaluating driver time derivatives.
   * - ``operator_beta``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Stage-operator coefficient on the mass-matrix term.
   * - ``operator_gamma``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Stage-operator coefficient on the Jacobian term.
   * - ``mass_flags``
     - :class:`BaseStepConfig`
     - Per-state mass-diagonal flags, ``True`` for a differential row.
   * - ``preconditioner_order``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Number of terms in the preconditioner series.
   * - ``preconditioner_type``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Preconditioner selection: ``"jacobi"``, ``"neumann"`` or
       ``"none"``.
   * - ``krylov_atol``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Absolute tolerance for the linear solver.
   * - ``krylov_rtol``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Relative tolerance for the linear solver.
   * - ``krylov_max_iters``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Maximum linear solver iterations.
   * - ``krylov_residual_reduction``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Relative term of the linear stopping rule
       ``||r|| <= floor + reduction * ||b||``.
   * - ``krylov_residual_floor``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Absolute term of the linear stopping rule, in weighted-norm
       units.
   * - ``linear_correction_type``
     -
       :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.LinearSolverBaseConfig`
     - Linear solver choice: ``"lu"``, ``"minimal_residual"``,
       ``"steepest_descent"`` or ``"bicgstab"``.
   * - ``newton_atol``
     -
       :class:`~cubie.integrators.matrix_free_solvers.newton_krylov.NewtonKrylovConfig`
     - Absolute tolerance for Newton iteration.
   * - ``newton_rtol``
     -
       :class:`~cubie.integrators.matrix_free_solvers.newton_krylov.NewtonKrylovConfig`
     - Relative tolerance for Newton iteration.
   * - ``newton_max_iters``
     -
       :class:`~cubie.integrators.matrix_free_solvers.newton_krylov.NewtonKrylovConfig`
     - Maximum Newton iterations.
   * - ``use_smoothed_error``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Apply an extra linear solve to smooth the error estimate.
   * - ``inexact_newton``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Freeze the Newton iteration matrix at the start of each step.
   * - ``prefactored``
     -
       :class:`~cubie.integrators.algorithms.ode_implicitstep.ImplicitStepConfig`
     - Reuse step-start LU factors per distinct tableau diagonal with
       ``inexact_newton`` and ``linear_correction_type="lu"``.
   * - ``dae_initialisation``
     -
       :class:`~cubie.integrators.SingleIntegratorRunCore.SingleIntegratorRunCore`
     - Consistent-initialisation mode for DAEs: ``"brown"`` (default),
       ``"shampine"`` or ``"none"``.
   * - Buffer location parameters
     - Various algorithm configs
     - Memory location (``"local"`` or ``"shared"``) for working
       buffers. Names follow the pattern ``<buffer>_location``.
"""

LINEAR_SOLVER_VARIANT_PARAMETERS = (
    "inexact_newton",
    "prefactored",
)
"""Newton-variant settings tied to an algorithm's linear solver."""


@frozen
class ButcherTableau:
    """Butcher tableau coefficients and typed array accessors.

    Parameters
    ----------
    a
        Lower-triangular or full matrix of stage coupling coefficients.
    b
        Quadrature weights combining stages into the proposed state.
    c
        Stage nodes expressed as fractions of the step size.
    order
        Classical order of accuracy of the method.
    b_hat
        Optional embedded weights used to compute an error estimate.
    embedded_order
        Classical order of the embedded companion method. Must be
        provided whenever ``b_hat`` is provided.
    dense_prediction_ratio_float16
        Maximum step-size ratio for stage prediction in ``float16``.
        Zero disables prediction at this precision.
    dense_prediction_ratio_float32
        Maximum step-size ratio for stage prediction in ``float32``.
        Zero disables prediction at this precision.
    dense_prediction_ratio_float64
        Maximum step-size ratio for stage prediction in ``float64``.
        Zero disables prediction at this precision.
    defaults
        Per-tableau default settings. Cubie overlays these on top of
        the step class defaults.
    """

    a: Tuple[Tuple[float, ...], ...] = field()
    b: Tuple[float, ...] = field()
    c: Tuple[float, ...] = field()
    order: int = field()
    b_hat: Optional[Tuple[float, ...]] = field(default=None)
    # Classical order of the embedded companion described by b_hat.
    embedded_order: Optional[int] = field(
        default=None, validator=opt_getype_validator(int, 1)
    )
    # Dense-prediction ratio ceilings; zero disables the precision.
    dense_prediction_ratio_float16: float = field(default=0.0)
    dense_prediction_ratio_float32: float = field(default=0.0)
    dense_prediction_ratio_float64: float = field(default=0.0)
    # Tableau defaults; each key overrides the step class default.
    defaults: Dict[str, Any] = field(factory=dict, eq=False)

    def __attrs_post_init__(self) -> None:
        """Validate tableau structure after initialisation."""
        if self.b_hat is not None and len(self.b_hat) != self.stage_count:
            raise ValueError("b_hat must match the number of stages in b")
        if (self.b_hat is None) != (self.embedded_order is None):
            raise ValueError(
                "b_hat and embedded_order must be declared together"
            )

    def _validate_weight_sums(self) -> None:
        """Validate that solution and embedded weights sum to one.

        Cubie calls this check from ``__attrs_post_init__`` on
        Runge--Kutta tableaus, and skips it on Rosenbrock-W tableaus
        because they satisfy a different consistency condition.
        """
        if self.b_hat is not None and abs(1.0 - np_sum(self.b_hat)) > 1e-8:
            raise ValueError("b_hat must sum to one")
        if abs(1.0 - np_sum(self.b)) > 1e-8:
            raise ValueError("b must sum to one")

    def _validate_stage_node_consistency(self) -> None:
        """Validate that every stage node matches its ``a`` row sum.

        Cubie calls this check from ``__attrs_post_init__`` on DIRK
        tableaus so each stage time ``c[i]`` agrees with its stage state
        sum ``sum(a[i])``, and skips it on Rosenbrock-W tableaus because
        they satisfy a different consistency condition.
        """
        for stage_index in range(self.stage_count):
            row = self.a[stage_index]
            node = self.c[stage_index]
            if abs(node - np_sum(row)) > 1e-8:
                raise ValueError(
                    f"Stage {stage_index} node c={node} does not equal "
                    f"its A row sum {np_sum(row)}; the stage time and "
                    "stage state disagree."
                )

    @property
    def d(self) -> Optional[Tuple[float, ...]]:
        """Return coefficients for embedded error estimation."""

        if self.b_hat is None:
            return None
        return tuple(
            b_value - b_hat_value
            for b_value, b_hat_value in zip(self.b, self.b_hat)
        )

    @property
    def smoothing_gamma(self) -> float:
        """Return the bottom-right ``a`` entry for error smoothing."""
        return float(self.a[-1][-1])

    @property
    def supports_smoothed_error(self) -> bool:
        """Return whether cubie can smooth this tableau's error."""
        return False

    def smoothed_error_weights(
        self,
        precision: PrecisionDType,
    ) -> Optional[np_ndarray]:
        """Return weights that replace the estimate when smoothing."""
        return None

    @property
    def stage_count(self) -> int:
        """Return the number of stages described by the tableau."""
        return len(self.b)

    @property
    def stage_coefficients(self) -> Tuple[Tuple[float, ...], ...]:
        """Return the stage coupling matrix as canonical row tuples."""
        return tuple(tuple(row) for row in self.a)

    @property
    def diagonal(self) -> Tuple[float, ...]:
        """Return the ``a`` diagonal as plain floats."""
        return tuple(
            float(self.a[idx][idx]) for idx in range(self.stage_count)
        )

    @property
    def equal_diagonals(self) -> Optional[float]:
        """Return the shared nonzero ``a`` diagonal, else ``None``."""
        values = {value for value in self.diagonal if value != 0.0}
        if len(values) == 1:
            return values.pop()
        return None

    @property
    def stage_nodes(self) -> Tuple[float, ...]:
        """Return the stage nodes as a canonical tuple."""
        return tuple(self.c)

    @property
    def has_error_estimate(self) -> bool:
        """Return ``True`` when embedded error weights are supplied."""
        error_coeffs = self.d
        if error_coeffs is None:
            return False
        return any(weight != 0.0 for weight in error_coeffs)

    def typed_rows(
        self,
        rows: Sequence[Sequence[float]],
        precision: PrecisionDType,
    ) -> np_ndarray:
        """Return ``rows`` as a zero-padded square array.

        Cubie casts every entry to ``precision``.
        """

        typed = np_zeros((len(rows), self.stage_count), dtype=precision)
        for row_idx, row in enumerate(rows):
            typed[row_idx, : len(row)] = tuple(row)
        return typed

    def typed_columns(
        self,
        rows: Sequence[Sequence[float]],
        precision: PrecisionDType,
    ) -> np_ndarray:
        """Return ``rows`` transposed in ``precision``.

        You can index the returned array as ``[column][row]``.
        """
        return np_ascontiguousarray(self.typed_rows(rows, precision).T)

    def a_flat(self, precision) -> np_ndarray:
        """Return ``a`` flattened row-major in ``precision``."""
        return np_ascontiguousarray(self.typed_rows(self.a, precision).ravel())

    def explicit_terms(self, precision) -> np_ndarray:
        """Return ``a`` transposed with its strictly lower entries.

        Cubie zeroes the diagonal and all entries above it.
        """
        strictly_lower = np_tril(self.typed_rows(self.a, precision), -1)
        return np_ascontiguousarray(strictly_lower.T)

    def typed_vector(
        self,
        vector: Sequence[float],
        precision: PrecisionDType,
    ) -> np_ndarray:
        """Return ``vector`` as a 1d array in the precision."""

        return np_array(tuple(vector), dtype=precision)

    def error_weights(
        self,
        precision: PrecisionDType,
    ) -> Optional[np_ndarray]:
        """Return the embedded error weights in ``precision``.

        Cubie returns ``None`` when the tableau has no embedded error
        estimate.
        """

        if not self.has_error_estimate:
            return None
        return self.typed_vector(self.d, precision)

    def dense_prediction_ratio_limit(
        self,
        precision: PrecisionDType,
    ) -> float:
        """Return the calibrated dense-prediction ratio ceiling.

        Dense prediction is applied only while the step-size ratio
        ``next dt / previous dt`` stays at or below this value. Zero
        means dense prediction is unavailable at that precision.
        """

        typed_precision = precision_converter(precision)
        if typed_precision is np_float16:
            value = self.dense_prediction_ratio_float16
        elif typed_precision is np_float32:
            value = self.dense_prediction_ratio_float32
        else:
            value = self.dense_prediction_ratio_float64
        return typed_precision(value)

    @property
    def explicit_first_stage(self) -> bool:
        """Return whether the first stage needs no implicit solve."""

        first_row = self.a[0] if self.a else ()
        return len(first_row) == 0 or first_row[0] == 0.0

    @property
    def prediction_sample_stages(self) -> np_ndarray:
        """Return the last stage index for each distinct node."""

        last_stage_at_node = {}
        for stage, node in enumerate(self.c):
            last_stage_at_node[node] = stage
        return np_array(list(last_stage_at_node.values()), dtype=np_int32)

    @property
    def first_same_as_last(self) -> bool:
        """Return ``True`` when the first and last stages align.

        Cubie returns ``True`` when stage 0 is explicit at
        ``c[0] == 0.0``, the final node is ``c[-1] == 1.0``, and
        ``a[-1] == b``.
        """

        return bool(
            self.c
            and self.c[0] == 0.0
            and self.c[-1] == 1.0
            and self.a[-1] == self.b
            and not any(self.a[0])
        )

    @property
    def can_reuse_accepted_start(self) -> bool:
        """Return ``True`` when stage 0 evaluates at ``c[0] == 0.0``."""

        return bool(self.c and (self.c[0] == 0.0))

    @property
    def accumulates_output(self) -> bool:
        """Return ``True`` when no row of ``a`` equals ``b``."""
        return self.b_matches_a_row is None

    @property
    def accumulates_error(self) -> bool:
        """Return ``True`` when no row of ``a`` equals ``b_hat``."""
        return self.b_hat_matches_a_row is None

    def _find_matching_row(
        self, target_weights: Optional[Tuple[float, ...]]
    ) -> Optional[int]:
        """Return the last ``a`` row matching ``target_weights``.

        Parameters
        ----------
        target_weights
            Weight vector to compare against each row of ``a``. When
            ``None``, cubie returns ``None``.

        Returns
        -------
        int or None
            Zero-based index of the last row matching
            ``target_weights`` within ``1e-15``, or ``None`` if no row
            matches.
        """
        if target_weights is None:
            return None

        tolerance = 1e-15
        stage_count = self.stage_count
        matching_row = None

        # Iterate through all rows to find matches, preferring the last
        for row_idx in range(len(self.a)):
            row = self.a[row_idx]
            # Compare only up to stage_count elements
            row_slice = row[:stage_count]
            target_slice = target_weights[:stage_count]

            # Check element-wise equality within tolerance
            matches = True
            for i in range(stage_count):
                if abs(row_slice[i] - target_slice[i]) > tolerance:
                    matches = False
                    break

            if matches:
                matching_row = row_idx

        return matching_row

    @property
    def b_matches_a_row(self) -> Optional[int]:
        """Return the last row index where ``a[row]`` equals ``b``.

        Returns
        -------
        int or None
            Zero-based row index where ``a[row]`` matches ``b`` within
            ``1e-15``, or ``None`` if no row matches.
        """
        return self._find_matching_row(self.b)

    @property
    def b_hat_matches_a_row(self) -> Optional[int]:
        """Return the last row index where ``a[row]`` equals ``b_hat``.

        Returns
        -------
        int or None
            Zero-based row index where ``a[row]`` matches ``b_hat``
            within ``1e-15``, or ``None`` if ``b_hat`` is ``None`` or no
            row matches.
        """
        return self._find_matching_row(self.b_hat)


@define
class AlgorithmDefaults:
    """Default controller and solver settings for an integration step.

    Cubie applies keys in :data:`ALL_ALGORITHM_STEP_PARAMETERS` to the
    step and all other keys to the step controller.
    """

    settings: Dict[str, Any] = field(factory=dict)

    def copy(self) -> "AlgorithmDefaults":
        """Return a copy of the defaults container."""
        return AlgorithmDefaults(settings=dict(self.settings))


@frozen
class BaseStepConfig(CUDAFactoryConfig, ABC):
    """Configuration shared by explicit and implicit integration steps.

    Parameters
    ----------
    precision
        Floating-point dtype for device buffers (``float16``,
        ``float32`` or ``float64``).
    n_states
        Number of state variables advanced on each step.
    n_drivers
        Number of external driver signals (zero or more).
    mass_flags
        Per-state mass-diagonal flags, ``True`` for a differential row.
        Defaults to all ``True``.
    is_adaptive
        Whether you are using an adaptive step controller.
    dxdt_fn
        Device function evaluating ``f(t, y)``.
    observables_fn
        Device function evaluating system observables.
    drivers_fn
        Device function evaluating drivers at a given time.
    get_solver_helper_fn
        Optional callable returning device helpers for solver
        construction.
    tableau
        Butcher tableau for the algorithm, or ``None`` for tableau-free
        steps.
    """

    n_states: int = field(default=1, validator=getype_validator(int, 1))
    n_drivers: int = field(default=0, validator=getype_validator(int, 0))
    _mass_flags: Optional[Tuple[bool, ...]] = field(
        default=None,
        converter=optional_tuple_converter,
        validator=validators.optional(
            validators.deep_iterable(
                validators.instance_of(bool),
                validators.instance_of(tuple),
            )
        ),
    )
    is_adaptive: bool = field(
        default=True, validator=validators.instance_of(bool)
    )
    dxdt_fn: Optional[Callable] = device_function_field()
    observables_fn: Optional[Callable] = device_function_field()
    drivers_fn: Optional[Callable] = device_function_field()
    get_solver_helper_fn: Optional[Callable] = field(
        default=None,
        validator=validators.optional(validators.is_callable()),
        eq=False,
    )
    tableau: Optional[ButcherTableau] = field(
        default=None,
        validator=validators.optional(
            validators.instance_of(ButcherTableau)
        ),
    )

    def __attrs_post_init__(self) -> None:
        """Validate that ``mass_flags`` has one entry per state."""
        super().__attrs_post_init__()
        if len(self.mass_flags) != self.n_states:
            raise ValueError(
                "mass_flags must carry one flag per state: got "
                f"{len(self.mass_flags)} flags for n_states={self.n_states}."
            )

    @property
    def mass_flags(self) -> Tuple[bool, ...]:
        """Return per-state mass flags, defaulting to all ``True``."""
        if self._mass_flags is None:
            return (True,) * self.n_states
        return self._mass_flags

    @property
    def first_same_as_last(self) -> bool:
        """Return ``True`` when the first and last stages align."""

        if self.tableau is None:
            return False
        return self.tableau.first_same_as_last

    @property
    def can_reuse_accepted_start(self) -> bool:
        """Return ``True`` when stage 0 evaluates at step start."""

        if self.tableau is None:
            return False
        return self.tableau.can_reuse_accepted_start

    @property
    def stage_count(self) -> int:
        """Return the number of stages described by the tableau."""
        if self.tableau is None:
            return 1
        return self.tableau.stage_count


@define
class StepCache(CUDADispatcherCache):
    """Compiled step device functions with step sizes and flags."""

    step_fn: Callable = field(validator=is_device_validator)
    nonlinear_solver_fn: Optional[Callable] = field(
        default=None,
        validator=validators.optional(is_device_validator),
    )
    threads_per_step: int = field(default=0)
    n_error: int = field(default=0)
    algorithm_order: int = field(default=0)
    has_error_estimate: bool = field(default=False)
    is_implicit: bool = field(default=False)
    is_linear: bool = field(default=False)
    newton_solves_per_step: int = field(default=0)
    step_operation_count: int = field(default=0)


class BaseAlgorithmStep(CUDAFactory):
    """Abstract base class for integration step factories.

    When you write a custom integration step, subclass
    :class:`~cubie.integrators.algorithms.ode_explicitstep.ODEExplicitStep`
    or
    :class:`~cubie.integrators.algorithms.ode_implicitstep.ODEImplicitStep`
    and implement :meth:`build_step`, or override :meth:`compile_step`
    directly. Set ``is_linear = True`` on your subclass when cubie
    solves each stage with a linear solver without Newton iteration, and
    set ``default_tableau`` to the default tableau for a bare group name
    (or ``None`` for tableau-free steps).
    """

    is_linear = False
    default_tableau = None

    settings_keys = frozenset(ALL_ALGORITHM_STEP_PARAMETERS)

    @classmethod
    def system_inputs(
        cls,
        system: Any,
        drivers_fn: Optional[Callable],
        driver_derivative_fn: Optional[Callable],
        is_adaptive: bool,
    ) -> Dict[str, Any]:
        """Return step settings extracted from a system."""
        return dict(
            precision=system.precision,
            n_states=system.sizes.states,
            n_drivers=system.sizes.drivers,
            mass_flags=system.mass_diagonal_flags,
            dxdt_fn=system.dxdt_fn,
            observables_fn=system.observables_fn,
            get_solver_helper_fn=system.get_solver_helper,
            drivers_fn=drivers_fn,
            driver_derivative_fn=driver_derivative_fn,
            is_adaptive=is_adaptive,
        )

    @classmethod
    def family_defaults(
        cls, tableau: Optional[ButcherTableau] = None
    ) -> AlgorithmDefaults:
        """Return default controller and solver settings."""
        raise NotImplementedError

    def __init__(
        self,
        config: BaseStepConfig,
        _defaults: AlgorithmDefaults,
    ) -> None:
        """Initialise the algorithm step with its config and defaults.

        Parameters
        ----------
        config
            Configuration describing the algorithm step.
        _defaults
            Default settings for the step and its controller.
        """

        super().__init__()
        self._defaults = _defaults.copy()
        self.setup_compile_settings(config)

    def register_buffers(self) -> None:
        """Register buffers required by the algorithm step."""
        pass

    def _update(self, updates: Dict[str, object], silent: bool) -> Set[str]:
        """Apply updates and accept other algorithms' parameters.

        Parameters
        ----------
        updates
            Mapping of setting names to new values.
        silent
            Suppress the warning for parameters of other algorithms.

        Returns
        -------
        set[str]
            Recognised setting names, including parameters belonging to
            other algorithms.

        Notes
        -----
        After :meth:`_apply_updates`, cubie treats any remaining names
        from ``ALL_ALGORITHM_STEP_PARAMETERS`` as recognised and warns
        unless ``silent`` is ``True``.
        """
        if "tableau" in updates and updates["tableau"] is None:
            # Keep the step's compiled tableau when an update passes
            # None.
            updates["tableau"] = self.compile_settings.tableau
        recognised = self._apply_updates(updates)

        inapplicable = (
            set(updates) - recognised
        ) & ALL_ALGORITHM_STEP_PARAMETERS
        if inapplicable and not silent:
            algorithm_type = self.__class__.__name__
            params_str = ", ".join(sorted(inapplicable))
            warnings.warn(
                f"Parameters {{{params_str}}} are not recognized by "
                f"{algorithm_type}; "
                "updates have been ignored.",
                UserWarning,
                stacklevel=3,
            )
        return recognised | inapplicable

    def _apply_updates(self, updates: Dict[str, object]) -> Set[str]:
        """Apply step setting updates and buffer location updates.

        Parameters
        ----------
        updates
            Mapping of setting names to new values.

        Returns
        -------
        set[str]
            Setting names accepted by the step settings and buffer
            registry.

        Raises
        ------
        ValueError
            If ``updates`` changes ``tableau`` or ``n_states``.
        """
        for name in ("tableau", "n_states"):
            if name in updates and updates[name] != getattr(
                self.compile_settings, name
            ):
                raise ValueError(
                    f"{name} is set at construction; build a new step."
                )
        recognised = self.update_compile_settings(updates, silent=True)
        recognised |= buffer_registry.update(self, updates, silent=True)
        self.register_buffers()
        return recognised

    def build(self) -> StepCache:
        """Compile the step and record its sizes, order and flags.

        Returns
        -------
        StepCache
            The compiled step with its products filled in.
        """
        cache = self.compile_step()
        cache.threads_per_step = self.threads_per_step
        cache.n_error = self.n_error
        cache.algorithm_order = self.algorithm_order
        cache.has_error_estimate = self.has_error_estimate
        cache.is_implicit = self.is_implicit
        cache.is_linear = self.is_linear
        cache.newton_solves_per_step = self.newton_solves_per_step
        cache.step_operation_count = self.step_operation_count
        return cache

    @abstractmethod
    def compile_step(self) -> StepCache:
        """Compile the step's device functions.

        Returns
        -------
        StepCache
            The compiled step and any nonlinear solver.
        """

    @property
    def n_error(self) -> int:
        """Return ``n_states`` when writing error, else ``0``."""
        return self.n_states if self.uses_error else 0

    @property
    def newton_solves_per_step(self) -> int:
        """Return the number of Newton solves per step."""
        return 0

    @property
    def step_operation_count(self) -> int:
        """Return the operator count of one fully unrolled step."""
        return 0

    @property
    def uses_direct_solver(self) -> bool:
        """Return whether the step uses a direct LU solver."""
        return False

    @property
    def accumulates_output(self) -> bool:
        """Return whether cubie accumulates the output across stages."""
        tableau = self.compile_settings.tableau
        return bool(tableau is not None and tableau.accumulates_output)

    @property
    def local_elements(self) -> int:
        """Return total buffer elements if all buffers are local."""
        return buffer_registry.declared_elements(self)

    @property
    def n_drivers(self) -> int:
        """Return the configured number of external drivers."""

        return int(self.compile_settings.n_drivers)

    @property
    def n_states(self) -> int:
        """Return the number of state variables advanced per step."""

        return self.compile_settings.n_states

    @property
    def algorithm_defaults(self) -> Dict[str, Any]:
        """Return step defaults overlaid with any tableau defaults."""
        merged = dict(self._defaults.settings)
        tableau = self.compile_settings.tableau
        if tableau is not None:
            merged.update(tableau.defaults)
        return merged

    @property
    def step_default_settings(self) -> Dict[str, Any]:
        """Return the default settings that apply to the step itself."""
        return {
            key: value
            for key, value in self.algorithm_defaults.items()
            if key in ALL_ALGORITHM_STEP_PARAMETERS
        }

    @property
    def controller_default_settings(self) -> Dict[str, Any]:
        """Return the default settings that apply to the controller."""
        return {
            key: value
            for key, value in self.algorithm_defaults.items()
            if key not in ALL_ALGORITHM_STEP_PARAMETERS
        }

    def performance_defaults(self, hardware: Any = None) -> Dict[str, Any]:
        """Return buffer placements chosen by ``auto_performance``."""
        return {}

    def shared_keeps_occupancy(
        self, elements: int, fraction: int = 1, hardware: Any = None
    ) -> bool:
        """Return whether shared buffers keep occupancy.

        Cubie checks whether placing ``elements`` in shared memory keeps
        at least ``1 / fraction`` of register-limited occupancy.
        """
        if hardware is None:
            hardware = device_hardware()
        itemsize = np_dtype(self.precision).itemsize
        return shared_keeps_occupancy(
            hardware, elements * itemsize + SHARED_SKEW_BYTES, fraction
        )

    @property
    def optimisation_candidates(self) -> Tuple[Dict[str, Any], ...]:
        """Return setting combinations for ``Solver.optimize``."""
        return ({},)

    @property
    @abstractmethod
    def threads_per_step(self) -> int:
        """Return the number of CUDA threads cubie uses per state."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_multistage(self) -> bool:
        """Return whether the algorithm has more than one stage."""
        raise NotImplementedError

    @property
    @abstractmethod
    def has_error_estimate(self) -> bool:
        """Return whether the method has an embedded error estimate."""
        raise NotImplementedError

    @property
    def is_adaptive(self) -> bool:
        """Return whether the step controller is adaptive."""

        return bool(self.compile_settings.is_adaptive)

    @property
    def uses_error(self) -> bool:
        """Return whether the compiled step writes an error estimate."""

        return bool(self.has_error_estimate and self.is_adaptive)

    @property
    def smooth_error(self) -> bool:
        """Return whether error smoothing is enabled for this step."""
        return False

    @property
    def smoothed_error_weights(self) -> Optional[np_ndarray]:
        """Return smoothed error weights when active, else ``None``."""
        if not self.smooth_error:
            return None
        return self.tableau.smoothed_error_weights(
            self.compile_settings.precision
        )

    @property
    def error_weights(self) -> Optional[np_ndarray]:
        """Return error weights in run precision, or zeros if unused."""

        tableau = self.tableau
        if tableau is None:
            return None
        precision = self.compile_settings.precision
        if not self.uses_error:
            return np_zeros(tableau.stage_count, dtype=precision)
        smoothed = self.smoothed_error_weights
        if smoothed is not None:
            return smoothed
        return tableau.error_weights(precision)

    @property
    def error_row(self) -> Optional[int]:
        """Return the ``a`` row matching ``b_hat``, else ``None``."""
        tableau = self.tableau
        if tableau is None or not self.uses_error:
            return None
        if self.smoothed_error_weights is not None:
            return None
        return tableau.b_hat_matches_a_row

    @property
    def accumulates_error(self) -> bool:
        """Return whether cubie sums error across stages."""
        return self.uses_error and self.error_row is None

    @property
    def tableau(self) -> Optional[ButcherTableau]:
        """Return the configured tableau, or ``None`` if unset."""

        return self.compile_settings.tableau

    @property
    def first_same_as_last(self) -> bool:
        """Return ``True`` when the first and last stages align."""

        return self.compile_settings.first_same_as_last

    @property
    def can_reuse_accepted_start(self) -> bool:
        """Return ``True`` when stage 0 evaluates at step start."""

        return self.compile_settings.can_reuse_accepted_start

    @property
    @abstractmethod
    def is_implicit(self) -> bool:
        """Return whether the algorithm is implicit."""
        raise NotImplementedError

    @property
    def solver_diagnostics(self) -> Dict[str, Any]:
        """Return the solver settings reported when runs fail."""
        return {}

    @property
    @abstractmethod
    def order(self) -> int:
        """Return the classical order of accuracy of the algorithm."""
        raise NotImplementedError

    @property
    def algorithm_order(self) -> int:
        """Return the order of accuracy used for step-size control."""
        tableau = self.compile_settings.tableau
        if tableau is None or tableau.embedded_order is None:
            return self.order
        return min(self.order, tableau.embedded_order)

    @property
    def step_fn(self) -> Callable:
        """Return the cached step device function."""
        return self.get_cached_output("step_fn")

    def copy(self) -> "BaseAlgorithmStep":
        """Return a copy with the same settings and helper factory."""
        return type(self)(
            tableau=self.compile_settings.tableau,
            get_solver_helper_fn=self.get_solver_helper_fn,
            **self.settings_dict,
        )

    @property
    def dxdt_fn(self) -> Optional[Callable]:
        """Return the compiled device derivative function."""
        return self.compile_settings.dxdt_fn

    @property
    def observables_fn(self) -> Optional[Callable]:
        """Return the compiled device observables function."""
        return self.compile_settings.observables_fn

    @property
    def get_solver_helper_fn(self) -> Optional[Callable]:
        """Return the helper factory for solver device functions.

        Returns
        -------
        Callable or None
            Callable returning device helpers for solver construction,
            or ``None``.
        """
        return self.compile_settings.get_solver_helper_fn

    @property
    def stage_count(self) -> int:
        """Return the number of stages described by the tableau."""
        return self.compile_settings.stage_count

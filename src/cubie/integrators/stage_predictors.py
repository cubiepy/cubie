"""CUDA factory for dense stage prediction of implicit RK methods.

After an implicit Runge--Kutta step converges, cubie can extrapolate
its stage increments to the next step's stage times to form a better
Newton starting guess than reusing the previous increments unchanged.
For collocation tableaus this equals extrapolating the collocation
polynomial.

:class:`DenseStagePredictor` compiles that extrapolation as an in-place
device function over a stage-major increment vector. Cubie precomputes
the ratio-polynomial coefficients from the tableau on the host so on
the GPU cubie evaluates one small polynomial in
``next dt / previous dt`` per matrix entry and applies one
matrix-vector product per state.

The calling algorithm tracks the previous step size, checks first-step,
rejected-step, and step-ratio-ceiling conditions, and passes both the
step ratio and a boolean flag. When the flag is ``True``, cubie
extrapolates and updates the stage increments per lane through
predicated selection, and leaves the vector unchanged when the flag is
``False``.

Published Functions
-------------------
:func:`dense_predictor_matrix`
    Return the dense extrapolation matrix for a tableau and ratio.

:func:`dense_predictor_ratio_coefficients`
    Return the per-power coefficient matrices of the ratio polynomial.

:func:`tableau_supports_dense_prediction`
    Return whether cubie can build a dense predictor for a tableau.

Published Classes
-----------------
:class:`DenseStagePredictorConfig`
    Frozen compile settings for the predictor factory.

:class:`DenseStagePredictorCache`
    Cache container holding the compiled prediction device function.

:class:`DenseStagePredictor`
    CUDAFactory building the in-place prediction device function.

See Also
--------
:class:`~cubie.integrators.algorithms.generic_firk.FIRKStep`
    Implicit FIRK step factory that applies dense prediction to its
    coupled stage vector.
:class:`~cubie.integrators.algorithms.generic_dirk.DIRKStep`
    Implicit DIRK step factory that applies dense prediction to its
    stage-increment history.
"""

from typing import Any, Callable, Dict, Set

from attrs import define, field, validators, frozen
from numpy import asarray as np_asarray
from numpy import ndarray as np_ndarray
from numpy import zeros as np_zeros
from numpy.polynomial import polynomial as np_poly
from numpy.polynomial.legendre import leggauss as np_leggauss

from cubie._utils import PrecisionDType, getype_validator, is_device_validator
from cubie.buffer_registry import buffer_registry
from cubie.CUDAFactory import (
    CUDADispatcherCache,
    CUDAFactory,
    CUDAFactoryConfig,
    build_config,
)
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if
from cubie.integrators.algorithms.base_algorithm_step import (
    ButcherTableau,
)


MAX_NODE_AMPLIFICATION_RATIO = 10.0
"""Maximum error amplification relative to Gauss--Legendre nodes.

Cubie bounds how much extrapolation amplifies solver tolerance errors
by comparing the worst row sum of absolute weights for a tableau's
nodes against ideally spread Gauss--Legendre nodes of the same stage
count. If a tableau has clustered nodes that exceed this ratio,
:func:`tableau_supports_dense_prediction` returns ``False`` and cubie
reuses the previous increments unchanged.
"""


def _predictor_matrix_from_nodes(
    stage_nodes: np_ndarray,
    step_ratio: float,
    sample_indices: tuple,
) -> np_ndarray:
    """Return the read-ahead matrix for *stage_nodes*.

    ``sample_indices`` lists the stage sampled at each distinct
    node, as :attr:`ButcherTableau.prediction_sample_stages` does.
    """

    stage_count = len(stage_nodes)
    distinct_nodes = np_asarray(
        [stage_nodes[index] for index in sample_indices]
    )
    # Each entry is the Lagrange weight of one sample at one of the
    # next step's stage times, times step_ratio for the new dt.
    predictor = np_zeros((stage_count, stage_count))
    for target_index, target_node in enumerate(
        1.0 + step_ratio * stage_nodes
    ):
        for basis_index, basis_node in enumerate(distinct_nodes):
            weight = step_ratio
            # Scale by distance ratios to every other kept sample.
            for other_index, other_node in enumerate(distinct_nodes):
                if other_index != basis_index:
                    weight *= (target_node - other_node) / (
                        basis_node - other_node
                    )
            predictor[
                target_index, sample_indices[basis_index]
            ] = weight

    return predictor


def _validate_tableau(tableau: ButcherTableau) -> np_ndarray:
    """Check the transform's preconditions and return the nodes.

    Parameters
    ----------
    tableau
        Runge--Kutta tableau to validate.

    Returns
    -------
    numpy.ndarray
        The tableau's stage nodes in float64.

    Raises
    ------
    ValueError
        If any precondition fails.
    """

    stage_nodes = np_asarray(tableau.c, dtype=float)
    sample_indices = tableau.prediction_sample_stages
    distinct_count = len(sample_indices)

    equal_step = _predictor_matrix_from_nodes(
        stage_nodes, 1.0, sample_indices
    )
    amplification = float(abs(equal_step).sum(axis=1).max())
    gauss_nodes = 0.5 * (np_leggauss(distinct_count)[0] + 1.0)
    reference = float(
        abs(
            _predictor_matrix_from_nodes(
                gauss_nodes, 1.0, tuple(range(distinct_count))
            )
        )
        .sum(axis=1)
        .max()
    )
    if amplification > MAX_NODE_AMPLIFICATION_RATIO * reference:
        raise ValueError(
            "Dense prediction amplifies stage-sample error "
            f"{amplification:.0f}-fold through this tableau's "
            f"nodes ({reference:.0f}-fold for ideally spread "
            "nodes); the guess would be no better than the "
            "carried increments."
        )
    return stage_nodes


def dense_predictor_matrix(
    tableau: ButcherTableau,
    step_ratio: float = 1.0,
) -> np_ndarray:
    """Return the dense extrapolation matrix for ``tableau``.

    Cubie builds a matrix that maps the previous step's converged stage
    increments to a starting guess for the next step's stage increments
    by extrapolating the derivative curve through the tableau's stage
    nodes and rescaling by ``step_ratio``. For collocation tableaus
    this matches extrapolating the collocation polynomial. When stages
    share a node, cubie samples only the last stage at that node and
    assigns the same predicted value to every stage sharing it.

    Parameters
    ----------
    tableau
        Runge--Kutta tableau accepted by
        :func:`tableau_supports_dense_prediction`.
    step_ratio
        Ratio of the next step size to the previous step size.

    Returns
    -------
    numpy.ndarray
        Dense predictor matrix in ``float64``.

    Raises
    ------
    ValueError
        If ``tableau`` fails the node-amplification precondition.
    """

    stage_nodes = _validate_tableau(tableau)
    return _predictor_matrix_from_nodes(
        stage_nodes, step_ratio, tableau.prediction_sample_stages
    )


def dense_predictor_ratio_coefficients(
    tableau: ButcherTableau,
) -> np_ndarray:
    """Return the per-power coefficient matrices of the transform.

    Each entry of the predictor matrix is a polynomial in the
    step-size ratio with no constant term and degree equal to the
    number of distinct stage nodes. Cubie computes those polynomial
    coefficients directly by expanding each stage-value weight about
    the end of the previous step.

    Parameters
    ----------
    tableau
        Runge--Kutta tableau meeting the transform's preconditions.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(distinct_count, stage_count, stage_count)``
        where index ``p`` holds the matrix multiplying
        ``step_ratio ** (p + 1)`` and ``distinct_count`` is the
        number of distinct stage nodes.

    Raises
    ------
    ValueError
        If the tableau does not meet the transform's preconditions.
    """

    stage_nodes = _validate_tableau(tableau)
    stage_count = tableau.stage_count
    sample_indices = tableau.prediction_sample_stages
    distinct_nodes = [stage_nodes[index] for index in sample_indices]
    distinct_count = len(distinct_nodes)

    # Weight of each kept derivative sample in the curve's value at a
    # time (1 + y) step-lengths after the previous step's start,
    # expanded in powers of y.
    shift = np_poly.Polynomial([1.0, 1.0])
    shifted_weight_powers = []
    for basis_index in range(distinct_count):
        other_nodes = [
            distinct_nodes[node_index]
            for node_index in range(distinct_count)
            if node_index != basis_index
        ]
        coefficients = np_poly.polyfromroots(other_nodes)
        coefficients = coefficients / np_poly.polyval(
            distinct_nodes[basis_index], coefficients
        )
        shifted = np_poly.Polynomial(coefficients)(shift)
        shifted_weight_powers.append(shifted.coef)

    # The new step's stage times sit at y = ratio * node, so the
    # weight's power-p term contributes at ratio power p + 1 once
    # the increments' step-size factor is rescaled. Kept samples fill
    # their stage's column; dropped duplicates keep zero columns.
    ratio_coefficients = np_zeros(
        (distinct_count, stage_count, stage_count)
    )
    for power in range(distinct_count):
        for target_index in range(stage_count):
            node_power = stage_nodes[target_index] ** power
            for basis_index in range(distinct_count):
                ratio_coefficients[
                    power, target_index, sample_indices[basis_index]
                ] = shifted_weight_powers[basis_index][power] * node_power
    return ratio_coefficients


def tableau_supports_dense_prediction(
    tableau: ButcherTableau,
) -> bool:
    """Return ``True`` if ``tableau`` supports dense stage prediction.

    Cubie verifies that extrapolating through the tableau's distinct
    stage nodes does not exceed :data:`MAX_NODE_AMPLIFICATION_RATIO`
    times the amplification of Gauss--Legendre nodes of the same count.

    Parameters
    ----------
    tableau
        Runge--Kutta tableau to check.

    Returns
    -------
    bool
        ``True`` if dense stage prediction is supported, ``False``
        otherwise.
    """

    try:
        _validate_tableau(tableau)
    except ValueError:
        return False
    return True


@frozen
class DenseStagePredictorConfig(CUDAFactoryConfig):
    """Store compile settings for :class:`DenseStagePredictor`.

    Parameters
    ----------
    n_states
        Number of state variables per stage.
    tableau
        Runge--Kutta tableau from which cubie derives the prediction
        matrix.
    predictor_transform_location
        Memory location (``'local'`` or ``'shared'``) for the transform
        matrix buffer.
    predictor_previous_values_location
        Memory location (``'local'`` or ``'shared'``) for the stage
        sample buffer.
    """

    n_states: int = field(default=1, validator=getype_validator(int, 1))
    tableau: ButcherTableau = field(
        default=None,
        validator=validators.instance_of(ButcherTableau),
    )
    predictor_transform_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    predictor_previous_values_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )

    @property
    def stage_count(self) -> int:
        """Return the number of stages in the tableau."""

        return self.tableau.stage_count

    @property
    def predict_first_stage(self) -> bool:
        """Return ``True`` when cubie predicts the first stage.

        Cubie skips predicting an explicit first stage and keeps its
        stored sample unchanged.
        """

        return not self.tableau.explicit_first_stage

    @property
    def first_predicted_row(self) -> int:
        """Return the index of the first stage row cubie predicts."""

        return 0 if self.predict_first_stage else 1

    @property
    def predicted_count(self) -> int:
        """Return the number of stage rows cubie predicts."""

        return self.stage_count - self.first_predicted_row

    @property
    def transform_size(self) -> int:
        """Return the number of entries in the predicted transform."""

        return self.predicted_count * self.stage_count

    @property
    def ratio_coefficients(self) -> np_ndarray:
        """Return flattened polynomial coefficients in run precision."""

        coefficient_stack = dense_predictor_ratio_coefficients(
            self.tableau
        )[:, self.first_predicted_row:, :]
        return np_asarray(
            coefficient_stack, dtype=self.precision
        ).ravel()

    @property
    def power_count(self) -> int:
        """Return the number of ratio powers in the polynomial."""

        return len(self.tableau.prediction_sample_stages)


@define
class DenseStagePredictorCache(CUDADispatcherCache):
    """Hold the compiled in-place prediction device function.

    Parameters
    ----------
    predictor_fn
        Compiled CUDA device function that extrapolates stage
        increments in place.
    """

    predictor_fn: Callable = field(validator=is_device_validator)


class DenseStagePredictor(CUDAFactory):
    """Compile an in-place dense stage prediction device function.

    The compiled device function has signature::

        predict(stage_increment, step_ratio, apply_flag, shared,
                persistent_local)

    The calling step supplies the previous step's converged stage
    increments in stage-major layout as ``stage_increment`` and
    ``next dt / previous dt`` as ``step_ratio``. When ``apply_flag`` is
    ``True``, cubie replaces the implicit stage entries in place with
    the extrapolated Newton guess; otherwise cubie leaves
    ``stage_increment`` unchanged. Because cubie commits via predicated
    selection, ``apply_flag`` may vary across warp lanes. Cubie leaves
    an explicit first stage untouched while still using its value to
    extrapolate the remaining stages.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        n_states: int,
        tableau: ButcherTableau,
        **kwargs,
    ) -> None:
        """Initialise the predictor factory.

        Parameters
        ----------
        precision
            Floating-point precision for the transform.
        n_states
            Number of state variables per stage.
        tableau
            Tableau the prediction matrix derives from.
        **kwargs
            Optional overrides for other compile settings. None
            values are ignored.
        """

        super().__init__()
        config = build_config(
            DenseStagePredictorConfig,
            required={
                "precision": precision,
                "n_states": n_states,
                "tableau": tableau,
            },
            **kwargs,
        )
        self.setup_compile_settings(config)
        self.register_buffers()

    def register_buffers(self) -> None:
        """Register the predictor's buffers with the registry."""

        config = self.compile_settings
        buffer_registry.register(
            "predictor_transform",
            self,
            int(config.transform_size),
            config.predictor_transform_location,
        )
        buffer_registry.register(
            "predictor_previous_values",
            self,
            int(config.stage_count),
            config.predictor_previous_values_location,
        )

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Apply the settings and re-register the buffers.

        Parameters
        ----------
        updates
            Setting names to new values.
        silent
            Whether :meth:`update` ignores unrecognised names.

        Returns
        -------
        set[str]
            Names the predictor settings recognised.
        """
        recognised = self.update_compile_settings(updates, silent=True)
        if recognised:
            self.register_buffers()
        return recognised

    @property
    def device_function(self) -> Callable:
        """Return the compiled prediction device function."""

        return self.get_cached_output("predictor_fn")

    def build(self) -> DenseStagePredictorCache:
        """Compile the in-place prediction device function."""

        config = self.compile_settings
        numba_precision = config.numba_precision
        typed_zero = numba_precision(0.0)
        n = int32(config.n_states)
        stage_count = int32(config.stage_count)
        transform_size = int32(config.transform_size)
        first_predicted = int32(config.first_predicted_row)
        predicted_count = int32(config.predicted_count)
        power_count = int32(config.power_count)
        ratio_coefficients = config.ratio_coefficients
        unroll_stage = config.unroll.unroll_stage
        unroll_step_element = config.unroll.unroll_step_element
        unroll_other_small = config.unroll.unroll_other_small

        getalloc = buffer_registry.get_allocator
        alloc_transform = getalloc("predictor_transform", self)
        alloc_previous_values = getalloc(
            "predictor_previous_values", self
        )

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def predict(
            stage_increment,
            step_ratio,
            apply_flag,
            shared,
            persistent_local,
        ):
            transform = alloc_transform(shared, persistent_local)
            previous_values = alloc_previous_values(
                shared, persistent_local
            )

            # Evaluate each matrix entry's ratio polynomial, highest
            # power first.
            for entry_idx in unroll_if(
                range(transform_size), unroll_other_small
            ):
                accumulator = typed_zero
                for power_idx in unroll_if(
                    range(power_count), unroll_other_small
                ):
                    flat_idx = (
                        (power_count - int32(1) - power_idx)
                        * transform_size
                        + entry_idx
                    )
                    accumulator = (
                        accumulator * step_ratio
                        + ratio_coefficients[flat_idx]
                    )
                transform[entry_idx] = accumulator * step_ratio

            # Multiply each state's stage vector by the matrix; the
            # caller's flag selects prediction or the stored value
            # per lane.
            for state_idx in unroll_if(range(n), unroll_step_element):
                for stage_idx in unroll_if(
                    range(stage_count), unroll_stage
                ):
                    previous_values[stage_idx] = stage_increment[
                        stage_idx * n + state_idx
                    ]
                for row_idx in unroll_if(
                    range(predicted_count), unroll_stage
                ):
                    accumulator = typed_zero
                    row_base = row_idx * stage_count
                    for source_idx in unroll_if(
                        range(stage_count), unroll_stage
                    ):
                        accumulator += (
                            transform[row_base + source_idx]
                            * previous_values[source_idx]
                        )
                    target_idx = (
                        (first_predicted + row_idx) * n + state_idx
                    )
                    stage_increment[target_idx] = cuda.selp(
                        apply_flag,
                        accumulator,
                        stage_increment[target_idx],
                    )

        # no cover: end
        return DenseStagePredictorCache(predictor_fn=predict)

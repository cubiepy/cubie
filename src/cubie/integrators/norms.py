"""CUDA factories for scaled vector and error norms.

Cubie uses these factories to compile mean-squared scaled norms for
step-error estimation, iterative linear solvers, and implicit Newton
updates:

- :class:`ScaledNorm`: whole-vector scaled norm using
  ``atol + rtol * |reference|``.
- :class:`TiledScaledNorm`: stage-tiled scaled norm for coupled FIRK
  vectors.
- :class:`DIRKCorrectionNorm` and :class:`FIRKCorrectionNorm`: Newton
  correction norms scaled against stage and step-start states.
- :class:`TwoRefMaskedScaledNorm`: two-reference scaled norm restricted
  to flagged (differential) states.
"""

from typing import Callable, Optional, Tuple
from warnings import warn

from numpy import asarray, finfo, int32 as np_int32, ndarray
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if
from attrs import define, field, Converter, frozen, validators

from cubie._utils import (
    PrecisionDType,
    getype_validator,
    nonnegative_float_array_validator,
    is_device_validator,
    optional_tuple_converter,
    tol_converter,
)
from cubie.CUDAFactory import (
    CUDADispatcherCache,
    MultipleInstanceCUDAFactoryConfig,
    MultipleInstanceCUDAFactory,
    build_config,
)

ATOL_FLOOR = 1e-16
"""Smallest absolute tolerance any norm divides by."""


def _floored(tolerance: ndarray, floor: float, mask: ndarray) -> ndarray:
    """Return ``tolerance`` with the masked entries raised to ``floor``."""
    if mask.any():
        tolerance = tolerance.copy()
        tolerance[mask] = floor
        tolerance.setflags(write=False)
    return tolerance


def atol_floor_converter(value, self_) -> ndarray:
    """Convert ``atol`` and raise entries below ``ATOL_FLOOR``.

    Parameters
    ----------
    value
        Scalar or array of absolute tolerances.
    self_
        Configuration instance providing ``precision`` and
        ``tol_length``.

    Returns
    -------
    numpy.ndarray
        Read-only tolerance array with entries below
        :data:`ATOL_FLOOR` raised to that floor (emitting a
        ``UserWarning``).
    """
    tolerance = tol_converter(value, self_)
    below = (tolerance >= 0.0) & (tolerance < ATOL_FLOOR)
    if below.any():
        warn(
            f"atol entries below {ATOL_FLOOR:g} raised to that floor: "
            f"{tolerance[below].tolist()}",
            UserWarning,
            stacklevel=2,
        )
    return _floored(tolerance, ATOL_FLOOR, below)


def rtol_floor_converter(value, self_) -> ndarray:
    """Convert ``rtol`` and floor nonzero entries at 4 ULPs.

    Parameters
    ----------
    value
        Scalar or array of relative tolerances.
    self_
        Configuration instance providing ``precision`` and
        ``tol_length``.

    Returns
    -------
    numpy.ndarray
        Read-only tolerance array with positive entries below four
        units in the last place raised to ``4 * eps``.
    """
    tolerance = tol_converter(value, self_)
    floor = 4.0 * float(finfo(self_.precision).eps)
    below = (tolerance > 0.0) & (tolerance < floor)
    return _floored(tolerance, floor, below)


@frozen
class ScaledNormConfig(MultipleInstanceCUDAFactoryConfig):
    """Store compile settings for a scaled norm.

    Parameters
    ----------
    solver_width
        Length of the solver vectors the norm reduces over.
    n_states
        Number of physical states per stage.
    atol
        Absolute tolerance array of shape ``(n_states,)``, with every
        entry floored at :data:`ATOL_FLOOR`.
    rtol
        Relative tolerance array of shape ``(n_states,)``.

    Notes
    -----
    When you update this configuration, cubie re-runs
    :func:`cubie._utils.tol_converter` to broadcast scalar or
    uniform-array tolerances to shape ``(n_states,)``. If you pass a
    non-uniform array whose length differs from ``n_states``, cubie
    raises ``ValueError``, so you should update ``n_states`` and the
    tolerance arrays in the same call.
    """

    solver_width: int = field(
        default=1,
        validator=getype_validator(int, 1),
    )
    n_states: int = field(
        default=1,
        validator=getype_validator(int, 1),
    )
    atol: ndarray = field(
        default=asarray([1e-6]),
        validator=nonnegative_float_array_validator,
        converter=Converter(atol_floor_converter, takes_self=True),
        metadata={"prefixed": True},
    )
    rtol: ndarray = field(
        default=asarray([1e-6]),
        validator=nonnegative_float_array_validator,
        converter=Converter(tol_converter, takes_self=True),
        metadata={"prefixed": True},
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self._check_widths()

    def _check_widths(self) -> None:
        """Require one tolerance per solver-vector entry."""
        if self.n_states != self.solver_width:
            raise ValueError(
                "n_states must equal solver_width for a whole-vector norm; "
                "use a tiled norm config for stage-blocked tolerances"
            )

    @property
    def inv_n(self) -> float:
        """Return 1/solver_width in configured precision."""
        return self.precision(1.0 / self.solver_width)

    @property
    def tol_length(self) -> int:
        """Return the tolerance-array length for tol_converter."""
        return self.n_states


@frozen
class CorrectionNormConfig(ScaledNormConfig):
    """Configure a Newton correction norm with nonzero ``rtol`` floored.

    Nonzero ``rtol`` entries are raised to at least four ULPs of the
    configured precision so Newton convergence checks remain attainable
    in floating-point arithmetic.
    """

    rtol: ndarray = field(
        default=asarray([1e-6]),
        validator=nonnegative_float_array_validator,
        converter=Converter(rtol_floor_converter, takes_self=True),
        metadata={"prefixed": True},
    )


@frozen
class FIRKCorrectionNormConfig(CorrectionNormConfig):
    """Store compile settings for a coupled FIRK correction norm.

    Parameters
    ----------
    n_states
        Number of physical states per stage. Cubie reuses one tolerance
        entry per physical state across every stage block.
    tableau
        Runge--Kutta tableau providing the stage weights ``a``.
    """

    tableau: Optional[object] = field(default=None)

    def _check_widths(self) -> None:
        """Require whole stage blocks of ``n_states`` physical states."""
        if self.solver_width % self.n_states != 0:
            raise ValueError(
                "solver_width must be a multiple of n_states"
            )

    @property
    def stage_count(self) -> int:
        """Return the number of coupled stages."""
        return self.solver_width // self.n_states


@define
class ScaledNormCache(CUDADispatcherCache):
    """Hold a compiled scaled-norm device function.

    Parameters
    ----------
    norm_fn
        Compiled CUDA device function returning a mean-squared scaled
        norm.
    """

    norm_fn: Callable = field(validator=is_device_validator)


class ScaledNorm(MultipleInstanceCUDAFactory):
    """Compile a mean-squared scaled vector norm device function."""

    config_type = ScaledNormConfig

    def __init__(
        self,
        precision: PrecisionDType,
        solver_width: int,
        n_states: int,
        instance_label: str = "",
        **kwargs,
    ) -> None:
        """Initialise the scaled-norm factory.

        Parameters
        ----------
        precision
            Floating-point precision for computations.
        solver_width
            Length of the solver vectors the norm reduces over.
        n_states
            Number of physical states per stage.
        instance_label
            Prefix label for parameter names when used as a nested
            factory.
        **kwargs
            Optional settings for :class:`ScaledNormConfig`, including
            ``atol`` and ``rtol`` (scalar or per-state arrays). ``None``
            values are ignored.
        """
        super().__init__(instance_label=instance_label)

        config = build_config(
            self.config_type,
            required={
                "precision": precision,
                "solver_width": solver_width,
                "n_states": n_states,
            },
            instance_label=instance_label,
            **kwargs,
        )

        self.setup_compile_settings(config)

    def build(self) -> ScaledNormCache:
        """Compile the whole-vector norm."""
        config = self.compile_settings

        n = config.solver_width
        atol = config.atol
        rtol = config.rtol
        numba_precision = config.numba_precision
        inv_n = config.inv_n

        typed_zero = numba_precision(0.0)
        n_val = int32(n)
        unroll_norms = config.unroll.unroll_norms

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def norm_fn(values, reference):
            """Return the mean squared scaled norm."""
            nrm2 = typed_zero
            for i in unroll_if(range(n_val), unroll_norms):
                tol_i = atol[i] + rtol[i] * abs(reference[i])
                ratio = abs(values[i]) / tol_i
                nrm2 += ratio * ratio
            return nrm2 * inv_n

        # no cover: end
        return ScaledNormCache(norm_fn=norm_fn)

    @property
    def device_function(self) -> Callable:
        """Return cached scaled norm device function."""
        return self.get_cached_output("norm_fn")

    @property
    def precision(self) -> PrecisionDType:
        """Return configured precision."""
        return self.compile_settings.precision

    @property
    def solver_width(self) -> int:
        """Return the solver vector length."""
        return self.compile_settings.solver_width

    @property
    def atol(self) -> ndarray:
        """Return absolute tolerance array."""
        return self.compile_settings.atol

    @property
    def rtol(self) -> ndarray:
        """Return relative tolerance array."""
        return self.compile_settings.rtol


@frozen
class TiledScaledNormConfig(ScaledNormConfig):
    """Store compile settings for a stage-tiled scaled norm.

    Parameters
    ----------
    n_states
        Number of physical states per stage. Cubie reuses one reference
        and tolerance entry per physical state for every stage block.
    """

    def _check_widths(self) -> None:
        """Require whole stage blocks of ``n_states`` physical states."""
        if self.solver_width % self.n_states != 0:
            raise ValueError(
                "solver_width must be a multiple of n_states"
            )


class TiledScaledNorm(ScaledNorm):
    """Compile a scaled norm that tiles its reference across stages.

    For coupled FIRK solves with ``solver_width = stage_count *
    n_states`` stacked stage entries, the compiled function indexes the
    reference and tolerance arrays by ``i mod n_states``, so you can
    pass a single-stage reference vector and per-state tolerances
    directly.
    """

    config_type = TiledScaledNormConfig

    def build(self) -> ScaledNormCache:
        """Compile the stage-tiled norm."""
        config = self.compile_settings

        atol = config.atol
        rtol = config.rtol
        numba_precision = config.numba_precision
        inv_n = config.inv_n
        n_val = int32(config.solver_width)
        unroll_norms = config.unroll.unroll_norms
        state_n = int32(config.n_states)

        typed_zero = numba_precision(0.0)

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def norm_fn(values, reference):
            """Return the mean squared scaled norm."""
            nrm2 = typed_zero
            for index in unroll_if(range(n_val), unroll_norms):
                stage_index = index // state_n
                state_index = index - stage_index * state_n
                tol_i = (
                    atol[state_index]
                    + rtol[state_index] * abs(reference[state_index])
                )
                ratio = abs(values[index]) / tol_i
                nrm2 += ratio * ratio
            return nrm2 * inv_n

        # no cover: end
        return ScaledNormCache(norm_fn=norm_fn)


class CorrectionNorm(ScaledNorm):
    """Base factory for Newton correction norms.

    Subclasses compile norms that scale the Newton update against both
    the physical stage state and the step-start state using
    ``atol + rtol * max(|stage_value|, |step_start|)``. The compiled
    device function takes
    ``(values, stage_increment, stage_base, step_start, a_ij)`` instead
    of the two-argument scaled norm signature.
    """

    config_type = CorrectionNormConfig


class DIRKCorrectionNorm(CorrectionNorm):
    """Compile a DIRK correction norm."""

    def build(self) -> ScaledNormCache:
        """Compile the correction norm function."""
        config = self.compile_settings
        atol = config.atol
        rtol = config.rtol
        inv_n = config.inv_n
        numba_precision = config.numba_precision
        n_val = int32(config.solver_width)
        unroll_norms = config.unroll.unroll_norms
        typed_zero = numba_precision(0.0)

        # no cover: start
        @cuda.jit(device=True, inline=True, **self.jit_kwargs)
        def correction_norm(
            values,
            stage_increment,
            stage_base,
            step_start,
            a_ij,
        ):
            """Return the mean squared scaled correction norm."""
            nrm2 = typed_zero
            for i in unroll_if(range(n_val), unroll_norms):
                stage_value = (
                    stage_base[i] + a_ij * stage_increment[i]
                )
                reference = max(abs(stage_value), abs(step_start[i]))
                tolerance = atol[i] + rtol[i] * reference
                ratio = values[i] / tolerance
                nrm2 += ratio * ratio
            return nrm2 * inv_n

        # no cover: end
        return ScaledNormCache(norm_fn=correction_norm)


class FIRKCorrectionNorm(CorrectionNorm):
    """Compile a coupled FIRK correction norm."""

    config_type = FIRKCorrectionNormConfig

    def build(self) -> ScaledNormCache:
        """Compile the correction norm function."""
        config = self.compile_settings
        atol = config.atol
        rtol = config.rtol
        inv_n = config.inv_n
        numba_precision = config.numba_precision
        n_val = int32(config.solver_width)
        unroll_norms = config.unroll.unroll_norms
        state_n = int32(config.n_states)
        stage_count = int32(config.stage_count)
        stage_coefficients = config.tableau.a_flat(config.precision)
        typed_zero = numba_precision(0.0)

        # no cover: start
        @cuda.jit(device=True, inline=True, **self.jit_kwargs)
        def correction_norm(
            values,
            stage_increment,
            stage_base,
            step_start,
            a_ij,
        ):
            """Return the mean squared scaled correction norm."""
            nrm2 = typed_zero
            for index in unroll_if(range(n_val), unroll_norms):
                stage_index = index // state_n
                state_index = index - stage_index * state_n
                stage_value = stage_base[state_index]
                for contribution_index in unroll_if(range(stage_count), unroll_norms):
                    coefficient_index = (
                        stage_index * stage_count + contribution_index
                    )
                    increment_index = (
                        contribution_index * state_n + state_index
                    )
                    stage_value += (
                        stage_coefficients[coefficient_index]
                        * stage_increment[increment_index]
                    )

                reference = max(
                    abs(stage_value), abs(step_start[state_index])
                )
                tolerance = (
                    atol[state_index] + rtol[state_index] * reference
                )
                ratio = values[index] / tolerance
                nrm2 += ratio * ratio
            return nrm2 * inv_n

        # no cover: end
        return ScaledNormCache(norm_fn=correction_norm)


@frozen
class TwoRefMaskedScaledNormConfig(ScaledNormConfig):
    """Store settings for a two-reference masked scaled norm."""

    _mass_flags: Optional[Tuple[bool, ...]] = field(
        default=None,
        converter=optional_tuple_converter,
        validator=validators.optional(
            validators.deep_iterable(
                validators.instance_of(bool),
                validators.instance_of(tuple),
            )
        ),
        metadata={"prefixed": True},
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if len(self.mass_flags) != self.n_states:
            raise ValueError(
                "mass_flags must carry one flag per state: got "
                f"{len(self.mass_flags)} flags for n_states={self.n_states}."
            )

    @property
    def mass_flags(self) -> Tuple[bool, ...]:
        """Return per-row boolean mass flags, all ``True`` if unset."""
        if self._mass_flags is None:
            return (True,) * self.n_states
        return self._mass_flags

    @property
    def flagged_indices(self) -> Tuple[int, ...]:
        """Return indices of rows whose mass flag is ``True``."""
        return tuple(
            index for index, flag in enumerate(self.mass_flags) if flag
        )

    @property
    def inv_n(self) -> float:
        """Return ``1 / count`` of flagged rows in run precision."""
        return self.precision(1.0 / max(1, len(self.flagged_indices)))


class TwoRefMaskedScaledNorm(ScaledNorm):
    """Compile a two-reference scaled norm over flagged state rows.

    The compiled function scales each included component by
    ``atol + rtol * max(|reference_a|, |reference_b|)`` and averages
    only over rows where ``mass_flags`` is ``True`` (differential
    states on DAE systems).
    """

    config_type = TwoRefMaskedScaledNormConfig

    def build(self) -> ScaledNormCache:
        """Compile the masked two-reference norm."""
        config = self.compile_settings
        atol = config.atol
        rtol = config.rtol
        inv_n = config.inv_n
        numba_precision = config.numba_precision
        typed_zero = numba_precision(0.0)
        jit_kwargs = self.jit_kwargs
        unroll_norms = config.unroll.unroll_norms

        if all(config.mass_flags):
            n_val = int32(config.n_states)

            # no cover: start
            @cuda.jit(device=True, inline=True, **jit_kwargs)
            def norm_fn(values, reference_a, reference_b):
                """Return the mean squared scaled norm."""
                nrm2 = typed_zero
                for i in unroll_if(range(n_val), unroll_norms):
                    tol_i = atol[i] + rtol[i] * max(
                        abs(reference_a[i]), abs(reference_b[i])
                    )
                    ratio = abs(values[i]) / tol_i
                    nrm2 += ratio * ratio
                return nrm2 * inv_n

            # no cover: end
            return ScaledNormCache(norm_fn=norm_fn)

        flagged_indices = asarray(config.flagged_indices, dtype=np_int32)
        flagged_count = int32(len(config.flagged_indices))

        # no cover: start
        @cuda.jit(device=True, inline=True, **jit_kwargs)
        def norm_fn(values, reference_a, reference_b):
            """Return the mean squared scaled norm over the flagged rows."""
            nrm2 = typed_zero
            for k in unroll_if(range(flagged_count), unroll_norms):
                i = flagged_indices[k]
                tol_i = atol[i] + rtol[i] * max(
                    abs(reference_a[i]), abs(reference_b[i])
                )
                ratio = abs(values[i]) / tol_i
                nrm2 += ratio * ratio
            return nrm2 * inv_n

        # no cover: end
        return ScaledNormCache(norm_fn=norm_fn)

    @property
    def mass_flags(self) -> Tuple[bool, ...]:
        """Return the per-row mass flags."""
        return self.compile_settings.mass_flags

"""Concrete solver-helper roles for symbolic CUDA code generation.

Defines one :class:`~cubie.odesystems.solver_helpers.SolverHelperRole`
subclass per role to declare its capabilities, binding contract and
code generator. :meth:`~cubie.odesystems.SymbolicODE.get_solver_helper`
computes two digests per request: :func:`helper_source_hash` names the
generated factory function on disk, and :func:`helper_member_hash`
keys the bound device function in memory so bindings that share source
reuse one generated factory.

See Also
--------
:mod:`cubie.odesystems.solver_helpers`
    Declarative role base class, request, variant and cache containers.
:mod:`cubie.odesystems.symbolic.codegen`
    CUDA source emitters invoked by these roles.
"""

from typing import Any, List

from cubie._serialize import canonical_digest
from cubie.odesystems.solver_helpers import (
    HelperVariant,
    ORDERED_FACTORY_ARGS,
    SCALAR_FACTORY_ARGS,
    SolverHelperRequest,
    SolverHelperRole,
)
from cubie.odesystems.symbolic.codegen import (
    generate_apply_mass_code,
    generate_init_residual_code,
    generate_jacobi_preconditioner_code,
    generate_linear_operator_code,
    generate_neumann_preconditioner_code,
    generate_no_preconditioner_code,
    generate_prepare_jac_code,
    generate_residual_code,
)
from cubie.odesystems.symbolic.codegen.dxdt import (
    generate_evaluate_inv_mass_f_code,
)
from cubie.odesystems.symbolic.codegen.jacobian import (
    generate_analytical_jvp,
    generate_jacobian,
)
from cubie.odesystems.symbolic.codegen.lu_solver import (
    generate_init_lu_solve_code,
    generate_lu_prepare_blocks_code,
    generate_lu_smoothing_solve_code,
    generate_lu_solve_code,
)
from cubie.odesystems.symbolic.codegen.time_derivative import (
    generate_time_derivative_fac_code,
)
from cubie.odesystems.symbolic.engine.adapter import buffer_maps
from cubie.odesystems.symbolic.parsing import JVPEquations

__all__ = [
    "LinearOperator",
    "NeumannPreconditioner",
    "JacobiPreconditioner",
    "NoPreconditioner",
    "LuSolve",
    "LuPrepareBlocks",
    "LuSmoothingSolve",
    "Residual",
    "InitResidual",
    "InitLuSolve",
    "ApplyMass",
    "EvaluateInvMassF",
    "TimeDerivativeRHS",
    "PrepareJac",
    "helper_source_hash",
    "helper_member_hash",
    "system_jacobian",
    "system_jvp_equations",
]


def system_jacobian(system) -> List[List[Any]]:
    """Return the symbolic Jacobian of ``system`` as IR rows.

    Generate the Jacobian rows once per build of ``system`` and cache
    them in the build's helper cache.

    Parameters
    ----------
    system
        :class:`~cubie.odesystems.SymbolicODE` instance to
        differentiate.

    Returns
    -------
    list[list[Any]]
        Dense Jacobian rows of IR expressions in state and derivative
        buffer order.
    """
    helpers = system.get_cached_output("helpers")
    if helpers.jacobian is None:
        maps = buffer_maps(system.layout)
        helpers.jacobian = generate_jacobian(
            system.equations,
            input_order=maps.state_order,
            output_order=maps.dxdt_order,
            operation_ordering=system.operation_ordering,
        )
    return helpers.jacobian


def system_jvp_equations(system) -> JVPEquations:
    """Return the Jacobian-vector product assignments for ``system``.

    Generate the assignments once per build of ``system`` and cache
    them in the build's helper cache.

    Parameters
    ----------
    system
        :class:`~cubie.odesystems.SymbolicODE` instance to
        differentiate.

    Returns
    -------
    ``JVPEquations``
        Ordered JVP equations and auxiliary cache-selection plan.
    """
    helpers = system.get_cached_output("helpers")
    if helpers.jvp_equations is None:
        maps = buffer_maps(system.layout)
        helpers.jvp_equations = generate_analytical_jvp(
            system.equations,
            input_order=maps.state_order,
            output_order=maps.dxdt_order,
            observables=maps.observable_symbols,
            cse=True,
            operation_ordering=system.operation_ordering,
        )
    return helpers.jvp_equations


class LinearOperator(SolverHelperRole):
    """Role for the linear operator ``beta*M@v - gamma*a_ij*h*J@v``."""

    name = "linear_operator"
    jacobian_carrying = True
    stacked_capable = True
    folded_args = ("operator_beta", "operator_gamma", "a_ij")

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the linear operator.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_linear_operator_code(
            system.equations,
            system.layout,
            variant=request.variant,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            jvp_equations=system_jvp_equations(system),
            operation_ordering=system.operation_ordering,
            beta=request.operator_beta,
            gamma=request.operator_gamma,
            a_ij=request.a_ij,
        )


class NeumannPreconditioner(SolverHelperRole):
    """Role for the truncated Neumann-series preconditioner."""

    name = "neumann_preconditioner"
    jacobian_carrying = True
    stacked_capable = True
    factory_args = ORDERED_FACTORY_ARGS
    folded_args = ("operator_beta", "operator_gamma", "a_ij")
    preconditioner_type_name = "neumann"
    default_preconditioner_order = 2

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the Neumann preconditioner.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_neumann_preconditioner_code(
            system.equations,
            system.layout,
            variant=request.variant,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            jvp_equations=system_jvp_equations(system),
            operation_ordering=system.operation_ordering,
            beta=request.operator_beta,
            gamma=request.operator_gamma,
            a_ij=request.a_ij,
        )

    @classmethod
    def validate(cls, system, request):
        """Reject Neumann requests on systems with a mass matrix.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`
            to validate.

        Raises
        ------
        ValueError
            If ``system.mass`` is not ``None``.
        """
        if system.mass is not None:
            raise ValueError(
                "Neumann preconditioners assume an identity mass "
                "matrix and cannot precondition a system with torn "
                "algebraic rows. Use preconditioner_type='jacobi'."
            )


class JacobiPreconditioner(SolverHelperRole):
    """Role for the diagonal Jacobi preconditioner and series."""

    name = "jacobi_preconditioner"
    jacobian_carrying = True
    stacked_capable = True
    factory_args = ORDERED_FACTORY_ARGS
    folded_args = ("operator_beta", "operator_gamma", "a_ij")
    preconditioner_type_name = "jacobi"
    default_preconditioner_order = 0

    @classmethod
    def validate(cls, system, request):
        """Reject positive series orders on stacked multi-stage solves.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`
            to validate.

        Raises
        ------
        ValueError
            If ``request.stacked`` is ``True``, the stage count exceeds
            one, and ``request.preconditioner_order`` is positive.
        """
        if (
            request.stacked
            and request.preconditioner_order > 0
            and len(request.stage_coefficients) > 1
        ):
            raise ValueError(
                "Jacobi series orders above zero diverge on stacked "
                "multi-stage operators; use preconditioner_order=0."
            )

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the Jacobi preconditioner.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        # For cached variants, cubie reads Jacobian entries from the
        # JVP graph, so build the full Jacobian only for uncached
        # variants.
        jacobian = None
        if request.variant not in (
            HelperVariant.CACHED,
            HelperVariant.CACHED_STACKED,
        ):
            jacobian = system_jacobian(system)
        return generate_jacobi_preconditioner_code(
            system.equations,
            system.layout,
            variant=request.variant,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            jvp_equations=system_jvp_equations(system),
            operation_ordering=system.operation_ordering,
            jacobian=jacobian,
            beta=request.operator_beta,
            gamma=request.operator_gamma,
            a_ij=request.a_ij,
        )


class NoPreconditioner(SolverHelperRole):
    """Role for ``preconditioner_type='none'`` (identity copy)."""

    name = "no_preconditioner"
    stacked_capable = True
    preconditioner_type_name = "none"

    @classmethod
    def legal_variants(cls):
        """Return every legal helper variant for this role.

        Accepts every
        :class:`~cubie.odesystems.solver_helpers.HelperVariant`.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            All helper variants. The identity copy width is sized from
            the request's stacked and stage settings.
        """
        return frozenset(HelperVariant)

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the identity preconditioner.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        n_out = system.sizes.states
        if request.stacked:
            n_out *= len(request.stage_coefficients)
        return generate_no_preconditioner_code(
            n_out=n_out, func_name=func_name
        )


class LuSolve(SolverHelperRole):
    """Role for sparse LU solves of ``beta*M - gamma*a_ij*h*J``."""

    name = "lu_solve"
    jacobian_carrying = True
    stacked_capable = True
    prefactor_capable = True
    factory_args = SCALAR_FACTORY_ARGS
    folded_args = ("operator_beta", "operator_gamma", "a_ij")

    @classmethod
    def uses_cache_selection(cls, variant):
        """Return whether ``variant`` uses the JVP auxiliary cache plan.

        Parameters
        ----------
        variant
            Requested
            :class:`~cubie.odesystems.solver_helpers.HelperVariant`.

        Returns
        -------
        bool
            ``True`` only for ``HelperVariant.CACHED``.
        """
        return variant is HelperVariant.CACHED

    @classmethod
    def prepare_request_kwargs(cls, request):
        """Return request kwargs for the companion prepare helper.

        Request ``prepare_jac`` for cached LU solves and
        ``lu_prepare_blocks`` for prefactored LU solves.

        Parameters
        ----------
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.

        Returns
        -------
        dict[str, Any]
            Keyword arguments for
            :meth:`~cubie.odesystems.SymbolicODE.get_solver_helper`.
        """
        if request.variant is HelperVariant.CACHED:
            return super().prepare_request_kwargs(request)
        return {
            "role": "lu_prepare_blocks",
            "jacobian_at": "step",
            "prefactored": True,
            "stacked": request.stacked,
            "operator_beta": request.operator_beta,
            "operator_gamma": request.operator_gamma,
            "stage_coefficients": request.stage_coefficients,
            "stage_nodes": request.stage_nodes,
        }

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the direct sparse LU solve.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        code, _ = generate_lu_solve_code(
            system.equations,
            system.layout,
            variant=request.variant,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            jvp_equations=system_jvp_equations(system),
            operation_ordering=system.operation_ordering,
            jacobian=system_jacobian(system),
            beta=request.operator_beta,
            gamma=request.operator_gamma,
            a_ij=request.a_ij,
        )
        return code


class LuPrepareBlocks(SolverHelperRole):
    """Role for step-start LU factorisation paired with ``lu_solve``.

    Writes the LU factors into ``cached_aux`` and records the flat
    factor length in reals on ``aux_count``.
    """

    name = "lu_prepare_blocks"
    jacobian_carrying = True
    is_prepare_helper = True
    factory_args = SCALAR_FACTORY_ARGS
    folded_args = ("operator_beta", "operator_gamma")

    @classmethod
    def legal_variants(cls):
        """Return the prefactored variants accepted by this role.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            ``PREFACTORED`` and ``PREFACTORED_STACKED``.
        """
        return frozenset(
            {
                HelperVariant.PREFACTORED,
                HelperVariant.PREFACTORED_STACKED,
            }
        )

    @classmethod
    def uses_cache_selection(cls, variant):
        """Return ``False`` because LU blocks do not use JVP caching.

        Parameters
        ----------
        variant
            Requested
            :class:`~cubie.odesystems.solver_helpers.HelperVariant`.

        Returns
        -------
        bool
            Always ``False``.
        """
        return False

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for LU block factorisation.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        code, _ = generate_lu_prepare_blocks_code(
            system.equations,
            system.layout,
            variant=request.variant,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
            jacobian=system_jacobian(system),
            beta=request.operator_beta,
            gamma=request.operator_gamma,
        )
        return code


class LuSmoothingSolve(SolverHelperRole):
    """Role for smoothed-error solves on the real transform block."""

    name = "lu_smoothing_solve"
    jacobian_carrying = True
    factory_args = SCALAR_FACTORY_ARGS
    folded_args = ("operator_beta", "operator_gamma")

    @classmethod
    def legal_variants(cls):
        """Return the sole variant accepted by this role.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            ``{HelperVariant.PREFACTORED_STACKED}``.
        """
        return frozenset({HelperVariant.PREFACTORED_STACKED})

    @classmethod
    def uses_cache_selection(cls, variant):
        """Return ``False`` because prefactored LU blocks are used.

        Parameters
        ----------
        variant
            Requested
            :class:`~cubie.odesystems.solver_helpers.HelperVariant`.

        Returns
        -------
        bool
            Always ``False``.
        """
        return False

    @classmethod
    def prepare_request_kwargs(cls, request):
        """Return request kwargs for the stacked ``lu_prepare_blocks``.

        Parameters
        ----------
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.

        Returns
        -------
        dict[str, Any]
            Keyword arguments for
            :meth:`~cubie.odesystems.SymbolicODE.get_solver_helper`.
        """
        return {
            "role": "lu_prepare_blocks",
            "jacobian_at": "step",
            "prefactored": True,
            "stacked": True,
            "operator_beta": request.operator_beta,
            "operator_gamma": request.operator_gamma,
            "stage_coefficients": request.stage_coefficients,
            "stage_nodes": request.stage_nodes,
        }

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the smoothed-error LU solve.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        code, _ = generate_lu_smoothing_solve_code(
            system.equations,
            system.layout,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
            jacobian=system_jacobian(system),
            beta=request.operator_beta,
            gamma=request.operator_gamma,
        )
        return code


class Residual(SolverHelperRole):
    """Role for the nonlinear stage-increment residual."""

    name = "residual"
    stacked_capable = True
    folded_args = ("operator_beta", "operator_gamma", "a_ij")

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the nonlinear residual.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_residual_code(
            system.equations,
            system.layout,
            variant=request.variant,
            M=system.mass,
            stage_coefficients=request.stage_coefficients,
            stage_nodes=request.stage_nodes,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
            beta=request.operator_beta,
            gamma=request.operator_gamma,
            a_ij=request.a_ij,
        )


class InitResidual(SolverHelperRole):
    """Role for the consistent-initialisation residual.

    Emits ``u[i]`` on identity-mass rows and
    ``-f_i(t, base_state + u)`` on algebraic zero rows.
    """

    name = "init_residual"

    @classmethod
    def legal_variants(cls):
        """Return the sole variant accepted by this role.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            ``{HelperVariant.PLAIN}``.
        """
        return frozenset({HelperVariant.PLAIN})

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the initialisation residual.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_init_residual_code(
            system.equations,
            system.layout,
            M=system.mass,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
        )


class InitLuSolve(SolverHelperRole):
    """Role for the direct LU solve during consistent initialisation."""

    name = "init_lu_solve"
    jacobian_carrying = True
    factory_args = SCALAR_FACTORY_ARGS

    @classmethod
    def legal_variants(cls):
        """Return the sole variant accepted by this role.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            ``{HelperVariant.PLAIN}``.
        """
        return frozenset({HelperVariant.PLAIN})

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the initialisation LU solve.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.

        Raises
        ------
        ValueError
            If the Brown initialisation matrix is structurally singular.
        """
        try:
            code, _ = generate_init_lu_solve_code(
                system.equations,
                system.layout,
                M=system.mass,
                func_name=func_name,
                operation_ordering=system.operation_ordering,
                jacobian=system_jacobian(system),
            )
        except ValueError as error:
            if "structurally singular" not in str(error):
                raise
            raise ValueError(
                "Brown initialisation cannot correct this system: "
                "its constraints do not contain every algebraic "
                "state, so the initialisation matrix is "
                "structurally singular. Use "
                "dae_initialisation='shampine' or 'none'."
            ) from error
        return code


class ApplyMass(SolverHelperRole):
    """Role for the mass-matrix product ``out = M @ v``."""

    name = "apply_mass"
    factory_args = SCALAR_FACTORY_ARGS

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the mass-matrix product.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_apply_mass_code(
            system.equations,
            system.layout,
            M=system.mass,
            func_name=func_name,
        )


class EvaluateInvMassF(SolverHelperRole):
    """Role for the combined evaluation ``out = M**-1 @ f``."""

    name = "evaluate_inv_mass_f"
    factory_args = SCALAR_FACTORY_ARGS

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for ``M**-1 @ f``.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_evaluate_inv_mass_f_code(
            system.equations,
            system.layout,
            M=system.mass,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
        )


class TimeDerivativeRHS(SolverHelperRole):
    """Role for the partial time derivative of the right-hand side."""

    name = "time_derivative_rhs"
    factory_args = SCALAR_FACTORY_ARGS

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for the RHS time derivative.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        return generate_time_derivative_fac_code(
            system.equations,
            system.layout,
            func_name=func_name,
            operation_ordering=system.operation_ordering,
        )


class PrepareJac(SolverHelperRole):
    """Role for the cache-preparation companion of cached helpers.

    Attached as ``HelperResult.prepare_jac`` on every cached
    Jacobian-based member and accepts only ``HelperVariant.CACHED``.
    """

    name = "prepare_jac"
    jacobian_carrying = True
    is_prepare_helper = True
    factory_args = SCALAR_FACTORY_ARGS

    @classmethod
    def legal_variants(cls):
        """Return the sole variant accepted by this role.

        Returns
        -------
        frozenset[~cubie.odesystems.solver_helpers.HelperVariant]
            ``{HelperVariant.CACHED}``.
        """
        return frozenset({HelperVariant.CACHED})

    @classmethod
    def generate(cls, system, request, func_name):
        """Generate CUDA factory source for auxiliary-cache preparation.

        Parameters
        ----------
        system
            :class:`~cubie.odesystems.SymbolicODE` being compiled.
        request
            Validated
            :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.
        func_name
            Name of the factory function to emit.

        Returns
        -------
        str
            Generated Python factory source.
        """
        code, _ = generate_prepare_jac_code(
            system.equations,
            system.layout,
            func_name=func_name,
            jvp_equations=system_jvp_equations(system),
            operation_ordering=system.operation_ordering,
        )
        return code


def helper_source_hash(system, request: SolverHelperRequest) -> str:
    """Return the generated-source digest for one helper request.

    Fold fixed parameter values through ``system.fn_hash``, include
    ``operation_ordering``, stage settings, any JVP cache selection and
    the role's ``folded_args``, and leave runtime factory binding
    arguments for :func:`helper_member_hash`.

    Parameters
    ----------
    system
        :class:`~cubie.odesystems.SymbolicODE` being compiled.
    request
        Validated
        :class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`.

    Returns
    -------
    str
        Canonical hex digest used to name the generated factory on
        disk.
    """
    selection = None
    if request.role.uses_cache_selection(request.variant):
        plan = system_jvp_equations(system).cache_selection
        selection = (
            tuple(repr(leaf) for leaf in plan.cached_leaf_order),
            tuple(repr(node) for node in plan.removal_nodes),
        )
    folded = tuple(
        (name, getattr(request, name))
        for name in request.role.folded_args
    )
    return canonical_digest(
        (
            "cubie-helper-source",
            request.role.name,
            request.variant.value,
            system.fn_hash,
            system.compile_settings.operation_ordering,
            request.stage_coefficients,
            request.stage_nodes,
            selection,
            folded,
        )
    )


def helper_member_hash(source_hash: str, canonical_args: tuple) -> str:
    """Return the cache key for one bound solver-helper member.

    Parameters
    ----------
    source_hash
        Generated-source digest from :func:`helper_source_hash`.
    canonical_args
        Tuple of ``(name, value)`` factory-binding pairs.

    Returns
    -------
    str
        Canonical hex digest used to key ``ODECache.helpers.members``.
    """
    return canonical_digest(
        ("cubie-helper-member", source_hash, canonical_args)
    )

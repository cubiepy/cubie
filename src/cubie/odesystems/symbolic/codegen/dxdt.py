"""Emit CUDA ``dxdt`` and observables factory code from equations.

Published Functions
-------------------
:func:`generate_dxdt_fac_code`
    Return Python source defining the ``dxdt`` CUDA factory function.

:func:`generate_observables_fac_code`
    Return Python source defining the observables CUDA factory function.

:func:`generate_evaluate_inv_mass_f_code`
    Return Python source defining a factory that computes
    ``out = M**-1 @ f(state, t)``.

:func:`generate_dxdt_lines`
    Return the CUDA assignment lines for ``dx/dt``.

:func:`generate_observables_lines`
    Return the CUDA assignment lines for observables.

See Also
--------
:class:`~cubie.odesystems.SymbolicODE`
    System class through which cubie calls these generators in
    :meth:`~cubie.odesystems.SymbolicODE.build`.
:mod:`cubie.odesystems.symbolic.engine`
    Expression engine used for IR transforms and CUDA printing.
:class:`~cubie.odesystems.symbolic.odefile.ODEFile`
    Disk cache where cubie stores and imports generated factory modules.
"""

from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.engine.adapter import system_ir
from cubie.odesystems.symbolic.engine.assignments import (
    cse_and_stack,
    prune_unused,
    topological_sort,
)
from cubie.odesystems.symbolic.engine.printer import (
    print_cuda_multiple,
)
from cubie._env import operation_ordering_default
from cubie.odesystems.symbolic.parsing import ParsedEquations
from cubie.odesystems.layout import SystemLayout
from cubie.time_logger import default_timelogger

from cubie.odesystems.symbolic.codegen._matrix_utils import (
    mass_matrix_is_identity,
)

# Register timing events for codegen functions
# Module-level registration required since codegen functions return code
# strings rather than cacheable objects that could auto-register
default_timelogger.register_event(
    "codegen_generate_dxdt_fac_code", "codegen",
    "Codegen time for generate_dxdt_fac_code")
default_timelogger.register_event(
    "codegen_generate_observables_fac_code", "codegen",
    "Codegen time for generate_observables_fac_code")
default_timelogger.register_event(
    "codegen_generate_evaluate_inv_mass_f_code", "codegen",
    "Codegen time for generate_evaluate_inv_mass_f_code")

DXDT_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED DXDT FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated dxdt factory."""\n'
    "    \n"
    "    @cuda.jit(\n"
    "        # (precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision),\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def dxdt(state, parameters, drivers, observables, out, t):\n"
    "    {body}\n"
    "    \n"
    "    return dxdt\n"
)

OBSERVABLES_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED OBSERVABLES FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated observables factory."""\n'
    "    @cuda.jit(\n"
    "        # (precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision),\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def get_observables(state, parameters, drivers, observables, t):\n"
    "    {body}\n"
    "    \n"
    "    return get_observables\n"
)


def generate_dxdt_lines(
    equations: ParsedEquations,
    layout: SystemLayout,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> list[str]:
    """Generate CUDA assignment statements for ``dx/dt`` updates.

    Parameters
    ----------
    equations
        Parsed equations describing the system's ``dx/dt`` assignments.
    layout
        Buffer layout mapping each symbol to its device array slot.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.

    Returns
    -------
    list of str
        CUDA source lines that evaluate the ``dx/dt`` equations.
    """
    sysir = system_ir(equations, layout)
    working_equations = sysir.non_observable_equations()

    if cse:
        processed = cse_and_stack(
            working_equations,
            operation_ordering=operation_ordering,
        )
    else:
        processed = topological_sort(
            working_equations,
            operation_ordering=operation_ordering,
        )

    observable_symbols = sysir.observable_set
    processed = [
        (lhs, rhs)
        for lhs, rhs in processed
        if lhs not in observable_symbols
    ]
    processed = prune_unused(
        processed, output_symbols=sysir.dxdt_symbols
    )

    dxdt_lines = print_cuda_multiple(
        processed,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not dxdt_lines:
        dxdt_lines = ["pass"]
    return dxdt_lines


def generate_observables_lines(
    equations: ParsedEquations,
    layout: SystemLayout,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> list[str]:
    """Generate CUDA assignment statements for observable calculations.

    Parameters
    ----------
    equations
        Parsed equations describing the system's observable assignments.
    layout
        Buffer layout mapping each symbol to its device array slot.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.

    Returns
    -------
    list of str
        CUDA source lines that compute the observables, or ``["pass"]``
        when the system defines no observables.
    """
    # Early return if no observables
    if not layout.observable_names:
        return ["pass"]

    sysir = system_ir(equations, layout)
    working_equations = list(sysir.equations)

    if cse:
        processed = cse_and_stack(
            working_equations,
            operation_ordering=operation_ordering,
        )
    else:
        processed = topological_sort(
            working_equations,
            operation_ordering=operation_ordering,
        )

    # dx/dt outputs are not written by the observables kernel; route
    # them to throwaway locals instead of the out array.
    out_subs = {
        dx_sym: ir.sym(f"_cubie_codegen_dxout_{position + 1}")
        for position, dx_sym in enumerate(sysir.dxdt_symbols)
    }
    memo: dict = {}
    substituted = [
        (
            ir.xreplace(lhs, out_subs, memo),
            ir.xreplace(rhs, out_subs, memo),
        )
        for lhs, rhs in processed
    ]

    observable_targets = [
        sysir.arrayrefs[obs.name] for obs in sysir.observable_symbols
    ]
    substituted = prune_unused(
        substituted,
        output_symbols=list(sysir.observable_symbols)
        + observable_targets,
    )
    obs_lines = print_cuda_multiple(
        substituted,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not obs_lines:
        obs_lines = ["pass"]
    return obs_lines


def generate_dxdt_fac_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    func_name: str = "dxdt_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Emit Python source for a ``dx/dt`` CUDA factory.

    When you call the generated factory with a precision dtype and
    optional ``lineinfo``, cubie returns a compiled CUDA device function
    computing ``dx/dt``.

    Parameters
    ----------
    equations
        Parsed equations describing the system's ``dx/dt`` assignments.
    layout
        Buffer layout mapping each symbol to its device array slot.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.

    Returns
    -------
    str
        Python source code defining the requested factory function.
    """
    default_timelogger.start_event("codegen_generate_dxdt_fac_code")
    dxdt_lines = generate_dxdt_lines(
        equations,
        layout=layout,
        cse=cse,
        operation_ordering=operation_ordering,
    )

    code = DXDT_TEMPLATE.format(
        func_name=func_name,
        body="    " + "\n        ".join(dxdt_lines),
    )
    default_timelogger.stop_event("codegen_generate_dxdt_fac_code")
    return code


INV_MASS_F_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED INVERSE-MASS RHS FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated effective-derivative factory.\n'
    "    Computes out = M**-1 @ f(state, t).\n"
    '    """\n'
    "    \n"
    "    @cuda.jit(\n"
    "        # (precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision[::1],\n"
    "        #  precision),\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def evaluate_inv_mass_f("
    "state, parameters, drivers, observables, out, t):\n"
    "    {body}\n"
    "    \n"
    "    return evaluate_inv_mass_f\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


def generate_evaluate_inv_mass_f_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    M=None,
    func_name: str = "evaluate_inv_mass_f_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Emit Python source for an ``out = M**-1 @ f`` CUDA factory.

    Because the identity is the only invertible mass matrix that
    structural simplification produces, cubie emits the plain ``dx/dt``
    body when ``M`` is ``None`` or an identity matrix, and raises
    ``ValueError`` otherwise.

    Parameters
    ----------
    equations
        Parsed equations describing the system's ``dx/dt`` assignments.
    layout
        Buffer layout mapping each symbol to its device array slot.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.

    Returns
    -------
    str
        Python source code defining the requested factory function.

    Raises
    ------
    ValueError
        If ``M`` has a zero (algebraic residual) row, making ``M**-1``
        undefined.
    """
    default_timelogger.start_event(
        "codegen_generate_evaluate_inv_mass_f_code"
    )
    if not mass_matrix_is_identity(M):
        default_timelogger.stop_event(
            "codegen_generate_evaluate_inv_mass_f_code"
        )
        raise ValueError(
            "The system's mass matrix is singular, so M**-1 cannot "
            "be formed. Explicit Runge-Kutta stages need an "
            "invertible mass matrix; choose an algorithm whose "
            "stages are all implicit."
        )
    lines = generate_dxdt_lines(
        equations,
        layout=layout,
        cse=cse,
        operation_ordering=operation_ordering,
    )

    code = INV_MASS_F_TEMPLATE.format(
        func_name=func_name,
        body="    " + "\n        ".join(lines),
    )
    default_timelogger.stop_event(
        "codegen_generate_evaluate_inv_mass_f_code"
    )
    return code


def generate_observables_fac_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    func_name: str = "observables",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Emit Python source for an observables CUDA factory.

    Parameters
    ----------
    equations
        Parsed equations describing the system's observable assignments.
    layout
        Buffer layout mapping each symbol to its device array slot.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.

    Returns
    -------
    str
        Python source code defining the requested factory function.
    """
    default_timelogger.start_event("codegen_generate_observables_fac_code")

    obs_lines = generate_observables_lines(
        equations,
        layout=layout,
        cse=cse,
        operation_ordering=operation_ordering,
    )

    code = OBSERVABLES_TEMPLATE.format(
        func_name=func_name,
        body="    " + "\n        ".join(obs_lines),
    )
    default_timelogger.stop_event("codegen_generate_observables_fac_code")
    return code

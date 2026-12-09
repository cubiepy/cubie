"""Load CellML 1.0 and 1.1 models into cubie's symbolic ODE framework.

Cubie wraps the vendored :mod:`cubie.vendored.cellmlmanip` package to
parse CellML files and build :class:`~cubie.odesystems.SymbolicODE`
instances.

Published Functions
-------------------
:func:`load_cellml_model`
    Parse a CellML file and return a
    :class:`~cubie.odesystems.SymbolicODE`.

See Also
--------
:class:`~cubie.odesystems.SymbolicODE`
    System class returned by :func:`load_cellml_model`.
:func:`~cubie.odesystems.create_ODE_system`
    Build a system from a Python function, equation strings or SymPy
    expressions.
"""

from cubie.vendored import cellmlmanip

import sympy as sp
from pathlib import Path
import numpy as np
from typing import Iterable, List, Optional
import re
import logging
import warnings

from cubie._utils import PrecisionDType
from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.engine.from_sympy import from_sympy
from cubie.time_logger import default_timelogger
from .cellml_cache import CellMLCache
from .parsed_system import ParsedSystem
from .parser import parse_system

logger = logging.getLogger(__name__)

# Register timing events for cellml import functions
# Module-level registration required for proper event tracking
default_timelogger.register_event(
    "codegen_cellml_load_model", "codegen",
    "Codegen time for cellmlmanip.load_model()"
)
default_timelogger.register_event(
    "codegen_cellml_symbol_conversion", "codegen",
    "Codegen time for converting Dummy symbols to Symbols"
)
default_timelogger.register_event(
    "codegen_cellml_equation_processing", "codegen",
    "Codegen time for processing differential and algebraic equations"
)
default_timelogger.register_event(
    "codegen_cellml_sympy_preparation", "codegen",
    "Codegen time for preparing SymPy equations for parser"
)


def _sanitize_symbol_name(name: str) -> str:
    """Convert a CellML symbol name into a valid Python identifier.

    Cubie replaces ``$`` and ``.`` separators with ``_`` and prefixes
    names that would start with a digit or an underscore followed by a
    digit.
    """
    # Replace $ with _
    name = name.replace('$', '_')

    # Replace . with _
    name = name.replace('.', '_')

    # If name starts with _, check if next char is a digit
    # If so, prepend with 'var_' to make it valid
    if name.startswith('_') and len(name) > 1 and name[1].isdigit():
        name = 'var' + name

    # Ensure name doesn't start with a digit
    if name and name[0].isdigit():
        name = 'var_' + name

    # Replace any remaining invalid characters with _
    name = re.sub(r'[^a-zA-Z0-9_]', '_', name)

    return name


def _find_membrane_voltage(model) -> Optional[sp.Symbol]:
    """Return the state variable identified as membrane voltage.

    Cubie matches the first membrane-component state whose lowercased
    name ends with ``$v`` or contains ``$voltage`` (such as
    ``membrane$V``), so other membrane states such as
    ``membrane$reversal_potential`` are not matched.

    Parameters
    ----------
    model
        A ``cellmlmanip`` model instance.

    Returns
    -------
    sympy.Symbol or None
        The membrane-voltage state variable, or ``None`` when no state
        name matches.
    """
    for state in model.get_state_variables():
        name = str(state).lower()
        if "membrane" in name and (
            name.endswith("$v") or "$voltage" in name
        ):
            return state
    return None


def _remove_fixable_singularities(model, voltage_variable) -> None:
    """Rewrite removable GHK singularities in a CellML model in place.

    Cubie replaces Goldman-Hodgkin-Katz terms of the form
    ``U / (exp(U) - 1)`` with ``cellmlmanip``'s piecewise bridge across
    ``U == 0`` so single-precision implicit solves avoid ``0 / 0``
    errors. When ``voltage_variable`` is ``None``, cubie detects the
    membrane-voltage state from its name, logs it at ``INFO`` level, or
    emits a :class:`UserWarning` and skips the rewrite if none matches.

    Parameters
    ----------
    model
        A ``cellmlmanip`` model instance, mutated in place.
    voltage_variable
        CellML name of the membrane-voltage variable, or ``None`` to
        detect it automatically.

    Raises
    ------
    ValueError
        If an explicit ``voltage_variable`` is not found in ``model``.
    """
    if voltage_variable is None:
        voltage = _find_membrane_voltage(model)
        if voltage is None:
            warnings.warn(
                "fix_singularities is enabled but no membrane voltage "
                "state could be auto-detected; skipping singularity "
                "removal. Pass voltage_variable to apply it.",
                UserWarning,
                stacklevel=3,
            )
            return
        logger.info(
            "fix_singularities: auto-detected membrane voltage '%s'",
            voltage,
        )
    else:
        try:
            voltage = model.get_variable_by_name(voltage_variable)
        except KeyError:
            raise ValueError(
                "Could not resolve membrane voltage variable "
                f"{voltage_variable!r} for singularity removal."
            )
    model.remove_fixable_singularities(voltage)


def load_cellml_model(
    path: str,
    precision: PrecisionDType = np.float32,
    name: Optional[str] = None,
    observables: Optional[List[str]] = None,
    fix_singularities: bool = True,
    voltage_variable: Optional[str] = None,
    show_gui: bool = False,
    swept_parameters: Optional[Iterable[str]] = None,
):
    """Load a CellML 1.0 or 1.1 model as a symbolic ODE system.

    Cubie parses the CellML file into a
    :class:`~cubie.odesystems.SymbolicODE`, turns differential
    equations into states (keeping the model's initial values), turns
    constant algebraic variables into parameters, and evaluates
    expression-based algebraic variables as intermediate values unless
    you list them in ``observables``. Cubie converts CellML's
    ``component$variable`` names into ``component_variable``
    identifiers.

    Parameters
    ----------
    path
        Path to a ``.cellml`` file as a string.
    precision
        Floating-point precision for compiled kernels: ``np.float32``
        (default) or ``np.float64``.
    name
        Name for the system. If you omit it, cubie uses the filename
        without its ``.cellml`` extension.
    observables
        Sanitised variable names (``component_variable``) whose
        trajectories you want to record.
    fix_singularities
        When ``True`` (default), cubie rewrites removable
        Goldman-Hodgkin-Katz singularities of the form
        ``U / (exp(U) - 1)`` before building the system so implicit
        solves avoid ``0 / 0`` errors.
    voltage_variable
        CellML name (for example ``"membrane$V"``) of the
        membrane-voltage variable used when rewriting singularities. If
        you omit it while ``fix_singularities`` is ``True``, cubie
        detects the voltage state from the model's names and skips the
        rewrite with a warning if none matches. Ignored when
        ``fix_singularities`` is ``False``.
    show_gui
        When ``True``, cubie opens an interactive editor so you can
        inspect and adjust parameter values and initial states before
        building the system. You need ``qtpy`` and a Qt binding
        installed to use the editor. Default is ``False``.
    swept_parameters
        Names of the parameters that vary across the runs of a batch.
        Cubie compiles every other parameter into the GPU code at its
        default value, or compiles all parameters in when you omit
        ``swept_parameters``. Passing your swept parameters here avoids
        re-specialising the system on the first solve.

    Returns
    -------
    SymbolicODE
        Parsed ODE system ready to pass to :func:`~cubie.solve_ivp` or
        :class:`~cubie.Solver`.

    Raises
    ------
    TypeError
        If ``path`` is not a string.
    FileNotFoundError
        If the CellML file does not exist.
    ValueError
        If ``path`` does not end with ``.cellml``, if the model uses
        more than one independent variable in derivatives, or if you
        pass a ``voltage_variable`` that is not in the model.

    Examples
    --------
    Load a CellML model and integrate it with its default initial
    states and parameters:

    >>> from cubie import load_cellml_model, solve_ivp
    >>> system = load_cellml_model("beeler_reuter_model_1977.cellml")
    >>> result = solve_ivp(system, duration=100.0)
    """
    # Validate input type
    if not isinstance(path, str):
        raise TypeError(
            f"path must be a string, got {type(path).__name__}"
        )

    # Validate file existence
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"CellML file not found: {path}")

    # Validate file extension
    if not path.endswith('.cellml'):
        raise ValueError(
            f"File must have .cellml extension, got: {path}"
        )

    # Use filename as default name if not provided
    if name is None:
        name = path_obj.stem

    # When no GUI is requested, check the cache early to skip the
    # expensive cellmlmanip parse entirely.  When the GUI is active
    # the cache check must wait until after user edits.
    parsed_system = None
    if not show_gui:
        cache = CellMLCache(model_name=name, cellml_path=path)
        args_hash = cache.compute_cache_key(
            observables, name,
            fix_singularities=fix_singularities,
            voltage_variable=voltage_variable,
        )
        parsed_system = _cached_parsed_system(cache, args_hash, name)
    if parsed_system is None:
        parsed_system = _parse_model(
            path, name, observables, fix_singularities, voltage_variable,
            show_gui,
        )

    # Import here because symbolicODE imports the parsing package,
    # which imports this module.
    from cubie.odesystems.symbolic.symbolicODE import SymbolicODE

    return SymbolicODE(
        parsed_system,
        precision,
        name=name,
        swept_parameters=swept_parameters,
    )


def _parse_model(
    path: str,
    name: str,
    observables: Optional[List[str]],
    fix_singularities: bool,
    voltage_variable: Optional[str],
    show_gui: bool,
) -> ParsedSystem:
    """Parse a CellML file into a parsed system and cache it.

    When the values edited in the GUI match a cached entry, cubie
    returns the cached parsed system without parsing.

    Parameters
    ----------
    path, name, observables
        As in :func:`load_cellml_model`.
    fix_singularities, voltage_variable, show_gui
        As in :func:`load_cellml_model`.

    Returns
    -------
    ParsedSystem
        The parsed model, with every parameter left as a symbol.
    """
    default_timelogger.start_event("codegen_cellml_load_model")
    model = cellmlmanip.load_model(path)
    if fix_singularities:
        # Rewrite removable GHK singularities before extracting
        # equations so the fix flows through parsing and codegen.
        _remove_fixable_singularities(model, voltage_variable)
    raw_states = list(model.get_state_variables())
    raw_derivatives = list(model.get_derivatives())
    default_timelogger.stop_event("codegen_cellml_load_model")

    # Extract state defaults and units.
    initial_values = {}
    state_units = {}

    default_timelogger.start_event("codegen_cellml_symbol_conversion")
    # Map CellML symbols to valid SymPy names. Rebuilding the SymPy
    # expression exposes equivalent terms before IR conversion.
    dummy_to_symbol = {}
    for raw_state in raw_states:
        clean_name = _sanitize_symbol_name(raw_state.name)
        dummy_to_symbol[raw_state] = sp.Symbol(clean_name)

        # Read the optional initial value.
        if (
            hasattr(raw_state, 'initial_value')
            and raw_state.initial_value is not None
        ):
            initial_values[clean_name] = float(raw_state.initial_value)

        # cellmlmanip Variables always have units
        state_units[clean_name] = str(raw_state.units)

    # Collect units for the remaining symbols.
    all_symbol_units = {}

    # Map the single derivative variable to ``t``.
    time_variable = None
    if raw_derivatives:
        independent_variables = set()
        for derivative in raw_derivatives:
            if hasattr(derivative, "args") and len(derivative.args) > 1:
                independent_variables.add(derivative.args[1][0])
        if len(independent_variables) > 1:
            raise ValueError(
                "CellML model uses multiple independent variables in "
                "derivatives; CuBIE requires a single shared time "
                "variable."
            )
        if independent_variables:
            time_variable = next(iter(independent_variables))
            dummy_to_symbol[time_variable] = sp.Symbol("t", real=True)

    # Convert remaining symbols, including numeric quantities.
    for eq in model.equations:
        for atom in eq.atoms(sp.Dummy):
            if atom not in dummy_to_symbol:
                clean_name = _sanitize_symbol_name(atom.name)

                if atom.name.startswith('_'):
                    try:
                        value = float(atom.name[1:])
                        if value == int(value):
                            dummy_to_symbol[atom] = sp.Integer(int(value))
                        else:
                            dummy_to_symbol[atom] = sp.Float(value)
                        continue
                    except (ValueError, IndexError):
                        pass

                dummy_to_symbol[atom] = sp.Symbol(clean_name)

                # cellmlmanip Variables and Quantities always have
                # units
                all_symbol_units[clean_name] = str(atom.units)
    default_timelogger.stop_event("codegen_cellml_symbol_conversion")

    default_timelogger.start_event("codegen_cellml_equation_processing")
    # Replace symbols, then convert all equations with one shared memo.
    convert_memo = {}
    dxdt_equations = []
    algebraic_pairs = []
    for eq in model.equations:
        rhs_ir = from_sympy(
            eq.rhs.xreplace(dummy_to_symbol), convert_memo
        )
        if eq.lhs in raw_derivatives:
            state_name = str(dummy_to_symbol[eq.lhs.args[0]])
            dxdt_equations.append((ir.sym(f"d{state_name}"), rhs_ir))
        else:
            algebraic_pairs.append(
                (
                    from_sympy(
                        eq.lhs.xreplace(dummy_to_symbol),
                        convert_memo,
                    ),
                    rhs_ir,
                )
            )
    default_timelogger.stop_event("codegen_cellml_equation_processing")

    default_timelogger.start_event("codegen_cellml_sympy_preparation")

    parameters_dict = {}
    parameter_units = {}
    algebraic_equation_tuples = []
    observable_units = {}

    for lhs_ir, rhs_ir in algebraic_pairs:
        if isinstance(rhs_ir, ir.Num):
            var_name = str(lhs_ir.name)
            parameters_dict[var_name] = float(rhs_ir.value)
            if var_name in all_symbol_units:
                parameter_units[var_name] = all_symbol_units[var_name]
        else:
            algebraic_equation_tuples.append((lhs_ir, rhs_ir))

            lhs_name = lhs_ir.name
            if lhs_name in all_symbol_units:
                observable_units[lhs_name] = all_symbol_units[lhs_name]

    all_equations = dxdt_equations + algebraic_equation_tuples

    if observables:
        for obs in observables:
            if obs not in observable_units and obs in all_symbol_units:
                observable_units[obs] = all_symbol_units[obs]

    default_timelogger.stop_event("codegen_cellml_sympy_preparation")

    # ---- Pre-parse GUI (before cache key) ----
    # Edited values reach the cache key and codegen output.
    if show_gui:
        # no cover: start
        from cubie.gui.parameters_editor import edit_pre_parse_dicts

        parameters_dict, initial_values = edit_pre_parse_dicts(
            parameters_dict,
            initial_values,
            parameter_units=parameter_units,
            state_units=state_units,
        )
        # no cover: end

    # ---- Cache check (incorporates GUI choices) ----
    # Initialize cache manager with argument-based cache keys
    cache = CellMLCache(model_name=name, cellml_path=path)
    args_hash = cache.compute_cache_key(
        observables, name,
        fix_singularities=fix_singularities,
        voltage_variable=voltage_variable,
        parameter_values=parameters_dict if show_gui else None,
        initial_values=initial_values if show_gui else None,
    )
    cached = _cached_parsed_system(cache, args_hash, name)
    if cached is not None:
        return cached

    # ---- Cache miss: parse from source ----
    # Register parsing event (same as SymbolicODE.create)
    default_timelogger.register_event(
        "symbolic_ode_parsing",
        "codegen",
        "Codegen time for symbolic ODE parsing",
    )

    # Parse equations into structured components
    default_timelogger.start_event("symbolic_ode_parsing")
    parsed_system = parse_system(
        dxdt=all_equations,
        states=initial_values if initial_values else None,
        observables=observables,
        parameters=parameters_dict if parameters_dict else None,
        drivers=None,
        user_functions=None,
        strict=False,
        state_units=state_units if state_units else None,
        parameter_units=parameter_units if parameter_units else None,
        observable_units=observable_units if observable_units else None,
        driver_units=None,
    )
    default_timelogger.stop_event("symbolic_ode_parsing")

    # Save to cache
    cache.save_to_cache(
        args_hash=args_hash, parsed_system=parsed_system, name=name
    )

    return parsed_system


def _cached_parsed_system(
    cache: CellMLCache, args_hash: str, name: str
) -> Optional[ParsedSystem]:
    """Return the cached parsed system, or ``None`` on a miss.

    Parameters
    ----------
    cache
        The model's :class:`CellMLCache`.
    args_hash
        Cache key for the loading arguments.
    name
        Model name, for the log message.

    Returns
    -------
    ParsedSystem or None
        The cached parsed system, or ``None`` when the cache holds no
        valid entry for ``args_hash``.
    """
    if not cache.cache_valid(args_hash):
        return None
    cached_data = cache.load_from_cache(args_hash)
    if cached_data is None:
        return None
    default_timelogger.print_message(
        f"Loaded {name} from CellML cache (config: {args_hash[:8]})"
    )
    return cached_data["parsed_system"]

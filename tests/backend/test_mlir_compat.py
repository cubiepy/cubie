"""Tests for AST lookup guards in ``cubie.backend._mlir_compat``."""

import ast
import importlib.util
import linecache

import numpy as np
from numba_cuda_mlir import ast_transforms as _ast_transforms
from numba_cuda_mlir.ast_transforms import apply_ast_transforms
from numba_cuda_mlir.ast_transforms import common as _ast_common

from cubie.backend._mlir_compat import reads_parameters
from cubie.odesystems.symbolic.codegen.lu_solver import LU_SOLVE_TEMPLATE


def _generated_lu_source(leading_blank_lines=0):
    """Build a module source string from ``LU_SOLVE_TEMPLATE``.

    Parameters
    ----------
    leading_blank_lines
        Number of empty lines cubie prepends before the header.

    Returns
    -------
    str
        Python module source containing one generated LU factory.
    """
    header = (
        "\n" * leading_blank_lines
        + "from numba_cuda_mlir.types import int32\n"
        + "from cubie.backend.jit import get_jit_kwargs\n"
        + "from cubie._cudasim_extensions import cuda\n"
    )
    return header + LU_SOLVE_TEMPLATE.format(
        func_name="lu_solve_factory",
        eval_point="stage",
        body="        x[0] = rhs[0]",
        lu_nnz=1,
    )


def _load_module(path, name):
    """Load a temporary Python file as a fresh module.

    Parameters
    ----------
    path
        Path to the Python source file to execute.
    name
        Module name assigned to the loaded spec.

    Returns
    -------
    ModuleType
        Executed module object loaded from ``path``.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_get_function_ast_parses_generated_lu_helper(tmp_path):
    """Verify cubie parses valid generated LU functions into an AST."""
    module_path = tmp_path / "gen_lu_valid.py"
    module_path.write_text(_generated_lu_source(0), encoding="utf-8")
    module = _load_module(module_path, "gen_lu_valid")
    pyfunc = module.lu_solve_factory(np.float32).py_func

    assert isinstance(_ast_common.get_function_ast(pyfunc), ast.Module)
    assert isinstance(_ast_transforms.get_function_ast(pyfunc), ast.Module)
    assert reads_parameters(pyfunc) is False


def test_get_function_ast_returns_none_on_stale_lu_docstring_lines(tmp_path):
    """Verify cubie returns ``None`` for stale LU docstring lines."""
    module_path = tmp_path / "gen_lu_shifted.py"
    module_path.write_text(_generated_lu_source(0), encoding="utf-8")
    module = _load_module(module_path, "gen_lu_shifted")
    pyfunc = module.lu_solve_factory(np.float32).py_func

    # Shift the file by four lines into the factory docstring.
    module_path.write_text(_generated_lu_source(4), encoding="utf-8")
    linecache.checkcache(str(module_path))
    lines = linecache.getlines(str(module_path))
    assert "Pivots are structurally nonzero" in lines[
        pyfunc.__code__.co_firstlineno - 1
    ]

    assert _ast_common.get_function_ast(pyfunc) is None
    assert _ast_transforms.get_function_ast(pyfunc) is None
    assert reads_parameters(pyfunc) is False
    transformed, source = apply_ast_transforms(
        pyfunc, {"experimental_ast_transforms": True}
    )
    assert transformed is pyfunc
    assert source is None


def test_get_function_ast_returns_none_on_mismatched_definition(tmp_path):
    """Verify cubie returns ``None`` for a mismatched function name."""
    module_path = tmp_path / "mismatched_def.py"
    module_path.write_text(
        "def target_fn(x):\n    return x\n",
        encoding="utf-8",
    )
    module = _load_module(module_path, "mismatched_def")
    target_fn = module.target_fn

    module_path.write_text(
        "def other_fn(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    linecache.checkcache(str(module_path))

    assert _ast_common.get_function_ast(target_fn) is None
    assert _ast_transforms.get_function_ast(target_fn) is None
    assert reads_parameters(target_fn) is False


def test_reads_parameters_detects_consteval_parameter():
    """Verify ``reads_parameters`` detects parameters in ``consteval``."""

    def uses_param(x):
        return consteval(x)  # noqa: F821

    def ignores_param(x):
        return consteval(1 + 2)  # noqa: F821

    assert reads_parameters(uses_param) is True
    assert reads_parameters(ignores_param) is False

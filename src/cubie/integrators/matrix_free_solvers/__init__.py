"""Linear and nonlinear solver factories for implicit integrators.

Cubie uses these CUDA device-function factories in
:mod:`cubie.integrators` to solve the linear and nonlinear stage
equations of implicit and Rosenbrock-W integration steps.
"""

from cubie.result_codes import CUBIE_RESULT_CODES
from .base_solver import (
    MatrixFreeSolver,
    MatrixFreeSolverConfig,
)
from .linear_solver_base import (
    IterativeLinearSolverBase,
    IterativeLinearSolverConfig,
    LinearSolverBase,
    LinearSolverBaseConfig,
    LinearSolverCache,
)
from .linear_solver import (
    MRLinearSolver,
    MRLinearSolverConfig,
)
from .bicgstab_solver import (
    BiCGSTABSolver,
    BiCGSTABSolverConfig,
)
from .lu_solver import (
    LUSolver,
    LUSolverConfig,
)
from .newton_krylov import (
    NewtonKrylov,
    NewtonKrylovConfig,
    NewtonKrylovCache,
)


__all__ = [
    "IterativeLinearSolverBase",
    "IterativeLinearSolverConfig",
    "LinearSolverBase",
    "LinearSolverBaseConfig",
    "LinearSolverCache",
    "MRLinearSolver",
    "MRLinearSolverConfig",
    "BiCGSTABSolver",
    "BiCGSTABSolverConfig",
    "LUSolver",
    "LUSolverConfig",
    "MatrixFreeSolver",
    "MatrixFreeSolverConfig",
    "NewtonKrylov",
    "NewtonKrylovConfig",
    "NewtonKrylovCache",
    "CUBIE_RESULT_CODES",
]

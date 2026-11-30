"""Single-trajectory ODE and DAE integration components.

:class:`~cubie.integrators.SingleIntegratorRun.SingleIntegratorRun`
assembles a CUDA integration loop from an algorithm step, step
controller, output handler, DAE initialiser, and starting-step
estimator configured through
:class:`~cubie.integrators.IntegratorRunSettings.IntegratorRunSettings`.

Subpackages
-----------
algorithms
    Explicit, diagonally implicit, fully implicit, and Rosenbrock-W
    step factories and their Butcher tableaus.
loops
    CUDA loop factories that drive integration steps, manage working
    memory layouts, and invoke output callbacks.
matrix_free_solvers
    Direct and matrix-free linear and nonlinear solver factories used
    by implicit algorithms.
step_control
    Fixed and adaptive step-size controller factories.

Notes
-----
:class:`~cubie.result_codes.CUBIE_RESULT_CODES` (re-exported here and
from :mod:`cubie`) defines the per-run status flags that device
functions OR into the status word. Cubie reports iteration counts
separately through the ``counters`` output array.
"""

from cubie.result_codes import CUBIE_RESULT_CODES
from cubie.integrators.SingleIntegratorRun import SingleIntegratorRun
from cubie.integrators.algorithms import (
    BackwardsEulerPCStep,
    BackwardsEulerStep,
    CrankNicolsonStep,
    ExplicitEulerStep,
    ExplicitStepConfig,
    ImplicitStepConfig,
    get_algorithm_step,
)
from cubie.integrators.loops import IVPLoop
from cubie.integrators.matrix_free_solvers import (
    MRLinearSolver,
    MRLinearSolverConfig,
    LinearSolverCache,
    BiCGSTABSolver,
    BiCGSTABSolverConfig,
    NewtonKrylov,
    NewtonKrylovConfig,
    NewtonKrylovCache,
)
from cubie.integrators.step_control import (
    AdaptiveIController,
    AdaptivePIController,
    AdaptivePIDController,
    FixedStepController,
    GustafssonController,
    get_controller,
)


__all__ = [
    "SingleIntegratorRun",
    "CUBIE_RESULT_CODES",
    "get_algorithm_step",
    "ExplicitStepConfig",
    "ImplicitStepConfig",
    "ExplicitEulerStep",
    "BackwardsEulerStep",
    "BackwardsEulerPCStep",
    "CrankNicolsonStep",
    "IVPLoop",
    "MRLinearSolver",
    "MRLinearSolverConfig",
    "LinearSolverCache",
    "BiCGSTABSolver",
    "BiCGSTABSolverConfig",
    "NewtonKrylov",
    "NewtonKrylovConfig",
    "NewtonKrylovCache",
    "AdaptiveIController",
    "AdaptivePIController",
    "AdaptivePIDController",
    "FixedStepController",
    "GustafssonController",
    "get_controller",
]

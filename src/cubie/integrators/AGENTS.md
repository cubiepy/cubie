<!-- Parent: ../AGENTS.md -->

# integrators

## Purpose
In `cubie.integrators`, cubie builds the **complete integrator for a single
thread / system — nothing here is batched** (batching lives in
`batchsolving/`). Through `SingleIntegratorRunCore` (the composition root),
cubie constructs the algorithm step, step controller, output functions, DAE
initialiser, starting-step estimator, and CUDA loop, wires their compiled
device functions and data together, and injects those products into the
children that need them. In `SingleIntegratorRun`, cubie adds read-only
inspection properties over `SingleIntegratorRunCore`. Here cubie also defines
the scaled error-norm factories (`ScaledNorm`) and
re-exports the kernel-level status vocabulary `CUBIE_RESULT_CODES` from
`cubie/result_codes.py`.

See `CUDAFactory` (repo root) for the build/cache/`update`, buffer-registry, and
attrs-config mechanics. Subsystems (`algorithms`, `loops`,
`matrix_free_solvers`, `step_control`) each have their own `AGENTS.md`.

## Key Files
| File | Description |
|------|-------------|
| `SingleIntegratorRun.py` | `SingleIntegratorRun(SingleIntegratorRunCore)`: read-only properties exposing compiled loop products, memory sizing, controller bounds, and output metadata for `BatchSolverKernel`. Cubie also defines `regular_event_count` here. No `build()` override. |
| `SingleIntegratorRunCore.py` | `SingleIntegratorRunCore(CUDAFactory)`, where cubie builds `_output_functions`, `_algo_step`, `_step_controller`, `_dae_initialiser`, `_starting_step`, and `_loop`. In `update()`, cubie forwards the flat settings and child inputs to each child factory and recaptures `loop_fn`. Through `optimisation_candidates`, cubie forwards the algorithm step's candidates. Cubie also defines `SingleIntegratorRunCache` here for `loop_fn`. |
| `IntegratorRunSettings.py` | `IntegratorRunSettings(CUDAFactoryConfig)`: `algorithm`, `tableau`, `step_controller`, `precision`, `drivers_fn`, `driver_derivative_fn`, and the captured `loop_fn`. |
| `norms.py` | CUDA factories for mean-squared scaled vector norms (`ScaledNorm`, `TiledScaledNorm`, `CorrectionNorm`, `DIRKCorrectionNorm`, `FIRKCorrectionNorm`, `TwoRefMaskedScaledNorm`). In every config, cubie floors `atol` at `ATOL_FLOOR` (`1e-16`) per entry on the host with a `UserWarning`, and in `CorrectionNormConfig`, cubie floors nonzero `rtol` entries at 4 ULPs. |
| `stage_predictors.py` | `DenseStagePredictor(CUDAFactory)`, where cubie compiles an in-place read-ahead of a stage-major increment vector to warm-start the next step's Newton solves and precomputes step-size-ratio polynomials from the tableau on the host. Cubie also defines `dense_predictor_matrix`, `dense_predictor_ratio_coefficients`, `tableau_supports_dense_prediction`, and `MAX_NODE_AMPLIFICATION_RATIO` here, and attaches one as a buffer-registry child of FIRK and DIRK steps. |
| `dae_initialiser.py` | `DAEInitialiser(CUDAFactory)`, where cubie compiles a one-shot consistent-initialisation solve at loop entry before the `t0` save, running a damped Newton solver (fixed cap `INIT_NEWTON_MAX_ITERS=50`, up to `INIT_MAX_BACKTRACKS=12` halvings) over a direct LU linear solver. In `SingleIntegratorRunCore`, cubie always builds it from the algorithm step's `settings_dict`, and compiles a no-op with zero-size buffers for non-DAE systems or when `dae_initialisation="none"`. Modes (`DAE_INITIALISATION_MODES`): `"brown"` (default, correcting only the algebraic components), `"shampine"` (one backward-Euler solve of `initial_step`), and `"none"`. When initialisation fails, cubie leaves the state unchanged, sets `DAE_INITIALISATION_FAILED` in the status bits, and ends the run at the `t0` save. |
| `starting_step.py` | `StartingStepEstimator(CUDAFactory)`, where cubie compiles `starting_step_fn` (Hairer's starting-step estimate) for an adaptive controller given no `dt` (`estimates_dt`), or leaves `starting_step_fn` as `None`. Cubie accepts the solver settings listed in `ALL_STARTING_STEP_PARAMETERS`. |
| `__init__.py` | Package API re-exports (`SingleIntegratorRun`, `CUBIE_RESULT_CODES`, `IVPLoop`, `get_algorithm_step`, `get_controller`, and explicit/implicit step, matrix-free solver, and step-controller classes). |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `algorithms/` | Step-function factories + `get_algorithm_step()` (see `algorithms/AGENTS.md`). |
| `loops/` | `IVPLoop` and `ODELoopConfig` (see `loops/AGENTS.md`). |
| `matrix_free_solvers/` | Matrix-free iterative linear solvers, direct sparse LU solver, and Newton--Krylov nonlinear solver (see `matrix_free_solvers/AGENTS.md`). |
| `step_control/` | Fixed/adaptive step-size controllers + `get_controller()` (see `step_control/AGENTS.md`). |

## CUBIE_RESULT_CODES
The kernel status word is `CUBIE_RESULT_CODES(IntFlag)` (`cubie/result_codes.py`,
re-exported here and from `cubie`). Cubie captures its values as closure
constants in device functions and ORs them into the status:
`SUCCESS=0`, `MAX_NEWTON_ITERATIONS_EXCEEDED=2`, `MAX_LINEAR_ITERATIONS_EXCEEDED=4`,
`STEP_TOO_SMALL=8` (controller reject at minimum step), `DT_EFF_EFFECTIVELY_ZERO=16` and
`MAX_LOOP_ITERS_EXCEEDED=32` (reserved, never set), `STAGNATION=64` (cubie made no
progress in the integration loop), `BICGSTAB_BREAKDOWN=128`, `NEWTON_DIVERGENCE=256`,
`DAE_INITIALISATION_FAILED=1024` (when the `t0` consistent-initialisation solve
fails, cubie ends the run at the `t0` save with the solver bits also set). Cubie
writes iteration counts to the `counters` array, never the status word. On the
host, decode status words with `cubie.result_codes.decode_status_codes`
(`SolveResult.status_messages`).

## Component assembly (`SingleIntegratorRunCore`)
In `SingleIntegratorRunCore`, cubie resolves no defaults and accepts one flat
settings dict. In `system_inputs(system, ...)` on each child class, you declare
what cubie reads from the system (sizes, precision, products, mass flags).
Construction order:
1. `IntegratorRunSettings` (`algorithm`, `tableau`, `step_controller`, driver
   functions, compile flags).
2. `OutputFunctions` from the output keys and its system inputs.
3. The step named by `algorithm`, from the settings, its system inputs, the
   driver evaluators and `is_adaptive`. Cubie raises `ValueError` if you pair an
   explicit step with a mass-matrix system.
4. The controller named by `step_controller`, given the step's order.
5. `DAEInitialiser` from the step's `settings_dict`. For a no-op initialiser,
   cubie registers zero-size buffers.
6. `StartingStepEstimator` from the settings, its system inputs and the step's
   and controller's products.
7. `IVPLoop` from the loop keys plus `_loop_inputs()` (the children's
   products). Cubie registers the step, controller, initialiser and estimator
   under the loop and captures `loop_fn`.

In `SingleIntegratorRunCore._update`, cubie updates its own config, forwards
the settings and child inputs to each child factory, and recaptures `loop_fn`.
When `algorithm`, `tableau`, or the state count changes, cubie rebuilds the
step by comparing the three against the values it built the step from and
calling `get_algorithm_step` to resolve the name and tableau. When
`step_controller` changes, cubie rebuilds the controller from `init_kwargs`
plus the update. In `Solver`, cubie updates the system before running this
chain. In `SingleIntegratorRunCore.build()`, cubie returns `loop_fn`, and in
`SingleIntegratorRunCore.settings_dict`, cubie merges the settings from every
child factory.

## Dependencies
### Internal
- `cubie.CUDAFactory`
- `cubie.buffer_registry`
- `cubie._utils` (`PrecisionDType`, `unpack_dict_values`, `build_config`,
  tolerance validators, `tol_converter`)
- `cubie._cudasim_extensions`
- `cubie.backend`
- `cubie.odesystems.ODEData` (`SystemSizes`) and `baseODE` (`TYPE_CHECKING`)
- `cubie.outputhandling` (`OutputFunctions`, `OutputCompileFlags`)
- The four integrators subpackages
### External
- `numba` (`cuda.jit`, `uint32`, `from_dtype`)
- `numpy`
- `attrs`

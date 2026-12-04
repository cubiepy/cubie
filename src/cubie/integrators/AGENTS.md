<!-- Parent: ../AGENTS.md -->

# integrators

## Purpose
The integration layer: it contains the **complete integrator for a single thread /
system — nothing here is batched** (batching lives in `batchsolving/`).
`SingleIntegratorRunCore` is the **composition/glue layer** (a composition root): it
instantiates the algorithm step, step controller, output functions, and CUDA loop, wires
their compiled device functions and data together, and injects the composed objects into
the children that need them; `SingleIntegratorRun` adds read-only properties over it. The
directory also provides a general scaled error-norm utility (`ScaledNorm`). The
kernel-level status vocabulary is the package-central `CUBIE_RESULT_CODES`
(`cubie/result_codes.py`), re-exported here.

See `CUDAFactory` (repo root) for the build/cache/`update`, buffer-registry, and
attrs-config mechanics. Subsystems (algorithms, loops, matrix_free_solvers, step_control)
each have their own `AGENTS.md`.

## Key Files
| File | Description |
|------|-------------|
| `SingleIntegratorRun.py` | `SingleIntegratorRun(SingleIntegratorRunCore)`: read-only properties exposing compiled loop artifacts, memory sizing, controller bounds, and output metadata to `BatchSolverKernel`. Also defines `regular_event_count`. No `build()` override. |
| `SingleIntegratorRunCore.py` | `SingleIntegratorRunCore(CUDAFactory)` owns `_output_functions`, `_algo_step`, `_step_controller`, `_dae_initialiser`, `_starting_step`, and `_loop`. In `update()`, it forwards the flat settings and child inputs to each child factory and recaptures `loop_fn`. Its `optimisation_candidates` property forwards the algorithm step's candidates. Also defines `SingleIntegratorRunCache` (holds `loop_fn`). |
| `IntegratorRunSettings.py` | `IntegratorRunSettings(CUDAFactoryConfig)`: `algorithm`, `tableau`, `step_controller`, `precision`, `drivers_fn`, `driver_derivative_fn`, and the captured `loop_fn`. |
| `norms.py` | CUDA factories for mean-squared scaled vector norms (`ScaledNorm`, `TiledScaledNorm`, `CorrectionNorm`, `DIRKCorrectionNorm`, `FIRKCorrectionNorm`, `TwoRefMaskedScaledNorm`); every config floors `atol` at `ATOL_FLOOR` (`1e-16`) per entry on the host with a `UserWarning`, and `CorrectionNormConfig` floors nonzero `rtol` entries at 4 ULPs. |
| `stage_predictors.py` | `DenseStagePredictor(CUDAFactory)`: compiles an in-place read-ahead of a stage-major increment vector to warm-start the next step's Newton solves; precomputes step-size-ratio polynomials from the tableau on the host. Exposes `dense_predictor_matrix`, `dense_predictor_ratio_coefficients`, `tableau_supports_dense_prediction`, and `MAX_NODE_AMPLIFICATION_RATIO`. FIRK and DIRK own one as a buffer-registry child. |
| `dae_initialiser.py` | `DAEInitialiser(CUDAFactory)` compiles a one-shot consistent-initialisation solve at loop entry before the `t0` save, running a damped Newton solver (fixed cap `INIT_NEWTON_MAX_ITERS=50`, up to `INIT_MAX_BACKTRACKS=12` halvings) over a direct LU linear solver. `SingleIntegratorRunCore` always constructs it from the algorithm step's `settings_dict`, and `DAEInitialiser` compiles a no-op with zero-size buffers for non-DAE systems or when `dae_initialisation="none"`. Modes (`DAE_INITIALISATION_MODES`): `"brown"` (default, correcting only the algebraic components), `"shampine"` (one backward-Euler solve of `initial_step`), and `"none"`. When initialisation fails, cubie leaves the state unchanged, sets `DAE_INITIALISATION_FAILED` in the status bits, and ends the run at the `t0` save. |
| `starting_step.py` | `StartingStepEstimator(CUDAFactory)` compiles `starting_step_fn`, Hairer's starting-step estimate, for an adaptive controller given no `dt` (`estimates_dt`); otherwise `starting_step_fn` is `None`. Accepts the Solver settings listed in `ALL_STARTING_STEP_PARAMETERS`. |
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
re-exported here and from `cubie`); device functions capture its values as closure
constants and OR them into their status:
`SUCCESS=0`, `MAX_NEWTON_ITERATIONS_EXCEEDED=2`, `MAX_LINEAR_ITERATIONS_EXCEEDED=4`,
`STEP_TOO_SMALL=8` (controller reject at minimum step), `DT_EFF_EFFECTIVELY_ZERO=16` and
`MAX_LOOP_ITERS_EXCEEDED=32` (reserved, never set), `STAGNATION=64` (loop made no
progress), `BICGSTAB_BREAKDOWN=128`, `NEWTON_DIVERGENCE=256`,
`DAE_INITIALISATION_FAILED=1024` (the t0 consistent-initialisation solve failed; the run
ends at the t0 save with the solver bits also set). Iteration counts go in the
`counters` array, never the status word. Host-side, decode with
`cubie.result_codes.decode_status_codes` (`SolveResult.status_messages`).

## Component assembly (`SingleIntegratorRunCore`)
The core resolves nothing; it takes one flat settings dict. Each child class declares
`system_inputs(system, ...)`, what it reads from the system (sizes, precision, products,
mass flags). Construction order:
1. `IntegratorRunSettings` (`algorithm`, `tableau`, `step_controller`, driver functions,
   compile flags).
2. `OutputFunctions` from the output keys and its system inputs.
3. The step named by `algorithm`, from the settings, its system inputs, the driver
   evaluators and `is_adaptive`; an explicit step on a mass-matrix system raises.
4. The controller named by `step_controller`, given the step's order.
5. `DAEInitialiser` from the step's `settings_dict`. A no-op initialiser registers
   zero-size buffers.
6. `StartingStepEstimator` from the settings, its system inputs and the step's and
   controller's products.
7. `IVPLoop` from the loop keys plus `_loop_inputs()` (the children's products). We
   register the step, controller, initialiser and estimator under it and capture
   `loop_fn`.

In `update()`, `SingleIntegratorRunCore` updates its own config, forwards the settings and child
inputs to each child factory, and recaptures `loop_fn`. When `algorithm`, `tableau`, or the state
count changes, `SingleIntegratorRunCore` rebuilds the step: it compares the three with the
ones it built the step from, and `get_algorithm_step` resolves the name and tableau. When `step_controller` changes, it
rebuilds the controller from `init_kwargs` plus the update. The Solver updates the system before
this chain runs. `SingleIntegratorRunCore.build()` returns `loop_fn`, and
`SingleIntegratorRunCore.settings_dict` merges the settings from every child factory.

## Dependencies
### Internal
- `cubie.CUDAFactory`; `cubie.buffer_registry`; `cubie._utils` (`PrecisionDType`,
  `unpack_dict_values`, `build_config`, tolerance validators, `tol_converter`);
  `cubie._cudasim_extensions`; `cubie.backend`; `cubie.odesystems.ODEData` (`SystemSizes`), `baseODE`
  (TYPE_CHECKING); `cubie.outputhandling` (`OutputFunctions`, `OutputCompileFlags`); the
  four integrators subpackages.
### External
- `numba` (`cuda.jit`, `int32`, `from_dtype`); `numpy`; `attrs`.

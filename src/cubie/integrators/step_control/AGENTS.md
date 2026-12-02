<!-- Parent: ../AGENTS.md -->

# step_control

## Purpose
Step-size controllers for the integrators. Each controller subclasses `CUDAFactory` to
compile a CUDA device function that decides whether to accept a step from its error
estimate, proposes the next `dt`, and returns a status code. `get_controller(precision,
settings)` resolves a controller from `settings["step_controller"]` via
`_CONTROLLER_REGISTRY` (`"fixed"`, `"i"`, `"pi"`, `"pid"`, `"gustafsson"`).

See `CUDAFactory` (repo root) for the build, cache, `update`, buffer-registry, and
attrs-config mechanics shared by all factories. This file covers only the controllers.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Exports the controller classes, `get_controller`, and `_CONTROLLER_REGISTRY`. |
| `base_step_controller.py` | Defines `BaseStepController`, `BaseStepControllerConfig`, and `ControllerCache`. Also defines `ALL_STEP_CONTROLLER_PARAMETERS` (union of all controller kwargs), `CONTROLLER_GAIN_NAMES` (PID gain keys), `CONTROLLER_GAIN_PARAMETERS` (gain keys plus `filter_coefficients`, excluded when swapping controllers), `GAIN_CONTROLLER_CHAIN`, `minimal_gain_controller`, `promoted_gain_controller`, `FILTER_COEFFICIENT_PRESETS`, and `filter_coefficients_to_gains`. `BaseStepController.gain_names` returns the gain keys defined by the controller's config class. `mass_flags` marks one differential flag per state (defaulting to all `True`) and stays in `settings_dict` across controller swaps. `BaseStepController.build()` calls `compile_controller()` and populates the remaining `ControllerCache` fields from the controller's matching properties. |
| `adaptive_step_controller.py` | Defines `BaseAdaptiveStepController`, `AdaptiveStepControlConfig` (`dt_min`, `dt_max`, `atol`, `rtol`, `algorithm_order`, `min_step_shrink`, `max_step_growth`, deadband, `safety`), `OrderDependentGain`, `gain_converter`, and `default_starting_step`. `BaseAdaptiveStepController` owns the `TwoRefMaskedScaledNorm` child `norm`, forwards `update` to it, and stores its compiled device function in the `eq=False` config field `norm_fn`. |
| `fixed_step_controller.py` | Defines `FixedStepController` and `FixedStepControlConfig`. Accepts every step unconditionally, returns `SUCCESS`, and keeps no history. |
| `adaptive_I_controller.py` | Defines `AdaptiveIController` and `IStepControlConfig` (`integral_gain=1.0`). Computes the step factor from the current error norm alone as `safety * norm^(-integral_gain / (2 * (1 + order)))` and keeps no history. |
| `adaptive_PI_controller.py` | Defines `AdaptivePIController` and `PIStepControlConfig` (extends `IStepControlConfig` with `integral_gain=0.3`, `proportional_gain=0.4`). Uses the current and previous error norms. Gains accept a float or a callable of algorithm order. |
| `adaptive_PID_controller.py` | Defines `AdaptivePIDController` and `PIDStepControlConfig` (extends `PIStepControlConfig` with `derivative_gain=0.0`). Uses the current and two previous error norms, with `derivative_gain` also accepting a float or a callable of algorithm order. |
| `gustafsson_controller.py` | Defines `GustafssonController` and `GustafssonStepControlConfig` (`safety=0.9`, `newton_target_iters=5`). Takes the minimum of a Newton-iteration-damped basic gain and a predictive gain, storing the previous `dt` and error norm. |

## Device-function contract (`IVPLoop` must match)
- Every compiled controller uses the same signature: `(dt, state, state_prev, error,
  niters, truncated, accept_out, shared_scratch, persistent_local)`.
- The controller writes `accept_out[0] = int32(1)` to accept or `int32(0)` to reject.
- `IVPLoop` sets `truncated` when it clamps a step onto an output boundary. When the
  controller accepts a truncated step, it leaves `dt` and the history unchanged and
  returns `SUCCESS`. When the controller rejects a truncated step, it shrinks `dt`
  normally.
- The controller returns `SUCCESS`, or `STEP_TOO_SMALL` when the proposed step falls at
  or below `dt_min`, ending the run's adaptive retries.

## Error norm
`TwoRefMaskedScaledNorm` (`../norms.py`, called as `error_norm(error, state, state_prev)`)
computes `nrm2 = mean((|error_i| / (atol_i + rtol_i * max(|state_i|, |state_prev_i|)))**2)`
over the rows whose `mass_flags` entry is `True`. When `nrm2` is zero, the controller
produces an infinite or NaN factor, and `clamp` (`fmax`/`fmin`, which drops NaN) resolves
it to `max_step_growth`. `GustafssonController` caps a non-finite norm at `1e16` because
its reject path also runs through `clamp`.

## History buffers
Controllers with history register one `timestep_buffer` of `_timestep_buffer_elements`
slots: PI registers 1 slot (previous norm), PID registers 2 slots (two previous norms),
and Gustafsson registers 2 slots (previous `dt` and previous norm). Fixed and I
controllers register no buffer. Query the slot count with
`persistent_local_buffer_size`. Controllers do not pre-fill this buffer. On the first
call, PI and PID fall back to the current norm, and Gustafsson clamps the uninitialised
history at `1e-16` and uses its basic gain directly.

## Controller specifics
- Step bounds are plain config fields with `DEFAULT_*` defaults. The config raises
  `ValueError` when the bounds contradict each other.
- An adaptive controller leaves `dt` as `None` when the caller passes `dt=None`.
  `default_starting_step(dt_min, dt_max)` returns the geometric mean of `dt_min` and
  `dt_max`, which `DAEInitialiser` uses in `"shampine"` mode and `StartingStepEstimator`
  (`../starting_step.py`) uses as its fallback guess when the initial state or derivative
  is near zero.
- `BaseStepController.build()` also writes `norm_fn` (the compiled error norm, or `None`
  for `FixedStepController`) into `ControllerCache` for `StartingStepEstimator`.
- When `deadband_min == deadband_max == 1.0`, cubie compiles out the deadband branch.
  Otherwise, when the controller accepts a step with a proposed factor inside the
  deadband, it snaps the factor to `1.0`. On a rejected step, the controller skips the
  deadband and retries using only the current-error term (or the basic gain for
  Gustafsson).
- `BaseStepController._update()` warns and drops keys in `ALL_STEP_CONTROLLER_PARAMETERS`
  that the active controller does not use. Unknown keys raise `KeyError`.
- `Solver` supplies the controller gains: it uses the algorithm group's defaults for that
  group's default controller, and the caller's gains otherwise. When `SingleIntegratorRunCore`
  swaps controllers, it builds the replacement from `init_kwargs` merged with the update.
- Filter exponents map to gains via `beta1 = kI + kP + kD`, `beta2 = -(kP + 2 * kD)`, and
  `beta3 = kD`, and the controller divides each gain by `order + 1` at build time.
  `filter_coefficients` (a beta triple or preset name) maps to gains on `"i"`, `"pi"`,
  and `"pid"`, and raises `ValueError` when combined with explicit gains.
- To add a controller: subclass `BaseStepControllerConfig` (or
  `AdaptiveStepControlConfig`) and `BaseStepController` (or
  `BaseAdaptiveStepController`), set `_config_class`, implement `build_controller(...)`
  (or `compile_controller()` for a non-adaptive controller), register any history buffer
  in `register_buffers()`, and add the controller to `_CONTROLLER_REGISTRY` and its
  fields to `ALL_STEP_CONTROLLER_PARAMETERS`.
- CPU reference implementation: `tests/integrators/cpu_reference/step_controllers.py`.

## Dependencies
Internal: `CUDAFactory`, `_utils` (`build_config`, `clamp_factory`, validators,
`tol_converter`, `PrecisionDType`), `buffer_registry` (`timestep_buffer`),
`_cudasim_extensions` (`cuda`), `backend.jit` (`compile_kwargs`), and `integrators.norms`
(`TwoRefMaskedScaledNorm`). Consumed by `integrators.loops` and `SingleIntegratorRun`.
External: `numba-cuda-mlir`, `attrs`, `numpy`, and `math`.

<!-- Parent: ../AGENTS.md -->

# loops

## Purpose
This directory contains the CUDA integration-loop factory. `IVPLoop(CUDAFactory)`
compiles a single `@cuda.jit(device=True, inline=True)` device function (`loop_fn`)
that runs the full per-thread integration lifecycle: allocating buffers, seeding
initial values, stepping in a `while True` loop, committing accepted steps with
predication, and scheduling saves and summaries. In `build()`, `IVPLoop` composes
the compiled step, controller, output, summary, initialiser, starting-step, driver,
and observable device functions into that closure. `ODELoopConfig` holds the
compile-critical settings for that closure: system sizes, buffer locations, timing
intervals, boolean control-flow constants, and device-function references.

## Key Files
| File | Description |
|------|-------------|
| `ode_loop.py` | Defines `IVPLoop(CUDAFactory)`, which registers the loop buffers and compiles `loop_fn` in `build()`, `IVPLoopCache(CUDADispatcherCache)`, which holds `loop_fn`, and `ALL_LOOP_SETTINGS`. |
| `ode_loop_config.py` | Defines `ODELoopConfig(CUDAFactoryConfig)` with system sizes, a location field per registered buffer (default `'local'`), `OutputCompileFlags`, timing fields, mode flags (`save_last`, `save_regularly`, `summarise_last`, `summarise_regularly`, `is_adaptive`), device-function references, and the `samples_per_summary` property with integer-multiple validation. |
| `__init__.py` | Re-exports `IVPLoop`. |

## Registered buffers
`IVPLoop` registers the following buffers in run precision: `state`,
`proposed_state`, `parameters`, `drivers`, `proposed_drivers`, `observables`,
`proposed_observables`, `error`, `state_summary`, `observable_summary`, and
`dt` (size 1). It also registers four `np_int32` buffers: `counters` (per-save
iteration counts), `accept_step` (size 1), `proposed_counters` (size 2, for
Newton and Krylov counts), and `save_row` (size 1, the index of the next output
row). The step controller writes the next step size to
`dt[0]` and its accept flag to `accept_step[0]`.

`SingleIntegratorRunCore` registers the algorithm step, controller,
`DAEInitialiser`, and `StartingStepEstimator` as children `'algorithm'`,
`'controller'`, `'initialiser'` (aliasing `algorithm_shared`), and
`'starting_step'` before `IVPLoop.build()` runs. Inside `build()`, `IVPLoop`
fetches their `*_shared` and `*_persistent` allocators from the buffer registry.
`IVPLoop` never calls `get_child_allocators()` itself.

## Consistent initialisation
After seeding state and parameters and evaluating drivers at `t0`, `loop_fn`
calls `initialise_state_fn` once before computing `t0` observables and writing
the `t0` save. For non-DAE configurations, `SingleIntegratorRunCore` supplies a
no-op function that returns 0. `loop_fn` records the initialiser's iteration
counts in the `t0` counter row. If `initialise_state_fn` returns a nonzero code
(solver bits plus `DAE_INITIALISATION_FAILED`), `loop_fn` ORs it into `status`,
sets `irrecoverable`, and ends the run at the `t0` save with the uncorrected
values.

## Starting step
After the `t0` save, `loop_fn` sets the initial step size from
`starting_step_fn` when one is compiled, or from the compiled `dt` when
`starting_step_fn` is `None`. When `starting_step_fn` is compiled, the compiled
`dt` is `None`, and `starting_step_fn` reuses the proposal buffers and `error`
as scratch space before the first step overwrites them.

## Output scheduling
`loop_fn` places every scheduled event a whole number of intervals after the
output start, `t0 + settling_time`. It keeps the interval count of each schedule
as a float (`save_intervals`, `sample_intervals`) and computes each event time
with `event_time` as `output_start + intervals * interval` in the run precision,
capped at `t_end`. For the last event of a schedule, `event_time` also returns
`t_end` from the representable time just before it.
`SingleIntegratorRun.regular_event_count` counts the events of a schedule, and
`loop_fn` stops the schedule at that count.

`save_intervals` is also the number of rows written, and `loop_fn` compares it
with `save_count`, which the kernel passes as a float. `loop_fn` holds the
integer row index in the `save_row` buffer and reads it only when it saves, so
that `save_intervals` is the only save counter in a register across a step. A
second counter in a register costs the adaptive Radau kernel 5 registers and 2
of its 12 resident blocks per SM (RTX 4070 SUPER, measured with
`benchmarks/ab_gate.py`), and converting between the two per save costs an
explicit kernel that saves often about 12 % of its kernel time.

Before stepping, `loop_fn` resets the summary buffers via `save_summaries_fn`
when `summarise` is true. When `settling_time == 0.0`, it writes the first
output row at `t0` via `save_state_fn` and schedules the first summary sample
one interval later. When `settling_time > 0`, it schedules both the first output
row and the first summary sample at the output start.

During stepping, `loop_fn` tracks a `next_*` event time for each enabled output
stream and clamps each step so it does not overshoot the next due event. An
event is due when an unclamped step would end at its time, later, or on the
representable time just before it, so `loop_fn` takes no extra step of one ulp
to reach an event. `due_slack` is the fraction of a time that `loop_fn` adds to
reach the next representable time. On a clamped step, `loop_fn` lands on the
earliest due event and fires only the events at that time or the next
representable one. On an unclamped step, it fires every due event.
- `save_every`: when a step reaches `next_save`, `loop_fn` calls `save_state_fn`
  to write state, observables, and per-save counters to the next row, then sets
  `next_save` to the next row's time. It stamps the row with the later of the
  step's end time and the scheduled time.
- `save_last`: `loop_fn` writes the first row at the output start and the second
  at `t_end`. When summaries are compiled, the host's `save_count` of 1
  schedules the first row as a save event. Otherwise `loop_fn` steps to the
  output start as if it were `t_end`, writes the row on that `at_end` step, and
  then sets `t_end` to the end of the run (`retarget_end`).
- `sample_summaries_every`: when a step reaches `next_update_summary`, `loop_fn`
  calls `update_summaries_fn` to accumulate one sample, then sets
  `next_update_summary` to the next sample's time.
- `summarise_every`: `ODELoopConfig` computes `samples_per_summary =
  round(summarise_every / sample_summaries_every)`. Every `samples_per_summary`
  samples, `loop_fn` calls `save_summaries_fn` to flush the window to the next
  summary row.
- `summarise_last`: `loop_fn` samples on the `sample_summaries_every` grid and
  calls `save_summaries_fn` once on the `at_end` step, passing `update_idx` as
  the sample count.

`loop_fn` writes outputs only on accepted steps (`do_save &= accept`, and the
same for summaries). `at_end` marks the step that lands on `t_end`.

## Loop behaviour
- `loop_fn` exits its `while True` loop when `all_sync(mask, finished)` is true,
  so every thread in a warp exits together. `loop_fn` sets `finished` once it
  has completed `save_count` saves and `summary_count` summary samples, or on an
  `irrecoverable` condition: a fixed-mode step failure, `STEP_TOO_SMALL` from
  the controller, or two consecutive steps that fail to advance `t`
  (`STAGNATION`, which a single stalled step does not trigger).
- `loop_fn` accumulates step, controller, and stagnation status bits in
  `iteration_status`, folds `iteration_status` into the persistent `status` word
  only when `irrecoverable` is true, and clears `iteration_status` on every
  accepted step so transient bits from rejected-then-recovered steps do not leak
  into the returned status.
- `loop_fn` stores `t` in `float64` and passes `t_prec = precision(t)` to device
  functions. It computes `t_next64 = t + float64(dt_raw)` and
  `t_next = narrow(t_next64)` before the step in fixed mode and after committing
  in adaptive mode, and commits state, drivers, observables, `t`, and `t_prec`
  with `selp(accept, new, old)`.
- When an output event is due, `loop_fn` clamps the step to
  `dt_eff = fmin(next_event - t_prec, dt_raw)` where
  `next_event = min(next_save, next_update_summary, t_end)`, and resumes
  `dt_raw` after the boundary. It passes `truncated = (dt_eff != dt_raw)` to the
  controller. On a clamped step, `loop_fn` commits the `float64` event time in
  fixed mode and `t + float64(dt_eff)` in adaptive mode.

## Config
- When `summarise_regularly` is true, `ODELoopConfig.samples_per_summary` checks
  that `summarise_every / sample_summaries_every` is within `0.01` of an integer
  and raises `ValueError` otherwise. Within `0.01`, if
  `samples_per_summary * sample_summaries_every` differs from `_summarise_every`,
  it emits a warning and returns the rounded sample count (`ODELoopConfig` is
  frozen, so `_summarise_every` itself is unchanged). `IVPLoop` evaluates this
  property on every `build()`.
- `ALL_LOOP_SETTINGS` lists the setting names parent factories filter updates
  against (the loop timing, mode, and buffer-location fields plus
  `ALL_UNROLL_PARAMETERS` and `ALL_JIT_PARAMETERS`). Add any new externally
  configurable `ODELoopConfig` field to it.
- `tests/integrators/cpu_reference/loops.py` (`run_reference_loop()`) provides
  the CPU reference for loop behaviour.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`ALL_JIT_PARAMETERS`, `ALL_UNROLL_PARAMETERS`,
  `CUDAFactory`, `CUDADispatcherCache`, `CUDAFactoryConfig`, `build_config`)
- `cubie.buffer_registry`
- `cubie.result_codes` (`CUBIE_RESULT_CODES`)
- `cubie._utils` (`PrecisionDType`, `device_function_field`, `getype_validator`,
  `opt_gttype_validator`)
- `cubie._cudasim_extensions` (`cuda`, `fmax`, `fmin`)
- `cubie.backend.intrinsics` (`narrow_f64`, `unroll_if`)
- `cubie.outputhandling.output_config` (`OutputCompileFlags`)

### External
- `numba_cuda_mlir.types` (`boolean as bool_`, `float32`, `float64`, `int32`)
- `numpy` (`int32 as np_int32`, for the integer-typed buffers; `finfo`)
- `attrs`

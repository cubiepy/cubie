<!-- Parent: ../AGENTS.md -->

# outputhandling

## Purpose
In `cubie.outputhandling`, cubie compiles, caches, and configures the CUDA
device functions for writing solver state and summary metrics during
integration. Through `OutputFunctions(CUDAFactory)`, cubie turns a validated
`OutputConfig` into three compiled device functions — save-state,
update-summaries, and save-summaries — and calls them from the integration
loop at the configured output intervals. You can also use the sizing classes
in this directory to turn the same configuration into host-side array shapes
for buffer allocation.

See `CUDAFactory` (repo root) for the build/cache/`update`, attrs-config,
config-mutation, and `ArraySizingClass`/`.nonzero` conventions. Cubie stores
the metric registry in `summarymetrics/` and reads the individual metric
device functions from it when compiling summary callbacks.

## Key Files
| File | Description |
|------|-------------|
| `output_functions.py` | `OutputFunctions(CUDAFactory)`, where cubie compiles the three device functions in `build()` into an `OutputFunctionCache` and exposes them along with sizing and flag properties. Cubie also defines `ALL_OUTPUT_FUNCTION_PARAMETERS` here as the set of accepted keyword arguments. |
| `output_config.py` | `OutputConfig(CUDAFactoryConfig)`, where cubie stores validated frozen compile settings (index arrays, output-type flags, and `sample_summaries_every`), along with `OutputCompileFlags(_CubieConfigBase)`, `_parse_output_types`, and `_indices_validator` for bounds and uniqueness checks. |
| `output_sizes.py` | `ArraySizingClass` and its subclasses that cubie uses to compute buffer dimensions: `OutputArrayHeights`, `SingleRunOutputSizes`, `BatchInputSizes`, and `BatchOutputSizes`. |
| `save_state.py` | `save_state_factory()`, where cubie compiles the device function for copying selected states, observables, counters, and optional timestamps into output windows. |
| `update_summaries.py` | `update_summary_factory()` and a recursive `chain_metrics` helper, where cubie compiles the device function for accumulating each summary metric into working buffers at every sample point. |
| `save_summaries.py` | `save_summary_factory()` and its own `chain_metrics` helper, where cubie compiles the device function for flushing accumulated metrics to output arrays at the end of each window. |
| `__init__.py` | Package API re-exports for `OutputConfig`, `OutputCompileFlags`, `OutputFunctionCache`, `OutputFunctions`, the four concrete sizing classes, `summary_metrics`, and `register_metric`. |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `summarymetrics/` | Metric registry (`summary_metrics` singleton and `register_metric`) and the built-in metric device-function pairs that cubie composes in the summary callbacks. See `summarymetrics/AGENTS.md`. |

## The three device functions
In `OutputFunctions`, cubie compiles three device functions that you call from
the integration loop (`save_state_fn`, `update_summaries_fn`, and
`save_summaries_fn`):
- In `save_state_fn(current_state, current_observables, current_counters, current_step, output_states, output_observables, output_counters, save_idx, run_index)`, cubie writes the selected states, the time at slot `nstates` (when `save_time` is enabled), the selected observables, and the four iteration counters (when `save_counters` is enabled), each using `stwt`. Cubie indexes `[save_idx, :, run_index]` only in the outputs you enable, because cubie allocates a single element for a disabled output.
- In `update_summaries_fn(current_state, current_observables, state_summary_buffer, observable_summary_buffer, current_step)`, cubie runs the metric update chain once per summarised variable.
- In `save_summaries_fn(buffer_state_summaries, buffer_observable_summaries, output_state_summaries, output_observable_summaries, summarise_every, summary_idx, run_index)`, cubie runs the metric save chain and flushes the working buffers to the summary output arrays once per window.

Because cubie validates all three callable entries of `OutputFunctionCache`
(`save_state_fn`, `update_summaries_fn`, and `save_summaries_fn`), cubie
compiles a no-op device function rather than storing `None` when an output
path is disabled. Cubie also caches `compile_flags`, `n_counters`,
`state_summaries_buffer_height`, `observable_summaries_buffer_height`, and
`output_array_heights` on `OutputFunctionCache`. When compiling the summary
functions, cubie passes the configured `precision`, `sample_summaries_every`,
and `lineinfo` to `summary_metrics.update()`.

## OutputConfig
- In `OutputFunctions.__init__`, cubie defaults `output_types` to `["state"]`
  when `None` and builds the frozen config through
  `OutputConfig.from_loop_settings(...)`, turning `None` index arguments into
  empty `int32` arrays.
- In `OutputConfig.__attrs_post_init__`, cubie calls `_parse_output_types` to
  derive `_save_state`, `_save_observables`, `_save_time`, `_save_counters`,
  and `_summary_types` from `output_types`, then validates every index array
  and raises `ValueError` when no output path is enabled.
- Cubie filters `update()` keys against `ALL_OUTPUT_FUNCTION_PARAMETERS`.
  Cubie sets `n_states` and `n_observables` (the total system dimensions) at
  construction and refreshes them only from `SingleIntegratorRunCore._update()`
  when the system layout changes. In `OutputFunctions._update()`, when
  `n_states` or `n_observables` changes, cubie trims stored index arrays that
  exceed the new bounds via `OutputConfig.trimmed_index_updates` unless you
  supply explicit indices in the same update.
- In `_parse_output_types`, cubie sets the output flags from `"state"`,
  `"observables"`, `"time"`, and `"iteration_counters"`, treats entries that
  prefix-match a registered metric as summary types, and warns and drops any
  unrecognised entry. Cubie returns `True` from `OutputConfig.save_state` and
  `OutputConfig.save_observables` only when the corresponding flag is set and
  its index array is non-empty.

## Layout and sizing
Cubie writes timestamps into the state output window at slot `nstates`, so in
`OutputArrayHeights.from_output_fns`, cubie computes the state height as
`n_saved_states + 1 * save_time`. You can compute per-run and batch buffer
shapes through the four `ArraySizingClass` subclasses in `output_sizes.py`:
`OutputArrayHeights`, `SingleRunOutputSizes`, `BatchInputSizes`, and
`BatchOutputSizes`.

## Metric chains
Because Numba cannot JIT an iterable of device functions, cubie builds a
recursive closure chain (`chain_metrics`) over the requested metric device
functions in both `update_summaries.py` and `save_summaries.py`. In the save
chain, cubie also threads output offsets and sizes through each step. See
`summarymetrics/AGENTS.md` for the metric contract.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`ALL_JIT_PARAMETERS`, `ALL_UNROLL_PARAMETERS`,
  `CUDAFactory`, `CUDADispatcherCache`, `CUDAFactoryConfig`,
  `_CubieConfigBase`, `build_config`)
- `cubie._utils` (`PrecisionDType`, `opt_gttype_validator`,
  `ensure_nonzero_size`)
- `cubie._cudasim_extensions` (`cuda`)
- `cubie.backend.jit` (`compile_kwargs`, `get_jit_kwargs`)
- `cubie.backend.intrinsics` (`unroll_if`, `UnrollFlag`)
- `cubie.outputhandling.summarymetrics` (`summary_metrics`)
### External
- `numba_cuda_mlir.types` (`uint32`)
- `attrs` (`define`, `frozen`, `field`, `Factory`, `cmp_using`, `evolve`,
  `fields`, `validators`)
- `numpy` (`any`, `array`, `array_equal`, `asarray`, `int32`, `int_`,
  `ndarray`, `uint32`, `unique`)

<!-- Parent: ../AGENTS.md -->

# summarymetrics

## Purpose
In `cubie.outputhandling.summarymetrics`, cubie provides the extensible
registry of CUDA summary metrics accumulated per thread over each summary
window. For each metric, cubie compiles two device functions through a
`SummaryMetric(CUDAFactory)` subclass (`update` per sample and `save` per
window). When you import the package, cubie creates the module-level
`summary_metrics` singleton and imports 12 user-facing built-in metric
modules plus 6 internal combined implementations, registering each one
through `@register_metric`.

## Key Files
| File | Description |
|------|-------------|
| `metrics.py` | Cubie defines the registry infrastructure here: `MetricFuncCache(update_fn, save_fn)`, `MetricConfig` (adds `sample_summaries_every`, default `0.01`), `SummaryMetric` (abstract `CUDAFactory` base), `SummaryMetrics` (registry and dispatcher), and the `register_metric` decorator. |
| `__init__.py` | Cubie creates the `summary_metrics` singleton (`precision=float32` as an import-time placeholder that cubie overwrites in `OutputFunctions.build()` via `summary_metrics.update(...)`), imports all 12 built-in and 6 internal combined metric modules to register them, and exports `summary_metrics` and `register_metric`. |

### Built-in metrics (buffer_size / output_size)
| Metric | Sizes | Notes |
|--------|-------|-------|
| `mean` | 1 / 1 | Running sum divided by `summarise_every`. |
| `max` / `min` | 1 / 1 | Running extremum with sentinels `-1e30` and `+1e30`. |
| `rms` | 1 / 1 | Sum of squares reduced with `sqrt(sum / summarise_every)`. |
| `std` | 3 / 1 | Population standard deviation from shifted-data sums (`[shift, sum_shifted, sum_sq_shifted]`). |
| `max_magnitude` | 1 / 1 | Maximum `fabs(value)` with sentinel `0.0`. |
| `peaks` / `negative_peaks` | `3+n` / `n` | 0-based global sample indices of local maxima or minima, requested as `"peaks[5]"` or `"negative_peaks[5]"`. |
| `dxdt_max` / `dxdt_min` | 2 / 1 | First derivative (`value - prev`) scaled by `sample_summaries_every`, with unit `[unit]*s^-1`. |
| `d2xdt2_max` / `d2xdt2_min` | 3 / 1 | Second derivative (`value - 2*prev + prev_prev`) scaled by `sample_summaries_every**2`, with unit `[unit]*s^-2`. |

### Internal combined implementations (buffer_size / output_size)
In `SummaryMetrics._apply_combined_metrics`, cubie substitutes these
internal classes automatically to share buffers and compute matching
individual metrics in one pass. Users do not request them directly.

| Metric | Sizes | Substitutes |
|--------|-------|-------------|
| `extrema` | 2 / 2 | `{max, min}` with `output_names=["max", "min"]`. |
| `mean_std` | 3 / 2 | `{mean, std}` with `output_names=["mean", "std"]`. |
| `mean_std_rms` | 3 / 3 | `{mean, std, rms}` with `output_names=["mean", "std", "rms"]`. |
| `std_rms` | 3 / 2 | `{std, rms}` with `output_names=["std", "rms"]`. |
| `dxdt_extrema` | 3 / 2 | `{dxdt_max, dxdt_min}` with `output_names=["dxdt_max", "dxdt_min"]`. |
| `d2xdt2_extrema` | 4 / 2 | `{d2xdt2_max, d2xdt2_min}` with `output_names=["d2xdt2_max", "d2xdt2_min"]`. |

## Metric device contract
Implement `build()` to return `MetricFuncCache(update_fn=update, save_fn=save)`
with both functions decorated with
`@cuda.jit(device=True, inline=True, **self.jit_kwargs)`:
- `update(value, buffer, current_index, customisable_variable)`: cubie calls
  this once per sample.
- `save(buffer, output_array, summarise_every, customisable_variable)`:
  cubie calls this once at the end of each window, and once before stepping
  (with `summarise_every=1`) to seed initial buffer sentinels. Write results
  to `output_array` and reset per-window buffer slots to their sentinels.

Cubie passes per-variable slices starting at offset `0` and computes the
offsets in `SummaryMetrics`. `customisable_variable` is the parsed integer
parameter (`n` for `peaks[n]`, `0` for fixed metrics). `current_index` is a
0-based global summary-sample counter that cubie does not reset at window
boundaries. `summarise_every` is the integer number of samples in the window.

## Registry
- Query `summary_metrics` for a requested list of metric strings:
  `buffer_sizes`, `buffer_offsets`, `summaries_buffer_height`,
  `output_sizes`, `output_offsets`, `summaries_output_height`, `legend`,
  `unit_modifications`, `params`, `update_functions`, and `save_functions`
  (cubie retrieves device functions lazily from each metric's cache).
- When you decorate a class with `@register_metric(summary_metrics)`, cubie
  instantiates `cls(registry.precision)` and calls
  `registry.register_metric(instance)` at import time. In `__init__.py`,
  cubie creates the singleton before importing the metric modules.
- When you call
  `summary_metrics.update(precision=..., sample_summaries_every=..., lineinfo=...)`,
  cubie updates every registered metric with `silent=True`.

## Combined metrics
In `SummaryMetrics._combined_metrics` (`metrics.py`), cubie maps a
`frozenset` of individual metric names to a combined metric:
`{mean, std, rms}` to `mean_std_rms`, `{mean, std}` to `mean_std`,
`{std, rms}` to `std_rms`, `{max, min}` to `extrema`,
`{dxdt_max, dxdt_min}` to `dxdt_extrema`, and
`{d2xdt2_max, d2xdt2_min}` to `d2xdt2_extrema`. In `preprocess_request`,
cubie parses `[param]` suffixes, substitutes larger combinations first when
all constituent names are present, and drops unregistered names with a
`UserWarning`.

Because cubie sets `output_names` on every built-in combined metric, cubie
returns the individual column names (such as `["max", "min"]`) from
`legend`. For metrics without `output_names` (such as `peaks[n]`), cubie
returns the metric name when `output_size == 1` (`"peaks"`) and numbered
headings (`peaks_1`, `peaks_2`, ...) when `output_size > 1`.

## Buffers and sizing
- Pass `buffer_size` and `output_size` as an `int` or as a `callable(n)`
  that cubie evaluates with the parsed integer parameter. When you evaluate
  a callable size with parameter `0`, cubie issues a `UserWarning` and
  evaluates `size(0)`.
- In `peaks` and `negative_peaks`, cubie uses `buffer_size = 3 + n` and
  `output_size = n`, storing the peak counter and recorded indices in an
  `int32` view of `buffer[2:]` when the precision itemsize is at least 4
  bytes.
- In `dxdt_*` and `d2xdt2_*`, cubie captures `sample_summaries_every` (or
  its square) at build time, commits extrema with `cuda.selp`, and divides
  in `save`.
- In `save`, cubie resets per-window accumulator slots to their sentinels
  (`-1e30` for maxima, `+1e30` for minima, `0.0` for sums, magnitudes, and
  peak counters). Cubie leaves peak and derivative history slots intact so
  finite differences and peak detection continue across window boundaries.
- In `std`, `mean_std`, `std_rms`, and `mean_std_rms`, cubie stores the
  first sample (`current_index == 0`) as the shift in `buffer[0]`. In each
  `save` call, cubie writes the completed window's mean into `buffer[0]` as
  the shift for the next window and zeroes `buffer[1]` and `buffer[2]`.

## Adding a metric
Subclass `SummaryMetric` (pass `name`, `precision`, `buffer_size`,
`output_size`, and optionally `unit_modification`,
`sample_summaries_every`, and `output_names`), implement `build()` returning
`MetricFuncCache(update_fn=update, save_fn=save)`, decorate with
`@register_metric(summary_metrics)`, and import the module in `__init__.py`.
To substitute a combined metric automatically, add a `frozenset` entry to
`SummaryMetrics._combined_metrics`.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDAFactory`, `CUDAFactoryConfig`,
  `CUDADispatcherCache`)
- `cubie._utils` (`gttype_validator`, `PrecisionDType`,
  `precision_converter`, `precision_validator`)
- `cubie._cudasim_extensions` (`cuda`)
### External
- `numba_cuda_mlir` (`types.int32`)
- `numpy` (`dtype`, `float32`, `int32`)
- `attrs`
- `math` (`sqrt`, `fabs`)

<!-- Parent: ../AGENTS.md -->

# summarymetrics

## Purpose
Provides the extensible registry of CUDA summary metrics accumulated per thread over each
summary window. Each metric subclasses `SummaryMetric(CUDAFactory)` and compiles two device
functions (`update` per sample, `save` per window). Importing the package creates the
module-level `summary_metrics` singleton and imports 12 user-facing built-in metric modules
plus 6 internal combined metric implementations, each of which registers itself through
`@register_metric`.

## Key Files
| File | Description |
|------|-------------|
| `metrics.py` | Infrastructure: `MetricFuncCache(update_fn, save_fn)`, `MetricConfig` (adds `sample_summaries_every`, default `0.01`), `SummaryMetric` (abstract `CUDAFactory` base), `SummaryMetrics` (registry and dispatcher), and `register_metric` decorator. |
| `__init__.py` | Creates the `summary_metrics` singleton (`precision=float32` as an import-time placeholder that `OutputFunctions.build()` overwrites via `summary_metrics.update(...)`), imports all 12 built-in and 6 internal combined metric modules to register them, and exports `summary_metrics` and `register_metric`. |

### Built-in metrics (buffer_size / output_size)
| Metric | Sizes | Notes |
|--------|-------|-------|
| `mean` | 1 / 1 | running sum → `sum / summarise_every`. |
| `max` / `min` | 1 / 1 | running extremum; sentinels `-1e30` / `+1e30`. |
| `rms` | 1 / 1 | sum of squares → `sqrt(sum / summarise_every)`. |
| `std` | 3 / 1 | population std via shifted-data sums (`[shift, Σ, Σ²]`). |
| `max_magnitude` | 1 / 1 | max `fabs(value)`; sentinel `0.0`. |
| `peaks` / `negative_peaks` | `3+n` / `n` | 0-based sample indices of local maxima/minima; request `"peaks[5]"`. |
| `dxdt_max` / `dxdt_min` | 2 / 1 | first derivative (backward difference `value - prev`), scaled by `sample_summaries_every`; unit `[unit]*s^-1`. |
| `d2xdt2_max` / `d2xdt2_min` | 3 / 1 | second derivative (central difference `value - 2*prev + prev_prev`), scaled by `sample_summaries_every²`; unit `[unit]*s^-2`. |

### Internal combined implementations (buffer_size / output_size)
Substituted automatically by `SummaryMetrics._apply_combined_metrics` to share buffers and
compute matching individual metrics in one pass; not user-facing.

| Metric | Sizes | Substitutes |
|--------|-------|-------------|
| `extrema` | 2 / 2 | `{max, min}`; `output_names=["max", "min"]`. |
| `mean_std` | 3 / 2 | `{mean, std}`; `output_names=["mean", "std"]`. |
| `mean_std_rms` | 3 / 3 | `{mean, std, rms}`; `output_names=["mean", "std", "rms"]`. |
| `std_rms` | 3 / 2 | `{std, rms}`; `output_names=["std", "rms"]`. |
| `dxdt_extrema` | 3 / 2 | `{dxdt_max, dxdt_min}`; `output_names=["dxdt_max", "dxdt_min"]`. |
| `d2xdt2_extrema` | 4 / 2 | `{d2xdt2_max, d2xdt2_min}`; `output_names=["d2xdt2_max", "d2xdt2_min"]`. |

## Metric device contract
Implement `build()` to return `MetricFuncCache(update_fn=update, save_fn=save)`, with both
functions decorated with `@cuda.jit(device=True, inline=True, **self.jit_kwargs)`:
- `update(value, buffer, current_index, customisable_variable)`: called once per sample.
- `save(buffer, output_array, summarise_every, customisable_variable)`: called once per
  window; writes results to `output_array` and resets per-window buffer slots to their
  sentinels.

Cubie passes per-variable slices starting at offset `0`; `SummaryMetrics` computes the
offsets. `customisable_variable` is the parsed integer parameter (`n` for `peaks[n]`, `0`
for fixed metrics). `current_index` is a 0-based global summary-sample counter that does
not reset per window. `summarise_every` is the integer number of samples in the window.

## Registry
- Query `summary_metrics` for a requested list of metric strings: `buffer_sizes`,
  `buffer_offsets`, `summaries_buffer_height`, `output_sizes`, `output_offsets`,
  `summaries_output_height`, `legend`, `unit_modifications`, `params`,
  `update_functions`, and `save_functions` (device functions are retrieved lazily from
  each metric's cache).
- `@register_metric(summary_metrics)` instantiates `cls(registry.precision)` and calls
  `registry.register_metric(instance)` at import time; `__init__.py` creates the singleton
  before importing the metric modules.
- `summary_metrics.update(precision=..., sample_summaries_every=..., lineinfo=...)`
  updates every registered metric with `silent=True`.

## Combined metrics
`SummaryMetrics._combined_metrics` (`metrics.py`) maps a `frozenset` of individual metric
names to a combined metric: `{mean, std, rms}` → `mean_std_rms`, `{mean, std}` →
`mean_std`, `{std, rms}` → `std_rms`, `{max, min}` → `extrema`, `{dxdt_max, dxdt_min}` →
`dxdt_extrema`, `{d2xdt2_max, d2xdt2_min}` → `d2xdt2_extrema`. `preprocess_request`
parses `[param]` suffixes, substitutes larger combinations first when all constituent
names are present, and drops unregistered names with a `UserWarning`.

Every built-in combined metric declares `output_names`, so `legend` returns the individual
column names (such as `["max", "min"]`). For metrics without `output_names` (such as
`peaks[n]`), `legend` returns the metric name when `output_size == 1` (`"peaks"`) and
numbered headings (`peaks_1`, `peaks_2`, ...) when `output_size > 1`.

## Buffers and sizing
- `buffer_size` and `output_size` are either an `int` or a `callable(n)` evaluated with
  the parsed integer parameter. `SummaryMetrics` raises `ValueError` when you request a
  metric with a callable size and a parameter below `1`, such as a bare `"peaks"`.
- `peaks` and `negative_peaks` use `buffer_size = 3 + n` and `output_size = n`, storing
  the peak counter and recorded indices in an `int32` view of `buffer[2:]` when the
  precision itemsize is at least 4 bytes.
- `dxdt_*` and `d2xdt2_*` capture `sample_summaries_every` (or its square) at build time,
  commit extrema with `cuda.selp`, and divide in `save`.
- `save` resets per-window accumulator slots to their sentinels (`-1e30` for maxima,
  `+1e30` for minima, `0.0` for sums, magnitudes, and peak counters). Peak and derivative
  history slots are not reset, so finite differences and peak detection continue across
  window boundaries.
- `std`, `mean_std`, `std_rms`, and `mean_std_rms` store the first sample of each window
  as the shift in `buffer[0]`. Each `save` zeroes `buffer[1]` and sets `buffer[2]` to
  `-1`, and `update` takes the next sample as the new shift when it finds `buffer[2]`
  negative.

## Adding a metric
Subclass `SummaryMetric` (pass `name`, `precision`, `buffer_size`, `output_size`, and
optionally `unit_modification`, `sample_summaries_every`, and `output_names`), implement
`build()` returning `MetricFuncCache(update_fn=update, save_fn=save)`, decorate with
`@register_metric(summary_metrics)`, and import the module in `__init__.py`. To substitute
a combined metric automatically, add a `frozenset` entry to `SummaryMetrics._combined_metrics`.

## Dependencies
### Internal
- `cubie.CUDAFactory` (`CUDAFactory`, `CUDAFactoryConfig`, `CUDADispatcherCache`);
  `cubie._utils` (`gttype_validator`, `PrecisionDType`, `precision_converter`,
  `precision_validator`); `cubie._cudasim_extensions` (`cuda`).
### External
- `numba_cuda_mlir` (`types.int32`); `numpy` (`dtype`, `float32`, `int32`); `attrs`;
  `math` (`sqrt`, `fabs`).

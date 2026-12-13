"""CUDA output management package for solver integrations.

Compile CUDA device functions for saving time histories and summary
metrics through
:class:`~cubie.outputhandling.output_functions.OutputFunctions`.
Configure requested outputs with
:class:`~cubie.outputhandling.output_config.OutputConfig` and compute
host and device buffer shapes with the sizing classes in
:mod:`cubie.outputhandling.output_sizes`. Register custom summary
metrics with
:func:`~cubie.outputhandling.summarymetrics.register_metric` and
inspect the shared registry through
:data:`~cubie.outputhandling.summarymetrics.summary_metrics`.
"""

from cubie.outputhandling.output_config import OutputCompileFlags, OutputConfig
from cubie.outputhandling.output_functions import (
    OutputFunctionCache,
    OutputFunctions,
)
from cubie.outputhandling.output_sizes import (
    BatchInputSizes,
    BatchOutputSizes,
    OutputArrayHeights,
    SingleRunOutputSizes,
)
from cubie.outputhandling.summarymetrics import (
    register_metric,
    summary_metrics,
)


__all__ = [
    "OutputCompileFlags",
    "OutputConfig",
    "OutputFunctionCache",
    "OutputFunctions",
    "OutputArrayHeights",
    "SingleRunOutputSizes",
    "BatchInputSizes",
    "BatchOutputSizes",
    "summary_metrics",
    "register_metric",
]

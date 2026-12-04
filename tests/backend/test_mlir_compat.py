"""Tests for cubie.backend._mlir_compat."""
import gc
import weakref

import numpy as np
import pytest
from numba_cuda_mlir.types import float32

from cubie.backend.jit import compile_kwargs
from cubie._cudasim_extensions import cuda
from cubie.memory import default_memmgr


class _Local:
    """Weakly referenceable stand-in for a caller's local."""


@pytest.mark.nocudasim
def test_compile_frees_the_calling_frames_locals():
    """A compile leaves no reference cycle through its caller's frame."""

    def compile_in_frame(device_out):
        local = _Local()
        local_ref = weakref.ref(local)

        @cuda.jit(**compile_kwargs)
        def kernel(out, x):
            # We use a local array and a mixed-type max because typing
            # catches an exception for each while the compile succeeds.
            scratch = cuda.local.array(1, float32)
            scratch[0] = max(x, 1)
            out[0] = scratch[0]

        kernel.compile_for(device_out, np.float32(1.0))
        return local_ref

    stream = default_memmgr.get_group_stream()
    device_out = cuda.to_device(
        np.zeros(1, dtype=np.float32), stream=stream
    )
    gc.collect()
    gc.disable()
    try:
        local_ref = compile_in_frame(device_out)
        assert local_ref() is None
    finally:
        gc.enable()

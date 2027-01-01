"""Tests for the 32-bit integer typing of device arithmetic."""

import numpy as np
import pytest

from cubie.backend.jit import compile_kwargs
from cubie._cudasim_extensions import cuda
from cubie.memory import default_memmgr


@pytest.mark.parametrize(
    "left, right",
    [
        pytest.param(np.uint32(7), np.uint32(3), id="uint32"),
        pytest.param(np.uint32(2**32 - 1), np.uint32(5), id="uint32-wrap"),
        pytest.param(np.int32(-7), np.int32(3), id="int32"),
        pytest.param(np.int32(2**31 - 1), np.int32(5), id="int32-wrap"),
    ],
)
def test_integer_operators_match_numpy(left, right):
    """Device operators on 32-bit integers return NumPy's results."""

    def evaluate(out, a, b):
        out[0] = a + b
        out[1] = a - b
        out[2] = a * b
        out[3] = a // b
        out[4] = a % b
        out[5] = a + 2
        out[6] = 2 - a
        out[7] = a * 3
        out[8] = a // 2
        out[9] = a % 4
        out[10] = a > 2
        out[11] = a == 7

    stream = default_memmgr.get_group_stream()
    # A 64-bit output shows whether the arithmetic wrapped at 32 bits.
    device_out = cuda.to_device(np.zeros(12, dtype=np.int64), stream=stream)
    cuda.jit(**compile_kwargs)(evaluate)[1, 1, stream](
        device_out, left, right
    )
    out = device_out.copy_to_host(stream=stream)
    stream.synchronize()

    expected = np.zeros(12, dtype=np.int64)
    with np.errstate(over="ignore"):
        evaluate(expected, left, right)
    np.testing.assert_array_equal(out, expected)


def _count_up(out, limit):
    """Write the values of a range that ends at ``limit``."""
    slot = 0
    for value in range(1, limit):
        out[slot] = value
        slot += 1


def _count_down(out, limit):
    """Write the values of a range that counts from ``limit`` to 0."""
    slot = 0
    for value in range(limit, -1, -1):
        out[slot] = value
        slot += 1


@pytest.mark.parametrize(
    "fill, limit",
    [
        pytest.param(_count_up, np.uint32(6), id="uint32-up"),
        pytest.param(_count_up, np.int32(6), id="int32-up"),
        pytest.param(_count_down, np.int32(4), id="int32-down"),
        pytest.param(_count_down, np.uint32(4), id="uint32-down"),
    ],
)
def test_integer_range_matches_python(fill, limit):
    """A device range over 32-bit integers yields Python's values."""

    stream = default_memmgr.get_group_stream()
    device_out = cuda.to_device(np.zeros(5, dtype=np.int64), stream=stream)
    cuda.jit(**compile_kwargs)(fill)[1, 1, stream](device_out, limit)
    out = device_out.copy_to_host(stream=stream)
    stream.synchronize()

    expected = np.zeros(5, dtype=np.int64)
    fill(expected, int(limit))
    np.testing.assert_array_equal(out, expected)


@pytest.mark.nocudasim
def test_kernels_without_cubie_options_keep_the_backend_typing(solverkernel):
    """A user's kernel returns the same sums after cubie compiles."""

    # Both kernels share one compiled copy of a function that is not
    # inlined, so check a sum inside one too.

    @cuda.jit(device=True, inline=False)
    def total(a, b):
        return a + b

    def evaluate(out, a, b):
        out[0] = a + b
        out[1] = total(a, b)

    def launch(**options):
        stream = default_memmgr.get_group_stream()
        device_out = cuda.to_device(np.zeros(2, dtype=np.int64), stream=stream)
        cuda.jit(**options)(evaluate)[1, 1, stream](
            device_out, np.int32(2**31 - 1), np.int32(5)
        )
        out = device_out.copy_to_host(stream=stream)
        stream.synchronize()
        return out.tolist()

    wide = 2**31 + 4
    assert launch() == [wide, wide]
    solverkernel.compile()
    assert launch(**compile_kwargs) == [wide - 2**32, wide]
    assert launch() == [wide, wide]

"""Solver resource cleanup tests."""

import gc
import weakref

import numpy as np
import pytest

from cubie.batchsolving.solver import solve_ivp
from cubie._cudasim_extensions import cuda, cuda_driver
from tests._utils import _build_solver_instance


def _build_owned_solver(
    system, solver_settings, driver_settings, manager, stream_group
):
    """Build a solver no fixture retains, so ``del`` can reclaim it.

    Teardown tests destroy the solver they exercise, which the shared
    session solvers cannot survive; the settings still mirror the
    chain so the build reuses the chain's compiled kernel.
    """
    return _build_solver_instance(
        system=system,
        solver_settings={
            **solver_settings, "stream_group": stream_group,
        },
        driver_settings=driver_settings,
        memory_manager=manager,
    )


def _instance_ids(solver):
    """Return the ids of the three memory-manager clients of a solver."""
    kernel = solver.kernel
    return (
        id(kernel),
        id(kernel.input_arrays),
        id(kernel.output_arrays),
    )


def _still_registered(manager, ids):
    """Return the subset of ``ids`` still present in the registry."""
    return [instance_id for instance_id in ids if instance_id in
            manager.registry]


def _registered_bytes(manager, ids):
    """Total device bytes the registry keeps alive for ``ids``."""
    total = 0
    for instance_id in ids:
        settings = manager.registry.get(instance_id)
        if settings is not None:
            total += settings.allocated_bytes
    return total


def test_solver_releases_registry_on_gc(
    system,
    solver_settings,
    driver_settings,
    batch_input_arrays,
    thread_mem_manager,
):
    """Collection defers teardown to the manager's next entry point.

    GC finalizers only record the teardown — running it inside the
    collection could mutate the registry while the manager iterates
    it — so the entries survive gc.collect() and disappear once any
    manager entry point drains the recorded teardowns.
    """
    manager = thread_mem_manager
    solver = _build_owned_solver(
        system, solver_settings, driver_settings, manager, "gc_release"
    )
    y0, params = batch_input_arrays
    solver.solve(y0, params, duration=0.1)

    ids = _instance_ids(solver)
    assert _still_registered(manager, ids) == list(ids)
    assert _registered_bytes(manager, ids) > 0

    del solver
    gc.collect()

    assert len(manager._pending_teardowns) > 0
    manager._purge_dead_instances()

    assert _still_registered(manager, ids) == []
    assert manager._pending_teardowns == []


def test_close_releases_registry_immediately(
    solver_mutable, batch_input_arrays, driver_settings, thread_mem_manager
):
    """``close`` deregisters without waiting for garbage collection."""
    manager = thread_mem_manager
    solver = solver_mutable
    y0, params = batch_input_arrays
    solver.solve(y0, params, drivers=driver_settings, duration=0.1)

    ids = _instance_ids(solver)
    assert _still_registered(manager, ids) == list(ids)

    solver.close()

    assert _still_registered(manager, ids) == []
    solver.close()
    assert _still_registered(manager, ids) == []


def test_closed_solver_raises_on_solve(
    solver_mutable, batch_input_arrays, driver_settings
):
    """A closed solver rejects another solve."""
    solver = solver_mutable
    y0, params = batch_input_arrays
    solver.solve(y0, params, drivers=driver_settings, duration=0.1)
    solver.close()

    with pytest.raises(RuntimeError, match="closed"):
        solver.solve(y0, params, duration=0.1)


def test_context_manager_releases_on_exit(
    solver_mutable, batch_input_arrays, driver_settings, thread_mem_manager
):
    """Context exit releases the solver."""
    manager = thread_mem_manager
    y0, params = batch_input_arrays
    with solver_mutable as solver:
        solver.solve(y0, params, drivers=driver_settings, duration=0.1)
        ids = _instance_ids(solver)
        assert _still_registered(manager, ids) == list(ids)

    assert _still_registered(manager, ids) == []


@pytest.mark.nocudasim
def test_close_timeout_is_retryable(
    solver_mutable,
    batch_input_arrays,
    driver_settings,
    thread_mem_manager,
    start_cuda_busy_work,
):
    """A timed-out close can be retried."""
    manager = thread_mem_manager
    solver = solver_mutable
    y0, params = batch_input_arrays
    solver.solve(y0, params, drivers=driver_settings, duration=0.1)
    input_arrays = solver.kernel.input_arrays
    instance_id = id(input_arrays)
    settings = manager.registry[instance_id]
    group = manager.get_stream_group(input_arrays)
    work, work_stream, work_done, release = start_cuda_busy_work()
    buffer = input_arrays._buffer_pool.acquire(
        "close_gate", (1,), np.dtype(np.float32)
    )
    input_arrays._transfer_watcher.submit_release(
        work_done,
        buffer,
        input_arrays._buffer_pool,
        "close_gate",
    )

    try:
        with pytest.raises(TimeoutError, match="wait_all timed out"):
            solver.close(shutdown_timeout=0.0)

        assert manager.registry[instance_id] is settings
        assert instance_id in manager._auto_pool
        assert instance_id in manager.stream_groups.get_instances_in_group(
            group
        )
    finally:
        release()
        work_stream.synchronize()
        assert work.copy_to_host()[0] > 0

    solver.close()
    assert _still_registered(manager, _instance_ids(solver)) == []


def test_solve_ivp_releases_temporary_solver(
    system, batch_input_arrays, thread_mem_manager, driver_settings
):
    """solve_ivp releases its temporary solver."""
    manager = thread_mem_manager
    # Purge dead registrants so the baseline holds only live entries.
    gc.collect()
    manager._purge_dead_instances()
    baseline = set(manager.registry)
    y0, params = batch_input_arrays

    solve_ivp(
        system,
        y0,
        params,
        drivers=driver_settings,
        duration=0.1,
        grid_type="verbatim",
        dt=0.01,
        memory_manager=manager,
    )

    assert set(manager.registry) == baseline


@pytest.mark.nocudasim
def test_close_does_not_wait_for_unrelated_stream(
    solver_mutable,
    solver,
    batch_input_arrays,
    thread_mem_manager,
    start_cuda_busy_work,
):
    """Close waits only for the solver's own stream.

    Every run launches on the kernel's memory-manager stream; close
    must synchronize that stream alone, leaving work on unrelated
    streams running.
    """
    manager = thread_mem_manager
    target_solver = solver_mutable
    y0, params = batch_input_arrays
    ids = _instance_ids(target_solver)
    assert _registered_bytes(manager, ids) == 0

    target_solver.compile(parameters=params)
    target_solver.kernel.run(y0, params, duration=0.1)
    closed_state_view = target_solver.kernel.state
    assert _registered_bytes(manager, ids) > 0
    (
        work,
        unrelated_stream,
        unrelated_done,
        release,
    ) = start_cuda_busy_work()
    try:
        # Numba's deferred-deallocation queue may hold driver frees
        # from earlier tests whose execution synchronizes the whole
        # device. Defer them so the canary assertion sees only the
        # waits close() itself performs.
        with cuda.defer_cleanup():
            target_solver.close()

            assert _still_registered(manager, ids) == []
            closed_state = closed_state_view.copy()
            assert not unrelated_done.query()
    finally:
        release()
        unrelated_stream.synchronize()
        assert work.copy_to_host()[0] > 0

    # The session solver differs from the closed one only in
    # registration settings, so it reproduces the same state.
    solver.compile(parameters=params)
    solver.kernel.run(y0, params, duration=0.1)
    solver.kernel.synchronize()
    solver.kernel.wait_for_writeback()
    expected_state = solver.kernel.state.copy()
    np.testing.assert_array_equal(closed_state, expected_state)


def test_repeated_solvers_do_not_grow_registry(
    system,
    solver_settings,
    driver_settings,
    batch_input_arrays,
    thread_mem_manager,
):
    """Repeated solvers do not grow the registry."""
    manager = thread_mem_manager
    y0, params = batch_input_arrays

    gc.collect()
    baseline = len(manager.registry)

    # Three iterations: enough to reach and repeat steady-state
    # reclamation.
    for _ in range(3):
        solver = _build_owned_solver(
            system,
            solver_settings,
            driver_settings,
            manager,
            "repeated_solvers",
        )
        solver.solve(y0, params, duration=0.1)
        del solver
        gc.collect()

    # Each Solver construction is a manager entry point, so every
    # iteration reclaims its predecessor's deferred teardown; one
    # final drain covers the last solver.
    manager._purge_dead_instances()
    assert len(manager.registry) <= baseline


def _pool_memory_bytes():
    """Return ``(used, reserved)`` bytes in the default memory pool.

    Returns
    -------
    tuple[int, int]
        Used and reserved byte counts of the current device pool.
    """
    attribute = cuda_driver.CUmemPool_attribute
    device = cuda.get_current_device().id
    pool = cuda_driver.cuDeviceGetDefaultMemPool(
        cuda_driver.CUdevice(device)
    )[1]
    used = int(
        cuda_driver.cuMemPoolGetAttribute(
            pool, attribute.CU_MEMPOOL_ATTR_USED_MEM_CURRENT
        )[1]
    )
    reserved = int(
        cuda_driver.cuMemPoolGetAttribute(
            pool, attribute.CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT
        )[1]
    )
    return used, reserved


@pytest.mark.nocudasim
def test_close_releases_device_memory_after_cold_compile(
    system,
    solver_settings,
    driver_settings,
    batch_input_arrays,
    thread_mem_manager,
    tmp_path,
):
    """Close frees device memory immediately after a cold compile."""
    manager = thread_mem_manager
    gc.collect()
    manager._purge_dead_instances()
    manager.release_idle_memory(keep_recent=False)
    baseline_used, _ = _pool_memory_bytes()

    cold_settings = {
        **solver_settings,
        "stream_group": "cold_compile_close",
        "cache_dir": tmp_path / "cold_solve_cache",
    }
    solver = _build_solver_instance(
        system=system,
        solver_settings=cold_settings,
        driver_settings=driver_settings,
        memory_manager=manager,
    )
    assert not solver.kernel.kernel_is_cached()

    y0, params = batch_input_arrays
    result = solver.solve(
        y0, params, drivers=driver_settings, duration=0.1
    )
    state_gpu_ref = weakref.ref(
        solver.kernel.output_arrays.device_state.gpu_data
    )
    inits_gpu_ref = weakref.ref(
        solver.kernel.input_arrays.device_initial_values.gpu_data
    )
    used_during_solve, _ = _pool_memory_bytes()
    assert used_during_solve > baseline_used
    del result

    solver.close()

    assert state_gpu_ref() is None
    assert inits_gpu_ref() is None
    used_after_close, reserved_after_close = _pool_memory_bytes()
    assert used_after_close == baseline_used
    if baseline_used == 0:
        assert reserved_after_close == 0


@pytest.mark.nocudasim
def test_close_releases_pool_after_cold_compile_only(
    system,
    solver_settings,
    driver_settings,
    batch_input_arrays,
    thread_mem_manager,
    tmp_path,
):
    """Close returns specialization pool memory after compile alone."""
    manager = thread_mem_manager
    gc.collect()
    manager._purge_dead_instances()
    manager.release_idle_memory(keep_recent=False)
    baseline_used, _ = _pool_memory_bytes()

    cold_settings = {
        **solver_settings,
        "stream_group": "cold_compile_only_close",
        "cache_dir": tmp_path / "cold_compile_only_cache",
    }
    solver = _build_solver_instance(
        system=system,
        solver_settings=cold_settings,
        driver_settings=driver_settings,
        memory_manager=manager,
    )
    _, params = batch_input_arrays
    solver.compile(parameters=params)
    spec_gpu_ref = weakref.ref(
        solver.kernel._specialization_cache[1][0].gpu_data
    )

    solver.close()

    assert spec_gpu_ref() is None
    used_after_close, reserved_after_close = _pool_memory_bytes()
    assert used_after_close == baseline_used
    if baseline_used == 0:
        assert reserved_after_close == 0

"""Tests for the shared candidate comparison runner."""

import gc
import os
import subprocess
import sys

import numpy as np
import pytest
from tests._utils import ALL_EXPLICIT_SETTINGS

from cubie.batchsolving.comparison import (
    SUCCESS_TIER_FRACTION,
    TIMED_WAVES_FLOOR,
    Candidate,
    CandidateTiming,
    ComparisonRunner,
    rank_timings,
    settings_label,
    tail_safe_runs,
    unused_wave_share,
    validate_sizing,
    worth_parallelising,
)
from cubie.CUDAFactory import UnrollChoice
from cubie.time_logger import default_timelogger


def test_tail_safe_runs_is_the_least_unused_wave_boundary():
    """The least unused share within a wave above the wanted batch wins."""
    concurrent = [71680, 43008, 64512, 57344]
    floor = TIMED_WAVES_FLOOR * 71680
    runs = tail_safe_runs(concurrent, 5 * 71680, floor)
    assert 5 * 71680 <= runs <= 6 * 71680
    exhaustive = min(
        range(5 * 71680, 6 * 71680 + 1),
        key=lambda batch: (unused_wave_share(batch, concurrent), batch),
    )
    assert runs == exhaustive
    assert runs % 43008 == 0
    assert unused_wave_share(runs, concurrent) == pytest.approx(0.0625)
    assert tail_safe_runs([14336], 5 * 14336, 2 * 14336) == 5 * 14336


def test_tail_safe_runs_reaches_the_exact_boundary():
    """A wave boundary beats any batch nearer the wanted count."""
    assert tail_safe_runs([640], 650, 640) == 1280
    assert unused_wave_share(650, [640]) == pytest.approx(0.4921875)
    assert unused_wave_share(1280, [640]) == 0.0
    assert tail_safe_runs([1000, 1700], 1000, 1000) == 1700
    assert unused_wave_share(1000, [1000, 1700]) == pytest.approx(7 / 17)
    assert unused_wave_share(1700, [1000, 1700]) == pytest.approx(0.15)


def test_tail_safe_runs_keeps_the_floor_and_the_cap():
    """The search moves down to end at a cap and never leaves the floor."""
    assert tail_safe_runs([14336], 5 * 14336, 2 * 14336, cap=80000) == (
        5 * 14336
    )
    assert tail_safe_runs([14336], 10000, 2 * 14336, cap=5 * 14336) == (
        2 * 14336
    )
    assert tail_safe_runs([14336], 5 * 14336, 2 * 14336, cap=20000) == 20000
    assert tail_safe_runs([14336], 79644, 2 * 14336, cap=1 << 30) == 86016


def test_validate_sizing_rejects_out_of_range_arguments():
    validate_sizing(1, 10.0)
    validate_sizing(5, 20.0)
    with pytest.raises(ValueError, match="waves"):
        validate_sizing(0, 20.0)
    with pytest.raises(ValueError, match="waves"):
        validate_sizing(2.5, 20.0)
    with pytest.raises(ValueError, match="target_ms"):
        validate_sizing(5, 9.9)
    with pytest.raises(ValueError, match="target_ms"):
        validate_sizing(5, float("inf"))


def _timing(label, times, failures, runs=100):
    return CandidateTiming(
        candidate=Candidate(label),
        times_ms=tuple(times),
        failures=failures,
        runs=runs,
    )


def test_rank_timings_keeps_the_top_success_tier_ahead():
    """Candidates within the success tier rank on time, the rest after."""
    clean_slow = _timing("clean slow", (3.0, 3.1), 0)
    clean_fast = _timing("clean fast", (2.0, 2.2), 0)
    edge = _timing("edge", (1.0,), failures=5)
    failing = _timing("failing", (0.5,), failures=6)
    untimed = _timing("untimed", (), 0)
    ranking = rank_timings([clean_slow, failing, untimed, edge, clean_fast])
    assert ranking == [edge, clean_fast, clean_slow, failing]
    assert edge.success_rate >= SUCCESS_TIER_FRACTION * 1.0
    assert failing.success_rate < SUCCESS_TIER_FRACTION * 1.0


def test_rank_timings_tier_follows_the_best_success_rate():
    """A worse best rate widens the tier in proportion."""
    best = _timing("best", (2.0,), failures=20)
    within = _timing("within", (1.0,), failures=23)
    outside = _timing("outside", (0.5,), failures=25)
    assert rank_timings([outside, within, best]) == [within, best, outside]


def test_rank_timings_empty_without_timed_candidates():
    assert rank_timings([_timing("x", (), 0)]) == []


def test_parallel_worth_only_when_serial_compiles_cost_more():
    """Spawning workers is chosen from the measured compile time."""

    def pays(compile_seconds, misses, max_parallel):
        return worth_parallelising(
            compile_seconds, misses, max_parallel, startup_seconds=12.0
        )

    assert pays(None, 5, 4) is False
    assert pays(80.0, 1, 4) is False
    assert pays(1.0, 5, 4) is False
    assert pays(80.0, 5, 4) is True
    assert pays(12.0, 2, 4) is False
    assert pays(13.0, 2, 4) is True


def test_settings_label_names_enums_and_placements():
    label = settings_label(
        {
            "unroll_other_small": UnrollChoice.ROLLED,
            "state_location": "shared",
            "algorithm": "tsit5",
        }
    )
    assert label == "other_small=rolled state=shared algorithm=tsit5"
    assert settings_label({}) == "current"


def _device_grid(solver, simple_initial_values, simple_parameters):
    return solver.prepare_grid_arrays(
        simple_initial_values, simple_parameters, grid_type="combinatorial"
    )


@pytest.mark.parametrize(
    "solver_settings_override", [ALL_EXPLICIT_SETTINGS], indirect=True
)
def test_runner_isolates_candidates_and_restores_the_solver(
    solver_mutable, simple_initial_values, simple_parameters
):
    """Candidates isolate, a rejection is recorded, close restores."""
    solver = solver_mutable
    inits, params = _device_grid(
        solver, simple_initial_values, simple_parameters
    )
    given = dict(solver.given.as_kwargs())
    loop = solver.kernel.single_integrator._loop
    state_location = loop.compile_settings.state_location
    observables_location = loop.compile_settings.observables_location
    assert not solver.given.is_given("observables_location")
    solver.kernel.resident_blocks = 3
    verbosity = default_timelogger.verbosity
    runner = ComparisonRunner(
        solver, inits, params, 0.1, 0.0, 0.0, max_parallel=1
    )
    with runner:
        assert default_timelogger.verbosity == "silent"
        runner.select(
            Candidate(
                "shared",
                {
                    "state_location": "shared",
                    "observables_location": "shared",
                    "dt": given["dt"] / 2,
                },
                resident_blocks=1,
            )
        )
        loop = solver.kernel.single_integrator._loop
        assert loop.compile_settings.state_location == "shared"
        assert loop.compile_settings.observables_location == "shared"
        assert solver.given.is_given("state_location")
        assert solver.kernel.resident_blocks == 1
        # An unset key goes back to its opening value.
        runner.select(Candidate("local", {"state_location": "local"}))
        loop = solver.kernel.single_integrator._loop
        assert loop.compile_settings.state_location == "local"
        assert (
            loop.compile_settings.observables_location
            == observables_location
        )
        assert solver.dt == given["dt"]
        assert solver.kernel.resident_blocks is None
        bogus = Candidate("bogus", {"state_location": "nowhere"})
        accepted = runner.compile([bogus])
        assert accepted == []
        assert "nowhere" in runner.rejection(bogus)
        timings = runner.time([bogus])
        assert timings[0].error == runner.rejection(bogus)
        assert timings[0].times_ms == ()
        runner.select(Candidate("shared", {"state_location": "shared"}))
        loop = solver.kernel.single_integrator._loop
        assert loop.compile_settings.state_location == "shared"
    assert default_timelogger.verbosity == verbosity
    assert dict(solver.given.as_kwargs()) == given
    assert not solver.given.is_given("state_location")
    assert not solver.given.is_given("observables_location")
    loop = solver.kernel.single_integrator._loop
    assert loop.compile_settings.state_location == state_location
    assert loop.compile_settings.observables_location == observables_location
    assert solver.dt == given["dt"]
    assert solver.kernel.resident_blocks == 3
    runner = ComparisonRunner(
        solver, inits, params[:0], 0.1, 0.0, 0.0, max_parallel=1
    )
    runner.set_batch(2 * inits.shape[1])
    assert runner._inits.shape == (inits.shape[0], 2 * inits.shape[1])


def test_device_only_solves_share_the_host_solves_device_buffers(
    unchunked_solved_solver, system, precision, driver_settings
):
    """Device-only solves make no host buffer; host solves still match."""
    solver, first = unchunked_solved_solver
    inits = np.ones((system.sizes.states, 5), dtype=precision)
    params = np.ones((system.sizes.swept_parameters, 5), dtype=precision)
    kwargs = dict(
        drivers=driver_settings,
        duration=0.05,
        summarise_every=None,
        save_every=0.01,
        dt=0.01,
    )
    expected = np.array(first.time_domain_array)
    codes = np.array(first.status_codes)
    first_state = first.state
    first_state_copy = np.array(first_state)
    device_state = solver.kernel.device_state
    solver.solve(inits, params, on_device=True, **kwargs)
    solver.kernel.synchronize()
    outputs = solver.kernel.output_arrays
    for _, slot in outputs.host.iter_managed_arrays():
        assert slot.array is None
    assert solver.kernel.device_state is device_state
    second = solver.solve(inits, params, **kwargs)
    assert solver.kernel.device_state is device_state
    assert second.state is not first_state
    assert first.state is first_state
    np.testing.assert_array_equal(first.state, first_state_copy)
    np.testing.assert_array_equal(second.time_domain_array, expected)
    np.testing.assert_array_equal(second.status_codes, codes)


def test_device_only_solve_keeps_a_dead_result_loan_for_the_next_host_solve(
    unchunked_solved_solver, system, precision, driver_settings
):
    """A dead result's buffers return on the next host solve only."""
    solver, _ = unchunked_solved_solver
    rng = np.random.default_rng(99)
    inits = rng.uniform(0.5, 1.5, (system.sizes.states, 5)).astype(precision)
    params = rng.uniform(
        0.5, 1.5, (system.sizes.swept_parameters, 5)
    ).astype(precision)
    kwargs = dict(
        drivers=driver_settings,
        duration=0.05,
        summarise_every=None,
        save_every=0.01,
        dt=0.01,
    )
    outputs = solver.kernel.output_arrays
    dropped = solver.solve(inits, params, **kwargs)
    loaned_state = dropped.state
    expected = np.array(dropped.time_domain_array)
    del dropped
    gc.collect()
    solver.solve(inits, params, on_device=True, **kwargs)
    solver.kernel.synchronize()
    for _, slot in outputs.host.iter_managed_arrays():
        assert slot.array is None
    second = solver.solve(inits, params, **kwargs)
    assert second.state is loaned_state
    np.testing.assert_array_equal(second.time_domain_array, expected)


@pytest.mark.nocudasim
def test_max_parallel_one_compiles_every_candidate_in_turn(
    solver_mutable, simple_initial_values, simple_parameters
):
    """max_parallel=1 never pays for a pool; both candidates compile."""
    solver = solver_mutable
    inits, params = _device_grid(
        solver, simple_initial_values, simple_parameters
    )
    runner = ComparisonRunner(
        solver, inits, params, 0.1, 0.0, 0.0, max_parallel=1
    )
    assert worth_parallelising(1e6, 2, runner._max_parallel) is False
    candidates = [
        Candidate("local", {"state_location": "local"}),
        Candidate("shared", {"state_location": "shared"}),
    ]
    with runner:
        accepted = runner.compile(candidates)
        assert accepted == candidates
        for candidate in candidates:
            runner.select(candidate)
            cached = solver.kernel.kernel_is_cached()
            assert cached


def test_runner_stages_the_batch_on_the_device(
    solver, simple_initial_values, simple_parameters
):
    """set_batch stages the wanted run count, cycling a short grid."""
    inits, params = _device_grid(
        solver, simple_initial_values, simple_parameters
    )
    runner = ComparisonRunner(
        solver, inits, params, 0.1, 0.0, 0.0, max_parallel=1
    )
    with runner:
        runner.set_batch(4 * inits.shape[1])
        assert runner.runs == 4 * inits.shape[1]
        assert runner.staged_bytes == 4 * (inits.nbytes + params.nbytes)


def test_can_spawn_workers_guards_top_level_scripts(tmp_path):
    """Check that cubie skips worker pools for top-level scripts."""
    script = tmp_path / "unguarded_probe.py"
    script.write_text(
        "from cubie.batchsolving.comparison import _can_spawn_workers\n"
        "print(_can_spawn_workers())\n",
        encoding="utf-8",
    )
    script_run = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert script_run.stdout.strip() == "False"

    command_run = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from cubie.batchsolving.comparison import "
                "_can_spawn_workers; print(_can_spawn_workers())"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert command_run.stdout.strip() == "True"

    package_dir = tmp_path / "spawn_probe_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "__main__.py").write_text(
        "from cubie.batchsolving.comparison import _can_spawn_workers\n"
        "print(_can_spawn_workers())\n",
        encoding="utf-8",
    )
    (tmp_path / "spawn_probe_mod.py").write_text(
        "from cubie.batchsolving.comparison import _can_spawn_workers\n"
        "print(_can_spawn_workers())\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{existing_path}"
        if existing_path
        else str(tmp_path)
    )
    package_run = subprocess.run(
        [sys.executable, "-m", "spawn_probe_pkg"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert package_run.stdout.strip() == "True"

    ordinary_module_run = subprocess.run(
        [sys.executable, "-m", "spawn_probe_mod"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert ordinary_module_run.stdout.strip() == "False"


@pytest.mark.nocudasim
def test_unguarded_script_compiles_candidates_once(tmp_path):
    """Verify cubie compiles an unguarded script once without re-entry."""
    counter_path = tmp_path / "runs.txt"
    cache_dir = tmp_path / "cache"
    script = tmp_path / "unguarded_compile.py"
    script.write_text(
        "from pathlib import Path\n"
        "from cubie.cache_root import set_cache_root\n"
        "from cubie.odesystems.symbolic.symbolicODE import "
        "create_ODE_system\n"
        "from cubie.batchsolving.comparison import (\n"
        "    Candidate,\n"
        "    ComparisonRunner,\n"
        "    worth_parallelising,\n"
        ")\n"
        "from cubie.batchsolving.solver import Solver\n"
        "from cubie.time_logger import default_timelogger\n"
        f"with open({str(counter_path)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('ran\\n')\n"
        f"set_cache_root(Path({str(cache_dir)!r}))\n"
        "system = create_ODE_system(\n"
        "    dxdt=[\n"
        "        'dx = -a * x + b * y * z',\n"
        "        'dy = a * x - b * y * z - c * y * y',\n"
        "        'dz = c * y * y',\n"
        "    ],\n"
        "    states={'x': 1.0, 'y': 0.0, 'z': 0.0},\n"
        "    parameters={'a': 0.04, 'b': 1e4, 'c': 3e7},\n"
        ")\n"
        "solver = Solver(system, algorithm='tsit5', atol=1e-4, rtol=1e-4)\n"
        "candidates = [\n"
        "    Candidate('radau5', {\n"
        "        'algorithm': 'radau_iia_5',\n"
        "        'linear_correction_type': 'bicgstab',\n"
        "        'preconditioner_type': 'neumann',\n"
        "        'preconditioner_order': 2,\n"
        "    }),\n"
        "    Candidate('heun', {'algorithm': 'heun-21'}),\n"
        "    Candidate('bs32', {'algorithm': 'bogacki-shampine-32'}),\n"
        "    Candidate('tsit5-local', {\n"
        "        'algorithm': 'tsit5',\n"
        "        'state_location': 'local',\n"
        "    }),\n"
        "    Candidate('tsit5-shared', {\n"
        "        'algorithm': 'tsit5',\n"
        "        'state_location': 'shared',\n"
        "    }),\n"
        "    Candidate('vern7-local', {\n"
        "        'algorithm': 'vern7',\n"
        "        'state_location': 'local',\n"
        "    }),\n"
        "    Candidate('vern7-shared', {\n"
        "        'algorithm': 'vern7',\n"
        "        'state_location': 'shared',\n"
        "    }),\n"
        "]\n"
        "try:\n"
        "    with ComparisonRunner(solver, max_parallel=4) as runner:\n"
        "        accepted = runner.compile(candidates)\n"
        "        assert accepted == candidates\n"
        "        starts = [\n"
        "            e.timestamp for e in default_timelogger.events\n"
        "            if e.name == 'compile_cuda_kernel'\n"
        "            and e.event_type == 'start'\n"
        "        ]\n"
        "        stops = [\n"
        "            e.timestamp for e in default_timelogger.events\n"
        "            if e.name == 'compile_cuda_kernel'\n"
        "            and e.event_type == 'stop'\n"
        "        ]\n"
        "        first_compile = stops[0] - starts[0]\n"
        "        assert worth_parallelising(\n"
        "            first_compile, len(candidates) - 1, 4\n"
        "        ) is True\n"
        "        for candidate in candidates:\n"
        "            runner.select(candidate)\n"
        "            assert solver.kernel.kernel_is_cached()\n"
        "finally:\n"
        "    solver.close()\n",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert counter_path.read_text(encoding="utf-8").splitlines() == ["ran"]

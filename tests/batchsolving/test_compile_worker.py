"""Tests for ``cubie.batchsolving._compile_worker``."""

import pickle

from cubie.batchsolving._compile_worker import compile_candidates


def test_compile_candidates_returns_one_error_per_settings_dict(system):
    """Each settings dict gets its own error message, in order."""
    settings_list = [{"algorithm": "no-such-algorithm"}, {"no_such_key": 1}]
    errors = compile_candidates(pickle.dumps(system), None, settings_list)
    assert len(errors) == len(settings_list)
    assert "no-such-algorithm" in errors[0]
    assert "no_such_key" in errors[1]


def test_compile_candidates_returns_none_for_an_unpicklable_system():
    """A system that cannot be unpickled returns ``None``."""
    assert compile_candidates(b"not a pickle", None, [{}]) is None

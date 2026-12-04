"""Tests for the candidate compile worker."""

import pickle

from cubie.batchsolving._compile_worker import compile_share


def test_compile_share_reports_each_candidate(system):
    """Each settings dict of a share gets its own error message."""
    settings_sets = [{"algorithm": "no-such-algorithm"}, {"no_such_key": 1}]
    errors = compile_share((pickle.dumps(system), None, settings_sets))
    assert len(errors) == len(settings_sets)
    assert "no-such-algorithm" in errors[0]
    assert "no_such_key" in errors[1]


def test_compile_share_declines_a_system_it_cannot_load():
    """A share whose system does not unpickle is handed back whole."""
    assert compile_share((b"not a pickle", None, [{}])) is None

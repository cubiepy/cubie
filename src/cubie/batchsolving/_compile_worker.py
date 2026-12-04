"""Compile candidate kernels in a process started on this module.

:class:`~cubie.batchsolving.comparison.ComparisonRunner` starts each
worker with ``python -m cubie.batchsolving._compile_worker``, so a
worker imports cubie and never the caller's script. The worker reads
one pickled ``(search path, share)`` pair from standard input and
writes the pickled result of :func:`compile_share` to standard output.

Published Functions
-------------------
:func:`compile_share`
    Compile one worker's share of the candidates.
:func:`main`
    Read a share, compile it and write its result.
"""

import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cubie.batchsolving.comparison import _compile_candidate


def compile_share(
    share: Tuple[bytes, Any, Sequence[Dict[str, Any]]],
) -> Optional[List[str]]:
    """Compile one worker's share of the candidates.

    Parameters
    ----------
    share
        The pickled system, the cache root override and one settings
        dict per candidate.

    Returns
    -------
    list of str or None
        One error message per candidate, empty for a candidate that
        compiled. ``None`` when this process cannot load the system,
        as when the system holds a function defined in the caller's
        script.
    """
    system_bytes, cache_root, settings_sets = share
    try:
        pickle.loads(system_bytes)
    except Exception:
        return None
    return [
        _compile_candidate(system_bytes, settings, cache_root)
        for settings in settings_sets
    ]


def main() -> None:
    """Read a share, compile it and write its result."""
    # Keep the result on its own descriptor and point descriptor 1 at
    # standard error, so nothing the compile prints joins the result.
    results = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    search_path, share = pickle.load(sys.stdin.buffer)
    # The system may name modules importable only on the caller's path.
    sys.path[:] = search_path
    with results:
        pickle.dump(compile_share(share), results)


if __name__ == "__main__":
    main()

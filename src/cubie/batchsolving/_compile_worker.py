"""Compile candidate kernels in a worker process.

Start a worker with ``python -m cubie.batchsolving._compile_worker``.
Write one pickled ``(search path, share)`` pair to its standard input
and read the pickled result of :func:`compile_share` from its standard
output.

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
        compiled, or ``None`` if this process cannot load the system.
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
    # standard error, so that compiler output stays out of the result.
    results = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    search_path, share = pickle.load(sys.stdin.buffer)
    # Use the caller's search path, because the system may name
    # modules found only there.
    sys.path[:] = search_path
    with results:
        pickle.dump(compile_share(share), results)


if __name__ == "__main__":
    main()

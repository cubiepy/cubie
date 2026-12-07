"""Compile candidate kernels in a separate Python process.

Run this module as ``python -m cubie.batchsolving._compile_worker``.
Write a pickled tuple ``(sys.path, system_bytes, cache_root,
settings_list)`` to its standard input. Read a pickled list of one
error message per candidate from its standard output.

Published Functions
-------------------
:func:`compile_candidates`
    Compile a kernel for each settings dict.
:func:`main`
    Compile the candidates received on standard input.
"""

import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Sequence

from cubie.batchsolving.comparison import _compile_candidate


def compile_candidates(
    system_bytes: bytes,
    cache_root: Any,
    settings_list: Sequence[Dict[str, Any]],
) -> Optional[List[str]]:
    """Compile a kernel for each settings dict.

    Parameters
    ----------
    system_bytes
        The pickled system.
    cache_root
        The cache directory to compile into, or ``None`` for the
        default.
    settings_list
        One dict of solver settings per candidate.

    Returns
    -------
    list of str or None
        One error string per candidate in input order (``""`` when the
        worker compiles the candidate without error), or ``None`` when
        this process cannot unpickle the system.
    """
    try:
        pickle.loads(system_bytes)
    except Exception:
        return None
    return [
        _compile_candidate(system_bytes, settings, cache_root)
        for settings in settings_list
    ]


def main() -> None:
    """Compile the candidates received on standard input.

    Write one error message per candidate to standard output.
    """
    # Keep a duplicate of standard output for the reply, then point
    # descriptor 1 at standard error, so that anything printed during
    # a compile stays out of the reply.
    reply = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    caller_path, system_bytes, cache_root, settings_list = pickle.load(
        sys.stdin.buffer
    )
    # Copy the caller's sys.path, so that every module the pickled
    # system needs can be imported.
    sys.path[:] = caller_path
    with reply:
        pickle.dump(
            compile_candidates(system_bytes, cache_root, settings_list),
            reply,
        )


if __name__ == "__main__":
    main()

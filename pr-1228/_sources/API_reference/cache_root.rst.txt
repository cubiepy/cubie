Cache root
==========

.. module:: cubie.cache_root

In :mod:`cubie.cache_root`, cubie resolves the shared root directory for its
on-disk generated source, CellML parse, and compiled-kernel caches. You can
call :func:`set_cache_root` to relocate every cache layer together at runtime
or inspect the active path with :func:`get_cache_root`.

.. autofunction:: get_cache_root

.. autofunction:: set_cache_root

.. autofunction:: get_cache_root_override

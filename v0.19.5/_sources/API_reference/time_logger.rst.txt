Time logging
============

.. module:: cubie.time_logger

In :mod:`cubie.time_logger`, cubie records compilation and solve timings on
the host and GPU. You can configure or inspect the shared
:data:`default_timelogger` instance, or construct a separate
:class:`TimeLogger`.

.. autoclass:: TimeLogger
   :members:
   :show-inheritance:

.. autodata:: default_timelogger

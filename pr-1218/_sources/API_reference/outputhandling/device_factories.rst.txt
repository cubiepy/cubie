Device function factories
=========================

In these leaf modules, cubie compiles the three CUDA device callbacks
exposed through
:class:`~cubie.outputhandling.output_functions.OutputFunctions` for
the integration loop.

State saving
------------

.. currentmodule:: cubie.outputhandling.save_state

.. autofunction:: save_state_factory

Summary updates
---------------

.. currentmodule:: cubie.outputhandling.update_summaries

.. autofunction:: update_summary_factory

Summary saving
--------------

.. currentmodule:: cubie.outputhandling.save_summaries

.. autofunction:: save_summary_factory

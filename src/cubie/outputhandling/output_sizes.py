"""Sizing containers for solver input and output arrays.

In this module, cubie computes the host and device array shapes needed
for single-run and batched CUDA solves. Through
:class:`ArraySizingClass`, cubie provides
:attr:`~cubie.outputhandling.output_sizes.ArraySizingClass.nonzero` on
every sizing container so you can replace zero-sized shapes with
minimal one-element placeholders before allocating memory.

Published Classes
-----------------
:class:`ArraySizingClass`
    Base container on which cubie provides
    :attr:`~cubie.outputhandling.output_sizes.ArraySizingClass.nonzero`
    for safe buffer allocation.

:class:`OutputArrayHeights`
    Per-sample row counts for time-series and summary outputs.

    >>> heights = OutputArrayHeights(state=10, observables=5)
    >>> heights.state
    10

:class:`SingleRunOutputSizes`
    Output array shapes for a single integration run.

:class:`BatchInputSizes`
    Input array shapes for a batch integration run.

:class:`BatchOutputSizes`
    Output array shapes for a batch integration run.

See Also
--------
:class:`~cubie.outputhandling.output_functions.OutputFunctions`
    Factory from which cubie builds :class:`OutputArrayHeights`.
:class:`~cubie.integrators.loops.ode_loop.IVPLoop`
    Integration loop factory in which cubie uses these output
    dimensions.
"""

from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from cubie.batchsolving.BatchSolverKernel import BatchSolverKernel
    from cubie.outputhandling.output_functions import OutputFunctions

from abc import ABC

import attrs

from cubie._utils import ensure_nonzero_size


@attrs.define
class ArraySizingClass(ABC):
    """Base class for solver input and output sizing containers.

    Notes
    -----
    You can read :attr:`nonzero` on any subclass so cubie replaces
    zero-sized integer or tuple fields with minimal one-element
    placeholders before host or device memory allocation.
    """

    @property
    def nonzero(self) -> "ArraySizingClass":
        """Return a copy with zero-sized shapes replaced by ones.

        Returns
        -------
        ArraySizingClass
            Copy in which cubie raises integer sizes to at least ``1``
            and replaces any tuple containing ``0`` or ``None`` with an
            all-ones tuple of the same length.

        Notes
        -----
        Because cubie cannot allocate zero-length CUDA buffers, you can
        read this property before preallocating host or device arrays.
        """
        new_obj = attrs.evolve(self)
        for field in attrs.fields(self.__class__):
            value = getattr(new_obj, field.name)
            if isinstance(value, (int, tuple)):
                setattr(new_obj, field.name, ensure_nonzero_size(value))
        return new_obj


@attrs.define
class OutputArrayHeights(ArraySizingClass):
    """Store per-sample row counts for time-series and summary outputs.

    Attributes
    ----------
    state : int, default 1
        Row count of the state output array, including one extra slot
        for timestamps when time saving is enabled.
    observables : int, default 1
        Row count of the observable output array.
    state_summaries : int, default 1
        Row count of the state summary output array.
    observable_summaries : int, default 1
        Row count of the observable summary output array.
    per_variable : int, default 1
        Summary output row count reserved per summarised variable.
    """

    state: int = attrs.field(
        default=1, validator=attrs.validators.instance_of(int)
    )
    observables: int = attrs.field(
        default=1, validator=attrs.validators.instance_of(int)
    )
    state_summaries: int = attrs.field(
        default=1, validator=attrs.validators.instance_of(int)
    )
    observable_summaries: int = attrs.field(
        default=1, validator=attrs.validators.instance_of(int)
    )
    per_variable: int = attrs.field(
        default=1, validator=attrs.validators.instance_of(int)
    )

    @classmethod
    def from_output_fns(
        cls, output_fns: "OutputFunctions"
    ) -> "OutputArrayHeights":
        """Compute array heights from an output-function factory.

        Parameters
        ----------
        output_fns
            Output-function factory configured with the requested
            outputs and summary metrics.

        Returns
        -------
        OutputArrayHeights
            Array heights derived from ``output_fns``.

        Notes
        -----
        When time saving is enabled, cubie adds one extra row to
        ``state`` for the saved timestamps.
        """
        state = output_fns.n_saved_states + 1 * output_fns.save_time
        observables = output_fns.n_saved_observables
        state_summaries = output_fns.state_summaries_output_height
        observable_summaries = output_fns.observable_summaries_output_height
        per_variable = output_fns.summaries_output_height_per_var
        obj = cls(
            state,
            observables,
            state_summaries,
            observable_summaries,
            per_variable,
        )
        return obj


@attrs.define
class SingleRunOutputSizes(ArraySizingClass):
    """Store 2D output array shapes for a single integration run.

    Cubie represents each shape as ``(time_samples, n_variables)`` for
    time-domain outputs or ``(summary_windows, n_summaries)`` for
    summary outputs.

    Attributes
    ----------
    state : tuple[int, int], default (1, 1)
        Shape of the state output array as
        ``(time_samples, n_variables)``.
    observables : tuple[int, int], default (1, 1)
        Shape of the observable output array as
        ``(time_samples, n_variables)``.
    state_summaries : tuple[int, int], default (1, 1)
        Shape of the state summary array as
        ``(summary_windows, n_summaries)``.
    observable_summaries : tuple[int, int], default (1, 1)
        Shape of the observable summary array as
        ``(summary_windows, n_summaries)``.
    """

    state: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    observables: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    state_summaries: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    observable_summaries: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )

    @classmethod
    def from_solver(
        cls, solver_instance: "BatchSolverKernel"
    ) -> "SingleRunOutputSizes":
        """Compute single-run output shapes from a solver kernel.

        Parameters
        ----------
        solver_instance
            Batch solver kernel from which cubie reads
            ``output_array_heights``, ``output_length``, and
            ``summaries_length``.

        Returns
        -------
        SingleRunOutputSizes
            Array shapes for one integration run.
        """
        heights = solver_instance.output_array_heights
        output_samples = solver_instance.output_length
        summarise_samples = solver_instance.summaries_length

        state = (output_samples, heights.state)
        observables = (output_samples, heights.observables)
        state_summaries = (summarise_samples, heights.state_summaries)
        observable_summaries = (
            summarise_samples,
            heights.observable_summaries,
        )
        obj = cls(
            state,
            observables,
            state_summaries,
            observable_summaries,
        )

        return obj


@attrs.define
class BatchInputSizes(ArraySizingClass):
    """Store input array shapes for a batch integration run.

    Attributes
    ----------
    initial_values : tuple[int, int], default (1, 1)
        Shape of the initial-values array as ``(n_states, n_runs)``.
    parameters : tuple[int, int], default (1, 1)
        Shape of the swept-parameters array as
        ``(n_parameters, n_runs)``.
    driver_coefficients : tuple[int, int, int], default (1, 1, 1)
        Shape of the driver coefficient array as
        ``(num_segments, num_drivers, order + 1)``, matching the
        compiled driver interpolator layout.
    """

    initial_values: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    parameters: Tuple[int, int] = attrs.field(
        default=(1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    driver_coefficients: Tuple[int, int, int] = attrs.field(
        default=(1, 1, 1), validator=attrs.validators.instance_of(Tuple)
    )

    @classmethod
    def from_solver(
        cls, solver_instance: "BatchSolverKernel"
    ) -> "BatchInputSizes":
        """Compute batch input shapes from a solver kernel.

        Parameters
        ----------
        solver_instance
            Batch solver kernel from which cubie reads ``num_runs``,
            ``system_sizes``, and ``coefficients_shape``.

        Returns
        -------
        BatchInputSizes
            Input array dimensions for the batch run.
        """
        system_sizes = solver_instance.system_sizes
        num_runs = solver_instance.num_runs
        initial_values = (system_sizes.states, num_runs)
        parameters = (system_sizes.swept_parameters, num_runs)
        driver_coefficients = solver_instance.coefficients_shape
        obj = cls(initial_values, parameters, driver_coefficients)
        return obj


@attrs.define
class BatchOutputSizes(ArraySizingClass):
    """Store 3D output array shapes for a batch integration run.

    Attributes
    ----------
    state : tuple[int, int, int], default (1, 1, 1)
        Shape of the state output array as
        ``(time_samples, n_variables, n_runs)``.
    observables : tuple[int, int, int], default (1, 1, 1)
        Shape of the observable output array as
        ``(time_samples, n_variables, n_runs)``.
    state_summaries : tuple[int, int, int], default (1, 1, 1)
        Shape of the state summary array as
        ``(summary_windows, n_summaries, n_runs)``.
    observable_summaries : tuple[int, int, int], default (1, 1, 1)
        Shape of the observable summary array as
        ``(summary_windows, n_summaries, n_runs)``.
    status_codes : tuple[int], default (1,)
        Shape of the per-run status code array as ``(n_runs,)``.
    iteration_counters : tuple[int, int, int], default (1, 4, 1)
        Shape of the iteration counter array as
        ``(time_samples, 4, n_runs)``. Cubie records Newton iterations,
        Krylov iterations, accepted steps, and rejected steps in the
        four channels.
    """

    state: Tuple[int, int, int] = attrs.field(
        default=(1, 1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    observables: Tuple[int, int, int] = attrs.field(
        default=(1, 1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    state_summaries: Tuple[int, int, int] = attrs.field(
        default=(1, 1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    observable_summaries: Tuple[int, int, int] = attrs.field(
        default=(1, 1, 1), validator=attrs.validators.instance_of(Tuple)
    )
    status_codes: Tuple[int] = attrs.field(
        default=(1,), validator=attrs.validators.instance_of(Tuple)
    )
    iteration_counters: Tuple[int, int, int] = attrs.field(
        default=(1, 4, 1), validator=attrs.validators.instance_of(Tuple)
    )

    @classmethod
    def from_solver(
        cls, solver_instance: "BatchSolverKernel"
    ) -> "BatchOutputSizes":
        """Compute batched 3D output shapes from a solver kernel.

        Parameters
        ----------
        solver_instance
            Batch solver kernel from which cubie reads ``num_runs``,
            ``save_counters``, and single-run output shapes.

        Returns
        -------
        BatchOutputSizes
            Output array dimensions for the batch run.

        Notes
        -----
        Cubie pairs the batch run count with the single-run shapes from
        :meth:`SingleRunOutputSizes.from_solver`, and sets
        ``iteration_counters`` to ``(0, 0, 0)`` when iteration counters
        are disabled.
        """
        single_run_sizes = SingleRunOutputSizes.from_solver(solver_instance)
        num_runs = solver_instance.num_runs
        state = (
            single_run_sizes.state[0],
            single_run_sizes.state[1],
            num_runs,
        )
        observables = (
            single_run_sizes.observables[0],
            single_run_sizes.observables[1],
            num_runs,
        )
        state_summaries = (
            single_run_sizes.state_summaries[0],
            single_run_sizes.state_summaries[1],
            num_runs,
        )
        observable_summaries = (
            single_run_sizes.observable_summaries[0],
            single_run_sizes.observable_summaries[1],
            num_runs,
        )
        status_codes = (num_runs,)

        # Iteration counters have shape (n_saves, 4, n_runs)
        # where 4 is for [Newton, Krylov, steps, rejections].
        # When counters are not requested the size collapses to a
        # placeholder, like every other inactive output.
        if solver_instance.save_counters:
            iteration_counters = (
                single_run_sizes.state[0],  # n_saves
                4,
                num_runs,
            )
        else:
            iteration_counters = (0, 0, 0)

        obj = cls(
            state,
            observables,
            state_summaries,
            observable_summaries,
            status_codes,
            iteration_counters,
        )
        return obj

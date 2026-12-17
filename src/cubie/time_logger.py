"""Time logging infrastructure for cubie compilation and runtime timing.

Published Classes
-----------------
:class:`TimeLogger`
    Callback-based timing system with configurable verbosity levels.

    >>> logger = TimeLogger(verbosity="default")
    >>> logger.register_event("build", "compile", "Build step")
    >>> logger.start_event("build")
    >>> logger.stop_event("build")  # doctest: +SKIP

:class:`CUDAEvent`
    CUDA event pair for GPU timeline timing.

Module-Level Instances
----------------------
:data:`default_timelogger`
    Global singleton ``TimeLogger`` (default verbosity ``None``).

See Also
--------
:mod:`cubie.cubie_cache`
    Uses ``default_timelogger`` for compile timing.
:class:`~cubie.batchsolving.BatchSolverKernel.BatchSolverKernel`
    Creates ``CUDAEvent`` instances for kernel timing.
"""

import time
from typing import Optional, Any
import attrs
from cubie._cudasim_extensions import cuda

VERBOSITY_LEVELS = frozenset(
    {"silent", "default", "verbose", "debug", None, "None"}
)
"""Accepted verbosity levels.

``"silent"`` records events without printing.
"""

RUNTIME_SPANS = ("solve_ivp", "solver_solve")
"""Runtime spans, outermost first. The first one recorded is the total."""

RUNTIME_DEVICE_COMPONENTS = (
    ("h2d_transfer", "h2d"),
    ("kernel", "kernel"),
    ("d2h_transfer", "d2h"),
)
"""Device event name prefixes and the labels they print under."""

RUNTIME_DEVICE_SPAN = "gpu_workload"
"""Device event enclosing the per-chunk components."""


def _is_device_event(name: str) -> bool:
    """Check whether a runtime event name is timed on the device."""
    prefixes = tuple(prefix for prefix, _ in RUNTIME_DEVICE_COMPONENTS)
    return name == RUNTIME_DEVICE_SPAN or name.startswith(prefixes)


@attrs.define(frozen=True)
class TimingEvent:
    """Record of a single timing event.

    Attributes
    ----------
    name : str
        Identifier for the event (e.g., 'dxdt_compilation')
    event_type : str
        Type of event: 'start', 'stop', or 'progress'
    timestamp : float
        Wall-clock time from time.perf_counter()
    metadata : dict
        Optional metadata (file names, sizes, counts, etc.)
    """

    name: str = attrs.field(validator=attrs.validators.instance_of(str))
    event_type: str = attrs.field(
        validator=attrs.validators.in_({"start", "stop", "progress"})
    )
    timestamp: float = attrs.field(
        validator=attrs.validators.instance_of(float)
    )
    metadata: dict = attrs.field(factory=dict)


class CUDAEvent:
    """CUDA event pair for timing measurements.

    Parameters
    ----------
    name : str, default="unnamed_cuda_event"
        Event identifier (e.g., "kernel_chunk_0")
    timelogger : TimeLogger, optional
        TimeLogger instance for registration. If None, uses default_timelogger.

    Attributes
    ----------
    name : str
        Event identifier
    _start_event : cuda.event or None
        Start event object
    _end_event : cuda.event or None
        End event object
    _verbosity : str or None
        TimeLogger verbosity (for no-op when None)
    """

    def __init__(
        self, name: str = "unnamed_cuda_event", timelogger=None
    ) -> None:
        self.name = name

        # Get TimeLogger instance for registration and verbosity check
        if timelogger is None:
            timelogger = default_timelogger
        self._timelogger = timelogger
        self._verbosity = timelogger.verbosity

        # Skip driver-event allocation when verbosity is None: every record/
        # elapsed method is a no-op then, so the batch kernel's 4 events/solve
        # would be created and discarded for nothing.
        if self._verbosity is not None:
            self._start_event = cuda.event()
            self._end_event = cuda.event()
        else:
            self._start_event = None
            self._end_event = None

        self.register()

    def register(self) -> None:
        """Register with the logger for the next timing retrieval."""
        self._timelogger._register_cuda_event(self)

    def record_start(self, stream) -> None:
        """Record start timestamp on given stream.

        Parameters
        ----------
        stream
            CUDA stream on which to record event

        Notes
        -----
        No-op when verbosity is None.
        Must be called before record_end().
        """
        if self._verbosity is None:
            return

        self._start_event.record(stream)

    def record_end(self, stream) -> None:
        """Record end timestamp on given stream.

        Parameters
        ----------
        stream
            CUDA stream on which to record event

        Notes
        -----
        No-op when verbosity is None.
        Must be called after record_start().
        """
        if self._verbosity is None:
            return

        self._end_event.record(stream)

    def elapsed_time_ms(self) -> float:
        """Calculate elapsed time in milliseconds.

        Read the elapsed time via ``cuda.event_elapsed_time`` without
        blocking or synchronising.

        Returns
        -------
        float
            Elapsed time in milliseconds, or ``0.0`` when ``verbosity``
            is ``None``.

        Notes
        -----
        Must be called after the stream has been synchronised
        externally.
        """
        if self._verbosity is None:
            return 0.0
        return cuda.event_elapsed_time(self._start_event, self._end_event)


class TimeLogger:
    """Callback-based timing system for compilation and solve runs.

    Parameters
    ----------
    verbosity : str or None, default=None
        Output verbosity level:

        - ``"silent"``: Record host and CUDA events without printing.
        - ``"default"``: Print aggregate category times.
        - ``"verbose"``: Print component-level timings and totals.
        - ``"debug"``: Print all start, stop, and progress events.
        - ``None`` or ``"None"``: Disable timing with no-op callbacks.

    Attributes
    ----------
    verbosity : str or None
        Current verbosity level.
    events : list[TimingEvent]
        Chronological list of recorded events.
    _active_starts : dict[str, tuple[float, bool]]
        Active event names mapped to ``(start_timestamp, skipped)``.
    _event_registry : dict[str, dict]
        Registered event metadata keyed by event label.

    Notes
    -----
    A shared instance is available as :data:`default_timelogger`.
    Call :meth:`set_verbosity` on it to change the global verbosity
    level.
    """

    def __init__(self, verbosity: Optional[str] = None) -> None:
        if verbosity not in VERBOSITY_LEVELS:
            raise ValueError(
                f"verbosity must be 'silent', 'default', 'verbose', "
                f"'debug', None, or 'None', got '{verbosity}'"
            )
        # Normalize string 'None' to None
        if verbosity == "None":
            verbosity = None
        self.verbosity = verbosity
        self.events: list[TimingEvent] = []
        self._active_starts: dict[str, tuple[float, bool]] = {}
        self._event_registry: dict[str, dict] = {}
        self._cuda_events: list = []  # Stores CUDAEvent instances

    def start_event(
        self, event_name: str, skipped: bool = False, **metadata: Any
    ) -> None:
        """Record the start of a timed operation.

        Parameters
        ----------
        event_name : str
            Unique identifier for this event
        skipped : bool, default=False
            If True, the event was found in cache and skipped
        **metadata : Any
            Optional metadata to store with event

        Raises
        ------
        ValueError
            If ``event_name`` is empty or not registered.

        Notes
        -----
        Events must be registered with :meth:`register_event` before
        use. Duplicate starts for an already-active event and calls
        made when ``verbosity`` is ``None`` are no-ops.
        """
        if self.verbosity is None:
            return

        if not event_name:
            raise ValueError("event_name cannot be empty")

        if event_name not in self._event_registry:
            raise ValueError(
                f"Event '{event_name}' not registered. "
                "Call _register_event() before using this event."
            )

        # If a job is logged twice for some reason, skip subsequent starts
        # to capture from first start to first return
        if event_name in self._active_starts:
            return

        timestamp = time.perf_counter()
        # Add skipped flag to metadata
        event_metadata = dict(metadata)
        event_metadata["skipped"] = skipped
        event = TimingEvent(
            name=event_name,
            event_type="start",
            timestamp=timestamp,
            metadata=event_metadata,
        )
        self.events.append(event)
        # Store both timestamp and skipped flag for efficient lookup in stop
        self._active_starts[event_name] = (timestamp, skipped)

        # Get custom start message if registered
        event_info = self._event_registry.get(event_name, {})
        custom_start = event_info.get("start_message")

        if self.verbosity == "debug":
            if skipped:
                print(
                    f"TIMELOGGER [DEBUG] Started: {event_name}... "
                    f"Skipped (found in cache)"
                )
            elif custom_start:
                print(
                    f"TIMELOGGER [DEBUG] "
                    f"{custom_start.format(label=event_name)}"
                )
            else:
                print(f"TIMELOGGER [DEBUG] Started: {event_name}")
        elif self.verbosity == "verbose":
            if skipped:
                print(f"Starting {event_name}... Skipped (found in cache)")
            elif custom_start:
                print(
                    custom_start.format(label=event_name), end="", flush=True
                )
            else:
                print(f"Starting {event_name}...", end="", flush=True)
        elif self.verbosity == "default" and custom_start:
            print(custom_start.format(label=event_name))

    def stop_event(self, event_name: str, **metadata: Any) -> None:
        """Record the end of a timed operation.

        Parameters
        ----------
        event_name : str
            Identifier matching a previous start_event call
        **metadata : Any
            Optional metadata to store with event

        Raises
        ------
        ValueError
            If ``event_name`` is empty or not registered.

        Notes
        -----
        Events must be registered with :meth:`register_event` before
        use. Calls with no matching active start and calls made when
        ``verbosity`` is ``None`` are no-ops.
        """
        if self.verbosity is None:
            return

        if not event_name:
            raise ValueError("event_name cannot be empty")

        if event_name not in self._event_registry:
            raise ValueError(
                f"Event '{event_name}' not registered. "
                "Call _register_event() before using this event."
            )

        if event_name not in self._active_starts:
            return  # skip extra stops if called twice

        start_timestamp, was_skipped = self._active_starts[event_name]
        timestamp = time.perf_counter()
        duration = timestamp - start_timestamp
        del self._active_starts[event_name]

        event = TimingEvent(
            name=event_name,
            event_type="stop",
            timestamp=timestamp,
            metadata=metadata,
        )
        self.events.append(event)

        # Get custom stop message if registered
        event_info = self._event_registry.get(event_name, {})
        custom_stop = event_info.get("stop_message")

        if self.verbosity == "debug":
            if custom_stop:
                stop_message = custom_stop.format(
                    label=event_name, duration=duration
                )
                print(f"TIMELOGGER [DEBUG] {stop_message}")
            else:
                print(
                    f"TIMELOGGER [DEBUG] Stopped: {event_name} "
                    f"({duration:.3f}s)"
                )
        elif self.verbosity == "verbose":
            # Only print completion for non-skipped events
            # (skipped events already printed their status in start_event)
            if not was_skipped:
                if custom_stop:
                    print(
                        custom_stop.format(label=event_name, duration=duration)
                    )
                else:
                    print(f" completed in {duration:.3f}s")
        elif self.verbosity == "default" and custom_stop:
            print(custom_stop.format(label=event_name, duration=duration))

    def progress(self, event_name: str, message: str, **metadata: Any) -> None:
        """Record a progress update within an operation.

        Parameters
        ----------
        event_name : str
            Identifier for the operation in progress
        message : str
            Progress message to log
        **metadata : Any
            Optional metadata to store with event

        Raises
        ------
        ValueError
            If event_name is empty or not registered.

        Notes
        -----
        Events must be registered with :meth:`register_event` before
        use. Progress events do not require matching start and stop
        calls, print only in ``"debug"`` mode, and are no-ops when
        ``verbosity`` is ``None``.
        """
        if self.verbosity is None:
            return

        if not event_name:
            raise ValueError("event_name cannot be empty")

        if event_name not in self._event_registry:
            raise ValueError(
                f"Event '{event_name}' not registered. "
                "Call _register_event() before using this event."
            )

        timestamp = time.perf_counter()
        metadata_with_msg = dict(metadata)
        metadata_with_msg["message"] = message
        event = TimingEvent(
            name=event_name,
            event_type="progress",
            timestamp=timestamp,
            metadata=metadata_with_msg,
        )
        self.events.append(event)

        if self.verbosity == "debug":
            print(f"TIMELOGGER [DEBUG] Progress: {event_name} - {message}")

    def get_event_duration(self, event_name: str) -> Optional[float]:
        """Return the duration of the most recent completed event.

        Parameters
        ----------
        event_name : str
            Name of the event to query.

        Returns
        -------
        float or None
            Duration in seconds of the most recent completed
            ``event_name`` pair, or ``None`` if no matching start/stop
            pair exists.
        """
        start_time = None
        stop_time = None

        # Search backwards for most recent pair
        for event in reversed(self.events):
            if event.name == event_name:
                if event.event_type == "stop" and stop_time is None:
                    stop_time = event.timestamp
                elif event.event_type == "start" and stop_time is not None:
                    start_time = event.timestamp
                    break

        if start_time is not None and stop_time is not None:
            return stop_time - start_time
        return None

    def get_aggregate_durations(
        self, category: Optional[str] = None
    ) -> dict[str, float]:
        """Aggregate event durations by category or across all events.

        Sum all completed durations for events with the same name,
        using the event registry to filter by category.

        Parameters
        ----------
        category : str, optional
            Registered category to filter by (``"codegen"``,
            ``"runtime"``, or ``"compile"``). When ``None``, all
            categories are included.

        Returns
        -------
        dict[str, float]
            Mapping of event names to total durations in seconds.
        """
        durations: dict[str, float] = {}
        event_starts: dict[str, float] = {}

        for event in self.events:
            # Filter by category using registry if requested
            if category is not None:
                event_info = self._event_registry.get(event.name)
                if event_info is None or event_info["category"] != category:
                    continue

            if event.event_type == "start":
                event_starts[event.name] = event.timestamp
            elif event.event_type == "stop":
                if event.name in event_starts:
                    duration = event.timestamp - event_starts[event.name]
                    durations[event.name] = (
                        durations.get(event.name, 0.0) + duration
                    )
                    del event_starts[event.name]

        return durations

    def _get_category_durations(self, cat: str) -> dict[str, float]:
        """Collect every recorded duration in a category, in seconds.

        Parameters
        ----------
        cat : str
            Category name ('codegen', 'compile', or 'runtime')

        Returns
        -------
        dict[str, float]
            Event names mapped to durations in seconds, in record order.
        """
        durations = self.get_aggregate_durations(category=cat)

        # Add CUDA event durations from metadata
        for event in self.events:
            if event.event_type == "stop" and "duration_ms" in event.metadata:
                event_info = self._event_registry.get(event.name)
                if event_info is None or event_info["category"] != cat:
                    continue
                # Convert ms to seconds for consistency
                duration_s = event.metadata["duration_ms"] / 1000.0
                durations[event.name] = duration_s

        return durations

    def _get_category_total(self, cat: str) -> float:
        """Calculate total duration for a category.

        Parameters
        ----------
        cat : str
            Category name ('codegen', 'compile', or 'runtime')

        Returns
        -------
        float
            Total duration in seconds for the category

        Notes
        -----
        The runtime total is host time: the outermost recorded span in
        ``RUNTIME_SPANS``, or the host events summed when none recorded.
        """
        durations = self._get_category_durations(cat)

        if cat == "runtime":
            for name in RUNTIME_SPANS:
                if name in durations:
                    return durations[name]
            return sum(
                duration
                for name, duration in durations.items()
                if not _is_device_event(name)
            )

        return sum(durations.values())

    def _device_breakdown_line(self) -> Optional[str]:
        """Render the runtime device components as one line, chunks summed."""
        durations = self._get_category_durations("runtime")

        parts = []
        for prefix, label in RUNTIME_DEVICE_COMPONENTS:
            total = sum(
                duration
                for name, duration in durations.items()
                if name.startswith(prefix)
            )
            if total > 0:
                parts.append(f"{total * 1000.0:.3f}ms {label}")

        if not parts:
            return None
        return "  device: " + ", ".join(parts)

    def print_summary(self, category: Optional[str] = None) -> None:
        """Print timing summary for all events or specific category.

        Parameters
        ----------
        category : str, optional
            If provided, print summary only for events in this category
            ('codegen', 'runtime', or 'compile'). If None, print all events.

        Notes
        -----
        Verbosity modes:

        - ``"silent"``: Clear recorded events without printing.
        - ``"default"``: Print one total line per category.
        - ``"verbose"``: Print category totals after inline timings.
        - ``"debug"``: Print per-event summaries per category.

        Calls made while an outer runtime span is open are skipped.
        CUDA event timings are retrieved automatically when ``category``
        is ``"runtime"`` or ``None``, and events are cleared after
        printing.
        """
        if self.verbosity is None:
            return

        if any(name in self._active_starts for name in RUNTIME_SPANS):
            return

        if self.verbosity == "silent":
            self._clear_events()
            return

        # Retrieve CUDA event timings when printing runtime summary
        if category == "runtime" or category is None:
            self._retrieve_cuda_events()

        if category is None:
            categories_to_print = ["codegen", "compile", "runtime"]
        else:
            categories_to_print = [category]

        if self.verbosity == "default":
            # Default mode: print one line per category
            for cat in categories_to_print:
                total = self._get_category_total(cat)
                if total > 0:
                    print(f"{cat} completed in {total:.3f}s")
                    if cat == "runtime":
                        device = self._device_breakdown_line()
                        if device:
                            print(device)

        elif self.verbosity == "verbose":
            # Verbose mode: individual timings printed inline during events
            # Now print category summaries at the end
            for cat in categories_to_print:
                total = self._get_category_total(cat)
                if total > 0:
                    print(f"\n{cat.capitalize()} total: {total:.3f}s")
                    if cat == "runtime":
                        device = self._device_breakdown_line()
                        if device:
                            print(device)

        elif self.verbosity == "debug":
            # Debug mode: individual start/stop already printed inline
            # Now print category summaries at the end
            for cat in categories_to_print:
                events_to_print = []

                # Get standard durations from start/stop pairs
                durations = self.get_aggregate_durations(category=cat)

                for name, duration in durations.items():
                    events_to_print.append((name, duration, False, cat))

                # Add CUDA event durations from metadata
                for event in self.events:
                    if event.event_type == "stop":
                        if "duration_ms" in event.metadata:
                            event_info = self._event_registry.get(event.name)
                            if event_info is None:
                                continue
                            if event_info["category"] != cat:
                                continue
                            duration_ms = event.metadata["duration_ms"]
                            events_to_print.append(
                                (event.name, duration_ms, True, cat)
                            )

                # Print events for this category
                if events_to_print:
                    print(f"\nTIMELOGGER {cat.capitalize()} Summary:")
                    for name, duration, is_cuda, _ in sorted(
                        events_to_print, key=lambda x: x[0]
                    ):
                        if is_cuda:
                            print(f"TIMELOGGER   {name}: {duration:.3f}ms")
                        else:
                            print(f"TIMELOGGER   {name}: {duration:.3f}s")

        # Clear events after printing to prevent bleeding between calls
        self._clear_events()

    def set_verbosity(self, verbosity: Optional[str]) -> None:
        """Set the verbosity level for this logger.

        Parameters
        ----------
        verbosity : str or None
            New verbosity level: ``"silent"`` (record host and CUDA
            events without printing), ``"default"``, ``"verbose"``,
            ``"debug"``, ``None``, or ``"None"``.

        Raises
        ------
        ValueError
            If ``verbosity`` is not a recognised level.

        Notes
        -----
        Changing verbosity does not clear existing events.
        """
        if verbosity not in VERBOSITY_LEVELS:
            raise ValueError(
                f"verbosity must be 'silent', 'default', 'verbose', "
                f"'debug', None, or 'None', got '{verbosity}'"
            )
        # Normalize string 'None' to None
        if verbosity == "None":
            verbosity = None
        self.verbosity = verbosity

    def register_event(
        self,
        label: str,
        category: str,
        description: str,
        start_message: Optional[str] = None,
        stop_message: Optional[str] = None,
    ) -> None:
        """Register an event with metadata for tracking and reporting.

        Parameters
        ----------
        label : str
            Event label used in :meth:`start_event` and
            :meth:`stop_event` calls.
        category : str
            Event category: ``"codegen"``, ``"runtime"``, or
            ``"compile"``.
        description : str
            Human-readable description included in printouts.
        start_message : str, optional
            Custom message to print when the event starts, using
            ``{label}`` as a placeholder. Defaults to the standard
            start format when ``None``.
        stop_message : str, optional
            Custom message to print when the event stops, using
            ``{label}`` and ``{duration}`` as placeholders. Defaults to
            the standard stop format when ``None``.

        Raises
        ------
        ValueError
            If ``category`` is not ``"codegen"``, ``"runtime"``, or
            ``"compile"``.

        Notes
        -----
        Register each timing event before calling :meth:`start_event`,
        :meth:`stop_event`, or :meth:`progress` so timings can be
        grouped by category.
        """
        if category not in {"codegen", "runtime", "compile"}:
            raise ValueError(
                f"category must be 'codegen', 'runtime', or 'compile', "
                f"got '{category}'"
            )
        if label not in self._event_registry:
            self._event_registry[label] = {
                "category": category,
                "description": description,
                "start_message": start_message,
                "stop_message": stop_message,
            }

    def print_message(
        self, message: str, min_verbosity: str = "verbose"
    ) -> None:
        """Print a message if the verbosity level is high enough.

        Parameters
        ----------
        message : str
            Message to print.
        min_verbosity : str, default="verbose"
            Minimum verbosity level required to print: ``"default"``,
            ``"verbose"``, or ``"debug"``. Higher verbosity levels
            include messages from lower ``min_verbosity`` thresholds.
            ``"silent"`` and ``None`` print nothing.

        Notes
        -----
        For one-time notifications such as cache-hit messages.
        """
        if self.verbosity is None:
            return

        verbosity_levels = {"default": 1, "verbose": 2, "debug": 3}
        current_level = verbosity_levels.get(self.verbosity, 0)
        required_level = verbosity_levels.get(min_verbosity, 2)

        if current_level >= required_level:
            print(message)

    def _register_cuda_event(self, event: "CUDAEvent") -> None:
        """Register a CUDA event for later timing retrieval (internal).

        Parameters
        ----------
        event : CUDAEvent
            CUDA event instance to register

        Notes
        -----
        Called internally by CUDAEvent.__init__().
        Events are stored until _retrieve_cuda_events() is called.
        No-op when verbosity is None.
        """
        if self.verbosity is None:
            return

        if event not in self._cuda_events:
            self._cuda_events.append(event)

        # Register with standard event registry
        self.register_event(event.name, "runtime", f"GPU event: {event.name}")

    def _retrieve_cuda_events(self) -> None:
        """Retrieve timing from all registered CUDA events.

        Convert CUDA event timings to :class:`TimingEvent` entries by
        calling :meth:`CUDAEvent.elapsed_time_ms` on each registered
        :class:`CUDAEvent`, then clear ``_cuda_events`` to avoid memory
        growth. No-op when ``verbosity`` is ``None`` or no events are
        registered.

        Notes
        -----
        Must be called after stream synchronisation.
        """
        if self.verbosity is None:
            return

        if not self._cuda_events:
            return

        # Process each CUDA event
        for event in self._cuda_events:
            # Get elapsed time (returns immediately, no blocking)
            elapsed_ms = event.elapsed_time_ms()

            # Create a TimingEvent with the duration in metadata
            timing_event = TimingEvent(
                name=event.name,
                event_type="stop",
                timestamp=0.0,  # Not used for CUDA events
                metadata={"duration_ms": elapsed_ms},
            )
            self.events.append(timing_event)

        # Clear list after retrieval
        self._cuda_events.clear()

    def discard_events(self) -> None:
        """Drop the recorded timing events without reading or printing them.

        Call this method in place of :meth:`print_summary` when you have
        not synchronized the streams that you recorded GPU events on.
        """
        self._clear_events()

    def _clear_events(self) -> None:
        """Clear all timing events.

        Notes
        -----
        Called automatically after print_summary to prevent event accumulation
        across multiple solve calls. Does not clear event registry.
        """
        self.events.clear()
        self._active_starts.clear()
        self._cuda_events.clear()


# Default global logger instance
# Use set_verbosity() to configure, or access via cubie.time_logger
default_timelogger = TimeLogger(verbosity=None)
"""Shared global :class:`TimeLogger` instance (verbosity ``None``)."""

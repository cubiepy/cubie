# no cover: start
"""Qt dialogs and helpers for editing ODE system parameters.

Provide :class:`ParametersEditor` and :func:`show_parameters_editor`
for editing default parameters on a
:class:`~cubie.odesystems.symbolic.SymbolicODE`,
:class:`PreParseEditor` and :func:`edit_pre_parse_dicts` for editing
parameter and initial-state dictionaries before building a system,
and :class:`FloatLineEdit` for numeric table cells.

See Also
--------
:mod:`cubie.gui.states_editor`
    Companion dialog and helper for initial state values.
:class:`~cubie.odesystems.symbolic.SymbolicODE`
    ODE system class edited by :class:`ParametersEditor`.
"""

from typing import TYPE_CHECKING, Optional

from qtpy.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QLineEdit, QPushButton, QLabel, QHeaderView,
    QMessageBox, QWidget,
)
from qtpy.QtCore import Qt

if TYPE_CHECKING:
    from cubie.odesystems.symbolic import SymbolicODE


class FloatLineEdit(QLineEdit):
    """Single-line numeric input widget with forgiving float parsing.

    Accept standard decimal numbers, scientific notation (``1e-5``),
    Fortran-style ``d`` exponents (``1.5d3``), and blank input (parsed
    as ``0.0``). Highlight invalid text with a light red background
    when editing finishes.

    Parameters
    ----------
    value
        Initial numeric value displayed in the field.
    parent
        Optional parent widget.
    """

    def __init__(self, value: float = 0.0, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._value = value
        self.setText(self._format_value(value))
        self.editingFinished.connect(self._on_editing_finished)
        self._valid = True

    def _format_value(self, value: float) -> str:
        """Format a numeric value for display in the text field."""
        if abs(value) < 1e-4 or abs(value) >= 1e6:
            return f"{value:.6e}"
        return f"{value:.6g}"

    def _on_editing_finished(self) -> None:
        """Validate the current text and update the stored float."""
        text = self.text().strip()
        try:
            self._value = self._parse_float(text)
            self._valid = True
            self.setStyleSheet("")
            self.setText(self._format_value(self._value))
        except ValueError:
            self._valid = False
            self.setStyleSheet("background-color: #ffcccc;")

    def _parse_float(self, text: str) -> float:
        """Parse text into a float with forgiving formatting rules.

        Accept standard decimals, scientific notation, Fortran-style
        ``d`` exponents, surrounding whitespace, and empty strings
        (returned as ``0.0``).

        Parameters
        ----------
        text
            Raw text from the line edit.

        Returns
        -------
        float
            Parsed numeric value.

        Raises
        ------
        ValueError
            If ``text`` cannot be parsed as a floating-point number.
        """
        text = text.strip().lower()
        if not text:
            return 0.0

        text = text.replace('d', 'e')

        return float(text)

    def value(self) -> float:
        """Return the last valid floating-point value.

        Returns
        -------
        float
            Stored numeric value. Remains at the previous valid value
            while the field contains invalid text.
        """
        return self._value

    def setValue(self, value: float) -> None:
        """Set the numeric value and clear any invalid-input highlight.

        Parameters
        ----------
        value
            New numeric value to store and display.
        """
        self._value = value
        self.setText(self._format_value(value))
        self._valid = True
        self.setStyleSheet("")

    def isValid(self) -> bool:
        """Return whether the most recent edit parsed as a valid float.

        Returns
        -------
        bool
            ``True`` when the stored value matches a valid parse of the
            field text, or ``False`` after an invalid edit.
        """
        return self._valid


def _value_table(parent_layout: QVBoxLayout, value_header: str):
    """Add a three-column Name/value/Unit table to ``parent_layout``."""
    table = QTableWidget()
    table.setColumnCount(3)
    table.setHorizontalHeaderLabels(["Name", value_header, "Unit"])
    header = table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.Stretch)
    header.setSectionResizeMode(1, QHeaderView.Fixed)
    header.setSectionResizeMode(2, QHeaderView.Fixed)
    table.setColumnWidth(1, 150)
    table.setColumnWidth(2, 100)
    parent_layout.addWidget(table)
    return table


def _fill_value_table(
    table: QTableWidget,
    values: dict[str, float],
    units: dict[str, str],
) -> dict[str, FloatLineEdit]:
    """Fill ``table`` with sorted rows and return the value editors."""
    edits = {}
    items = sorted(values.items())
    table.setRowCount(len(items))
    for row, (name, value) in enumerate(items):
        name_item = QTableWidgetItem(name)
        name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 0, name_item)

        edit = FloatLineEdit(value)
        edits[name] = edit
        table.setCellWidget(row, 1, edit)

        unit_item = QTableWidgetItem(units.get(name, ""))
        unit_item.setFlags(unit_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 2, unit_item)
    return edits


def _invalid_names(*edit_maps: dict[str, FloatLineEdit]) -> list[str]:
    """Return the names whose editor holds an invalid value."""
    return [
        name
        for edits in edit_maps
        for name, edit in edits.items()
        if not edit.isValid()
    ]


class ParametersEditor(QDialog):
    """Modal Qt dialog for editing default parameters on a SymbolicODE.

    Display each parameter's name, current default value, and unit in a
    sorted table. Clicking OK updates changed defaults on ``ode`` and
    closes the dialog, or warns if any entry is invalid or cannot be
    applied. Closing the dialog without clicking OK leaves ``ode``
    unchanged.

    Parameters
    ----------
    ode
        :class:`~cubie.odesystems.symbolic.SymbolicODE` instance to
        edit.
    parent
        Optional parent widget.

    Notes
    -----
    Requires an active ``QApplication``. Cubie creates a
    ``QApplication`` automatically when you call
    :func:`show_parameters_editor` or
    :meth:`~cubie.odesystems.symbolic.SymbolicODE.parameters_gui`.

    Examples
    --------
    >>> from qtpy.QtWidgets import QApplication
    >>> from cubie import create_ODE_system
    >>> from cubie.gui import ParametersEditor
    >>> ode = create_ODE_system(
    ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
    ... )
    >>> app = QApplication.instance() or QApplication([])
    >>> editor = ParametersEditor(ode)
    >>> editor.exec()  # doctest: +SKIP
    """

    def __init__(
        self,
        ode: "SymbolicODE",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._ode = ode
        self.setWindowTitle("Parameters Editor")
        self.setMinimumSize(500, 400)

        layout = QVBoxLayout(self)
        info = ode.get_parameters_info()
        self._table = _value_table(layout, "Value")
        self._value_edits = _fill_value_table(
            self._table,
            {item['name']: item['value'] for item in info},
            {item['name']: item['unit'] for item in info},
        )

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self._on_ok)
        button_layout.addWidget(ok_btn)
        layout.addLayout(button_layout)

    def _on_ok(self) -> None:
        """Save changed defaults to the system and accept the dialog."""
        invalid = _invalid_names(self._value_edits)
        if invalid:
            QMessageBox.warning(
                self,
                "Invalid Values",
                f"The following entries have invalid values: "
                f"{', '.join(invalid)}"
            )
            return
        defaults = self._ode.parameters.defaults
        changed = {
            name: edit.value()
            for name, edit in self._value_edits.items()
            if edit.value() != defaults[name]
        }
        try:
            self._ode.set_default_parameters(changed)
        except Exception as error:
            QMessageBox.warning(
                self,
                "Errors Applying Changes",
                f"The values could not be applied:\n{error}",
            )
            return
        self.accept()


class PreParseEditor(QDialog):
    """Modal Qt dialog for editing parameter and state value dicts.

    Display separate sorted tables for parameter values and initial
    state values before a system is built. Clicking OK validates every
    entry, stores the edited values in :attr:`result_parameters` and
    :attr:`result_initial_values`, and sets :attr:`accepted` to
    ``True``. Clicking Cancel leaves the stored dictionaries unchanged.

    Parameters
    ----------
    parameters_dict
        Mapping from parameter name to numeric value.
    initial_values
        Mapping from state name to initial numeric value.
    parameter_units
        Optional mapping from parameter name to display unit string.
    state_units
        Optional mapping from state name to display unit string.
    parent
        Optional parent widget.

    Notes
    -----
    Requires an active ``QApplication``. Cubie creates a
    ``QApplication`` automatically when you call
    :func:`edit_pre_parse_dicts`.

    See Also
    --------
    edit_pre_parse_dicts
        Launch this dialog and return the edited dictionaries.
    """

    def __init__(
        self,
        parameters_dict: dict[str, float],
        initial_values: dict[str, float],
        parameter_units: Optional[dict[str, str]] = None,
        state_units: Optional[dict[str, str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._parameters = dict(parameters_dict)
        self._initial_values = dict(initial_values)
        self._accepted = False
        self.setWindowTitle("CellML Model Setup")
        self.setMinimumSize(650, 500)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Parameters"))
        self._value_edits = _fill_value_table(
            _value_table(layout, "Value"),
            self._parameters,
            parameter_units or {},
        )
        layout.addWidget(QLabel("Initial State Values"))
        self._state_edits = _fill_value_table(
            _value_table(layout, "Initial Value"),
            self._initial_values,
            state_units or {},
        )

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self._on_ok)
        button_layout.addWidget(ok_btn)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)
        layout.addLayout(button_layout)

    @property
    def accepted(self) -> bool:
        """Whether the dialog was accepted by clicking OK."""
        return self._accepted

    @property
    def result_parameters(self) -> dict[str, float]:
        """Copy of the parameter dictionary, updated after OK."""
        return dict(self._parameters)

    @property
    def result_initial_values(self) -> dict[str, float]:
        """Copy of the initial-value dictionary, updated after OK."""
        return dict(self._initial_values)

    def _on_ok(self) -> None:
        """Validate entries, store edited dictionaries, and accept."""
        invalid = _invalid_names(self._value_edits, self._state_edits)
        if invalid:
            QMessageBox.warning(
                self, "Invalid Values",
                "Invalid entries: " + ", ".join(invalid),
            )
            return

        for name, edit in self._value_edits.items():
            self._parameters[name] = edit.value()
        for name, edit in self._state_edits.items():
            self._initial_values[name] = edit.value()

        self._accepted = True
        self.accept()


def edit_pre_parse_dicts(
    parameters_dict: dict[str, float],
    initial_values: dict[str, float],
    parameter_units: Optional[dict[str, str]] = None,
    state_units: Optional[dict[str, str]] = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Open :class:`PreParseEditor` and return the edited dictionaries.

    Create a temporary ``QApplication`` when none is running, display
    the modal dialog, and return the edited dictionaries when the user
    clicks OK or the original dictionaries when the user cancels.

    Parameters
    ----------
    parameters_dict
        Mapping from parameter name to numeric value.
    initial_values
        Mapping from state name to initial numeric value.
    parameter_units
        Optional mapping from parameter name to display unit string.
    state_units
        Optional mapping from state name to display unit string.

    Returns
    -------
    tuple of (dict[str, float], dict[str, float])
        ``(parameters_dict, initial_values)`` after clicking OK, or the
        original input dictionaries unchanged on cancel.

    Examples
    --------
    >>> from cubie.gui.parameters_editor import edit_pre_parse_dicts
    >>> params, inits = edit_pre_parse_dicts(  # doctest: +SKIP
    ...     {"k": 1.0}, {"x": 0.0}
    ... )
    """
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    editor = PreParseEditor(
        parameters_dict, initial_values, parameter_units, state_units,
    )
    editor.exec() if hasattr(editor, 'exec') else editor.exec_()

    if created_app:
        app.quit()

    if editor.accepted:
        return editor.result_parameters, editor.result_initial_values
    return parameters_dict, initial_values


def show_parameters_editor(
    ode: "SymbolicODE",
    blocking: bool = True,
) -> Optional[ParametersEditor]:
    """Display :class:`ParametersEditor` for a symbolic ODE system.

    Create a ``QApplication`` when none is running and show a
    :class:`ParametersEditor` bound to ``ode``.

    Parameters
    ----------
    ode
        :class:`~cubie.odesystems.symbolic.SymbolicODE` instance to
        edit.
    blocking
        When ``True`` (default), wait until the dialog closes and
        return ``None``. When ``False``, show the dialog without
        blocking and return the dialog instance.

    Returns
    -------
    ParametersEditor or None
        Open dialog instance when ``blocking`` is ``False``, or
        ``None`` when ``blocking`` is ``True``.

    Examples
    --------
    >>> from cubie import create_ODE_system
    >>> from cubie.gui.parameters_editor import show_parameters_editor
    >>> ode = create_ODE_system(
    ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
    ... )
    >>> show_parameters_editor(ode)  # doctest: +SKIP
    """
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    editor = ParametersEditor(ode)

    if blocking:
        editor.exec() if hasattr(editor, 'exec') else editor.exec_()
        if created_app:
            app.quit()
        return None
    else:
        editor.show()
        return editor
# no cover: end

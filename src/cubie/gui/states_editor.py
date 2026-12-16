# no cover: start
"""Qt dialog and helper for editing ODE system initial states.

Provide :class:`StatesEditor` and :func:`show_states_editor` for
viewing and editing default initial state values on a
:class:`~cubie.odesystems.symbolic.SymbolicODE`.

See Also
--------
:mod:`cubie.gui.parameters_editor`
    Companion dialogs and helpers for parameter values.
:class:`~cubie.odesystems.symbolic.SymbolicODE`
    ODE system class edited by :class:`StatesEditor`.
"""

from typing import TYPE_CHECKING, Optional

from qtpy.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QPushButton, QLabel, QHeaderView, QMessageBox,
    QWidget,
)
from qtpy.QtCore import Qt

from cubie.gui.parameters_editor import FloatLineEdit

if TYPE_CHECKING:
    from cubie.odesystems.symbolic import SymbolicODE


class StatesEditor(QDialog):
    """Modal Qt dialog for editing default initial states on a SymbolicODE.

    Display each state's name, current default initial value, and unit
    in a sorted table. Clicking OK applies the edited initial values to
    ``ode`` and closes the dialog, or warns if any entry is invalid or
    cannot be applied. Closing the dialog without clicking OK leaves
    ``ode`` unchanged.

    Parameters
    ----------
    ode
        :class:`~cubie.odesystems.symbolic.SymbolicODE` instance to
        edit.
    parent
        Optional parent widget.

    Notes
    -----
    Instantiate this dialog inside an existing Qt application, or call
    :func:`show_states_editor` or
    :meth:`~cubie.odesystems.symbolic.SymbolicODE.states_gui` to create
    one automatically.

    Examples
    --------
    >>> from qtpy.QtWidgets import QApplication
    >>> from cubie import create_ODE_system
    >>> from cubie.gui import StatesEditor
    >>> ode = create_ODE_system(
    ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
    ... )
    >>> app = QApplication.instance() or QApplication([])
    >>> editor = StatesEditor(ode)
    >>> editor.exec()  # doctest: +SKIP
    """

    def __init__(
        self,
        ode: "SymbolicODE",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._ode = ode
        self._value_edits: dict[str, FloatLineEdit] = {}

        self._setup_ui()
        self._populate_table()

    def _setup_ui(self) -> None:
        """Build the dialog layout, table widget, and OK button."""
        self.setWindowTitle("Initial States Editor")
        self.setMinimumSize(500, 400)

        layout = QVBoxLayout(self)

        info_label = QLabel(
            "Edit initial values for state variables.\n"
            "These values are used as the starting point for simulations."
        )
        layout.addWidget(info_label)

        self._table = QTableWidget()
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Initial Value", "Unit"]
        )

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        self._table.setColumnWidth(1, 150)
        self._table.setColumnWidth(2, 100)

        layout.addWidget(self._table)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self._on_ok)
        button_layout.addWidget(ok_btn)

        layout.addLayout(button_layout)

    def _populate_table(self) -> None:
        """Fill the table with state names, initial values, and units."""
        states = self._ode.get_states_info()

        states.sort(key=lambda x: x['name'])

        self._table.setRowCount(len(states))

        for row, state in enumerate(states):
            name = state['name']
            value = state['value']
            unit = state['unit']

            name_item = QTableWidgetItem(name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, 0, name_item)

            value_edit = FloatLineEdit(value)
            self._value_edits[name] = value_edit
            self._table.setCellWidget(row, 1, value_edit)

            unit_item = QTableWidgetItem(unit)
            unit_item.setFlags(unit_item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, 2, unit_item)

    def _on_ok(self) -> None:
        """Save edited initial values to the system and accept."""
        invalid_edits = [
            name for name, edit in self._value_edits.items()
            if not edit.isValid()
        ]
        if invalid_edits:
            QMessageBox.warning(
                self,
                "Invalid Values",
                f"The following entries have invalid values: "
                f"{', '.join(invalid_edits)}"
            )
            return

        values = {
            name: edit.value() for name, edit in self._value_edits.items()
        }
        try:
            self._ode.set_initial_values(values)
        except Exception as error:
            QMessageBox.warning(
                self,
                "Errors Applying Changes",
                f"The values could not be applied:\n{error}",
            )
            return
        self.accept()


def show_states_editor(
    ode: "SymbolicODE",
    blocking: bool = True,
) -> Optional[StatesEditor]:
    """Display :class:`StatesEditor` for a symbolic ODE system.

    Create a ``QApplication`` when none is running and show a
    :class:`StatesEditor` bound to ``ode``.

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
    StatesEditor or None
        Open dialog instance when ``blocking`` is ``False``, or
        ``None`` when ``blocking`` is ``True``.

    Examples
    --------
    >>> from cubie import create_ODE_system
    >>> from cubie.gui.states_editor import show_states_editor
    >>> ode = create_ODE_system(
    ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
    ... )
    >>> show_states_editor(ode)  # doctest: +SKIP
    """
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    editor = StatesEditor(ode)

    if blocking:
        editor.exec() if hasattr(editor, 'exec') else editor.exec_()
        if created_app:
            app.quit()
        return None
    else:
        editor.show()
        return editor
# no cover: end

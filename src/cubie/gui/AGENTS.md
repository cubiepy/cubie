<!-- Parent: ../AGENTS.md -->

# gui

## Purpose
In `cubie.gui`, cubie provides optional Qt editor dialogs for inspecting and
editing a `SymbolicODE`'s parameters and initial states. You use
`ParametersEditor` and `StatesEditor` to edit a live `SymbolicODE`, and
`PreParseEditor` to edit plain parameter and initial-value dictionaries before
building a `SymbolicODE` so you can pass them into `parse_system()`. Cubie
abstracts the Qt binding through `qtpy` (PyQt6, PyQt5, PySide6, or PySide2).

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Where cubie re-exports `ParametersEditor` and `StatesEditor` as the package's public exports. |
| `parameters_editor.py` | Where cubie defines `FloatLineEdit`, `ParametersEditor` (for editing live parameter values), `PreParseEditor` (for editing plain parameter and initial-value dictionaries), and the `show_parameters_editor()` and `edit_pre_parse_dicts()` wrappers. |
| `states_editor.py` | Where cubie defines `StatesEditor` (for editing live initial states) and the `show_states_editor()` wrapper. |

## SymbolicODE coupling
- In `ParametersEditor`, cubie reads `get_parameters_info()`, compares edits
  against `ode.parameters.defaults`, and saves changed values through
  `set_default_parameters()`. In `StatesEditor`, cubie reads
  `get_states_info()` and saves all edited values through
  `set_initial_values()`. Cubie imports `SymbolicODE` under `TYPE_CHECKING`
  only.
- In `PreParseEditor`, cubie accepts and returns plain dictionaries. Cubie
  updates `result_parameters` and `result_initial_values` and sets `accepted`
  to `True` only when the user clicks OK. When the user cancels
  `edit_pre_parse_dicts()`, cubie returns the input dictionaries unchanged.
- In `show_parameters_editor()`, `show_states_editor()`, and
  `edit_pre_parse_dicts()`, cubie creates a `QApplication` when none exists
  and quits that temporary application after a blocking dialog closes.
- Set `QT_QPA_PLATFORM=offscreen` when instantiating or testing these dialogs
  headless.

## Dependencies
- `qtpy` with one of PyQt6, PyQt5, PySide6, or PySide2.
- `cubie.odesystems.symbolic.SymbolicODE` (imported under `TYPE_CHECKING` only).

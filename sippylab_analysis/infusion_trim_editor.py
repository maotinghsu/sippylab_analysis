"""Human-editable exclusion table used only by the infusion QC window."""
from copy import deepcopy

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QDoubleSpinBox, QLineEdit, QComboBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView)

from .infusion_trimming import (available_scopes, recording_duration, validate_intervals,
                                apply_exclusions)
from .infusion_signals import available_signals


class ExclusionEditor(QWidget):
    applied = pyqtSignal()
    display_changed = pyqtSignal()
    selection_changed = pyqtSignal(float, float)
    draft_changed = pyqtSignal()

    def __init__(self, session, cursor_time, parent=None):
        super().__init__(parent)
        self.session, self.cursor_time = session, cursor_time
        self.duration = recording_duration(session)
        self.scope_labels = available_scopes(session)
        sigs = available_signals(session)
        self.selection_signal = next((s for s in ("vm", "lfp", "fp_red", "fp_green") if s in sigs), "lfp")
        selection_names = {"vm": "Vm", "lfp": "LFP", "fp_red": "FP Red", "fp_green": "FP Green"}
        self.history = []
        self.loading = False
        self.changed_since_save = False
        self.setMinimumWidth(380)
        layout = QVBoxLayout(self)
        heading = QLabel("Exclude bad periods — WaveSurfer seconds\nRaw data and the time axis are preserved.")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        form = QFormLayout()
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.start, self.end):
            spin.setDecimals(9)
            spin.setRange(0, self.duration)
            spin.setSingleStep(.1)
        self.end.setValue(min(1., self.duration))
        form.addRow("Start (included in exclusion)", self.start)
        form.addRow("End (not excluded)", self.end)
        self.scope = QComboBox()
        for key, label in self.scope_labels.items():
            self.scope.addItem(label, key)
        form.addRow("Signals", self.scope)
        self.reason = QLineEdit()
        self.reason.setPlaceholderText("Required, e.g. cell lost / recording artifact")
        form.addRow("Reason", self.reason)
        layout.addLayout(form)
        self.select_region = QCheckBox("Show draggable cyan selection on " + selection_names.get(self.selection_signal, self.selection_signal))
        self.select_region.setToolTip("Drag the band or its edges; cyan is only a selection, not an exclusion.")
        layout.addWidget(self.select_region)
        self.select_region.toggled.connect(self.display_changed)
        self.start.valueChanged.connect(self.emit_selection)
        self.end.valueChanged.connect(self.emit_selection)
        buttons = QHBoxLayout()
        for title, callback in (("Add interval", self.add_interval), ("Update selected", self.update_selected)):
            button = QPushButton(title)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        tail = QPushButton("Exclude from cursor to recording end")
        tail.setToolTip("Uses the last trace-click time (or current playback frame); requires a reason and scope.")
        tail.clicked.connect(self.exclude_tail)
        layout.addWidget(tail)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Start (s)", "End (s)", "Signals", "Reason"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(135)
        self.table.cellChanged.connect(self.table_changed)
        self.table.itemSelectionChanged.connect(self.row_selected)
        layout.addWidget(self.table, 1)
        controls = QHBoxLayout()
        for title, callback in (("Remove", self.remove_selected), ("Undo", self.undo), ("Reset all", self.reset)):
            button = QPushButton(title)
            button.clicked.connect(callback)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.raw_overlay = QCheckBox("Show excluded raw values (grey; never analyzed)")
        self.raw_overlay.toggled.connect(self.display_changed)
        layout.addWidget(self.raw_overlay)
        self.apply_button = QPushButton("Apply exclusions and recompute affected baselines")
        self.apply_button.clicked.connect(self.apply)
        layout.addWidget(self.apply_button)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.last_rows = []
        rows = session.get("qc_exclusion_draft", session.get("qc_exclusions", {}).get("intervals", []))
        self.load_rows(rows)
        self.update_message()

    def emit_selection(self, *_):
        self.selection_changed.emit(self.start.value(), self.end.value())

    def set_selection(self, start, end, notify=True):
        for widget, value in ((self.start, start), (self.end, end)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        if notify:
            self.emit_selection()

    def rows(self):
        rows = []
        for row in range(self.table.rowCount()):
            # Retain invalid numeric text in an in-memory draft until corrected.
            values = [self.table.item(row, col).text() for col in (0, 1, 3)]
            rows.append(dict(start_s=values[0], end_s=values[1],
                             scope=self.table.cellWidget(row, 2).currentData(), reason=values[2]))
        return rows

    def load_rows(self, rows):
        self.loading = True
        # Qt defers deleting replaced cell widgets. Hide/remove the old combo
        # boxes now so they cannot briefly float over the first numeric column.
        for index in range(self.table.rowCount()):
            combo = self.table.cellWidget(index, 2)
            if combo is not None:
                combo.hide()
                self.table.removeCellWidget(index, 2)
                combo.deleteLater()
        self.table.clearContents()
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for col, key in ((0, "start_s"), (1, "end_s"), (3, "reason")):
                item = QTableWidgetItem(str(row[key]))
                item.setToolTip(str(row[key]))
                self.table.setItem(index, col, item)
            combo = QComboBox()
            for key, label in self.scope_labels.items():
                combo.addItem(label, key)
            if row["scope"] not in self.scope_labels:
                raise ValueError("Stored exclusion scope targets a signal not acquired in this session")
            combo.setCurrentIndex(combo.findData(row["scope"]))
            combo.currentIndexChanged.connect(self.table_changed)
            self.table.setCellWidget(index, 2, combo)
        self.loading = False
        self.last_rows = self.rows()

    def record_draft(self):
        rows = self.rows()
        applied = self.session.get("qc_exclusions", {}).get("intervals", [])
        try:
            matches = validate_intervals(rows, self.duration) == applied
        except ValueError:
            matches = False
        if matches:
            self.session.pop("qc_exclusion_draft", None)
        else:
            self.session["qc_exclusion_draft"] = deepcopy(rows)
        self.update_message()
        self.draft_changed.emit()

    def table_changed(self, *_):
        if self.loading:
            return
        self.history.append(deepcopy(self.last_rows))
        self.last_rows = self.rows()
        self.record_draft()

    def replace_rows(self, rows):
        self.history.append(deepcopy(self.last_rows))
        self.load_rows(rows)
        self.record_draft()

    def proposed_interval(self):
        return validate_intervals([dict(start_s=self.start.value(), end_s=self.end.value(),
            scope=self.scope.currentData(), reason=self.reason.text())], self.duration)[0]

    def add_interval(self):
        try:
            self.replace_rows(self.rows() + [self.proposed_interval()])
        except ValueError as error:
            self.show_error(error)

    def update_selected(self):
        row = self.table.currentRow()
        if row < 0:
            self.show_error("Select a table row to update")
            return
        try:
            rows = self.rows()
            rows[row] = self.proposed_interval()
            self.replace_rows(rows)
        except ValueError as error:
            self.show_error(error)

    def row_selected(self):
        row = self.table.currentRow()
        if self.loading or row < 0:
            return
        try:
            interval = self.rows()[row]
            self.set_selection(float(interval["start_s"]), float(interval["end_s"]))
            self.scope.setCurrentIndex(self.scope.findData(interval["scope"]))
            self.reason.setText(interval["reason"])
            self.reason.setCursorPosition(0)
        except ValueError:
            pass  # A temporarily invalid table cell is reported by Apply.

    def exclude_tail(self):
        self.set_selection(max(0., min(self.duration, self.cursor_time())), self.duration)
        self.add_interval()

    def remove_selected(self):
        row = self.table.currentRow()
        if row >= 0:
            rows = self.rows()
            rows.pop(row)
            self.replace_rows(rows)

    def undo(self):
        if self.history:
            self.load_rows(self.history.pop())
            self.record_draft()

    def reset(self):
        self.replace_rows([])

    def apply(self):
        try:
            apply_exclusions(self.session, self.rows())
            self.changed_since_save = True
            self.load_rows(self.session["qc_exclusions"]["intervals"])
            self.update_message()
            self.applied.emit()
            return True
        except (ValueError, KeyError) as error:
            self.show_error(error)
            return False

    def show_error(self, error):
        self.message.setStyleSheet("color: #c05020")
        self.message.setText(str(error))

    def update_message(self):
        self.message.setStyleSheet("")
        if "qc_exclusion_draft" in self.session:
            self.message.setText("Unapplied table edits. Apply before accepting QC.\nClosing new-session QC retains this draft in memory and pauses the queue.")
        else:
            analysis = self.session.get("analysis_data", {})
            counts = analysis.get("sample_counts", {})
            text = "\n".join(f"{name}: {count['user_excluded']:,} excluded; {count['finite_usable']:,} finite usable"
                             for name, count in counts.items())
            warnings = "\n".join(analysis.get("warnings", []))
            self.message.setText((text + "\n" + warnings).strip() or "No user exclusions. Add an interval only if needed.")

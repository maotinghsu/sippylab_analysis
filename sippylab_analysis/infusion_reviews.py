"""Human-facing metadata, continuous-cell and Optopatch type reviews.

These dialogs only collect decisions; the window owns queue advancement and
the dataset helpers own numerical calculations. Closing a dialog is a pause.
"""
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QFormLayout, QLabel, QLineEdit,
    QComboBox, QDoubleSpinBox, QDialogButtonBox, QPushButton, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView)

from .infusion_intrinsic import classify_optopatch, confirm_optopatch


def attention(parent, message, field=None, details=""):
    """Expected input errors stay readable; tracebacks are expandable details."""
    box = QMessageBox(QMessageBox.Warning, "Infusion workflow needs attention", str(message),
                      QMessageBox.Ok, parent)
    if details:
        box.setDetailedText(details)
    box.exec_()
    if field is not None:
        field.setFocus()


def read_only_item(value):
    item = QTableWidgetItem(str(value))
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    item.setToolTip(str(value))
    return item


class MouseSheetReview(QDialog):
    """Preview every relevant row, then explicitly import exactly one."""
    def __init__(self, rows, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.setWindowTitle("Recording sheet: choose and confirm one Information row")
        self.resize(1100, 600)
        layout = QVBoxLayout(self)
        note = QLabel("This is a read-only import. Confirm the date/treatment row. Brain Region supplies only a Whole-cell default; "
                      "session treatment/dose and LFP region must be confirmed during pairing.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.fields = ["mouse_id", "recording_date", "genotype", "strain", "sex", "group",
                       "whole_cell_region_default", "sheet_treatment", "sheet_dose_mg_kg"]
        self.table = QTableWidget(len(rows), len(self.fields) + 1)
        self.table.setHorizontalHeaderLabels(["Excel row", "Mouse", "Date", "Genotype", "Strain", "Sex",
                                              "Group", "WC default", "Treatment", "Dose mg/kg"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((80, 85, 115, 190, 90, 70, 80, 110, 95, 95)):
            self.table.setColumnWidth(column, width)
        for i, row in enumerate(rows):
            values = [row["provenance"]["excel_row"], *[row["values"].get(key, "") for key in self.fields]]
            for j, value in enumerate(values):
                self.table.setItem(i, j, read_only_item(value))
            self.table.item(i, 2).setText(str(values[2]).split("T", 1)[0])
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Import selected row (I confirm)")
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def confirm(self):
        row = self.table.currentRow()
        if row < 0:
            attention(self, "Select the Information row to import", self.table)
            return
        self.selected = self.rows[row]
        self.accept()


class CellOverview(QDialog):
    """Continuous Vm at native sample rates with explicit sweep boundaries."""
    def __init__(self, raw_cell_id, sweeps, defaults, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Raw cell {raw_cell_id}: characterization overview")
        self.resize(1250, 820)
        self.decision = None
        root = QVBoxLayout(self)
        note = QLabel("Continuous acquisition order (sweeps concatenated, not wall-clock gaps). Dashed lines mark sweep boundaries. "
                      "Accept this cell to review resistance; Reject excludes this raw ID from later stages. Close / Pause retains it for Continue.")
        note.setWordWrap(True)
        root.addWidget(note)
        self.vm, self.current = pg.PlotWidget(), pg.PlotWidget()
        self.current.setXLink(self.vm)
        for plot, label in ((self.vm, "Vm (mV)"), (self.current, "Current (pA)")):
            plot.setLabel("left", label)
            plot.setLabel("bottom", "Continuous acquisition time", units="s")
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            root.addWidget(plot, 1)
        self.boundaries = []
        offset = 0.
        for key, sweep in sweeps.items():
            fs = sweep["sampling_rate_hz"]
            times = offset + np.arange(len(sweep["vm_mV"])) / fs
            self.boundaries.append((key, offset, fs))
            for plot, field in ((self.vm, "vm_mV"), (self.current, "current_pA")):
                plot.plot(times, sweep[field], pen="w", connect="finite")
                line = pg.InfiniteLine(offset, pen=pg.mkPen("#9ba4b4", style=Qt.DashLine))
                line.setToolTip(f"{key}; {fs:g} Hz; continuous start {offset:.3f} s")
                plot.addItem(line)
            offset += len(times) / fs
        form = QFormLayout()
        root.addLayout(form)
        self.cell_type = QComboBox()
        self.cell_type.setEditable(True)
        self.cell_type.addItems(["MSN", "D1", "D2", "Undetermined MSN", "CIN", "FSI", "Other"])
        self.cell_type.setCurrentText(defaults.get("cell_type", "MSN"))
        self.region = QLineEdit(defaults.get("whole_cell", ""))
        self.height = QDoubleSpinBox()
        self.height.setRange(-150, 100)
        self.height.setValue(defaults.get("peak_height_mV", -15.))
        self.step = QDoubleSpinBox()
        self.step.setRange(-2000, -1)
        self.step.setValue(defaults.get("selected_current_pA", -200.))
        self.reason = QLineEdit(defaults.get("reason", ""))
        for title, field in (("Cell type (explicit types are preserved during Optopatch)", self.cell_type),
                             ("Whole-cell region (required only for an accepted cell)", self.region),
                             ("Characterization AP peak height (mV; not ramp dV/dt)", self.height),
                             ("Selected step for resting Vm / sag / non-MSN resistance (pA)", self.step),
                             ("Review note / reason for rejecting this cell", self.reason)):
            form.addRow(title, field)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Keep cell and review resistance")
        buttons.button(QDialogButtonBox.Cancel).setText("Pause queue")
        reject = buttons.addButton("Reject cell and continue", QDialogButtonBox.ActionRole)
        reject.clicked.connect(lambda: self.confirm(False))
        buttons.accepted.connect(lambda: self.confirm(True))
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def values(self):
        region = self.region.text().strip()
        return dict(cell_type=self.cell_type.currentText().strip(), whole_cell="RSC" if region.upper() == "RSP" else region,
                    peak_height_mV=self.height.value(), selected_current_pA=self.step.value(), reason=self.reason.text().strip())

    def confirm(self, keep):
        values = self.values()
        if keep and not values["whole_cell"]:
            attention(self, "Enter the Whole-cell region for this cell. LFP region is requested later during pairing.", self.region)
            return
        if keep and not values["cell_type"]:
            attention(self, "Enter the cell type", self.cell_type)
            return
        if not keep and not values["reason"]:
            attention(self, "Enter a reason for rejecting this cell", self.reason)
            return
        self.decision = "accepted" if keep else "rejected"
        self.accept()


class OptopatchTypeReview(QDialog):
    """Per-file agreement plus an explicit human-confirmed final cell type."""
    def __init__(self, recordings, initial_type, genotype, decisions, parent=None,
                 previous=None, skip_reason=""):
        super().__init__(parent)
        self.recordings, self.initial_type = recordings, initial_type
        self.decisions = decisions
        previous = previous or {}
        self.setWindowTitle("Optopatch: genotype eligibility and per-file agreement")
        self.resize(1050, 650)
        root = QVBoxLayout(self)
        note = QLabel("Only initially MSN cells receive automatic typing. Optical TTL > 1 V is ON, < 1 V is OFF; exactly 1 V is excluded. "
                      "Each included file is evaluated separately: mean ON Vm minus mean OFF Vm > threshold suggests D2, otherwise D1. "
                      "Conflicting / unavailable files require a manual resolution; explicitly assigned types remain unchanged.")
        note.setWordWrap(True)
        root.addWidget(note)
        form = QFormLayout()
        root.addLayout(form)
        self.genotype = QLineEdit(genotype)
        self.genotype.setReadOnly(True)
        self.eligibility = QComboBox()
        for label, value in (("Unknown / cannot confirm", "unknown"),
                             ("I confirm an eligible positive genotype", "positive"),
                             ("I confirm a negative genotype", "negative")):
            self.eligibility.addItem(label, value)
        self.eligibility.setCurrentIndex(self.eligibility.findData(previous.get("genotype_eligibility", "unknown")))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(-100, 100)
        self.threshold.setValue(previous.get("delta_threshold_mV", 5.))
        self.final_type = QComboBox()
        self.final_type.addItems(["Choose final type", "D1", "D2", "Undetermined MSN"] if initial_type.upper() == "MSN" else [initial_type])
        self.final_type.setCurrentText(previous.get("final_type", self.final_type.currentText()))
        self.reason = QLineEdit(previous.get("review_reason", skip_reason))
        for label, widget in (("Recorded genotype", self.genotype), ("Genotype eligibility (explicit confirmation)", self.eligibility),
                              ("D2 depolarization threshold (mV)", self.threshold), ("Human-confirmed final type", self.final_type),
                              ("Override / missing-data / skip reason", self.reason)):
            form.addRow(label, widget)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Recording", "ON n", "OFF n", "ON mean mV", "OFF mean mV", "Delta mV", "Evidence"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        root.addWidget(self.table, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Confirm final type and continue")
        buttons.button(QDialogButtonBox.Cancel).setText("Pause queue")
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.eligibility.currentIndexChanged.connect(self.recalculate)
        self.threshold.valueChanged.connect(self.recalculate)
        self.recalculate()

    def recalculate(self, *_):
        self.classification = classify_optopatch(self.recordings, self.initial_type, self.genotype.text(),
            self.eligibility.currentData(), self.decisions, self.threshold.value())
        self.table.setRowCount(len(self.classification["per_recording"]))
        for i, (name, entry) in enumerate(self.classification["per_recording"].items()):
            evidence = entry["proposed_type"] or entry["reason"]
            if entry["valid"] and not entry["proposed_type"]:
                evidence = "No automatic type: genotype / initial type not eligible"
            if not entry["accepted"]:
                evidence = "Excluded: all sweeps rejected"
            values = [name, entry["on_sample_count"], entry["off_sample_count"],
                      f"{entry['on_mean_mV']:.3f}", f"{entry['off_mean_mV']:.3f}", f"{entry['delta_mV']:.3f}", evidence]
            for j, value in enumerate(values):
                self.table.setItem(i, j, read_only_item(value))
        c = self.classification
        self.status.setText(f"Status: {c['status']} | Proposed type: {c['proposed_type'] or 'unavailable — resolve manually'}\n"
                            "Choose the final type explicitly. A different type or unavailable proposal requires a reason.")

    def draft(self):
        return dict(genotype_eligibility=self.eligibility.currentData(), delta_threshold_mV=self.threshold.value(),
                    final_type=self.final_type.currentText(), review_reason=self.reason.text())

    def confirm(self):
        self.recalculate()
        try:
            self.result_data = confirm_optopatch(self.classification, self.final_type.currentText(), self.reason.text())
        except ValueError as error:
            attention(self, str(error), self.reason)
            return
        self.accept()

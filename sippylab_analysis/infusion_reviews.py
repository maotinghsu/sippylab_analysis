"""Human-facing metadata, continuous-cell and Optopatch type reviews.

These dialogs only collect decisions; the window owns queue advancement and
the dataset helpers own numerical calculations. Closing a dialog is a pause.
"""
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QLineEdit,
    QComboBox, QDoubleSpinBox, QDialogButtonBox, QPushButton, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView)

from .infusion_intrinsic import characterization, classify_optopatch, confirm_optopatch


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
    """Continuous Vm at native sample rates with explicit sweep boundaries, detected spikes, and F-I curve."""
    def __init__(self, raw_cell_id, sweeps, defaults, parent=None):
        super().__init__(parent)
        self.sweeps = sweeps
        self.recording_ids = list(dict.fromkeys(k.split("__", 1)[0] if "__" in k else "recording" for k in sweeps)) or ["recording"]
        self.setWindowTitle(f"Raw cell {raw_cell_id}: characterization overview")
        self.resize(1420, 900)
        self.decision = None
        root = QVBoxLayout(self)
        note = QLabel("Continuous acquisition order (sweeps concatenated, not wall-clock gaps). Dashed lines mark sweep boundaries. "
                      "Legend: Red circle = Detected AP peak | Yellow triangle = AP slope threshold (dV/dt) | Cyan diamond = Sag trough. "
                      "Accept this cell to choose sweeps and review resistance; all raw sweeps are saved in the intermediate HDF5 file.")
        note.setWordWrap(True)
        root.addWidget(note)
        self.char_summary = QLabel()
        self.char_summary.setWordWrap(True)
        root.addWidget(self.char_summary)
        plots_row = QHBoxLayout()
        trace_col = QVBoxLayout()
        self.vm, self.current = pg.PlotWidget(), pg.PlotWidget()
        self.current.setXLink(self.vm)
        for plot, label in ((self.vm, "Vm (mV)"), (self.current, "Current (pA)")):
            plot.setLabel("left", label)
            plot.setLabel("bottom", "Continuous acquisition time", units="s")
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            trace_col.addWidget(plot, 1)
        plots_row.addLayout(trace_col, 2)
        fi_col = QVBoxLayout()
        self.fi_plots = {}
        for rec_id in self.recording_ids:
            fi_widget = pg.PlotWidget()
            title = (f"F–I Curve (-200 to +200 pA): {rec_id}"
                     if len(self.recording_ids) > 1 else "Characterization F–I Curve (-200 to +200 pA)")
            fi_widget.setTitle(title)
            fi_widget.setLabel("left", "Firing rate (Hz)")
            fi_widget.setLabel("bottom", "Step current (pA)")
            fi_widget.setXRange(-210., 210., padding=0)
            self.fi_plots[rec_id] = fi_widget
            fi_col.addWidget(fi_widget, 1)
        self.fi_plot = next(iter(self.fi_plots.values()))
        plots_row.addLayout(fi_col, 1)
        root.addLayout(plots_row, 1)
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
        self.vm_legend = self.vm.addLegend(offset=(10, 10))
        self.spike_peaks = pg.ScatterPlotItem(size=8, pen=pg.mkPen("#ff4d4d", width=1.5),
                                              brush=pg.mkBrush(255, 77, 77, 210), symbol="o",
                                              name="AP peak (red circle)")
        self.spike_thresholds = pg.ScatterPlotItem(size=8, pen=pg.mkPen("#ffd166", width=1.2),
                                                   brush=pg.mkBrush(255, 209, 102, 220), symbol="t",
                                                   name="AP threshold dV/dt (yellow triangle)")
        self.spike_troughs = pg.ScatterPlotItem(size=8, pen=pg.mkPen("#52b788", width=1.2),
                                                brush=pg.mkBrush(82, 183, 136, 220), symbol="t1",
                                                name="AP trough (green triangle)")
        self.sag_trough_markers = pg.ScatterPlotItem(size=9, pen=pg.mkPen("#00f5d4", width=1.5),
                                                     brush=pg.mkBrush(0, 245, 212, 220), symbol="d",
                                                     name="Sag trough (cyan diamond)")
        self.vm.addItem(self.spike_peaks)
        self.vm.addItem(self.spike_thresholds)
        self.vm.addItem(self.spike_troughs)
        self.vm.addItem(self.sag_trough_markers)
        self.sag_regions = []
        form = QFormLayout()
        root.addLayout(form)
        self.cell_type = QComboBox()
        self.cell_type.setEditable(True)
        self.cell_type.addItems(["MSN", "D1", "D2", "Undetermined MSN", "CIN", "FSI", "Other"])
        self.cell_type.setCurrentText(defaults.get("cell_type", "MSN"))
        self.region = QLineEdit(defaults.get("whole_cell", ""))
        self.dvdt_threshold = QDoubleSpinBox()
        self.dvdt_threshold.setRange(.1, 1000.)
        self.dvdt_threshold.setDecimals(2)
        self.dvdt_threshold.setValue(float(defaults.get("dvdt_threshold_mV_ms", 20.)))
        self.height = self.dvdt_threshold
        self.trough_window = QDoubleSpinBox()
        self.trough_window.setRange(.1, 200.)
        self.trough_window.setDecimals(2)
        self.trough_window.setSingleStep(1.)
        self.trough_window.setValue(float(defaults.get("ap_trough_window_ms", 15.)))
        self.trough_window.setToolTip("AP trough = minimum Vm within this many ms after each AP peak, "
                                      "never crossing the next AP, injection end, or a data gap.")
        self.step = QDoubleSpinBox()
        self.step.setRange(-2000, -1)
        self.step.setValue(defaults.get("selected_current_pA", -200.))
        sag_peak_default = defaults.get("sag_peak_window_s", (0., .1))
        sag_steady_default = defaults.get("sag_steady_window_s", (.4, .5))
        sag_row = QHBoxLayout()
        self.sag_peak_start = QDoubleSpinBox()
        self.sag_peak_end = QDoubleSpinBox()
        self.sag_steady_start = QDoubleSpinBox()
        self.sag_steady_end = QDoubleSpinBox()
        for spin, val in ((self.sag_peak_start, sag_peak_default[0]),
                          (self.sag_peak_end, sag_peak_default[1]),
                          (self.sag_steady_start, sag_steady_default[0]),
                          (self.sag_steady_end, sag_steady_default[1])):
            spin.setRange(0., 2.)
            spin.setSingleStep(.01)
            spin.setDecimals(3)
            spin.setValue(float(val))
        sag_row.addWidget(QLabel("Trough window (s from onset):"))
        sag_row.addWidget(self.sag_peak_start)
        sag_row.addWidget(QLabel("to"))
        sag_row.addWidget(self.sag_peak_end)
        sag_row.addWidget(QLabel(" | Steady-state window (s from onset):"))
        sag_row.addWidget(self.sag_steady_start)
        sag_row.addWidget(QLabel("to"))
        sag_row.addWidget(self.sag_steady_end)
        sag_row.addStretch(1)
        self.reason = QLineEdit(defaults.get("reason", ""))
        for title, field in (("Cell type (explicit types are preserved during Optopatch)", self.cell_type),
                             ("Whole-cell region (required only for an accepted cell)", self.region),
                             ("Characterization AP slope threshold during current injection (dV/dt, mV/ms)", self.dvdt_threshold),
                             ("AP trough search window after each AP peak (ms)", self.trough_window),
                             ("Selected step for resting Vm / sag / non-MSN resistance (pA)", self.step),
                             ("Sag windows (purple = trough search, teal = steady state)", sag_row),
                             ("Review note / reason for rejecting this cell", self.reason)):
            form.addRow(title, field)
        for widget in (self.dvdt_threshold, self.trough_window, self.step, self.sag_peak_start, self.sag_peak_end,
                       self.sag_steady_start, self.sag_steady_end):
            widget.valueChanged.connect(self.update_preview)
        self.cell_type.currentTextChanged.connect(self.update_preview)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Keep cell and review resistance")
        buttons.button(QDialogButtonBox.Cancel).setText("Pause queue")
        reject = buttons.addButton("Reject cell and continue", QDialogButtonBox.ActionRole)
        reject.clicked.connect(lambda: self.confirm(False))
        buttons.accepted.connect(lambda: self.confirm(True))
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.update_preview()

    def sag_windows(self):
        p0, p1 = float(self.sag_peak_start.value()), float(self.sag_peak_end.value())
        s0, s1 = float(self.sag_steady_start.value()), float(self.sag_steady_end.value())
        if p1 <= p0:
            p1 = p0 + .01
        if s1 <= s0:
            s1 = s0 + .01
        return (p0, p1), (s0, s1)

    def update_preview(self, *_):
        dvdt = float(self.dvdt_threshold.value())
        ctype = self.cell_type.currentText().strip() or "MSN"
        peak_win, steady_win = self.sag_windows()
        self.characterization_result = characterization(
            self.sweeps, ctype, selected_current_pA=self.step.value(),
            dvdt_threshold_mV_ms=dvdt, sag_peak_window_s=peak_win, sag_steady_window_s=steady_win,
            ap_trough_window_ms=float(self.trough_window.value()))
        fi_rows = self.characterization_result.get("F_I_curve", {})
        offset_by_key = {key: offset for key, offset, _ in self.boundaries}
        peak_x, peak_y, thresh_x, thresh_y, trough_x, trough_y = [], [], [], [], [], []
        for key, row in fi_rows.items():
            offset = offset_by_key.get(key, 0.)
            p_times = np.asarray(row.get("peak_times_s", []), dtype=float)
            p_vms = np.asarray(row.get("peak_vm_mV", []), dtype=float)
            if len(p_times) and len(p_times) == len(p_vms):
                peak_x.extend(offset + p_times)
                peak_y.extend(p_vms)
            t_times = np.asarray(row.get("threshold_times_s", []), dtype=float)
            t_vms = np.asarray(row.get("threshold_vm_mV", []), dtype=float)
            if len(t_times) and len(t_times) == len(t_vms):
                thresh_x.extend(offset + t_times)
                thresh_y.extend(t_vms)
            tr_times = np.asarray(row.get("trough_times_s", []), dtype=float)
            tr_vms = np.asarray(row.get("trough_vm_mV", []), dtype=float)
            if len(tr_times) and len(tr_times) == len(tr_vms):
                trough_x.extend(offset + tr_times)
                trough_y.extend(tr_vms)
        self.spike_peaks.setData(peak_x, peak_y)
        self.spike_thresholds.setData(thresh_x, thresh_y)
        self.spike_troughs.setData(trough_x, trough_y)
        for item in self.sag_regions:
            self.vm.removeItem(item)
        self.sag_regions.clear()
        sag_x, sag_y = [], []
        per_rec = self.characterization_result.get("per_recording", {})
        for rec_id, rec_data in per_rec.items():
            sag_data = rec_data.get("sag", {})
            s_key = sag_data.get("sweep_key", "")
            if s_key in offset_by_key and s_key in self.sweeps:
                off = offset_by_key[s_key]
                fs = float(self.sweeps[s_key]["sampling_rate_hz"])
                p_samp = np.asarray(sag_data.get("peak_samples", [0, 0]), float) / fs + off
                s_samp = np.asarray(sag_data.get("steady_samples", [0, 0]), float) / fs + off
                if p_samp[1] > p_samp[0]:
                    r1 = pg.LinearRegionItem(p_samp, movable=False, brush=(180, 90, 255, 55))
                    self.vm.addItem(r1)
                    self.sag_regions.append(r1)
                if s_samp[1] > s_samp[0]:
                    r2 = pg.LinearRegionItem(s_samp, movable=False, brush=(0, 210, 190, 55))
                    self.vm.addItem(r2)
                    self.sag_regions.append(r2)
                if np.isfinite(sag_data.get("trough_time_s", np.nan)) and np.isfinite(sag_data.get("trough_vm_mV", np.nan)):
                    sag_x.append(off + float(sag_data["trough_time_s"]))
                    sag_y.append(float(sag_data["trough_vm_mV"]))
        self.sag_trough_markers.setData(sag_x, sag_y)
        for rec_id, plot in self.fi_plots.items():
            plot.clear()
            rec_fi = per_rec.get(rec_id, {}).get("F_I_curve", fi_rows)
            points = [(r.get("current_pA", np.nan), r.get("rate_Hz", np.nan))
                      for r in rec_fi.values()
                      if np.isfinite(r.get("current_pA", np.nan)) and -200. <= r.get("current_pA", np.nan) <= 200.
                      and np.isfinite(r.get("rate_Hz", np.nan))]
            if points:
                points.sort(key=lambda item: item[0])
                xs = np.asarray([p[0] for p in points], dtype=float)
                ys = np.asarray([p[1] for p in points], dtype=float)
                plot.plot(xs, ys, pen=pg.mkPen("#4ea8de", width=1.8),
                          symbol="o", symbolSize=7, symbolBrush="#ff4d4d", symbolPen="w")
            rec_rheo = per_rec.get(rec_id, self.characterization_result).get("step_rheobase", {}).get("Rheobase_pA", np.nan)
            if np.isfinite(rec_rheo) and -200. <= rec_rheo <= 200.:
                plot.addItem(pg.InfiniteLine(rec_rheo, pen=pg.mkPen("#80ed99", width=1.5, style=Qt.DashLine)))
            plot.setXRange(-210., 210., padding=0)
        firing_sweeps = sum(1 for r in fi_rows.values() if r.get("spike_count", 0) > 0)
        summary_lines = [
            f"Detected spikes: {len(peak_x)} across {firing_sweeps}/{len(fi_rows)} sweeps "
            f"(dV/dt >= {dvdt:g} mV/ms during injection; AP trough within {self.trough_window.value():g} ms after peak)"
        ]
        for rec_id, rec_data in per_rec.items():
            rheo = rec_data.get("step_rheobase", {}).get("Rheobase_pA", np.nan)
            ap = rec_data.get("rheobase_AP_properties", {})
            rest_val = rec_data.get("resting_Vm", {}).get("value_mV", np.nan)
            sag_val = rec_data.get("sag", {}).get("value_mV", np.nan)
            sag_amp = rec_data.get("sag", {}).get("sag_amplitude_mV", np.nan)
            rheo_text = f"{rheo:g} pA" if np.isfinite(rheo) else "unavailable"
            prefix = f"[{rec_id}] " if len(per_rec) > 1 else ""
            summary_lines.append(
                f"{prefix}Step rheobase: {rheo_text} | "
                f"Threshold: {ap.get('threshold_vm_mV_mean', np.nan):.3g} mV | "
                f"Trough: {ap.get('trough_vm_mV_mean', np.nan):.3g} mV | "
                f"Amplitude: {ap.get('amplitude_mV_mean', np.nan):.3g} mV | "
                f"1/2 width: {ap.get('halfwidth_ms_mean', np.nan):.3g} ms | "
                f"Resting Vm: {rest_val:.3g} mV | Sag: {sag_val:.3g} mV (|Sag|: {sag_amp:.3g} mV)"
            )
        self.char_summary.setText("\n".join(summary_lines))

    def values(self):
        region = self.region.text().strip()
        peak_win, steady_win = self.sag_windows()
        return dict(cell_type=self.cell_type.currentText().strip(), whole_cell="RSC" if region.upper() == "RSP" else region,
                    dvdt_threshold_mV_ms=self.dvdt_threshold.value(), selected_current_pA=self.step.value(),
                    ap_trough_window_ms=float(self.trough_window.value()),
                    sag_peak_window_s=peak_win, sag_steady_window_s=steady_win,
                    reason=self.reason.text().strip())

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

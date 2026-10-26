"""Seven-stage GUI for the independent infusion intermediate dataset.

The video worker supplies DLC inference. Normal tracking and QC read the
original video; pairings are reviewed individually, never positional zip.
"""
from dataclasses import asdict
from copy import deepcopy
from functools import partial
from pathlib import Path
import traceback

import cv2
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt5 import sip
from PyQt5.QtCore import Qt, QEventLoop, QProcess, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QLineEdit, QPlainTextEdit, QTabWidget, QComboBox, QCheckBox,
    QDoubleSpinBox, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QDialogButtonBox, QSplitter, QHeaderView, QInputDialog)

from .video_gui import VideoWindow, VideoQC, Task
from .video_session import validate_tracking, video_identity, RISE, FALL
from .video_storage import (parse_recording_info, RecordingInfo, safe_component,
                            stage_recording, reserve_session_folder, cache_lock,
                            publish_tracking, check_cancel)
from .video_session import load_session
from .infusion_intrinsic import (read_recording, recording_ids, membrane_resistance,
                                 ramp_rheobase)
from .infusion_alignment import (AlignmentParameters, build_aligned_session,
                                 qc_video_result)
from .infusion_dataset import (new_dataset, prepare_ramps, flatten_sweeps,
                               add_session, save_dataset, load_dataset,
                               prepare_characterization, cell_from_characterization, read_cell_recordings,
                               add_lfp_session, iter_sessions, missing_ramp)
from .infusion_linked import link_followup, import_followup
from .infusion_cache import cleanup_verified_infusion_caches
from .infusion_signals import ephys_fields, available_signals, RECORDING_MODES
from .infusion_trimming import (analysis_view, SCOPE_SIGNALS, SCOPE_LABELS,
                                remember_exclusions, restore_exclusions, recording_duration,
                                merged_ranges, plot_connections)
from .infusion_trim_editor import ExclusionEditor
from .infusion_batch import StageQueue, group_recording_paths, read_recording_sheet
from .infusion_reviews import (CellOverview, OptopatchTypeReview, MouseSheetReview,
                               attention, read_only_item)


def reviewed(dialog):
    """Show plot previews non-modally and retain them while awaiting Next/Close."""
    loop = QEventLoop(dialog)
    dialog.finished.connect(loop.quit)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    loop.exec_()
    return dialog.result() == QDialog.Accepted


def interval_value(edit):
    text = edit.text().strip()
    if not text:
        return None
    values = tuple(float(v.strip()) for v in text.split(","))
    if len(values) != 2 or not np.isfinite(values).all() or not 0 <= values[0] < values[1]:
        raise ValueError("Interval must be start,end seconds, or blank for stimulus metadata")
    return values


def file_list(layout, title):
    layout.addWidget(QLabel(title))
    edit = QPlainTextEdit()
    edit.setMaximumHeight(90)
    edit.setPlaceholderText("One full file path per line")
    layout.addWidget(edit)
    button = QPushButton("Select HDF5 files…")
    def browse():
        paths, _ = QFileDialog.getOpenFileNames(edit, title, "", "WaveSurfer (*.h5)")
        if paths:
            edit.setPlainText("\n".join(paths))
    button.clicked.connect(browse)
    layout.addWidget(button)
    return edit


def paths_from(edit):
    return [line.strip() for line in edit.toPlainText().splitlines() if line.strip()]


def save_qc_image(widget):
    path, _ = QFileDialog.getSaveFileName(widget, "Save current QC view", "", "PNG (*.png)")
    if path and not widget.grab().save(path, "PNG"):
        QMessageBox.warning(widget, "QC image", f"Could not save {path}")


class IntrinsicQC(QDialog):
    """Inspect traces, inclusion decisions, windows, and ramp thresholds."""
    def __init__(self, sweeps, mode, parent=None, cell_type="MSN", selected_current=-200, decisions=None):
        super().__init__(parent)
        self.sweeps, self.mode = sweeps, mode
        self.cell_type, self.selected_current = cell_type, selected_current
        self.keys = list(sweeps)
        self.setWindowTitle(f"{mode.capitalize()} QC — raw sweeps and inclusion decisions")
        self.resize(1250, 900)
        root = QVBoxLayout(self)
        legend = QLabel("Optopatch: white Vm, cyan recorded optical TTL. Include/reject sweeps below; the next review shows per-file typing."
                        if mode == "optopatch" else
                        "Blue shading: 500 ms baseline | Orange: injection | Red dashed line/dot: first AP threshold. "
                        "Ramp current is sampled at that threshold without subtracting holding current.")
        legend.setWordWrap(True)
        if mode == "resistance":
            legend.setText("Blue: preceding 500 ms baseline | Orange: injection | Green: 200–500 ms after onset | "
                           "Magenta: voltage at 1 ms after onset. Membrane resistance = total − series.")
        root.addWidget(legend)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.table = QTableWidget(len(self.keys), 6)
        self.table.setHorizontalHeaderLabels(["Include", "Sweep", "dV/dt mV/ms", "Current / result", "Status", "QC reason"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((65, 285, 125, 195, 250)):
            self.table.setColumnWidth(column, width)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        for row, key in enumerate(self.keys):
            decision = (decisions or {}).get(key, sweeps[key].get("QC_decision", {}))
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Checked if decision.get("accepted", True) else Qt.Unchecked)
            self.table.setItem(row, 0, check)
            name = QTableWidgetItem(key)
            name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, 1, name)
            threshold = QDoubleSpinBox()
            threshold.setRange(.1, 1000)
            threshold.setValue(float(decision.get("dvdt_threshold_mV_ms", sweeps[key].get("dvdt_threshold_mV_ms", 20))))
            threshold.setEnabled(mode == "ramp")
            self.table.setCellWidget(row, 2, threshold)
            self.table.setItem(row, 5, QTableWidgetItem(decision.get("reason", "")))
        root.addWidget(self.table, 2)
        self.vm, self.current = pg.PlotWidget(), pg.PlotWidget()
        current_label = "Optical TTL (V)" if mode == "optopatch" else "Current (pA)"
        for plot, label in ((self.vm, "Vm (mV)"), (self.current, current_label)):
            plot.setLabel("left", label)
            plot.setLabel("bottom", "Sweep time", units="s")
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            root.addWidget(plot, 2)
        self.current.setXLink(self.vm)
        recalculate = QPushButton("Recalculate using these inclusion decisions / thresholds")
        recalculate.clicked.connect(self.recalculate)
        root.addWidget(recalculate)
        image_button = QPushButton("Save current QC view as PNG…")
        image_button.clicked.connect(lambda: save_qc_image(self))
        root.addWidget(image_button)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Accept QC")
        buttons.button(QDialogButtonBox.Cancel).setText("Pause queue")
        buttons.accepted.connect(self.accept_review)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.table.currentCellChanged.connect(self.draw_sweep)
        self.recalculate()
        if self.keys:
            self.table.setCurrentCell(0, 1)

    def decisions(self):
        return {key: dict(accepted=self.table.item(row, 0).checkState() == Qt.Checked,
                          reason=self.table.item(row, 5).text(),
                          dvdt_threshold_mV_ms=self.table.cellWidget(row, 2).value())
                for row, key in enumerate(self.keys)}

    def recalculate(self):
        decisions = self.decisions()
        if self.mode == "resistance":
            self.calculation = membrane_resistance(self.sweeps, self.cell_type, decisions, self.selected_current)
            from .infusion_resistance import analyze_resistance
            # This flattened QC view is temporary; accepted cells retain real recording IDs.
            self.resistance_analysis = analyze_resistance({"QC": dict(sweeps=self.sweeps)}, self.cell_type,
                {"QC__"+key: value for key, value in decisions.items()}, self.selected_current)
            c = self.calculation
            self.results = c["per_sweep_results"]
            level_text = "; ".join(f"{level:g} pA: {value:.2f} MOhm" for level, value in
                                   zip(c["current_levels_pA"], c["resistance_by_level_MOhm"]))
            method_text = ("MSN: mean of within-level means; available valid levels only. Full 500 ms injection."
                           if c["method"] == "equal_level_mean_full_500ms" else
                           "Non-MSN: first accepted selected-step sweep, retaining the previous method.")
            self.summary.setText(f"Mean {c['mean_MOhm']:.3f} MOhm | {c['valid_level_count']}/{c['expected_level_count']} levels | "
                                 f"{c['accepted_sweep_count']} included sweeps\n{level_text}\n{method_text}")
            timed = self.resistance_analysis["summary"]
            self.summary.setText(f"Series (1 ms): {timed['series_MOhm']:.3f} MOhm | "
                f"Total (200–500 ms): {timed['total_MOhm']:.3f} MOhm | "
                f"Membrane (total − series): {timed['membrane_MOhm']:.3f} MOhm\n"
                f"Legacy full-step estimate: {c['mean_MOhm']:.3f} MOhm\n{level_text}")
        elif self.mode == "ramp":
            self.calculation = ramp_rheobase(self.sweeps, decisions)
            self.results = self.calculation["sweeps"]
            c = self.calculation
            self.summary.setText(f"Ramp rheobase {c['mean_pA']:.3f} pA | {c['valid_count']}/{c['expected_count']} valid sweeps. "
                                 "Fewer than 3 contributes only accepted valid sweeps; none gives NaN.")
        else:
            self.calculation = decisions
            self.results = {key: dict(accepted=d["accepted"], exclusion_reason=d["reason"]) for key, d in decisions.items()}
            self.summary.setText("Optopatch raw Vm and measured optical stimulation; save inclusion decisions without altering traces.")
        for row, key in enumerate(self.keys):
            r = self.results[key]
            value = (f"{r.get('current_level_pA', np.nan):g} pA / {r.get('resistance_MOhm', np.nan):.3f} MOhm"
                     if self.mode == "resistance" else f"{r.get('rheobase_pA', np.nan):.3f} pA" if self.mode == "ramp" else "")
            if self.mode == "resistance":
                r = self.resistance_analysis["per_sweep_results"]["QC__"+key]
                value = f"Rs {r['series_MOhm']:.3f}; Rt {r['total_MOhm']:.3f}; Rm {r['membrane_MOhm']:.3f} MOhm"
            for col, text in ((3, value), (4, "Included" if r["accepted"] else r["exclusion_reason"])):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, col, item)
        self.draw_sweep()

    def draw_sweep(self, *_):
        row = self.table.currentRow()
        if row < 0 or not self.keys:
            return
        key = self.keys[row]
        sweep = self.sweeps[key]
        fs = sweep["sampling_rate_hz"]
        times = np.arange(len(sweep["vm_mV"])) / fs
        self.vm.clear()
        self.current.clear()
        self.vm.plot(times, sweep["vm_mV"], pen="w")
        current = sweep.get("current_pA", sweep.get("optical_stimulation", {}).get("voltage_V"))
        self.current.plot(times, current, pen="c")
        if "injection_window_s" in sweep:
            start, stop = sweep["injection_window_s"]
            for plot in (self.vm, self.current):
                plot.addItem(pg.LinearRegionItem([max(0, start-.5), start], movable=False, brush=(40, 120, 255, 40)))
                plot.addItem(pg.LinearRegionItem([start, stop], movable=False, brush=(240, 160, 30, 40)))
            self.vm.setXRange(max(0, start-.55), stop+.2, padding=0)
        result = self.results[key]
        if self.mode == "resistance":
            result = self.resistance_analysis["per_sweep_results"]["QC__"+key]
            if "total_samples" in result:
                for plot in (self.vm, self.current):
                    plot.addItem(pg.LinearRegionItem(np.asarray(result["total_samples"])/fs,
                        movable=False, brush=(80, 220, 100, 65)))
            if "series_time_s" in result:
                self.vm.addItem(pg.InfiniteLine(result["series_time_s"], pen=pg.mkPen("m", style=Qt.DashLine)))
                self.vm.plot([result["series_time_s"]], [result["series_voltage_mV"]], pen=None, symbol="o", symbolBrush="m")
        threshold = result.get("threshold_sample", -1)
        if threshold >= 0:
            for plot, values in ((self.vm, sweep["vm_mV"]), (self.current, current)):
                plot.addItem(pg.InfiniteLine(threshold/fs, pen=pg.mkPen("r", style=Qt.DashLine)))
                plot.plot([threshold/fs], [values[threshold]], pen=None, symbol="o", symbolBrush="r")
        self.vm.setTitle(key)

    def accept_review(self):
        self.recalculate()
        self.accept()


class PairingDialog(QDialog):
    def __init__(self, cells, mouse_id, parent=None, pair=None, ramp_pool=None, planned_pairs=None):
        super().__init__(parent)
        self.mouse_id = mouse_id
        self.cells = cells if isinstance(cells, dict) else {str(raw): {} for raw in cells}
        self.planned_pairs = planned_pairs or []
        self.current_pair_id = (pair or {}).get("session_id")
        self.recording_mode = (pair or {}).get("recording_mode", "vm_lfp")
        self.is_lfp_only = self.recording_mode == "lfp_only"
        self.setWindowTitle("Explicit infusion pairing — " + RECORDING_MODES[self.recording_mode])
        self.resize(1000, 760)
        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)
        form.addRow("Recording type", QLabel(RECORDING_MODES[self.recording_mode]))
        self.cell = QComboBox()
        self.cell.addItems(["Not applicable — no patched cell"] if self.is_lfp_only else sorted(cells, key=int))
        self.cell.setEnabled(not self.is_lfp_only)
        form.addRow("Raw cell ID", self.cell)
        self.reference_session = QComboBox()
        self.reference_session.addItem("Independent recording", "")
        self.reference_offset = QLineEdit()
        self.reference_offset.setPlaceholderText("Optional seconds from reference infusion to this sweep start; blank uses WaveSurfer clocks")
        if not self.is_lfp_only:
            form.addRow("Baseline reference (same cell)", self.reference_session)
            form.addRow("Manual follow-up offset (s)", self.reference_offset)
            self.cell.currentTextChanged.connect(self.populate_reference_sessions)
            self.populate_reference_sessions()
        self.lfp = QLineEdit()
        form.addRow("LFP region (required for this session)" if self.is_lfp_only else "LFP region (required here, one region per raw cell)", self.lfp)
        self.video = self.path_field(form, "Video recording folder", True)
        self.ws = self.path_field(form, "Behavior WaveSurfer HDF5", False)
        self.session_id, self.treatment, self.dose, self.date = (QLineEdit() for _ in range(4))
        for label, edit in (("Session ID (acquisition date/time)", self.session_id), ("Treatment", self.treatment),
                            ("Dose (mg/kg)", self.dose), ("Recording date", self.date)):
            form.addRow(label, edit)
        self.video.editingFinished.connect(self.infer_info)
        self.ramp_box = QWidget()
        ramp_layout = QVBoxLayout(self.ramp_box)
        root.addWidget(self.ramp_box)
        self.ramp_choices = {}
        for period in ("pre", "post"):
            choice = QComboBox()
            choice.addItems(["Recorded", "Not recorded"])
            availability = QHBoxLayout()
            availability.addWidget(QLabel(f"{period.upper()} ramp availability"))
            availability.addWidget(choice)
            ramp_layout.addLayout(availability)
            box = QWidget()
            edit = file_list(QVBoxLayout(box), f"{period.upper()} ramp files for this cell/session")
            edit.setMaximumHeight(55)
            ramp_layout.addWidget(box)
            choice.currentIndexChanged.connect(lambda index, target=box: target.setEnabled(index == 0))
            self.ramp_choices[period] = choice
            setattr(self, period, edit)
        if ramp_pool:
            self.ramp_pool = ramp_pool
            for title, edit in (("Assign PRE ramps from bulk selection...", self.pre),
                                ("Assign POST ramps from bulk selection...", self.post)):
                button = QPushButton(title)
                button.clicked.connect(partial(self.choose_ramps, edit))
                ramp_layout.addWidget(button)
        self.window = QLineEdit()
        self.window.setPlaceholderText("Blank: use ramp stimulus metadata; otherwise start,end seconds")
        ramp_layout.addWidget(self.window)
        self.ramp_box.setVisible(not self.is_lfp_only)
        if self.is_lfp_only:
            root.addWidget(QLabel("Characterization, Optopatch, cell type and PRE/POST ramps: not applicable (no patch)."))
        self.confirmed = QCheckBox("I confirm this video, WaveSurfer recording and LFP region (no patch)." if self.is_lfp_only
                                  else "I confirm this video, WaveSurfer recording, raw cell ID, and pre/post ramp pairing.")
        root.addWidget(self.confirmed)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        if pair:
            if not self.is_lfp_only:
                self.cell.setCurrentText(pair["raw_cell_id"])
                self.reference_session.setCurrentIndex(max(0, self.reference_session.findData(pair.get("baseline_reference_session_id", ""))))
                if pair.get("baseline_offset_s") is not None:
                    self.reference_offset.setText(str(pair["baseline_offset_s"]))
            self.cell.setEnabled(False)
            self.ws.setText(pair["wavesurfer"])
            self.ws.setReadOnly(True)
            self.lfp.setText(pair.get("lfp_region", ""))
            self.video.setText(str(Path(pair["video"]).parent) if pair.get("video") else "")
            self.session_id.setText(pair.get("session_id", ""))
            for field in ("treatment", "dose_mg_kg", "recording_date"):
                edit = {"treatment": self.treatment, "dose_mg_kg": self.dose, "recording_date": self.date}[field]
                edit.setText(str(pair.get("recording_info", {}).get(field, "")))
            self.pre.setPlainText("\n".join(pair.get("pre", [])))
            self.post.setPlainText("\n".join(pair.get("post", [])))
            for period in ("pre", "post"):
                if pair.get("ramp_status", {}).get(period) == "not_recorded":
                    self.ramp_choices[period].setCurrentIndex(1)
            if pair.get("ramp_window_s") is not None:
                self.window.setText(",".join(str(v) for v in pair["ramp_window_s"]))

    def choose_ramps(self, edit, *_):
        paths = self.ramp_pool.get(self.cell.currentText(), [])
        if not paths:
            attention(self, "No bulk-selected ramp files for this raw cell. Use Select HDF5 files instead.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Explicit ramp role assignment — select files for this field only")
        dialog.resize(900, 380)
        layout = QVBoxLayout(dialog)
        checks = []
        for path in paths:
            check = QCheckBox(path)
            check.setChecked(path in paths_from(edit))
            checks.append(check)
            layout.addWidget(check)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec_() == QDialog.Accepted:
            edit.setPlainText("\n".join(check.text() for check in checks if check.isChecked()))

    def populate_reference_sessions(self, *_):
        selected = self.reference_session.currentData()
        self.reference_session.clear()
        self.reference_session.addItem("Independent recording", "")
        cell = self.cells.get(self.cell.currentText(), {})
        for session_id, session in cell.get("sessions", {}).items():
            if len(session["infusions"]["measured_WS"]["onset_s"]):
                self.reference_session.addItem(session_id + " (measured infusion)", session_id)
        existing = {self.reference_session.itemData(i) for i in range(self.reference_session.count())}
        for pair in self.planned_pairs:
            session_id = pair.get("session_id")
            if (pair.get("raw_cell_id") == self.cell.currentText() and session_id
                    and session_id != self.current_pair_id and pair.get("explicitly_confirmed")
                    and session_id not in existing):
                self.reference_session.addItem(session_id + " (planned; DO2 checked at QC)", session_id)
                existing.add(session_id)
        self.reference_session.setCurrentIndex(max(0, self.reference_session.findData(selected)))

    def path_field(self, form, title, directory):
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit()
        button = QPushButton("Browse…")
        def browse():
            path = QFileDialog.getExistingDirectory(self, title) if directory else QFileDialog.getOpenFileName(self, title, "", "WaveSurfer (*.h5)")[0]
            if path:
                edit.setText(path)
                if directory:
                    self.infer_info()
        button.clicked.connect(browse)
        row.addWidget(edit, 1)
        row.addWidget(button)
        form.addRow(title, box)
        return edit

    def infer_info(self):
        try:
            folder = Path(self.video.text())
            info = parse_recording_info(folder.name)
            self.treatment.setText(info.treatment)
            self.dose.setText(info.dose_mg_kg)
            self.date.setText(info.recording_date)
            self.session_id.setText(folder.name.rsplit("_", 1)[-1])
        except ValueError:
            pass  # Unrecognized folders require explicit metadata entries.

    def confirm(self):
        try:
            for title, field in (("Video folder", self.video), ("Behavior WaveSurfer file", self.ws),
                                 ("LFP region", self.lfp), ("Session ID", self.session_id),
                                 ("Treatment", self.treatment), ("Dose (mg/kg)", self.dose), ("Recording date", self.date)):
                if not field.text().strip():
                    attention(self, f"Enter {title}", field)
                    return
            if not self.confirmed.isChecked():
                raise ValueError("Confirm the pairing before proceeding")
            folder = Path(self.video.text())
            videos = list(folder.glob("*_cam0.avi"))
            if len(videos) != 1:
                raise ValueError("The paired folder must contain exactly one *_cam0.avi")
            try:
                inferred_mouse = parse_recording_info(folder.name).mouse_id
            except ValueError:
                inferred_mouse = self.mouse_id  # User-entered metadata for an unrecognized name.
            if inferred_mouse != self.mouse_id:
                raise ValueError(f"Video folder belongs to {inferred_mouse}, not {self.mouse_id}")
            if self.is_lfp_only:
                path = Path(self.ws.text())
                if not path.is_file() or path.suffix.lower() != ".h5" or not path.stem.startswith(self.mouse_id + "_"):
                    raise ValueError("Select an existing WaveSurfer file whose name starts with this MouseID_")
            else:
                for path in [self.ws.text(), *paths_from(self.pre), *paths_from(self.post)]:
                    mouse, cell, _ = recording_ids(path)
                    if mouse != self.mouse_id or cell != self.cell.currentText() or not Path(path).is_file():
                        raise ValueError(f"Pairing identity mismatch or missing source: {path}")
                for period in ("pre", "post"):
                    recorded = self.ramp_choices[period].currentIndex() == 0
                    selected = paths_from(getattr(self, period))
                    if recorded and not selected:
                        raise ValueError(f"Select {period.upper()} ramp files or explicitly choose Not recorded")
                    if not recorded and selected:
                        raise ValueError(f"Clear {period.upper()} ramp files before choosing Not recorded")
                group_recording_paths([self.ws.text(), *paths_from(self.pre), *paths_from(self.post)], self.mouse_id)
                if set(paths_from(self.pre)) & set(paths_from(self.post)):
                    raise ValueError("The same ramp file cannot be both pre and post")
            info = RecordingInfo(self.treatment.text(), self.dose.text(), self.date.text(), self.mouse_id)
            self.pair = dict(raw_cell_id=None if self.is_lfp_only else self.cell.currentText(),
                             recording_mode=self.recording_mode, source_recording_id=Path(self.ws.text()).stem,
                             session_id=safe_component(self.session_id.text(), "Session ID"),
                             video=str(videos[0]), wavesurfer=self.ws.text(),
                             pre=[] if self.is_lfp_only else paths_from(self.pre), post=[] if self.is_lfp_only else paths_from(self.post),
                             ramp_window_s=None if self.is_lfp_only or all(
                                 choice.currentIndex() == 1 for choice in self.ramp_choices.values()) else interval_value(self.window),
                             recording_info=asdict(info), explicitly_confirmed=True)
            if not self.is_lfp_only and self.reference_session.currentData():
                self.pair["baseline_reference_session_id"] = self.reference_session.currentData()
                if self.reference_offset.text().strip():
                    self.pair["baseline_offset_s"] = float(self.reference_offset.text())
            if self.is_lfp_only:
                self.pair["ramp_status"] = dict(pre="not_applicable", post="not_applicable")
            else:
                self.pair["ramp_status"] = {period: "pending" if choice.currentIndex() == 0 else "not_recorded"
                                            for period, choice in self.ramp_choices.items()}
            region = self.lfp.text().strip()
            self.pair["lfp_region"] = "RSC" if region.upper() == "RSP" else region
            self.accept()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Pairing needs attention", str(error))


class InfusionQC(VideoQC):
    accepted = pyqtSignal()
    review_closed = pyqtSignal()

    def closeEvent(self, event):
        if getattr(self, "saving_revision", False):
            event.ignore()
            return
        if getattr(self, "saved_file_review", False) and self.has_unsaved_exclusions():
            answer = QMessageBox.question(self, "Unsaved exclusions",
                "Discard these unsaved exclusion edits and close? The original HDF5 is unchanged.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        super().closeEvent(event)
        if event.isAccepted():
            self.review_closed.emit()

    def __init__(self, session, parent=None, video_path=None, allow_accept=False,
                 embedded=False, read_only=False):
        self.aligned_session = session
        self.ephys_fields = ephys_fields(session)
        self.selection_signal = "vm" if "vm" in self.ephys_fields else "lfp"
        self.playback_path = video_path
        self.saved_file_review = not allow_accept and not read_only
        self.saving_revision = False
        super().__init__(qc_video_result(session, video_path), parent, embedded=embedded)
        self.setWindowTitle("Infusion QC — " + ("LFP only, no patch — " if "vm" not in self.ephys_fields else "") + "all panels on WaveSurfer time (s)")
        self.ephys_row = QSplitter(Qt.Horizontal)
        self.rows.insertWidget(0, self.ephys_row)
        ws = session["wavesurfer"]
        times = np.arange(len(ws["lfp_uV"])) / ws["sampling_rate_hz"]
        for name, field in self.ephys_fields.items():
            unit = "mV" if name == "vm" else "uV"
            plot = pg.PlotWidget()
            plot.setTitle("Vm" if name == "vm" else "LFP")
            plot.setLabel("left", unit)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            self.curves[name] = plot.plot(times, analysis_view(session)["wavesurfer"][field], pen="w", connect="finite")
            self.ephys_row.addWidget(plot)
            self.plots[name] = plot
            plot.getViewBox().sigXRangeChanged.connect(self.sync_x_range)
            plot.scene().sigMouseClicked.connect(partial(self.trace_clicked, plot))
            for _, pulse in self.result.session.infusions.iterrows():
                plot.addItem(pg.LinearRegionItem([pulse[RISE], pulse[FALL]], movable=False, brush=(220, 50, 50, 50)))
            playhead = pg.InfiniteLine(self.times[0], pen=pg.mkPen("#ffd166", width=2))
            self.playheads[name] = playhead
            plot.addItem(playhead)
        for plot in self.plots.values():
            plot.setLabel("bottom", "WaveSurfer time", units="s")
        self.overlay_legend.setToolTip("Camera hardware gaps retain their duration on the fitted WS clock. Red shading is measured WS channel 4 infusion TTL.")
        self.overlay_legend.setText(self.overlay_legend.text() + "<br>Behavior / piezo z = (value − pre-infusion mean) / pre-infusion SD; Vm/LFP always use physical units.")
        link = session["metadata"].get("baseline_reference", {})
        if link.get("role") == "followup":
            self.overlay_legend.setText(self.overlay_legend.text() +
                f"<br>Linked baseline: {link['session_id']}, -60 to 0 s before its first measured DO2.")
        for plot in (self.plots[n] for n in ("pupil", "whisker", "face")):
            for item in plot.items():
                if isinstance(item, pg.LinearRegionItem) and "host_elapsed_s" in item.toolTip():
                    item.setToolTip(item.toolTip().replace("host_elapsed_s", "WaveSurfer time (display-only adapter)"))
        a = session["alignment"]
        sync = a["DO3_matches"]
        self.status.setText(f"{len(self.times):,} frames | DO3 {sync['inlier_count']}/{sync['matched_count']} pairs | "
                            f"RMS {sync['accepted_rms_s']*1000:.3f} ms | DO2 max error "
                            f"{a['DO2_validation']['max_abs_residual_s']*1000:.3f} ms")
        report_button = QPushButton("Inspect pulse matches, clock drift, and residuals")
        report_button.clicked.connect(self.show_alignment)
        self.layout().addWidget(report_button)
        image_button = QPushButton("Save current combined QC view as PNG…")
        image_button.clicked.connect(lambda: save_qc_image(self))
        self.layout().addWidget(image_button)
        self.exclusion_summary = QLabel()
        self.exclusion_summary.setWordWrap(True)
        self.layout().addWidget(self.exclusion_summary)
        self.edit_exclusions_button = QPushButton("Edit exclusions (optional)…")
        self.edit_exclusions_button.setCheckable(True)
        self.layout().addWidget(self.edit_exclusions_button)
        self.trim_editor = ExclusionEditor(session, lambda: self.cursor_time_s, self)
        self.trim_editor.hide()
        # A side panel leaves the trace/video rows usable on laptop displays.
        self.layout().removeWidget(self.rows)
        self.qc_content = QSplitter(Qt.Horizontal)
        self.qc_content.addWidget(self.rows)
        self.qc_content.addWidget(self.trim_editor)
        self.layout().insertWidget(2, self.qc_content, 1)
        self.qc_content.setSizes([1100, 420])
        self.edit_exclusions_button.toggled.connect(self.trim_editor.setVisible)
        self.edit_exclusions_button.toggled.connect(lambda: self.draw_exclusion_overlays())
        self.trim_editor.applied.connect(self.refresh_exclusions)
        self.trim_editor.display_changed.connect(self.draw_exclusion_overlays)
        self.trim_editor.draft_changed.connect(self.update_exclusion_summary)
        self.selection = pg.LinearRegionItem([0, min(1., recording_duration(session))],
            bounds=(0, recording_duration(session)), brush=(0, 210, 230, 35), pen=pg.mkPen("c"))
        self.selection.setToolTip("Cyan selection only — enter a reason, Add interval, then Apply")
        self.selection.setZValue(15)
        self.plots[self.selection_signal].addItem(self.selection)
        self.selection.hide()
        self.selection.sigRegionChanged.connect(lambda: self.trim_editor.set_selection(*self.selection.getRegion(), notify=False))
        self.trim_editor.selection_changed.connect(lambda first, last: self.selection.setRegion((first, last)))
        self.exclusion_items = []
        self.raw_exclusion_curves = {}
        self.overlay_legend.setText(self.overlay_legend.text() +
            '<br><span style="color: #cc80ff">Purple bands</span>: applied user exclusions on affected signals; '
            'gaps are not analyzed. Cyan band: selection only. Grey line (optional): excluded raw data.')
        if not allow_accept:
            self.refine_button.setEnabled(False)
        if read_only:
            self.refine_button.hide()
            self.edit_exclusions_button.hide()
            self.trim_editor.hide()
            image_button.hide()
        if allow_accept:
            self.accept_button = QPushButton("Accept combined QC and add this session to the intermediate dataset")
            self.accept_button.clicked.connect(self.accept_qc)
            self.layout().addWidget(self.accept_button)
        self.rows.setSizes([260, 260, 260])
        self.plots["pupil"].setXRange(self.times[0], self.times[-1], padding=.01)
        self.refresh_exclusions()

    def has_unsaved_exclusions(self):
        return "qc_exclusion_draft" in self.aligned_session or self.trim_editor.changed_since_save

    def update_exclusion_summary(self):
        session = self.aligned_session
        count = len(session.get("qc_exclusions", {}).get("intervals", []))
        draft = " | TABLE HAS UNAPPLIED EDITS" if "qc_exclusion_draft" in session else ""
        warnings = session.get("analysis_data", {}).get("warnings", [])
        self.exclusion_summary.setText(f"{count} applied exclusion interval(s){draft}. Raw data/timestamps are retained."
                                       + ("\n" + "; ".join(warnings) if warnings else ""))

    def refresh_exclusions(self):
        self.result = qc_video_result(self.aligned_session, self.playback_path)
        self.draw_traces()
        ws = self.aligned_session["wavesurfer"]
        times = np.arange(len(ws["lfp_uV"])) / ws["sampling_rate_hz"]
        view = analysis_view(self.aligned_session)
        for name, field in self.ephys_fields.items():
            self.curves[name].setData(times, view["wavesurfer"][field])
        self.update_analysis_connections(self.ephys_fields)
        self.update_exclusion_summary()
        self.draw_exclusion_overlays()
        self.update_video_exclusion_status()

    def update_analysis_connections(self, names):
        intervals = self.aligned_session.get("qc_exclusions", {}).get("intervals", [])
        for name in names:
            curve = self.curves[name]
            ranges = merged_ranges(intervals, name)
            connect = plot_connections(curve.xData, curve.yData, ranges) if ranges else "finite"
            curve.setData(curve.xData, curve.yData, connect=connect)

    def draw_exclusion_overlays(self):
        if not hasattr(self, "selection"):
            return
        self.selection.setVisible(self.trim_editor.select_region.isChecked() and self.trim_editor.isVisible())
        for plot, item in self.exclusion_items:
            plot.removeItem(item)
        self.exclusion_items = []
        for interval in self.aligned_session.get("qc_exclusions", {}).get("intervals", []):
            for name in SCOPE_SIGNALS[interval["scope"]]:
                if name not in self.plots:
                    continue
                region = pg.LinearRegionItem([interval["start_s"], interval["end_s"]], movable=False,
                    brush=(155, 65, 200, 65), pen=pg.mkPen((205, 128, 255, 190)))
                region.setZValue(-2)
                region.setToolTip(f"Excluded [{interval['start_s']}, {interval['end_s']}) WS s\n"
                                  f"{SCOPE_LABELS[interval['scope']]}: {interval['reason']}")
                self.plots[name].addItem(region)
                self.exclusion_items.append((self.plots[name], region))
        for name, curve in self.raw_exclusion_curves.items():
            self.plots[name].removeItem(curve)
        self.raw_exclusion_curves = {}
        analysis = self.aligned_session.get("analysis_data")
        if analysis is None or not self.trim_editor.raw_overlay.isChecked():
            return
        raw_units = self.units.currentIndex() == 1
        for name in available_signals(self.aligned_session):
            if name in ("vm", "lfp"):
                ws = self.aligned_session["wavesurfer"]
                times = np.arange(len(ws["lfp_uV"])) / ws["sampling_rate_hz"]
                values = ws["vm_mV" if name == "vm" else "lfp_uV"]
            else:
                data = (self.aligned_session["piezo"]["samples"] if name == "piezo"
                        else self.aligned_session["video"]["cam0"]["metrics"])
                times = data.ws_time_s.to_numpy()
                field = ("voltage_v" if name == "piezo" else name + "_px") if raw_units else name + "_z"
                values = data[field].to_numpy()
                if not raw_units:
                    # The optional overlay uses the SAME reviewed baseline as the analysis curve.
                    baseline = analysis["baseline_statistics"][name]
                    raw_field = "voltage_v" if name == "piezo" else name + "_px"
                    values = ((data[raw_field].to_numpy() - baseline["mean"]) / baseline["std"]
                              if baseline["available"] else np.full(len(data), np.nan))
            excluded = ~analysis["included_masks"][name]
            if name not in ("vm", "lfp"):
                excluded &= data.in_ws_coverage.to_numpy(dtype=bool)
            values = np.where(excluded, values, np.nan)
            self.raw_exclusion_curves[name] = self.plots[name].plot(times, values,
                pen=pg.mkPen((180, 180, 180, 150)), connect="finite")

    def trace_clicked(self, plot, event):
        if hasattr(self, "trim_editor") and self.trim_editor.select_region.isChecked() and plot is self.plots[self.selection_signal]:
            return  # Dragging a selection must not seek the video underneath it.
        super().trace_clicked(plot, event)
        if event.button() == Qt.LeftButton and plot.getViewBox().sceneBoundingRect().contains(event.scenePos()):
            self.cursor_time_s = float(plot.getViewBox().mapSceneToView(event.scenePos()).x())

    def update_video_exclusion_status(self):
        if self.frame < 0:
            return
        seconds = self.times[self.frame]
        excluded = set()
        for interval in self.aligned_session.get("qc_exclusions", {}).get("intervals", []):
            if interval["start_s"] <= seconds < interval["end_s"]:
                excluded.update(SCOPE_SIGNALS[interval["scope"]])
        analysis = self.aligned_session.get("analysis_data")
        if analysis:
            for name in ("whisker", "face"):
                covered = self.aligned_session["video"]["cam0"]["metrics"].in_ws_coverage.iloc[self.frame]
                if covered and not analysis["included_masks"][name][self.frame]:
                    excluded.add(name)
        excluded.intersection_update(available_signals(self.aligned_session))
        label = ", ".join(sorted(excluded)) if excluded else "none at this frame"
        base = self.ttl_text.toPlainText().split("\nQC exclusions:")[0]
        self.ttl_text.setText(base + "\nQC exclusions: " + label)

    def review_exclusions(self):
        if "qc_exclusion_draft" in self.aligned_session:
            QMessageBox.warning(self, "Unapplied exclusion edits", "Apply exclusions and inspect the updated traces before accepting QC.")
            return False
        warnings = self.aligned_session.get("analysis_data", {}).get("warnings", [])
        if warnings and QMessageBox.question(self, "Review unavailable analysis values",
                "\n".join(warnings) + "\n\nAccept these unavailable values and continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return False
        if "qc_exclusions" in self.aligned_session:
            self.aligned_session["qc_exclusions"]["review_status"] = "accepted"
        return True

    def draw_traces(self, *_):
        # The base viewer owns only behavior signals; Vm/LFP never become z-scores.
        ephys = {k: self.plots.pop(k) for k in ("vm", "lfp") if k in self.plots}
        try:
            super().draw_traces()
            raw = self.units.currentIndex() == 1
            for name, label in (("pupil", "Diameter"), ("whisker", "Whisker_1"), ("face", "face_2"), ("piezo", "Piezo")):
                unit = ("V" if name == "piezo" else "px") if raw else "z"
                self.plots[name].setLabel("left", f"{label} ({unit})")
        finally:
            self.plots.update(ephys)
        if hasattr(self, "trim_editor"):
            self.update_analysis_connections(("pupil", "whisker", "face", "piezo"))
            self.draw_exclusion_overlays()

    def seek(self, frame):
        super().seek(frame)
        if self.frame >= 0:
            self.cursor_time_s = float(self.times[self.frame])
        self.readout.setText(self.readout.text().replace("Session ", "WaveSurfer "))
        self.ttl_text.setText(self.ttl_text.toPlainText().replace("Session", "WaveSurfer"))
        self.update_video_exclusion_status()

    def show_alignment(self):
        a = self.aligned_session["alignment"]
        matches = a["DO3_matches"]
        dialog = QDialog(self)
        dialog.resize(1050, 750)
        dialog.setWindowTitle("Clock alignment diagnostics")
        layout = QVBoxLayout(dialog)
        fit = a["clock_transforms"]["session_to_ws"]
        camera = a["clock_transforms"]["camera_to_session"]
        text = QLabel(f"WS = {fit['slope']:.10f} × session_s + {fit['offset_s']:.6f} s; drift {fit['drift_ppm']:.3f} ppm\n"
                      f"Camera→PC fit RMS {1000*camera['rms_s']:.3f} ms (includes PC jitter/transport latency)\n"
                      f"Outside WS: {a['coverage']['video']['unavailable_count']} frames, "
                      f"{a['coverage']['piezo']['unavailable_count']} piezo samples\n{a['limitation']}")
        text.setWordWrap(True)
        layout.addWidget(text)
        plot = pg.PlotWidget()
        plot.addLegend()
        x = matches["measured_WS"]["onset_s"]
        for key, color, title in (("onset_residual_s", "c", "DO3 rising residual"), ("offset_residual_s", "m", "DO3 falling residual")):
            plot.plot(x, 1000*matches[key], pen=None, symbol="o", symbolBrush=color, name=title)
        tolerance = a["parameters"]["pair_tolerance_s"] * 1000
        for sign in (-1, 1):
            plot.addItem(pg.InfiniteLine(sign*tolerance, angle=0, pen=pg.mkPen("y", style=Qt.DashLine)))
        plot.setLabel("left", "Residual", units="ms")
        plot.setLabel("bottom", "WaveSurfer time", units="s")
        layout.addWidget(plot)
        table = QTableWidget(len(x), 5)
        table.setHorizontalHeaderLabels(["CSV onset (s)", "WS onset (s)", "Rise error (ms)", "Fall error (ms)", "Accepted pair"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for row in range(len(x)):
            values = [matches["csv"][RISE].iloc[row], x[row], 1000*matches["onset_residual_s"][row],
                      1000*matches["offset_residual_s"][row], bool(matches["inlier"][row])]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                table.setItem(row, col, item)
        layout.addWidget(table)
        done = QDialogButtonBox(QDialogButtonBox.Close)
        done.rejected.connect(dialog.reject)
        layout.addWidget(done)
        reviewed(dialog)

    def accept_qc(self):
        if not self.review_exclusions():
            return
        validation = self.aligned_session["alignment"]["DO2_validation"]
        if validation["review_required"] and not validation["review_accepted"]:
            note, ok = QInputDialog.getText(self, "DO2 discrepancy requires review",
                f"DO2 max residual {1000*validation['max_abs_residual_s']:.3f} ms exceeds tolerance.\n"
                "WS channel 4 remains authoritative. Enter your reason to explicitly accept, or cancel:")
            if not ok or not note.strip():
                return
            validation.update(review_accepted=True, review_note=note.strip())
        self.aligned_session["alignment"]["QC_status"] = "accepted"
        self.accepted.emit()


class TrackingBridge(VideoWindow):
    """Reuse existing DLC lifecycle, but deliver data to infusion analysis only."""
    tracking_ready = pyqtSignal(object)
    session_accepted = pyqtSignal(object)
    operation_failed = pyqtSignal(str)
    operation_cancelled = pyqtSignal()
    qc_closed = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.pair = None
        self.aligned_session = None
        self.start_button.setText("Use original video and track the selected pairing")
        self.cleanup_button.hide()  # New HDF5 requires its own cleanup durability contract.
        self.preview.hide()
        self.refinement_transition = False

    def refine_tracking(self):
        # Closing the viewer to launch refinement is not a user's QC pause.
        self.refinement_transition = True
        try:
            super().refine_tracking()
        finally:
            self.refinement_transition = False

    def refine_tracking_ready(self):
        """Stage a local video only when the user starts DLC refinement."""
        if self.session.cache_dir and Path(self.active_cache_root or "") in Path(self.session.cache_dir).parents:
            super().refine_tracking_ready()
            return
        if self.pair is None:
            raise ValueError("A confirmed pairing is required for refinement")
        original = Path(self.pair["video"])
        cache_root = Path(self.cache_root.text()).resolve()
        output = Path(self.output_dir).resolve()
        if cache_root == output or cache_root in output.parents:
            raise ValueError("Durable output must be outside the video refinement cache")
        info = RecordingInfo(**self.pair["recording_info"])
        self.refinement_transition = True
        self.set_busy(True)
        def stage(log, cancel):
            return stage_recording(original, cache_root, info, log, cancel)
        def ready(prepared):
            local, cache, identity = prepared
            self.session.video = local
            self.session.cache_dir = cache
            self.session.local_identity = video_identity(local)
            self.session.source_video = original
            self.active_cache_root = cache_root
            self.set_busy(False)
            try:
                super(TrackingBridge, self).refine_tracking_ready()
            finally:
                self.refinement_transition = False
        self.task(stage, ready)

    def offer_retraining(self):
        super().offer_retraining()
        if not self.busy and self.aligned_session is not None and not self.cancelled and not self.qc_windows:
            self.show_qc()  # Labels retained, no training: review the unchanged result.

    def forget_qc(self, window, *_):
        # QObject children can emit destroyed after their parent C++ object is
        # gone. Identity checks also avoid Qt equality on deleted wrappers.
        if sip.isdeleted(self):
            return
        self.qc_windows = [item for item in self.qc_windows if item is not window]
        if not self.qc_windows:
            self.release_qc_cache()

    def session_ready(self, session):
        before = self._operation_outcome
        super().session_ready(session)
        if not self.busy and self._operation_outcome == before:
            self.tracking_cancelled()

    def new_tracking(self):
        before = self._operation_outcome
        super().new_tracking()
        if not self.busy and self._operation_outcome == before:
            self.tracking_cancelled()

    def tracking_cancelled(self):
        super().tracking_cancelled()
        self._operation_outcome += 1
        self.operation_cancelled.emit()

    def failed(self, error):
        self.refinement_transition = False
        self._operation_outcome += 1
        self.restore_analysis_context()
        self.log(error)
        self.set_busy(False)
        if not self.cancelled:
            self.operation_failed.emit(str(error))

    def cancel(self):
        was_cancelled = self.cancelled
        super().cancel()
        if self.cancelled and not was_cancelled:
            self._operation_outcome += 1
            self.operation_cancelled.emit()

    def set_busy(self, busy):
        super().set_busy(busy)
        # Source identity is owned by the confirmed pairing, not these display fields.
        self.source.setReadOnly(True)
        self.output.setReadOnly(True)
        self.start_button.setEnabled(not busy and self.pair is not None)

    def select_source(self):
        QMessageBox.information(self, "Explicit pairing", "Choose the video in the Explicit pairing tab.")

    def select_output(self):
        QMessageBox.information(self, "Durable output", "Choose the output root in Save / reopen, then process the pairing.")

    def start_ready(self):
        if self.busy or self.pair is None:
            return
        pair = self.pair
        info = RecordingInfo(**pair["recording_info"])
        video = Path(pair["video"])
        output_root = Path(self.output.text()).resolve()
        self.remember_analysis_context()
        self.close_qc_windows()
        self.active_cache_root = None
        self.aligned_session = None
        self.legacy_output = output_root / video.parent.name
        self.cancelled = False
        self.set_busy(True)
        def work(log, cancel):
            identity = video_identity(video)
            output = reserve_session_folder(output_root, info, identity)
            # The work directory holds DLC requests/outputs, never a copied video.
            work_dir = output / "tracking_work"
            work_dir.mkdir(parents=True, exist_ok=True)
            session = load_session(video, log, cancel, identity, work_dir, asdict(info))
            return session, output
        self.task(work, self.prepared_session_ready)

    def begin_analysis(self, path, metadata):
        if self.session.cache_dir and Path(self.session.cache_dir) in Path(path).parents:
            self.task(lambda log, cancel: publish_tracking(Path(path).parent, self.output_dir, log, cancel), self.tracking_published)
            return
        self.current_tracking_path, self.current_tracking_metadata = Path(path), metadata
        self.can_refine = bool(self.session.cache_dir and metadata.get("raw_file") and (Path(path).parent / "model_config.yaml").is_file())
        def work(log, cancel):
            if video_identity(self.session.video) != (self.session.local_identity or self.session.identity):
                raise ValueError("Local video changed after validation")
            log(f"Using cleaned tracking: {path}")
            return self.session, validate_tracking(path, self.session), dict(metadata, cleaned_tracking_path=str(path))
        def ready(prepared):
            self.close_qc_windows()
            self._analysis_context = None
            self._restore_qc = False
            self.tracking_ready.emit(prepared)
        self.task(work, ready)

    def show_qc(self):
        if self.aligned_session is None:
            return
        self.open_aligned_qc(self.aligned_session, allow_accept=self.pair is not None)

    def open_aligned_qc(self, session, video_path=None, allow_accept=False):
        result = qc_video_result(session, video_path)
        cache = result.session.cache_dir
        if cache and cache.is_dir() and self.qc_cache_context is None:
            context = cache_lock(cache)
            context.__enter__()
            self.qc_cache_context = context
        try:
            qc = InfusionQC(session, self, video_path, allow_accept)
        except Exception:
            if not self.qc_windows:
                self.release_qc_cache()
            raise
        qc.refine_requested.connect(self.refine_tracking)
        qc.review_closed.connect(lambda: self.qc_closed.emit(session))
        if allow_accept:
            qc.accepted.connect(lambda: self.session_accepted.emit(session))
        self.qc_windows.append(qc)
        qc.setAttribute(Qt.WA_DeleteOnClose)
        qc.destroyed.connect(partial(self.forget_qc, qc))
        qc.show()
        qc.raise_()
        return qc


class InfusionWindow(QWidget):
    """One mouse, patched cells and/or unpatched LFP sessions, reviewed in stages.

    The roster contains saveable review metadata, drafts hold native arrays
    during pauses, and only accepted cells/sessions enter the numerical dataset.
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Infusion intermediate dataset — patched cells / LFP-only recordings")
        self.resize(1380, 960)
        self.dataset, self.pending = None, None
        self.roster, self.cell_drafts, self.session_drafts = {}, {}, {}
        self.pairs, self.jobs, self.ramp_pool = [], [], {}
        self.saved_qc_windows = []
        self.queue = StageQueue()
        self.busy = self.unsaved_changes = self.stop_requested = False
        self.active_review = None
        self.import_provenance = None
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        layouts = []
        for title in ("1 Mouse information", "2 Characterization", "3 Optopatch",
                      "4 Session pairing", "5 Ramps", "6 Alignment / QC", "7 Save / reopen"):
            page = QWidget()
            layouts.append(QVBoxLayout(page))
            self.tabs.addTab(page, title)
        self.queue_status = QLabel("For patched cells, select characterization files. For LFP only, enter mouse information and go to Session pairing.")
        self.queue_status.setWordWrap(True)
        root.addWidget(self.queue_status)
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.continue_button = self.button(controls, "Continue queue", self.continue_queue)
        self.retry_button = self.button(controls, "Retry failed item", lambda: self.continue_queue(retry=True))
        self.stop_button = self.button(controls, "Stop queue (retain completed reviews)", self.stop_queue)
        form = QFormLayout()
        layouts[0].addLayout(form)
        self.mouse_fields = {}
        for key, label in (("mouse_id", "Mouse ID (or infer from characterization filenames)"),
                           ("genotype", "Genotype"), ("strain", "Strain"), ("sex", "Sex"),
                           ("group", "Group"), ("date_of_birth", "Date of birth"),
                           ("date_of_experiment", "Date of experiment")):
            edit = QLineEdit()
            self.mouse_fields[key] = edit
            form.addRow(label, edit)
        self.mouse = self.mouse_fields["mouse_id"]
        self.whole_region = QLineEdit()
        form.addRow("Default Whole-cell region (confirm separately for each cell)", self.whole_region)
        self.mouse_notes = QPlainTextEdit()
        form.addRow("Mouse notes", self.mouse_notes)
        self.import_button = self.button(layouts[0], "Import recording sheet — select and confirm an Information row...", self.import_sheet)
        layouts[0].addWidget(QLabel("No raw-cell ID or LFP region is required here. Raw IDs come from filenames."))
        self.button(layouts[0], "LFP only — skip patch stages and go to Session pairing", lambda: self.tabs.setCurrentIndex(3))
        layouts[0].addStretch()
        self.char_files = file_list(layouts[1], "Select characterization files for ALL cells of this mouse")
        self.char_window = QLineEdit()
        self.char_window.setPlaceholderText("Blank: stimulus metadata; otherwise injection start,end seconds")
        layouts[1].addWidget(self.char_window)
        self.load_cell_button = self.button(layouts[1], "Build cell roster and review characterization queue", self.load_cells)
        self.roster_table = QTableWidget(0, 7)
        self.roster_table.setHorizontalHeaderLabels(["Raw cell", "Files", "Characterization", "Cell type", "Whole-cell region", "Optopatch", "Review note"])
        self.roster_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.roster_table.horizontalHeader().setStretchLastSection(True)
        layouts[1].addWidget(self.roster_table, 1)
        self.cell_status = QLabel()
        layouts[1].addWidget(self.cell_status)
        self.opto_files = file_list(layouts[2], "Select Optopatch files for ALL accepted raw cells")
        layouts[2].addWidget(QLabel("Review each accepted cell separately. Missing recordings can be skipped with a reason and a confirmed final type."))
        self.button(layouts[2], "Review Optopatch queue", self.start_optopatch)
        self.opto_status = QLabel()
        self.opto_status.setWordWrap(True)
        layouts[2].addWidget(self.opto_status)
        layouts[2].addStretch()
        self.pair_table = QTableWidget(0, 10)
        self.pair_table.setHorizontalHeaderLabels(["Cell / type", "Session", "Video folder", "WaveSurfer", "Treatment / dose",
                                                   "LFP region", "PRE ramps", "POST ramps", "Confirmed", "Status"])
        self.pair_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((70, 165, 175, 150, 125, 75, 130, 130, 90, 135)):
            self.pair_table.setColumnWidth(column, width)
        self.pair_table.setTextElideMode(Qt.ElideMiddle)
        self.pair_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.pair_table.setSelectionMode(QTableWidget.SingleSelection)
        self.pair_table.cellDoubleClicked.connect(lambda *_: self.edit_pair())
        layouts[3].addWidget(QLabel("Bulk-add behavior files, then double-click each row to edit its video, LFP region and PRE/POST roles. No list-order pairing."))
        layouts[3].addWidget(self.pair_table, 1)
        self.button(layouts[3], "Bulk-add behavior WaveSurfer HDF5 files...", self.add_behavior_files)
        self.button(layouts[3], "Add LFP-only recordings (no characterization, Optopatch or ramps)…", self.add_lfp_files)
        self.button(layouts[3], "Bulk-select ramp files (assign roles in each row)...", self.select_ramp_pool)
        self.button(layouts[3], "Edit / confirm selected pairing...", self.edit_pair)
        self.button(layouts[3], "Remove selected unprocessed pairing", self.remove_pair)
        self.button(layouts[3], "All pairings confirmed — proceed to ramps", self.start_ramps)
        self.button(layouts[3], "Start alignment / QC (unrecorded ramps are skipped)", self.start_alignment)
        layouts[4].addWidget(QLabel("Review recorded ramps only; PRE and POST may independently be Not recorded.\n"
                                   "Rheobase uses measured current at the first AP dV/dt threshold (default 20 mV/ms).\n"
                                   "Characterization peak-height settings do not change the ramp threshold."))
        self.ramp_status = QLabel("No ramps reviewed yet")
        self.ramp_status.setWordWrap(True)
        layouts[4].addWidget(self.ramp_status)
        self.button(layouts[4], "Start / continue ramp queue", self.start_ramps)
        self.button(layouts[4], "All ramps reviewed — start alignment / tracking queue", self.start_alignment)
        layouts[4].addStretch()
        self.bridge = TrackingBridge()
        self.bridge.setWindowFlags(Qt.Widget)
        self.bridge.tracking_ready.connect(self.align_tracking)
        self.bridge.session_accepted.connect(self.accept_session)
        self.bridge.operation_failed.connect(self.error)
        self.bridge.operation_cancelled.connect(self.tracking_cancelled)
        self.bridge.qc_closed.connect(self.alignment_closed)
        self.bridge.start_button.hide()  # The queue owns starting/retrying.
        settings = QFormLayout()
        self.alignment_fields = {}
        for name, value in asdict(AlignmentParameters()).items():
            edit = QLineEdit(str(value))
            self.alignment_fields[name] = edit
            settings.addRow(name, edit)
        layouts[5].addLayout(settings)
        layouts[5].addWidget(self.bridge, 1)
        self.button(layouts[5], "Start / continue alignment queue", self.start_alignment)
        self.output = QLineEdit()
        layouts[6].addWidget(QLabel("Durable output root: Infusion_Intermediate/MouseID/run_NNN/"))
        layouts[6].addWidget(self.output)
        self.button(layouts[6], "Choose output folder...", self.choose_output)
        self.button(layouts[6], "Save accepted cells and sessions as a new HDF5 version", self.save)
        self.button(layouts[6], "Reopen saved infusion HDF5 for inspection (no retracking)", self.reopen)
        self.button(layouts[6], "Link accepted follow-up in saved HDF5(s) and save a new revision", self.link_saved_followup)
        self.save_status = QLabel("Not saved")
        self.save_status.setWordWrap(True)
        layouts[6].addWidget(self.save_status)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        layouts[6].addWidget(self.log_view, 1)
        self.update_status()

    @staticmethod
    def button(layout, title, callback):
        button = QPushButton(title)
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def active_workers(self):
        return (self.busy or self.bridge.busy or any(job.isRunning() for job in self.jobs + self.bridge.jobs)
                or any(qc.saving_revision for qc in self.saved_qc_windows if not sip.isdeleted(qc))
                or (self.bridge.process is not None and self.bridge.process.state() != QProcess.NotRunning))

    def idle_for_edit(self):
        if self.active_workers() or self.queue.running or self.active_review is not None:
            attention(self, "Finish or stop the current queue item before changing selections.")
            return False
        return True

    def update_status(self):
        locked = self.busy or self.queue.running
        for index in (0, 1, 2, 3, 4, 6):
            self.tabs.widget(index).setEnabled(not locked)
        # Combined QC is parented to the bridge; keep it enabled for review.
        self.bridge.setEnabled(not self.busy)
        for edit in self.alignment_fields.values():
            edit.setReadOnly(locked)
        self.continue_button.setEnabled(not self.active_workers() and not self.queue.running)
        self.retry_button.setEnabled(not self.active_workers() and not self.queue.running
                                     and "failed" in self.queue.states.values())
        self.stop_button.setEnabled(self.queue.running or self.active_workers())
        self.roster_table.setRowCount(len(self.roster))
        for row, (raw, review) in enumerate(self.roster.items()):
            settings = review.get("settings", {})
            values = [raw, len(review["characterization_files"]), review["characterization_status"],
                      review.get("final_type", settings.get("cell_type", "")), settings.get("whole_cell", ""),
                      review.get("optopatch_status", "pending"), settings.get("reason", "")]
            for col, value in enumerate(values):
                self.roster_table.setItem(row, col, read_only_item(value))
            self.roster_table.item(row, 1).setToolTip("\n".join(review["characterization_files"]))
        cells = ", ".join(self.dataset["cells"]) if self.dataset else ""
        self.cell_status.setText("Accepted raw cells: " + (cells or "none (not required for LFP-only recordings)"))
        self.opto_status.setText("\n".join(f"Cell {raw}: {r.get('optopatch_status', 'pending')} — {r.get('final_type', '')}"
                                            for raw, r in self.roster.items() if r["characterization_status"] == "accepted"))
        self.refresh_pairs()
        self.ramp_status.setText("\n".join(f"{'LFP only' if p.get('recording_mode') == 'lfp_only' else 'Cell ' + str(p['raw_cell_id'])} / {p.get('session_id', 'unconfirmed')}: "
                                + ", ".join(f"{period}: {p.get('ramp_status', {}).get(period, 'pending')}" for period in ("pre", "post"))
                                for p in self.pairs) or "No ramps reviewed yet")
        if self.queue.stage:
            counts = {state: list(self.queue.states.values()).count(state) for state in sorted(set(self.queue.states.values()))}
            self.queue_status.setText(f"{self.queue.stage.capitalize()} queue: {counts}. "
                + (f"Current: {self.queue.current}" if self.queue.running else
                   "Stage complete. Choose the next stage." if self.queue.complete else
                   "Continue handles pending/paused items; Retry handles failed items."))

    def refresh_pairs(self):
        self.pair_table.setRowCount(len(self.pairs))
        for row, pair in enumerate(self.pairs):
            info = pair.get("recording_info", {})
            lfp_only = pair.get("recording_mode") == "lfp_only"
            values = ["LFP only" if lfp_only else pair["raw_cell_id"], pair.get("session_id", ""), Path(pair["video"]).parent.name if pair.get("video") else "",
                      Path(pair["wavesurfer"]).name, f"{info.get('treatment', '')} {info.get('dose_mg_kg', '')} mg/kg",
                      pair.get("lfp_region", ""), "Not applicable" if lfp_only else "Not recorded" if pair.get("ramp_status", {}).get("pre") == "not_recorded" else "\n".join(Path(p).stem.rsplit("_", 1)[-1] for p in pair.get("pre", [])),
                      "Not applicable" if lfp_only else "Not recorded" if pair.get("ramp_status", {}).get("post") == "not_recorded" else "\n".join(Path(p).stem.rsplit("_", 1)[-1] for p in pair.get("post", [])),
                      "Yes" if pair.get("explicitly_confirmed") else "No — edit",
                      pair.get("alignment_status", "not processed")]
            for col, value in enumerate(values):
                self.pair_table.setItem(row, col, read_only_item(value))
            for col, value in ((2, pair.get("video", "")), (3, pair["wavesurfer"]),
                               (6, "\n".join(pair.get("pre", []))), (7, "\n".join(pair.get("post", [])))):
                self.pair_table.item(row, col).setToolTip(value)
        self.pair_table.resizeRowsToContents()

    def error(self, message, field=None):
        details = str(message)
        lines = [line.strip() for line in details.splitlines() if line.strip()]
        summary = (lines[-1] if "Traceback (most recent call last)" in details else lines[0]) if lines else "Operation failed"
        self.log_view.appendPlainText(details)
        if self.queue.running:
            self.finish_item("failed", advance=False)
        self.update_status()
        attention(self, summary, field, details if "\n" in details else "")

    def work(self, function, success):
        """Deliver results after QThread finishes; ignore stopped/stale work."""
        if self.active_workers():
            raise ValueError("Wait for the current worker to finish stopping")
        self.busy = True
        self.update_status()
        job = Task(function, self)
        self.jobs.append(job)
        outcome = {}
        in_queue = self.queue.running
        identity = (self.queue.stage, self.queue.current)
        job.log.connect(self.log_view.appendPlainText)
        job.result.connect(lambda value: outcome.update(value=value))
        job.error.connect(lambda message: outcome.update(error=message))
        def finished():
            self.jobs.remove(job)
            job.deleteLater()
            self.busy = False
            self.update_status()
            if in_queue and (self.stop_requested or identity != (self.queue.stage, self.queue.current)):
                return
            if "error" in outcome:
                self.error(outcome["error"])
                return
            try:
                success(outcome["value"])
            except Exception:
                self.error(traceback.format_exc())
        job.finished.connect(finished)
        job.start()

    def run_review(self, dialog):
        self.active_review = dialog
        try:
            return reviewed(dialog) and not self.stop_requested
        finally:
            self.active_review = None
            # Parent-owned Qt dialogs otherwise retain all plot arrays until
            # the whole mouse window closes. Their Python decisions remain
            # readable until the next event-loop turn.
            dialog.deleteLater()

    def configure_queue(self, stage, items, statuses):
        if not self.idle_for_edit():
            return False
        self.bridge.close_qc_windows()
        self.bridge.pair = None
        self.bridge.can_refine = False
        self.pending = None
        self.queue.configure(stage, items)
        self.queue.states.update({item: statuses.get(item, "pending") for item in items})
        self.stop_requested = False
        self.continue_queue()
        return True

    def continue_queue(self, *_, retry=False):
        if self.active_workers() or self.queue.running or self.active_review is not None:
            return
        item = self.queue.next(retry=retry)
        if item is None:
            self.update_status()
            return
        self.stop_requested = False
        self.update_status()
        try:
            handlers = {"characterization": self.run_characterization, "optopatch": self.run_optopatch,
                        "ramps": self.run_ramp, "alignment": self.run_alignment}
            handlers[self.queue.stage](item)
        except Exception:
            self.error(traceback.format_exc())

    def finish_item(self, status, advance=True):
        stage, item = self.queue.stage, self.queue.current
        self.queue.finish(status)
        if stage in {"characterization", "optopatch"} and item in self.roster:
            self.roster[item][stage + "_status"] = status
        elif stage == "ramps" and item is not None:
            row, period = item
            self.pairs[row].setdefault("ramp_status", {})[period] = status
        elif stage == "alignment" and item is not None:
            self.pairs[item]["alignment_status"] = status
        self.unsaved_changes = True
        self.update_status()
        if advance and status in {"accepted", "rejected", "skipped"} and not self.stop_requested:
            QTimer.singleShot(0, self.continue_queue)

    def stop_queue(self):
        if self.bridge.worker_action == "labels" and self.bridge.process is not None and self.bridge.process.state() != QProcess.NotRunning:
            attention(self, "Save and close napari first; Stop queue does not terminate the label editor.")
            return
        self.stop_requested = True
        for job in self.jobs:
            job.requestInterruption()
        if self.bridge.busy or any(job.isRunning() for job in self.bridge.jobs):
            self.bridge.cancel()
        if self.active_review is not None:
            self.active_review.reject()
        if self.queue.running:
            self.finish_item("paused", advance=False)
        self.bridge.close_qc_windows()
        self.update_status()

    def tracking_cancelled(self):
        if self.queue.stage == "alignment" and self.queue.running:
            self.stop_requested = True
            self.finish_item("paused", advance=False)
        QTimer.singleShot(200, self.poll_tracking_stop)

    def poll_tracking_stop(self):
        self.update_status()
        if self.active_workers():
            QTimer.singleShot(200, self.poll_tracking_stop)

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Durable output root")
        if path:
            self.output.setText(path)

    def import_sheet(self):
        if not self.idle_for_edit() or self.dataset is not None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Recording sheet (read-only)", "", "Excel (*.xlsx)")
        if path:
            self.work(lambda log, cancel: read_recording_sheet(path), self.review_sheet)

    def review_sheet(self, rows):
        dialog = MouseSheetReview(rows, self)
        if not reviewed(dialog):
            return
        selected = dialog.selected
        for key, edit in self.mouse_fields.items():
            if key in selected["values"]:
                edit.setText(str(selected["values"][key]))
        self.whole_region.setText(str(selected["values"].get("whole_cell_region_default", "")))
        self.import_provenance = selected
        self.log_view.appendPlainText(f"Imported Information row {selected['provenance']['excel_row']} (original workbook unchanged).")

    def load_cells(self):
        if not self.idle_for_edit():
            return
        try:
            groups = group_recording_paths(paths_from(self.char_files), self.mouse.text().strip() or None)
            if not groups:
                attention(self, "Select characterization HDF5 files for one or more cells", self.char_files)
                return
            mouse = recording_ids(next(iter(groups.values()))[0])[0]
            self.mouse.setText(mouse)
            safe_component(mouse, "Mouse ID")
            window = interval_value(self.char_window)
            for raw, review in self.roster.items():
                if groups.get(raw) != review["characterization_files"]:
                    raise ValueError(f"Raw cell {raw} already belongs to this roster. Keep its original files; use a new window for a different selection.")
            if any(review.get("optopatch_status") in {"accepted", "skipped"} for review in self.roster.values()):
                raise ValueError("Characterization is locked after Optopatch starts.")
            self.ensure_mouse_dataset()
            for raw, files in groups.items():
                if raw not in self.roster:
                    self.roster[raw] = dict(characterization_files=files, characterization_status="pending",
                                           optopatch_status="pending", settings=dict(cell_type="MSN",
                                               whole_cell=self.whole_region.text().strip(), peak_height_mV=-15., selected_current_pA=-200.))
                self.roster[raw]["window_s"] = window
            self.roster = dict(sorted(self.roster.items(), key=lambda pair: int(pair[0])))
            self.dataset["metadata"]["cell_reviews"] = self.roster
            for edit in self.mouse_fields.values():
                edit.setReadOnly(True)
            self.mouse_notes.setReadOnly(True)
            self.import_button.setEnabled(False)
            self.tabs.setCurrentIndex(1)
            self.configure_queue("characterization", list(self.roster),
                                 {raw: review["characterization_status"] for raw, review in self.roster.items()})
        except Exception:
            self.error(traceback.format_exc(), self.char_files)

    def run_characterization(self, raw):
        self.tabs.setCurrentIndex(1)
        draft = self.cell_drafts.setdefault(raw, {})
        if "recordings" in draft:
            self.review_characterization(raw, draft["recordings"])
            return
        mouse = self.dataset["metadata"]["mouse_information"]["mouse_id"]
        files = list(self.roster[raw]["characterization_files"])
        window = interval_value(self.char_window)
        self.work(lambda log, cancel: prepare_characterization(files, mouse, raw, window, log, cancel),
                  partial(self.review_characterization, raw))

    def review_characterization(self, raw, recordings):
        draft, review = self.cell_drafts[raw], self.roster[raw]
        draft["recordings"] = recordings
        if not draft.get("overview_accepted"):
            dialog = CellOverview(raw, flatten_sweeps(recordings), review["settings"], self)
            accepted = self.run_review(dialog)
            review["settings"] = dialog.values()
            if not accepted:
                self.finish_item("paused", advance=False)
                return
            if dialog.decision == "rejected":
                self.finish_item("rejected")
                self.cell_drafts.pop(raw, None)
                return
            draft["overview_accepted"] = True
        settings = review["settings"]
        if "cell" not in draft:
            self.work(lambda log, cancel: cell_from_characterization(raw, recordings, settings["cell_type"],
                      dict(whole_cell=settings["whole_cell"], lfp=None), settings["selected_current_pA"], settings["peak_height_mV"]),
                      partial(self.review_resistance, raw))
        else:
            self.review_resistance(raw, draft["cell"])

    def review_resistance(self, raw, cell):
        draft = self.cell_drafts[raw]
        draft["cell"] = cell
        meta = cell["metadata"]
        dialog = IntrinsicQC(flatten_sweeps(cell["characterization"]["recordings"]), "resistance", self,
                             meta["cell_type"], meta["selected_current_pA"], draft.get("resistance_decisions"))
        dialog.setWindowTitle(f"Raw cell {raw}: per-sweep resistance QC")
        ap = cell["intrinsic_properties"]["characterization"].get("rheobase_AP_properties", {})
        if ap:
            label = QLabel(
                f"Step rheobase: {ap['current_pA']:g} pA (confirmed at {ap['confirmation_current_pA']:g} pA) | "
                f"All APs at rheobase: {ap['detected_ap_count']} in {ap['sweep_count']} sweeps\n"
                f"Mean amplitude: {ap['amplitude_mV_mean']:.3g} mV (n={ap['amplitude_mV_valid_count']}) | "
                f"Mean half-width: {ap['halfwidth_ms_mean']:.3g} ms (n={ap['halfwidth_ms_valid_count']})\n"
                + ap['reason'])
            label.setWordWrap(True)
            dialog.layout().insertWidget(1, label)
        accepted = self.run_review(dialog)
        draft["resistance_decisions"] = dialog.decisions()
        if not accepted:
            self.finish_item("paused", advance=False)
            return
        cell["intrinsic_properties"]["membrane_resistance"] = dialog.calculation
        from .infusion_resistance import analyze_resistance
        cell["intrinsic_properties"]["resistance_analysis"] = analyze_resistance(
            cell["characterization"]["recordings"], meta["cell_type"], draft["resistance_decisions"], meta["selected_current_pA"])
        meta["QC_decisions"] = dict(accepted=True, characterization_overview=deepcopy(self.roster[raw]["settings"]),
                                    resistance=draft["resistance_decisions"])
        self.dataset["cells"][raw] = cell
        self.dataset["cells"] = dict(sorted(self.dataset["cells"].items(), key=lambda pair: int(pair[0])))
        self.finish_item("accepted")

    def require_characterization(self):
        if not self.roster or any(r["characterization_status"] not in {"accepted", "rejected"} for r in self.roster.values()):
            raise ValueError("Complete characterization for every selected raw cell first (Continue or Retry failed item).")
        if not self.dataset["cells"]:
            raise ValueError("No cells were accepted")

    def start_optopatch(self):
        if not self.idle_for_edit():
            return
        try:
            self.require_characterization()
            groups = group_recording_paths(paths_from(self.opto_files), self.mouse.text())
            unknown = set(groups) - set(self.roster)
            if unknown:
                raise ValueError(f"Optopatch contains unselected raw cells: {sorted(unknown, key=int)}")
            for raw in groups:
                if raw not in self.dataset["cells"]:
                    self.log_view.appendPlainText(f"Skipping Optopatch files for rejected raw cell {raw}.")
            for raw in self.dataset["cells"]:
                review = self.roster[raw]
                files = groups.get(raw, [])
                if review["optopatch_status"] in {"accepted", "skipped"} and files != review.get("optopatch_files", []):
                    raise ValueError(f"Optopatch for raw cell {raw} is already reviewed; its files cannot be changed")
            for raw in self.dataset["cells"]:
                files = groups.get(raw, [])
                if files != self.roster[raw].get("optopatch_files", []):
                    # A paused/failed item's changed input invalidates only its drafts.
                    for key in ("opto_recordings", "opto_decisions", "opto_sweeps_accepted", "opto_type_draft", "skip_reason"):
                        self.cell_drafts[raw].pop(key, None)
                self.roster[raw]["optopatch_files"] = files
            self.configure_queue("optopatch", list(self.dataset["cells"]),
                                 {raw: self.roster[raw]["optopatch_status"] for raw in self.dataset["cells"]})
        except Exception:
            self.error(traceback.format_exc(), self.opto_files)

    def run_optopatch(self, raw):
        self.tabs.setCurrentIndex(2)
        draft = self.cell_drafts[raw]
        files = self.roster[raw].get("optopatch_files", [])
        if not files:
            if not draft.get("skip_reason"):
                reason, ok = QInputDialog.getText(self, f"Raw cell {raw}: no Optopatch files",
                                                  "Enter a reason to skip this recording, or Cancel to pause.")
                if not ok or not reason.strip():
                    self.finish_item("paused", advance=False)
                    return
                draft["skip_reason"] = reason.strip()
            self.review_opto_type(raw, {})
        elif "opto_recordings" in draft:
            self.review_optopatch(raw, draft["opto_recordings"])
        else:
            mouse = self.mouse.text()
            self.work(lambda log, cancel: read_cell_recordings(files, "optopatch", mouse, raw, log=log, cancel=cancel),
                      partial(self.review_optopatch, raw))

    def review_optopatch(self, raw, recordings):
        draft = self.cell_drafts[raw]
        draft["opto_recordings"] = recordings
        if not draft.get("opto_sweeps_accepted"):
            dialog = IntrinsicQC(flatten_sweeps(recordings), "optopatch", self, decisions=draft.get("opto_decisions"))
            dialog.setWindowTitle(f"Raw cell {raw}: Optopatch sweep inclusion")
            accepted = self.run_review(dialog)
            draft["opto_decisions"] = dialog.decisions()
            if not accepted:
                self.finish_item("paused", advance=False)
                return
            draft["opto_sweeps_accepted"] = True
        self.review_opto_type(raw, recordings)

    def review_opto_type(self, raw, recordings):
        cell, draft = self.dataset["cells"][raw], self.cell_drafts[raw]
        meta = cell["metadata"]
        dialog = OptopatchTypeReview(recordings, meta["initial_cell_type"],
            self.dataset["metadata"]["mouse_information"].get("genotype", ""), draft.get("opto_decisions", {}), self,
            previous=draft.get("opto_type_draft"), skip_reason=draft.get("skip_reason", ""))
        dialog.setWindowTitle(f"Raw cell {raw}: Optopatch type confirmation")
        accepted = self.run_review(dialog)
        draft["opto_type_draft"] = dialog.draft()
        if not accepted:
            self.finish_item("paused", advance=False)
            return
        result = dialog.result_data
        # Only MSN-family labels can change here. Accepted MSN resistance stays
        # valid; explicitly assigned CIN/FSI/other types are not overwritten.
        meta["cell_type"] = result["final_type"]
        cell["optopatch"] = dict(recordings=recordings, QC_decisions=draft.get("opto_decisions", {}),
                                 classification=result, skip_reason=draft.get("skip_reason", ""))
        self.roster[raw]["final_type"] = result["final_type"]
        self.finish_item("accepted" if recordings else "skipped")

    def require_optopatch(self):
        self.require_characterization()
        if any(self.roster[raw]["optopatch_status"] not in {"accepted", "skipped"} for raw in self.dataset["cells"]):
            raise ValueError("Complete Optopatch review or explicitly skip missing recordings for each accepted cell first.")

    def ensure_mouse_dataset(self):
        """Initialize once, including when LFP sessions precede patched cells."""
        mouse = safe_component(self.mouse.text().strip(), "Mouse ID")
        if self.dataset is not None:
            if self.dataset["metadata"]["mouse_information"]["mouse_id"] != mouse:
                raise ValueError("This window already belongs to a different mouse")
            return
        metadata = {key: edit.text().strip() for key, edit in self.mouse_fields.items()}
        metadata["notes"] = self.mouse_notes.toPlainText()
        if self.import_provenance:
            metadata["recording_sheet_import"] = deepcopy(self.import_provenance)
        self.dataset = new_dataset(mouse, metadata)
        for edit in self.mouse_fields.values():
            edit.setReadOnly(True)
        self.mouse_notes.setReadOnly(True)
        self.import_button.setEnabled(False)

    def require_patched_cell(self, raw):
        if self.dataset is None or raw not in self.dataset["cells"]:
            raise ValueError(f"Raw cell {raw} needs accepted characterization before pairing")
        if self.roster.get(raw, {}).get("optopatch_status") not in {"accepted", "skipped"}:
            raise ValueError(f"Complete Optopatch review or explicitly skip it for raw cell {raw}")

    def add_lfp_files(self):
        if not self.idle_for_edit():
            return
        if not self.mouse.text().strip():
            attention(self, "Enter Mouse ID in Mouse information first", self.mouse)
            self.tabs.setCurrentIndex(0)
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "LFP-only behavior WaveSurfer files (no patch)", "", "WaveSurfer (*.h5)")
        if paths:
            try:
                self.add_lfp_paths(paths)
            except Exception:
                self.error(traceback.format_exc())

    def add_lfp_paths(self, paths):
        """No cell roster required. Filename IDs remain source provenance only."""
        mouse = safe_component(self.mouse.text().strip(), "Mouse ID")
        paths = [Path(path).resolve() for path in paths]
        known = {Path(pair["wavesurfer"]).resolve() for pair in self.pairs}
        names = {Path(pair["wavesurfer"]).stem.casefold() for pair in self.pairs}
        for path in paths:
            if not path.is_file() or path.suffix.lower() != ".h5" or not path.stem.startswith(mouse + "_"):
                raise ValueError(f"Select an existing WaveSurfer HDF5 named {mouse}_…: {path}")
            if path in known or path.stem.casefold() in names:
                raise ValueError("This recording already has a pairing row; edit that row instead")
            known.add(path)
            names.add(path.stem.casefold())
        if not paths:
            return
        self.ensure_mouse_dataset()
        for path in paths:
            self.pairs.append(dict(recording_mode="lfp_only", raw_cell_id=None,
                source_recording_id=path.stem, wavesurfer=str(path), pre=[], post=[], lfp_region="",
                ramp_status=dict(pre="not_applicable", post="not_applicable"), explicitly_confirmed=False))
        self.unsaved_changes = True
        self.tabs.setCurrentIndex(3)
        self.update_status()

    def add_behavior_files(self):
        if not self.idle_for_edit():
            return
        try:
            paths, _ = QFileDialog.getOpenFileNames(self, "Behavior WaveSurfer files for all accepted cells", "", "WaveSurfer (*.h5)")
            if paths:
                self.add_behavior_paths(paths)
        except Exception:
            self.error(traceback.format_exc())

    def add_behavior_paths(self, paths):
        """Validate a bulk selection atomically before adding incomplete rows."""
        groups = group_recording_paths(paths, self.mouse.text())
        for raw in groups:
            self.require_patched_cell(raw)
        known = {Path(pair["wavesurfer"]).resolve() for pair in self.pairs}
        known_names = {Path(pair["wavesurfer"]).stem for pair in self.pairs}
        if any(Path(path) in known or Path(path).stem in known_names for files in groups.values() for path in files):
            raise ValueError("A selected behavior recording already has a pairing row; edit that row instead")
        for raw, files in groups.items():
            for path in files:
                self.pairs.append(dict(raw_cell_id=raw, recording_mode="vm_lfp", source_recording_id=Path(path).stem,
                                       wavesurfer=path, pre=[], post=[],
                                       lfp_region=self.dataset["cells"][raw]["metadata"]["brain_regions"].get("lfp") or "",
                                       explicitly_confirmed=False))
        self.unsaved_changes = True
        self.update_status()

    def select_ramp_pool(self):
        if not self.idle_for_edit():
            return
        try:
            self.require_optopatch()
            paths, _ = QFileDialog.getOpenFileNames(self, "Bulk ramp files — PRE/POST roles are assigned later", "", "WaveSurfer (*.h5)")
            if paths:
                groups = group_recording_paths(paths, self.mouse.text())
                if set(groups) - set(self.dataset["cells"]):
                    raise ValueError("Ramp files must belong to accepted raw cells")
                self.ramp_pool = groups
                self.log_view.appendPlainText(f"Ramp pool: {sum(map(len, groups.values()))} files. No PRE/POST roles assigned automatically.")
        except Exception:
            self.error(traceback.format_exc())

    def pair_is_processed(self, row):
        return bool(self.session_drafts.get(row)) or self.pairs[row].get("alignment_status") == "accepted"

    def edit_pair(self):
        if not self.idle_for_edit():
            return
        row = self.pair_table.currentRow()
        if row < 0:
            attention(self, "Select a pairing row (bulk-add behavior files first)", self.pair_table)
            return
        if self.pair_is_processed(row):
            attention(self, "This pairing has loaded/reviewed data and is locked to preserve its provenance.")
            return
        try:
            pair = deepcopy(self.pairs[row])
            raw = pair["raw_cell_id"]
            if pair.get("recording_mode", "vm_lfp") == "vm_lfp":
                pair["lfp_region"] = self.dataset["cells"][raw]["metadata"]["brain_regions"].get("lfp") or pair.get("lfp_region", "")
            dialog = PairingDialog(self.dataset["cells"], self.mouse.text(), self, pair, self.ramp_pool,
                                   self.pairs[:row])
            if dialog.exec_() == QDialog.Accepted:
                self.confirm_pair(row, dialog.pair)
        except Exception:
            self.error(traceback.format_exc())

    def confirm_pair(self, row, pair):
        if self.pair_is_processed(row):
            raise ValueError("Recording type and pairing are locked after processing starts")
        if pair.get("recording_mode", "vm_lfp") != self.pairs[row].get("recording_mode", "vm_lfp"):
            raise ValueError("Remove the unprocessed row and add it under the correct recording type")
        for i, other in enumerate(self.pairs):
            if i == row:
                continue
            if other["wavesurfer"] == pair["wavesurfer"] or (other["raw_cell_id"], other.get("session_id")) == (pair["raw_cell_id"], pair["session_id"]):
                raise ValueError("This behavior recording / session already has a pairing")
            if other.get("video") and Path(other["video"]).resolve() == Path(pair["video"]).resolve():
                raise ValueError("This video is already paired to another recording")
        raw = pair["raw_cell_id"]
        region = pair["lfp_region"]
        if pair.get("recording_mode") == "lfp_only":
            if raw is not None or not region.strip():
                raise ValueError("LFP-only pairings require an LFP region and no raw cell ID")
            pair["ramp_status"] = dict(pre="not_applicable", post="not_applicable")
            self.pairs[row] = pair
            self.unsaved_changes = True
            self.update_status()
            return
        old_region = self.dataset["cells"][raw]["metadata"]["brain_regions"].get("lfp")
        if old_region and old_region != region:
            if any(self.pair_is_processed(i) for i, p in enumerate(self.pairs) if p["raw_cell_id"] == raw):
                raise ValueError("LFP region is locked after processing. All sessions of a raw cell must agree.")
            answer = QMessageBox.question(self, "Update this cell's LFP region",
                f"Change raw cell {raw} from {old_region} to {region} for all of its pairing rows?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.dataset["cells"][raw]["metadata"]["brain_regions"]["lfp"] = region
        for existing in self.pairs:
            if existing["raw_cell_id"] == raw:
                existing["lfp_region"] = region
        self.pairs[row] = pair
        self.unsaved_changes = True
        self.update_status()

    def remove_pair(self):
        if not self.idle_for_edit():
            return
        row = self.pair_table.currentRow()
        if row < 0:
            return
        if self.session_drafts:
            attention(self, "Pair rows are locked after processing starts; completed work will not be removed.")
            return
        self.pairs.pop(row)
        self.queue = StageQueue()
        self.unsaved_changes = True
        self.update_status()

    def validate_pairings(self):
        if not self.pairs or any(not pair.get("explicitly_confirmed") for pair in self.pairs):
            raise ValueError("Edit and explicitly confirm every session pairing before processing")
        for pair in self.pairs:
            mode = pair.get("recording_mode", "vm_lfp")
            if mode not in RECORDING_MODES:
                raise ValueError("Unknown pairing recording type")
            if mode == "vm_lfp":
                self.require_patched_cell(pair["raw_cell_id"])
                for period in ("pre", "post"):
                    absent = pair.get("ramp_status", {}).get(period) == "not_recorded"
                    if absent and pair.get(period):
                        raise ValueError(f"{period.upper()} is Not recorded but still has selected files")
                    if not absent and not pair.get(period):
                        raise ValueError(f"Select {period.upper()} ramps or explicitly confirm Not recorded")
            elif pair.get("raw_cell_id") is not None or pair.get("pre") or pair.get("post"):
                raise ValueError("LFP-only sessions have no cell ID or patch ramps")
            if not pair.get("lfp_region"):
                raise ValueError("Enter LFP region for every recording in Session pairing")

    def start_ramps(self):
        if not self.idle_for_edit():
            return
        try:
            self.validate_pairings()
            items = [(row, period) for row, pair in enumerate(self.pairs)
                     if pair.get("recording_mode", "vm_lfp") == "vm_lfp" for period in ("pre", "post")
                     if pair.get("ramp_status", {}).get(period) != "not_recorded"]
            if not items:
                self.tabs.setCurrentIndex(5)
                self.ramp_status.setText("No recorded ramps to review. Start alignment / QC.")
                return
            self.tabs.setCurrentIndex(4)
            self.configure_queue("ramps", items, {item: self.pairs[item[0]].get("ramp_status", {}).get(item[1], "pending") for item in items})
        except Exception:
            self.error(traceback.format_exc())

    def run_ramp(self, item):
        row, period = item
        self.tabs.setCurrentIndex(4)
        pair = deepcopy(self.pairs[row])
        draft = self.session_drafts.setdefault(row, {})
        result = draft.get("ramps", {}).get(period)
        if result is not None:
            self.review_ramp(item, result)
        else:
            mouse = self.mouse.text()
            self.work(lambda log, cancel: prepare_ramps(pair[period], mouse, pair["raw_cell_id"], pair["ramp_window_s"], log, cancel),
                      partial(self.review_ramp, item))

    def review_ramp(self, item, result):
        row, period = item
        draft = self.session_drafts[row]
        draft.setdefault("ramps", {})[period] = result
        dialog = IntrinsicQC(result["sweeps"], "ramp", self, decisions=draft.get("ramp_decisions", {}).get(period))
        pair = self.pairs[row]
        dialog.setWindowTitle(f"Cell {pair['raw_cell_id']} / {pair['session_id']} / {period.upper()} ramps")
        accepted = self.run_review(dialog)
        draft.setdefault("ramp_decisions", {})[period] = dialog.decisions()
        if not accepted:
            self.finish_item("paused", advance=False)
            return
        draft["ramps"][period] = dialog.calculation
        self.finish_item("accepted")

    def start_alignment(self):
        if not self.idle_for_edit():
            return
        try:
            self.validate_pairings()
            if any(pair.get("ramp_status", {}).get(period) not in {"accepted", "not_recorded"} for pair in self.pairs
                   if pair.get("recording_mode", "vm_lfp") == "vm_lfp" for period in ("pre", "post")):
                raise ValueError("Accept QC for each recorded ramp, or confirm Not recorded in session pairing")
            if not self.output.text().strip():
                self.choose_output()
            if not self.output.text().strip():
                attention(self, "Choose the durable output root in Save / reopen", self.output)
                self.tabs.setCurrentIndex(6)
                return
            AlignmentParameters(**{key: float(edit.text()) for key, edit in self.alignment_fields.items()})
            self.configure_queue("alignment", list(range(len(self.pairs))),
                                 {row: pair.get("alignment_status", "pending") for row, pair in enumerate(self.pairs)})
        except Exception:
            self.error(traceback.format_exc())

    def run_alignment(self, row):
        self.tabs.setCurrentIndex(5)
        self.bridge.close_qc_windows()
        draft = self.session_drafts.setdefault(row, {})
        self.pending = draft
        draft["row"] = row
        draft["pair"] = deepcopy(self.pairs[row])
        if draft["pair"].get("recording_mode", "vm_lfp") == "vm_lfp":
            for period in ("pre", "post"):
                if draft["pair"].get("ramp_status", {}).get(period) == "not_recorded":
                    draft.setdefault("ramps", {})[period] = missing_ramp()
        parameters = AlignmentParameters(**{key: float(edit.text()) for key, edit in self.alignment_fields.items()})
        if draft.get("parameters") != parameters:
            remember_exclusions(draft)
            draft.pop("aligned_session", None)
        draft["parameters"] = parameters
        if "aligned_session" in draft:
            self.review_alignment(draft["aligned_session"])
        elif "wavesurfer" in draft:
            self.start_tracking(draft)
        else:
            pair = draft["pair"]
            def prepare(log, cancel):
                log(f"Reading paired behavior recording: {pair['wavesurfer']}")
                if pair.get("recording_mode") == "lfp_only":
                    recording = read_recording(pair["wavesurfer"], "behavior", recording_mode="lfp_only")
                else:
                    recording = read_recording(pair["wavesurfer"], "behavior")
                check_cancel(cancel)
                if len(recording["sweeps"]) != 1:
                    raise ValueError("Pair a single-sweep behavior WS file; do not silently select from multiple sweeps")
                return recording
            self.work(prepare, partial(self.behavior_ready, row))

    def behavior_ready(self, row, recording):
        draft = self.session_drafts[row]
        draft.update(wavesurfer=next(iter(recording["sweeps"].values())), ws_run_clock=recording["clock_at_run_start"])
        self.start_tracking(draft)

    def start_tracking(self, pending):
        self.bridge.pair = pending["pair"]
        self.bridge.source.setText(str(Path(pending["pair"]["video"]).parent))
        self.bridge.output.setText(self.output.text())
        if "tracking_input" in pending:
            self.align_tracking(pending["tracking_input"])
        else:
            self.bridge.start()

    def align_tracking(self, prepared):
        if self.stop_requested or self.pending is None:
            self.bridge.set_busy(False)
            return
        try:
            video, tracking, tracking_metadata = prepared
            pending = self.pending
            pair = pending["pair"]
            pending["tracking_input"] = prepared
            pending["tracking_context"] = {name: getattr(self.bridge, name) for name in
                ("session", "current_tracking_path", "current_tracking_metadata", "output_dir", "active_cache_root",
                 "inference_config", "can_refine") if hasattr(self.bridge, name)}
            remember_exclusions(pending)
            pending.pop("aligned_session", None)
            self.bridge.set_busy(False)
            def work(log, cancel):
                log("Fitting DO3 session clock and camera hardware spacing to WaveSurfer...")
                check_cancel(cancel)
                do3 = pd.read_csv(video.video.parent / "DO3Pulses.csv")
                metadata = dict(pair["recording_info"], source_pairing=pair, ws_clock_at_run_start=pending["ws_run_clock"])
                metadata.update(recording_mode=pair.get("recording_mode", "vm_lfp"),
                                lfp_region=pair["lfp_region"], source_recording_id=Path(pair["wavesurfer"]).stem)
                if metadata["recording_mode"] == "lfp_only":
                    metadata["intrinsic_status"] = "not_applicable_no_patch"
                session = build_aligned_session(video, tracking, pending["wavesurfer"], do3, metadata,
                                                pending["parameters"], tracking_metadata)
                return restore_exclusions(session, pending)
            # VideoWindow emits its result before releasing its worker.
            def after_tracking():
                if self.stop_requested or pending is not self.pending:
                    return
                if any(job.isRunning() for job in self.bridge.jobs):
                    QTimer.singleShot(50, after_tracking)
                    return
                try:
                    self.work(work, self.review_alignment)
                except Exception:
                    self.error(traceback.format_exc())
            QTimer.singleShot(0, after_tracking)
        except Exception:
            self.error(traceback.format_exc())

    def review_alignment(self, session):
        pair = self.pending["pair"]
        reference_id = pair.get("baseline_reference_session_id")
        if reference_id:
            cell_id = pair["raw_cell_id"]
            cell = self.dataset["cells"][cell_id]
            provisional = dict(metadata=dict(self.dataset["metadata"]),
                cells={cell_id: dict(cell, sessions=dict(cell["sessions"], **{pair["session_id"]: session}))})
            link_followup(provisional, cell_id, reference_id, pair["session_id"], pair.get("baseline_offset_s"))
        self.pending["aligned_session"] = session
        for name, value in self.pending.get("tracking_context", {}).items():
            setattr(self.bridge, name, value)
        self.bridge.pair = self.pending["pair"]
        self.bridge.aligned_session = session
        self.bridge.result = qc_video_result(session)
        self.bridge.set_busy(False)
        self.bridge.open_aligned_qc(session, allow_accept=True)
        self.update_status()

    def alignment_closed(self, session):
        if (self.queue.stage == "alignment" and self.queue.running and self.pending is not None
                and self.queue.current == self.pending["row"]
                and session is self.pending.get("aligned_session")
                and session["alignment"]["QC_status"] != "accepted" and not self.bridge.busy
                and not self.bridge.refinement_transition):
            self.finish_item("paused", advance=False)

    def accept_session(self, session):
        if self.active_workers() or self.pending is None:
            return
        if self.queue.stage != "alignment" or self.queue.current != self.pending["row"]:
            return
        if session is not self.pending.get("aligned_session"):
            return
        try:
            pending = self.pending
            pair = pending["pair"]
            if pair.get("recording_mode") == "lfp_only":
                add_lfp_session(self.dataset, pair["session_id"], session)
            else:
                add_session(self.dataset, pair["raw_cell_id"], pair["session_id"], session,
                            pending["ramps"]["pre"], pending["ramps"]["post"])
                if pair.get("baseline_reference_session_id"):
                    self.dataset["metadata"]["schema_version"] = "infusion_intermediate_v4"
            self.unsaved_changes = True
            self.bridge.close_qc_windows()
            self.bridge.can_refine = False
            self.bridge.pair = None
            self.pending = None
            self.finish_item("accepted")
            self.save_status.setText("Accepted sessions are in memory. Save / reopen publishes patched and LFP-only sessions together.")
        except Exception:
            self.error(traceback.format_exc())

    def save(self):
        if not self.idle_for_edit():
            return
        try:
            if self.dataset is None:
                raise ValueError("No dataset to save")
            if not self.output.text():
                self.choose_output()
            if self.output.text():
                output = self.output.text()
                self.dataset["metadata"]["session_reviews"] = deepcopy(self.pairs)
                self.work(lambda log, cancel: save_dataset(self.dataset, output, cancel), self.saved)
        except Exception:
            self.error(traceback.format_exc())

    def saved(self, path):
        self.unsaved_changes = any(p.get("alignment_status") != "accepted" for p in self.pairs)
        self.unsaved_changes |= any(r["characterization_status"] not in {"accepted", "rejected"}
                                    or (r["characterization_status"] == "accepted" and r["optopatch_status"] not in {"accepted", "skipped"})
                                    for r in self.roster.values())
        self.save_status.setText(f"Saved accepted data: {path}\nIntrinsic summary: {path.parent / 'intrinsic_summary.csv'}"
                                + f"\nAll sessions: {path.parent / 'session_summary.csv'}"
                                + ("\nUnfinished numerical drafts remain in memory only; they cannot be resumed from this HDF5." if self.unsaved_changes else ""))
        self.log_view.appendPlainText(f"Saved {path}")
        cache_root = Path(self.bridge.cache_root.text()).resolve()
        if any((session["video"]["cam0"]["source_paths"].get("cache_dir") or "").lower().startswith(str(cache_root).lower())
               for _, _, session in iter_sessions(self.dataset)):
            self.work(lambda log, cancel: cleanup_verified_infusion_caches(path, cache_root, log),
                      lambda results: self.log_view.appendPlainText(
                          f"Infusion cache cleanup: {sum(r['status'] == 'cleaned' for r in results)} cleaned, "
                          f"{sum(r['status'] == 'retained' for r in results)} retained"))

    def reopen(self):
        if not self.idle_for_edit():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Reopen saved infusion intermediate dataset", "", "Infusion HDF5 (*.h5)")
        if path:
            # Reopening for inspection does not overwrite the in-progress dataset.
            self.work(lambda log, cancel: load_dataset(path), lambda dataset: self.inspect_saved(dataset, path))

    def link_saved_followup(self):
        if not self.idle_for_edit():
            return
        reference_path, _ = QFileDialog.getOpenFileName(
            self, "Select saved intermediate containing the measured infusion", "", "Infusion HDF5 (*.h5)")
        if not reference_path:
            return
        followup_path, _ = QFileDialog.getOpenFileName(
            self, "Select saved no-pulse follow-up HDF5; Cancel if in the same file", "", "Infusion HDF5 (*.h5)")
        def load(log, cancel):
            reference = load_dataset(reference_path)
            later = load_dataset(followup_path) if followup_path else reference
            return reference, later
        def choose(loaded):
            dataset, later_dataset = loaded
            options = {}
            for cell_id, cell in dataset["cells"].items():
                for session_id, session in cell["sessions"].items():
                    if len(session["infusions"]["measured_WS"]["onset_s"]):
                        options[f"Cell {cell_id} / {session_id}"] = cell_id, session_id
            if not options:
                raise ValueError("The selected reference HDF5 has no accepted measured infusion")
            label, ok = QInputDialog.getItem(self, "Reference infusion", "Choose cell and infusion sweep", list(options), 0, False)
            if not ok:
                return
            cell_id, reference_id = options[label]
            candidates = {session_id: session for session_id, session in later_dataset["cells"][cell_id]["sessions"].items()
                          if not len(session["infusions"]["measured_WS"]["onset_s"])}
            if not candidates:
                raise ValueError(f"No accepted no-pulse follow-up under raw cell {cell_id}")
            followup_id, ok = QInputDialog.getItem(self, "Follow-up sweep", "Choose no-pulse sweep", list(candidates), 0, False)
            if not ok:
                return
            entered, ok = QInputDialog.getText(self, "Follow-up timing",
                "Seconds from the reference infusion to follow-up sweep start. Leave blank to use WaveSurfer clocks:")
            if not ok:
                return
            offset = float(entered) if entered.strip() else None
            if later_dataset is not dataset:
                import_followup(dataset, later_dataset, cell_id, followup_id)
            link_followup(dataset, cell_id, reference_id, followup_id, offset)
            output_root = (Path(self.output.text()).resolve() if self.output.text().strip()
                           else Path(reference_path).resolve().parents[3])
            def saved_revision(path):
                self.save_status.setText(f"Linked cell {cell_id}: {reference_id} / {followup_id}\nSaved new revision: {path}")
                self.work(lambda log, cancel: cleanup_verified_infusion_caches(path, self.bridge.cache_root.text(), log),
                          lambda results: self.log_view.appendPlainText(
                              f"Infusion cache cleanup: {sum(r['status'] == 'cleaned' for r in results)} cleaned, "
                              f"{sum(r['status'] == 'retained' for r in results)} retained"))
            self.work(lambda log, cancel: save_dataset(dataset, output_root, cancel), saved_revision)
        self.work(load, choose)

    def inspect_saved(self, dataset, source_path=None):
        sessions = {(f"Cell {cell_id}" if cell_id is not None else "LFP only — no patch") + f" / {session_id}":
                    (cell_id, session_id, session) for cell_id, session_id, session in iter_sessions(dataset)}
        label, ok = QInputDialog.getItem(self, "Saved session", "Select QC", list(sessions), 0, False)
        if not ok:
            return
        cell_id, session_id, session = sessions[label]
        paths = session["video"]["cam0"]["source_paths"]
        video = paths.get("source_video") or paths.get("local_video")
        if not Path(video).is_file():
            video, _ = QFileDialog.getOpenFileName(self, "Locate the same cam0 video for playback (no retracking)", "", "Video (*.avi)")
            if not video:
                return
            # A relocated playback file is explicit user input, not an identity-matching change.
        expected = session["video"]["cam0"]["source_identity"]
        actual = video_identity(video)
        if actual["size"] != expected["size"] or actual["edge_sha256"] != expected["edge_sha256"]:
            raise ValueError("Selected playback video does not match saved source size/content fingerprint")
        cap = cv2.VideoCapture(video)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if count != len(session["video"]["cam0"]["frames"]):
            raise ValueError("Playback video header frame count differs from saved QC")
        # This viewer owns the reopened whole mouse and a separate save worker.
        # Never replace dataset/pending/bridge state belonging to the active queue.
        from .infusion_saved_qc import SavedInfusionQC
        qc = SavedInfusionQC(dataset, cell_id, session_id, source_path, video, self)
        self.saved_qc_windows.append(qc)
        qc.setAttribute(Qt.WA_DeleteOnClose)
        qc.show()
        qc.raise_()
        return qc

    def closeEvent(self, event):
        if self.active_workers() or self.queue.running or self.active_review is not None:
            event.ignore()
            QMessageBox.information(self, "Work in progress", "Use Stop queue and wait for the current worker/review to stop before closing.")
            return
        if self.bridge.process is not None and self.bridge.process.state() != QProcess.NotRunning:
            event.ignore()
            return
        if self.unsaved_changes:
            answer = QMessageBox.question(self, "Unsaved intermediate dataset",
                "Discard the unsaved cell/session changes and close? Use Save / reopen to save them first.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        for qc in self.saved_qc_windows:
            if not sip.isdeleted(qc) and not qc.close():
                event.ignore()
                return
        self.bridge.close_qc_windows()
        super().closeEvent(event)

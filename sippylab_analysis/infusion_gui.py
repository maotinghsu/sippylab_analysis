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
from PyQt5.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QPlainTextEdit, QTabWidget, QComboBox, QCheckBox,
    QDoubleSpinBox, QSpinBox, QGroupBox, QScrollArea, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QDialogButtonBox, QSplitter, QHeaderView, QInputDialog)

from .video_gui import VideoWindow, VideoQC, Task
from .video_session import validate_tracking, video_identity, RISE, FALL
from .video_storage import (parse_recording_info, RecordingInfo, safe_component,
                            stage_recording, reserve_session_folder, cache_lock,
                            publish_tracking, check_cancel, find_cam0_videos, video_file_filter)
from .video_session import load_session
from .infusion_intrinsic import (read_recording, read_behavior_recording, recording_ids, membrane_resistance,
                                 ramp_rheobase, characterization, step_level, MSN_TYPES, MSN_LEVELS_PA)
from .infusion_alignment import (AlignmentParameters, build_aligned_session,
                                 recompute_aligned_session_pupil, qc_video_result)
from .infusion_dataset import (new_dataset, prepare_ramps, flatten_sweeps,
                               add_session, save_dataset, load_dataset,
                               prepare_characterization, cell_from_characterization, read_cell_recordings,
                               add_lfp_session, add_fp_session, iter_sessions, missing_ramp)
from .infusion_linked import link_followup, import_followup
from .infusion_cache import cleanup_verified_infusion_caches
from .infusion_signals import (ephys_fields, available_signals, RECORDING_MODES,
                               has_video, has_piezo, fp_channels,
                               mode_from_channels, mode_has_lfp, mode_has_vm, mode_has_fp)
from .infusion_fp import FPDemodParameters, canonical_fp_region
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
    """Inspect traces, inclusion decisions, windows, F-I curve, and AP slope thresholds."""
    def __init__(self, sweeps, mode, parent=None, cell_type="MSN", selected_current=-200,
                 decisions=None, dvdt_threshold=20., sag_peak_window_s=(0., .1),
                 sag_steady_window_s=(.4, .5), resistance_parameters=None, ap_trough_window_ms=15.,
                 membrane_parameters=None):
        super().__init__(parent)
        self.sweeps, self.mode = sweeps, mode
        self.cell_type, self.selected_current = cell_type, selected_current
        self.default_dvdt = float(dvdt_threshold)
        self.default_trough_window_ms = float(ap_trough_window_ms)
        self.keys = list(sweeps)
        self.recording_ids = list(dict.fromkeys(key.split("__", 1)[0] if "__" in key else "recording"
                                                for key in self.keys)) or ["recording"]
        self._updating_table = False
        self._explicit_custom_selection = any(isinstance(d, dict) and d.get("user_selected")
                                              for d in (decisions or {}).values())
        self.characterization_result = None
        self.fi_plot = None
        self.fi_plots = {}
        self.recording_checks = {}
        self.setWindowTitle(f"{mode.capitalize()} QC — raw sweeps and inclusion decisions")
        self.resize(1420, 960)
        root = QVBoxLayout(self)
        legend = QLabel("Optopatch: white Vm, cyan recorded optical TTL. Include/reject sweeps below; the next review shows per-file typing."
                        if mode == "optopatch" else
                        "Blue shading: 500 ms baseline | Orange: injection | Red dashed line/dot: first AP threshold. "
                        "Ramp current is sampled at that threshold without subtracting holding current.")
        legend.setWordWrap(True)
        if mode == "resistance":
            legend.setText("Blue: baseline | Orange: injection | Green: total resistance window | "
                           "Magenta circle/line: series resistance sample | Orange curve/shading: τ fit | Purple: sag trough window | Teal: sag steady-state window | "
                           "Red circle: detected AP peak | Yellow triangle: AP slope threshold (dV/dt) during injection.\n"
                           "Checked negative-step sweeps are used to calculate the average resistance. "
                           "ALL characterization recordings and raw sweep traces (checked and unchecked) are saved in the intermediate HDF5 file.")
        root.addWidget(legend)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.ap_summary = QLabel()
        self.ap_summary.setWordWrap(True)
        if mode == "resistance":
            root.addWidget(self.ap_summary)
            controls = QHBoxLayout()
            controls.addWidget(QLabel("Global AP slope threshold (dV/dt, mV/ms):"))
            self.global_dvdt = QDoubleSpinBox()
            self.global_dvdt.setRange(.1, 1000.)
            self.global_dvdt.setDecimals(2)
            self.global_dvdt.setValue(self.default_dvdt)
            controls.addWidget(self.global_dvdt)
            self.apply_dvdt_button = QPushButton("Apply dV/dt to all sweeps")
            self.apply_dvdt_button.clicked.connect(self.apply_global_dvdt)
            controls.addWidget(self.apply_dvdt_button)
            controls.addWidget(QLabel("AP trough window after peak (ms):"))
            self.trough_window = QDoubleSpinBox()
            self.trough_window.setRange(.1, 200.)
            self.trough_window.setDecimals(2)
            self.trough_window.setSingleStep(1.)
            self.trough_window.setValue(self.default_trough_window_ms)
            self.trough_window.setToolTip("AP trough = minimum Vm within this many ms after each AP peak, "
                                          "never crossing the next AP, injection end, or a data gap.")
            self.trough_window.valueChanged.connect(self.recalculate)
            controls.addWidget(self.trough_window)
            self.select_default_sweeps_button = QPushButton("Check default resistance sweeps")
            self.select_default_sweeps_button.clicked.connect(self.select_default_resistance_sweeps)
            controls.addWidget(self.select_default_sweeps_button)
            self.select_negative_sweeps_button = QPushButton("Check all negative sweeps")
            self.select_negative_sweeps_button.clicked.connect(self.select_all_negative_sweeps)
            controls.addWidget(self.select_negative_sweeps_button)
            self.clear_sweeps_button = QPushButton("Uncheck all sweeps")
            self.clear_sweeps_button.clicked.connect(lambda: self.set_all_sweeps_checked(False))
            controls.addWidget(self.clear_sweeps_button)
            controls.addStretch(1)
            root.addLayout(controls)

            from .infusion_resistance import parameters_value
            res_defaults = parameters_value(resistance_parameters)
            timing_bar = QHBoxLayout()
            timing_bar.addWidget(QLabel("Resistance timing (s from onset) — Baseline:"))
            self.res_baseline_s = QDoubleSpinBox()
            self.res_baseline_s.setRange(.01, 2.)
            self.res_baseline_s.setDecimals(3)
            self.res_baseline_s.setSingleStep(.05)
            self.res_baseline_s.setValue(float(res_defaults.baseline_s))
            timing_bar.addWidget(self.res_baseline_s)
            timing_bar.addWidget(QLabel("Series delay:"))
            self.res_series_delay_s = QDoubleSpinBox()
            self.res_series_delay_s.setRange(.0001, .1)
            self.res_series_delay_s.setDecimals(4)
            self.res_series_delay_s.setSingleStep(.0005)
            self.res_series_delay_s.setValue(float(res_defaults.series_delay_s))
            timing_bar.addWidget(self.res_series_delay_s)
            timing_bar.addWidget(QLabel("Total R window:"))
            self.res_total_start_s = QDoubleSpinBox()
            self.res_total_start_s.setRange(.005, 2.)
            self.res_total_start_s.setDecimals(3)
            self.res_total_start_s.setSingleStep(.025)
            self.res_total_start_s.setValue(float(res_defaults.total_start_s))
            timing_bar.addWidget(self.res_total_start_s)
            timing_bar.addWidget(QLabel("to"))
            self.res_total_end_s = QDoubleSpinBox()
            self.res_total_end_s.setRange(.01, 2.)
            self.res_total_end_s.setDecimals(3)
            self.res_total_end_s.setSingleStep(.025)
            self.res_total_end_s.setValue(float(res_defaults.total_end_s))
            timing_bar.addWidget(self.res_total_end_s)
            timing_bar.addWidget(QLabel("| Sag trough window (s):"))
            self.sag_peak_start = QDoubleSpinBox()
            self.sag_peak_end = QDoubleSpinBox()
            self.sag_steady_start = QDoubleSpinBox()
            self.sag_steady_end = QDoubleSpinBox()
            for spin, val in ((self.sag_peak_start, sag_peak_window_s[0]),
                              (self.sag_peak_end, sag_peak_window_s[1]),
                              (self.sag_steady_start, sag_steady_window_s[0]),
                              (self.sag_steady_end, sag_steady_window_s[1])):
                spin.setRange(0., 2.)
                spin.setDecimals(3)
                spin.setSingleStep(.01)
                spin.setValue(float(val))
            timing_bar.addWidget(self.sag_peak_start)
            timing_bar.addWidget(QLabel("to"))
            timing_bar.addWidget(self.sag_peak_end)
            timing_bar.addWidget(QLabel("Sag steady (s):"))
            timing_bar.addWidget(self.sag_steady_start)
            timing_bar.addWidget(QLabel("to"))
            timing_bar.addWidget(self.sag_steady_end)
            from .infusion_membrane import parameters_value as membrane_parameters_value
            mem_defaults = membrane_parameters_value(membrane_parameters)
            timing_bar.addWidget(QLabel("| Membrane τ fit — Delay:"))
            self.mem_fit_delay_s = QDoubleSpinBox()
            self.mem_fit_delay_s.setRange(.0001, .1)
            self.mem_fit_delay_s.setDecimals(4)
            self.mem_fit_delay_s.setSingleStep(.0005)
            self.mem_fit_delay_s.setValue(float(mem_defaults.fit_delay_s))
            timing_bar.addWidget(self.mem_fit_delay_s)
            timing_bar.addWidget(QLabel("Max win:"))
            self.mem_fit_max_s = QDoubleSpinBox()
            self.mem_fit_max_s.setRange(.005, .5)
            self.mem_fit_max_s.setDecimals(3)
            self.mem_fit_max_s.setSingleStep(.01)
            self.mem_fit_max_s.setValue(float(mem_defaults.fit_max_s))
            timing_bar.addWidget(self.mem_fit_max_s)
            timing_bar.addWidget(QLabel("Min R²:"))
            self.mem_min_r2 = QDoubleSpinBox()
            self.mem_min_r2.setRange(0., .999)
            self.mem_min_r2.setDecimals(3)
            self.mem_min_r2.setSingleStep(.05)
            self.mem_min_r2.setValue(float(mem_defaults.min_r_squared))
            timing_bar.addWidget(self.mem_min_r2)
            timing_bar.addStretch(1)
            root.addLayout(timing_bar)
            for spin in (self.res_baseline_s, self.res_series_delay_s, self.res_total_start_s,
                         self.res_total_end_s, self.sag_peak_start, self.sag_peak_end,
                         self.sag_steady_start, self.sag_steady_end,
                         self.mem_fit_delay_s, self.mem_fit_max_s, self.mem_min_r2):
                spin.valueChanged.connect(self.recalculate)

            rec_ids = list(dict.fromkeys(key.split("__", 1)[0] for key in self.keys if "__" in key))
            if len(rec_ids) > 1:
                rec_bar = QHBoxLayout()
                rec_bar.addWidget(QLabel("Include recordings in resistance average:"))
                for rec_id in rec_ids:
                    box = QCheckBox(rec_id)
                    box.setChecked(True)
                    box.toggled.connect(partial(self.set_recording_checked, rec_id))
                    self.recording_checks[rec_id] = box
                    rec_bar.addWidget(box)
                rec_bar.addStretch(1)
                root.addLayout(rec_bar)
        self.table = QTableWidget(len(self.keys), 6)
        self.table.setHorizontalHeaderLabels(["Include", "Sweep", "dV/dt mV/ms", "Current / result", "Status", "QC reason"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((65, 285, 125, 235, 250)):
            self.table.setColumnWidth(column, width)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self._updating_table = True
        for row, key in enumerate(self.keys):
            decision = (decisions or {}).get(key, sweeps[key].get("QC_decision", {}))
            if "accepted" in decision:
                default_checked = bool(decision["accepted"])
            elif mode == "resistance":
                try:
                    lvl, _ = step_level(sweeps[key])
                    default_checked = lvl < 0
                except ValueError:
                    default_checked = True
            else:
                default_checked = True
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Checked if default_checked else Qt.Unchecked)
            self.table.setItem(row, 0, check)
            name = QTableWidgetItem(key)
            name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, 1, name)
            threshold = QDoubleSpinBox()
            threshold.setRange(.1, 1000)
            threshold.setDecimals(2)
            threshold.setValue(float(decision.get("dvdt_threshold_mV_ms",
                               sweeps[key].get("dvdt_threshold_mV_ms", self.default_dvdt))))
            threshold.setEnabled(mode in {"ramp", "resistance"})
            threshold.valueChanged.connect(self.recalculate)
            self.table.setCellWidget(row, 2, threshold)
            self.table.setItem(row, 5, QTableWidgetItem(decision.get("reason", "")))
        self._updating_table = False
        self.table.itemChanged.connect(self._on_table_item_changed)
        root.addWidget(self.table, 2)
        self.vm, self.current = pg.PlotWidget(), pg.PlotWidget()
        current_label = "Optical TTL (V)" if mode == "optopatch" else "Current (pA)"
        if mode == "resistance":
            plots_row = QHBoxLayout()
            trace_col = QVBoxLayout()
            for plot, label in ((self.vm, "Vm (mV)"), (self.current, current_label)):
                plot.setLabel("left", label)
                plot.setLabel("bottom", "Sweep time", units="s")
                plot.setDownsampling(auto=True, mode="peak")
                plot.setClipToView(True)
                trace_col.addWidget(plot, 1)
            plots_row.addLayout(trace_col, 2)
            fi_col = QVBoxLayout()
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
            root.addLayout(plots_row, 2)
        else:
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

    def sag_windows(self):
        if not hasattr(self, "sag_peak_start"):
            return (0., .1), (.4, .5)
        p0, p1 = float(self.sag_peak_start.value()), float(self.sag_peak_end.value())
        s0, s1 = float(self.sag_steady_start.value()), float(self.sag_steady_end.value())
        if p1 <= p0:
            p1 = p0 + .01
        if s1 <= s0:
            s1 = s0 + .01
        return (p0, p1), (s0, s1)

    def trough_window_ms(self):
        if hasattr(self, "trough_window"):
            return float(self.trough_window.value())
        return self.default_trough_window_ms

    def membrane_parameters(self):
        from .infusion_membrane import MembraneParameters
        if not hasattr(self, "mem_fit_delay_s"):
            return MembraneParameters()
        return MembraneParameters(
            fit_delay_s=float(self.mem_fit_delay_s.value()),
            fit_max_s=float(self.mem_fit_max_s.value()),
            min_r_squared=float(self.mem_min_r2.value()),
        ).validate()

    def resistance_parameters(self):
        from .infusion_resistance import ResistanceParameters
        if not hasattr(self, "res_baseline_s"):
            return ResistanceParameters()
        base = max(.01, float(self.res_baseline_s.value()))
        series = max(.0001, float(self.res_series_delay_s.value()))
        t_start = max(series + .001, float(self.res_total_start_s.value()))
        t_end = max(t_start + .005, float(self.res_total_end_s.value()))
        return ResistanceParameters(baseline_s=base, series_delay_s=series,
                                    total_start_s=t_start, total_end_s=t_end).validate()

    def _on_table_item_changed(self, item):
        if self._updating_table or item is None or item.column() not in {0, 5}:
            return
        self.recalculate()

    def apply_global_dvdt(self):
        value = float(self.global_dvdt.value())
        self.default_dvdt = value
        self._updating_table = True
        for row in range(len(self.keys)):
            spin = self.table.cellWidget(row, 2)
            if spin is not None:
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        self._updating_table = False
        self.recalculate()

    def set_all_sweeps_checked(self, checked):
        self._updating_table = True
        state = Qt.Checked if checked else Qt.Unchecked
        for row in range(len(self.keys)):
            self.table.item(row, 0).setCheckState(state)
        for box in self.recording_checks.values():
            box.blockSignals(True)
            box.setChecked(bool(checked))
            box.blockSignals(False)
        self._updating_table = False
        self.recalculate()

    def select_all_negative_sweeps(self):
        self._explicit_custom_selection = True
        self._updating_table = True
        for row, key in enumerate(self.keys):
            try:
                lvl, _ = step_level(self.sweeps[key])
                checked = lvl < 0
            except ValueError:
                checked = False
            self.table.item(row, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self._updating_table = False
        self.recalculate()

    def select_default_resistance_sweeps(self):
        self._explicit_custom_selection = False
        msn = self.cell_type.strip().lower() in MSN_TYPES
        self._updating_table = True
        non_msn_selected_found = False
        for row, key in enumerate(self.keys):
            try:
                lvl, _ = step_level(self.sweeps[key])
                if msn:
                    checked = bool(lvl in MSN_LEVELS_PA)
                else:
                    checked = bool(lvl == self.selected_current and not non_msn_selected_found)
                    if checked:
                        non_msn_selected_found = True
            except ValueError:
                checked = False
            self.table.item(row, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self._updating_table = False
        self.recalculate()

    def set_recording_checked(self, rec_id, checked):
        prefix = f"{rec_id}__"
        self._updating_table = True
        for row, key in enumerate(self.keys):
            if key.startswith(prefix):
                if checked:
                    try:
                        lvl, _ = step_level(self.sweeps[key])
                        should_check = lvl < 0
                    except ValueError:
                        should_check = True
                else:
                    should_check = False
                self.table.item(row, 0).setCheckState(Qt.Checked if should_check else Qt.Unchecked)
        self._updating_table = False
        self.recalculate()

    def decisions(self):
        custom = self._explicit_custom_selection
        if self.mode == "resistance" and not custom:
            msn = self.cell_type.strip().lower() in MSN_TYPES
            checked_neg = []
            for row, key in enumerate(self.keys):
                if self.table.item(row, 0).checkState() == Qt.Checked:
                    try:
                        lvl, _ = step_level(self.sweeps[key])
                        if lvl < 0:
                            checked_neg.append(lvl)
                    except ValueError:
                        pass
            if msn and any(lvl not in MSN_LEVELS_PA for lvl in checked_neg):
                custom = True
            elif not msn and (len(checked_neg) > 1 or any(lvl != self.selected_current for lvl in checked_neg)):
                custom = True
        out = {}
        for row, key in enumerate(self.keys):
            entry = dict(accepted=self.table.item(row, 0).checkState() == Qt.Checked,
                         reason=self.table.item(row, 5).text(),
                         dvdt_threshold_mV_ms=self.table.cellWidget(row, 2).value())
            if custom:
                entry["user_selected"] = True
            out[key] = entry
        return out

    def recalculate(self, *_):
        if self._updating_table:
            return
        decisions = self.decisions()
        if self.mode == "resistance":
            global_dvdt = float(self.global_dvdt.value()) if hasattr(self, "global_dvdt") else self.default_dvdt
            peak_win, steady_win = self.sag_windows()
            res_params = self.resistance_parameters()
            self.characterization_result = characterization(
                self.sweeps, self.cell_type, self.selected_current,
                dvdt_threshold_mV_ms=global_dvdt, decisions=decisions,
                sag_peak_window_s=peak_win, sag_steady_window_s=steady_win,
                ap_trough_window_ms=self.trough_window_ms())
            self.calculation = membrane_resistance(self.sweeps, self.cell_type, decisions, self.selected_current)
            from .infusion_resistance import analyze_resistance
            # This flattened QC view is temporary; accepted cells retain real recording IDs.
            self.resistance_analysis = analyze_resistance(
                {"QC": dict(sweeps=self.sweeps)}, self.cell_type,
                {"QC__"+key: value for key, value in decisions.items()},
                self.selected_current, parameters=res_params)
            c = self.calculation
            self.results = c["per_sweep_results"]
            level_text = "; ".join(f"{level:g} pA: {value:.2f} MOhm" for level, value in
                                   zip(c["current_levels_pA"], c["resistance_by_level_MOhm"]))
            timed = self.resistance_analysis["summary"]
            from .infusion_membrane import analyze_membrane
            mem_params = self.membrane_parameters()
            self.membrane_analysis = analyze_membrane(
                {"QC": dict(sweeps=self.sweeps)}, self.cell_type,
                self.resistance_analysis, parameters=mem_params)
            mem_s = self.membrane_analysis["summary"]
            tau_s_txt = f" | τm: {mem_s['tau_ms']:.2f} ms | Cm: {mem_s['capacitance_pF']:.1f} pF ({mem_s['accepted_sweep_count']} sweeps)" if np.isfinite(mem_s.get("tau_ms", np.nan)) else ""
            self.summary.setText(
                f"Series ({res_params.series_delay_s*1000:.2f} ms): {timed['series_MOhm']:.3f} MOhm | "
                f"Total ({res_params.total_start_s*1000:.0f}–{res_params.total_end_s*1000:.0f} ms): {timed['total_MOhm']:.3f} MOhm | "
                f"Membrane (total − series): {timed['membrane_MOhm']:.3f} MOhm{tau_s_txt}\n"
                f"Legacy full-step estimate: {c['mean_MOhm']:.3f} MOhm | "
                f"Included resistance sweeps: {timed['accepted_sweep_count']} ({timed['valid_level_count']}/{timed['expected_level_count']} levels)\n"
                f"{level_text}")
            per_rec = self.characterization_result.get("per_recording", {})
            ap_lines = []
            for rec_id, rec_data in per_rec.items():
                ap = rec_data.get("rheobase_AP_properties", {})
                rec_fi = rec_data.get("F_I_curve", {})
                rest_val = rec_data.get("resting_Vm", {}).get("value_mV", np.nan)
                sag_val = rec_data.get("sag", {}).get("value_mV", np.nan)
                sag_amp = rec_data.get("sag", {}).get("sag_amplitude_mV", np.nan)
                rec_spikes = sum(r.get("spike_count", 0) for r in rec_fi.values())
                prefix = f"[{rec_id}] " if len(per_rec) > 1 else ""
                if ap:
                    ap_lines.append(
                        f"{prefix}Resting Vm: {rest_val:.2f} mV | "
                        f"Sag ({peak_win[0]:.3f}–{peak_win[1]:.3f} s vs {steady_win[0]:.3f}–{steady_win[1]:.3f} s): {sag_val:.2f} mV (|Sag|: {sag_amp:.2f} mV) | "
                        f"Step rheobase: {ap['current_pA']:g} pA (confirmed at {ap['confirmation_current_pA']:g} pA) | "
                        f"Detected spikes: {rec_spikes} (rheobase APs: {ap['detected_ap_count']} in {ap['sweep_count']} sweeps)\n"
                        f"{prefix}Rheobase APs — Threshold: {ap.get('threshold_vm_mV_mean', np.nan):.3g} mV (n={ap.get('threshold_vm_mV_valid_count', 0)}) | "
                        f"Trough (≤{self.trough_window_ms():g} ms after peak): {ap.get('trough_vm_mV_mean', np.nan):.3g} mV (n={ap.get('trough_vm_mV_valid_count', 0)}) | "
                        f"Amplitude: {ap['amplitude_mV_mean']:.3g} mV (n={ap['amplitude_mV_valid_count']}) | "
                        f"1/2 width: {ap['halfwidth_ms_mean']:.3g} ms (n={ap['halfwidth_ms_valid_count']})"
                        + (f" ({ap['reason']})" if ap.get("reason") else "")
                    )
            self.ap_summary.setText("\n".join(ap_lines))
        elif self.mode == "ramp":
            self.calculation = ramp_rheobase(self.sweeps, decisions, trough_window_ms=self.trough_window_ms())
            self.results = self.calculation["sweeps"]
            c = self.calculation
            self.summary.setText(f"Ramp rheobase {c['mean_pA']:.3f} pA | {c['valid_count']}/{c['expected_count']} valid sweeps. "
                                 "Fewer than 3 contributes only accepted valid sweeps; none gives NaN.")
        else:
            self.calculation = decisions
            self.results = {key: dict(accepted=d["accepted"], exclusion_reason=d["reason"]) for key, d in decisions.items()}
            self.summary.setText("Optopatch raw Vm and measured optical stimulation; save inclusion decisions without altering traces.")
        self._updating_table = True
        for row, key in enumerate(self.keys):
            r = self.results[key]
            value = (f"{r.get('current_level_pA', np.nan):g} pA / {r.get('resistance_MOhm', np.nan):.3f} MOhm"
                     if self.mode == "resistance" else f"{r.get('rheobase_pA', np.nan):.3f} pA" if self.mode == "ramp" else "")
            status_text = "Included" if r["accepted"] else r["exclusion_reason"]
            if self.mode == "resistance":
                r = self.resistance_analysis["per_sweep_results"]["QC__"+key]
                fi = (self.characterization_result or {}).get("F_I_curve", {}).get(key, {})
                lvl = r.get("current_level_pA", fi.get("current_pA", np.nan))
                spikes = fi.get("spike_count", 0)
                rate = fi.get("rate_Hz", 0.)
                ap_info = ""
                if spikes:
                    ap_info = (f" | {spikes} APs ({rate:.1f} Hz; "
                               f"thr {fi.get('threshold_vm_mV_mean', np.nan):.1f} mV, "
                               f"tr {fi.get('trough_vm_mV_mean', np.nan):.1f} mV, "
                               f"amp {fi.get('amplitude_mV_mean', np.nan):.1f} mV, "
                               f"hw {fi.get('halfwidth_ms_mean', np.nan):.2f} ms)")
                mem_r = self.membrane_analysis["per_sweep_results"]["QC__"+key]
                tau_info = f" | τ {mem_r['tau_ms']:.1f} ms; Cm {mem_r['capacitance_pF']:.0f} pF (R²={mem_r['r_squared']:.2f})" if mem_r.get("accepted") else ""
                if np.isfinite(r.get("membrane_MOhm", np.nan)):
                    value = f"{lvl:g} pA | Rs {r['series_MOhm']:.2f}; Rt {r['total_MOhm']:.2f}; Rm {r['membrane_MOhm']:.2f} MOhm{tau_info}{ap_info}"
                elif np.isfinite(lvl):
                    value = f"{lvl:g} pA{ap_info if spikes else ' | 0 APs (0.0 Hz)'}"
                else:
                    value = f"Rs {r['series_MOhm']:.3f}; Rt {r['total_MOhm']:.3f}; Rm {r['membrane_MOhm']:.3f} MOhm"
                status_text = "Included" if r["accepted"] else r["exclusion_reason"]
            for col, text in ((3, value), (4, status_text)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, col, item)
        self._updating_table = False
        self.draw_sweep()

    def draw_sweep(self, *_):
        if self.mode == "resistance" and self.fi_plots and self.characterization_result is not None:
            fi_rows = self.characterization_result.get("F_I_curve", {})
            per_rec = self.characterization_result.get("per_recording", {})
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
                rheo = per_rec.get(rec_id, self.characterization_result).get("step_rheobase", {}).get("Rheobase_pA", np.nan)
                if np.isfinite(rheo) and -200. <= rheo <= 200.:
                    plot.addItem(pg.InfiniteLine(rheo, pen=pg.mkPen("#80ed99", width=1.5, style=Qt.DashLine)))
                plot.setXRange(-210., 210., padding=0)
        row = self.table.currentRow()
        if row < 0 or not self.keys:
            return
        key = self.keys[row]
        sweep = self.sweeps[key]
        fs = sweep["sampling_rate_hz"]
        times = np.arange(len(sweep["vm_mV"])) / fs
        self.vm.clear()
        self.current.clear()
        if getattr(self.vm.plotItem, "legend", None) is not None:
            self.vm.plotItem.legend.clear()
        elif self.mode == "resistance":
            self.vm.addLegend(offset=(10, 10))
        self.vm.plot(times, sweep["vm_mV"], pen="w")
        current = sweep.get("current_pA", sweep.get("optical_stimulation", {}).get("voltage_V"))
        self.current.plot(times, current, pen="c")
        if "injection_window_s" in sweep:
            start, stop = sweep["injection_window_s"]
            base_s = float(self.res_baseline_s.value()) if hasattr(self, "res_baseline_s") else .5
            for plot in (self.vm, self.current):
                plot.addItem(pg.LinearRegionItem([max(0, start - base_s), start], movable=False, brush=(40, 120, 255, 40)))
                plot.addItem(pg.LinearRegionItem([start, stop], movable=False, brush=(240, 160, 30, 40)))
            self.vm.setXRange(max(0, start - base_s - .05), stop + .2, padding=0)
        result = self.results[key]
        if self.mode == "resistance":
            result = self.resistance_analysis["per_sweep_results"]["QC__"+key]
            if "total_samples" in result:
                for plot in (self.vm, self.current):
                    plot.addItem(pg.LinearRegionItem(np.asarray(result["total_samples"])/fs,
                        movable=False, brush=(80, 220, 100, 65)))
            if "series_time_s" in result:
                self.vm.addItem(pg.InfiniteLine(result["series_time_s"], pen=pg.mkPen("m", style=Qt.DashLine)))
                self.vm.plot([result["series_time_s"]], [result["series_voltage_mV"]], pen=None, symbol="o",
                             symbolBrush="m", name="Series R sample (magenta circle)")
            mem_r = self.membrane_analysis["per_sweep_results"]["QC__"+key]
            if mem_r.get("accepted") and "fit_sample_indices" in mem_r:
                self.vm.addItem(pg.LinearRegionItem([mem_r["fit_start_s"], mem_r["fit_end_s"]],
                                                    movable=False, brush=(255, 160, 40, 45)))
                n_fit = int(mem_r.get("fit_samples", 0))
                fs = sweep["sampling_rate_hz"]
                t_fit = (mem_r["fit_sample_indices"][0] + np.arange(n_fit)) / fs
                t_rel = np.arange(n_fit) / fs
                from .infusion_membrane import _exp_decay
                v_fit = _exp_decay(t_rel, mem_r["fit_v_ss_mV"], mem_r["fit_amplitude_mV"], mem_r["fit_tau_s"])
                self.vm.plot(t_fit, v_fit, pen=pg.mkPen("#ff9f1c", width=1.8), name=f"τ fit ({mem_r['tau_ms']:.1f} ms)")
            if "injection_window_s" in sweep:
                start, stop = sweep["injection_window_s"]
                peak_win, steady_win = self.sag_windows()
                try:
                    lvl, _ = step_level(sweep)
                except ValueError:
                    lvl = np.nan
                if np.isfinite(lvl) and lvl < 0:
                    self.vm.addItem(pg.LinearRegionItem([start + peak_win[0], min(stop, start + peak_win[1])],
                                                        movable=False, brush=(180, 90, 255, 55)))
                    self.vm.addItem(pg.LinearRegionItem([start + steady_win[0], min(stop, start + steady_win[1])],
                                                        movable=False, brush=(0, 210, 190, 55)))
                    from .infusion_intrinsic import calculate_sag_and_resting
                    sag_info = calculate_sag_and_resting(sweep, lvl, self.cell_type, peak_win, steady_win)
                    if np.isfinite(sag_info.get("trough_time_s", np.nan)):
                        self.vm.plot([sag_info["trough_time_s"]], [sag_info["trough_vm_mV"]], pen=None,
                                     symbol="d", symbolSize=9, symbolBrush="#00f5d4", symbolPen="w",
                                     name="Sag trough (cyan diamond)")
            fi = (self.characterization_result or {}).get("F_I_curve", {}).get(key, {})
            p_times = np.asarray(fi.get("peak_times_s", []), dtype=float)
            p_vms = np.asarray(fi.get("peak_vm_mV", []), dtype=float)
            t_times = np.asarray(fi.get("threshold_times_s", []), dtype=float)
            t_vms = np.asarray(fi.get("threshold_vm_mV", []), dtype=float)
            tr_times = np.asarray(fi.get("trough_times_s", []), dtype=float)
            tr_vms = np.asarray(fi.get("trough_vm_mV", []), dtype=float)
            self.vm.plot(p_times if len(p_times) == len(p_vms) else [],
                         p_vms if len(p_times) == len(p_vms) else [],
                         pen=None, symbol="o", symbolSize=9,
                         symbolBrush="#ff4d4d", symbolPen="w", name="AP peak (red circle)")
            self.vm.plot(t_times if len(t_times) == len(t_vms) else [],
                         t_vms if len(t_times) == len(t_vms) else [],
                         pen=None, symbol="t", symbolSize=8,
                         symbolBrush="#ffd166", symbolPen="k", name="AP threshold dV/dt (yellow triangle)")
            self.vm.plot(tr_times if len(tr_times) == len(tr_vms) else [],
                         tr_vms if len(tr_times) == len(tr_vms) else [],
                         pen=None, symbol="t1", symbolSize=8,
                         symbolBrush="#52b788", symbolPen="k", name="AP trough (green triangle)")
            if len(t_times) and len(t_times) == len(t_vms):
                self.vm.addItem(pg.InfiniteLine(float(t_times[0]), pen=pg.mkPen("r", style=Qt.DashLine)))
            rec_id = key.split("__", 1)[0] if "__" in key else self.recording_ids[0]
            target_plot = self.fi_plots.get(rec_id, self.fi_plot)
            if (target_plot is not None and np.isfinite(fi.get("current_pA", np.nan))
                    and -200. <= fi.get("current_pA", np.nan) <= 200.
                    and np.isfinite(fi.get("rate_Hz", np.nan))):
                target_plot.plot([fi["current_pA"]], [fi["rate_Hz"]], pen=None,
                                 symbol="o", symbolSize=12, symbolBrush="#ffd166", symbolPen="w")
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
    def __init__(self, cells, mouse_id, parent=None, pair=None, ramp_pool=None, planned_pairs=None, defaults=None):
        super().__init__(parent)
        self.mouse_id = mouse_id
        self.cells = cells if isinstance(cells, dict) else {str(raw): {} for raw in cells}
        self.planned_pairs = planned_pairs or []
        self.defaults = dict(defaults or {})
        self.current_pair_id = (pair or {}).get("session_id")
        self.recording_mode = (pair or {}).get("recording_mode", "vm_lfp")
        self.is_patched = mode_has_vm(self.recording_mode)
        self.is_lfp_only = not self.is_patched
        self.setWindowTitle("Explicit infusion pairing — " + RECORDING_MODES.get(self.recording_mode, self.recording_mode))
        self.resize(1040, 840)
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)
        body = QWidget()
        scroll.setWidget(body)
        root = QVBoxLayout(body)
        form = QFormLayout()
        root.addLayout(form)
        self.mode_label = QLabel(RECORDING_MODES.get(self.recording_mode, self.recording_mode))
        form.addRow("Recording family", self.mode_label)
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

        # Recorded channels checklist (user explicitly confirms which channels contain real data)
        ch_box = QGroupBox("Recorded channels in this session (confirm actual recordings)")
        ch_grid = QGridLayout(ch_box)
        pair_channels = dict((pair or {}).get("channels") or {})
        pair_fp = dict((pair or {}).get("fp_params") or {})
        self.chk_vm = QCheckBox("Vm (Whole-cell)")
        self.chk_vm.setChecked(self.is_patched)
        self.chk_vm.setEnabled(False)
        self.chk_lfp = QCheckBox("LFP")
        self.chk_lfp.setChecked(pair_channels.get("lfp", mode_has_lfp(self.recording_mode)))
        self.chk_video = QCheckBox("Video / DLC tracking (*_cam0.avi/.mp4)")
        self.chk_video.setChecked(bool((pair or {}).get("has_video", bool((pair or {}).get("video")))))
        ch_grid.addWidget(self.chk_vm, 0, 0)
        ch_grid.addWidget(self.chk_lfp, 0, 1)
        ch_grid.addWidget(self.chk_video, 0, 2, 1, 3)

        self.chk_fp_red = QCheckBox("FP Red")
        self.chk_fp_red.setChecked(bool(pair_fp.get("red_enabled", pair_channels.get("fp_red", False))))
        self.fp_red_ch = QSpinBox()
        self.fp_red_ch.setRange(1, 32)
        self.fp_red_ch.setValue(int(pair_fp.get("red_channel", 5)))
        self.fp_red_carrier = QDoubleSpinBox()
        self.fp_red_carrier.setRange(1.0, 9999.0)
        self.fp_red_carrier.setDecimals(1)
        self.fp_red_carrier.setSuffix(" Hz")
        self.fp_red_carrier.setValue(float(pair_fp.get("red_carrier_hz", 531.0)))
        self.fp_red_virus = QLineEdit(str(pair_fp.get("red_virus", self.defaults.get("fp_red_virus", ""))))
        self.fp_red_virus.setPlaceholderText("e.g. GRAB-rDA3m")
        self.fp_red_region = QLineEdit(str(pair_fp.get("red_region", self.defaults.get("fp_region", ""))))
        self.fp_red_region.setPlaceholderText("e.g. DMS")
        ch_grid.addWidget(self.chk_fp_red, 1, 0)
        ch_grid.addWidget(QLabel("Ch:"), 1, 1)
        ch_grid.addWidget(self.fp_red_ch, 1, 2)
        ch_grid.addWidget(self.fp_red_carrier, 1, 3)
        ch_grid.addWidget(self.fp_red_virus, 1, 4)
        ch_grid.addWidget(self.fp_red_region, 1, 5)

        self.chk_fp_green = QCheckBox("FP Green")
        self.chk_fp_green.setChecked(bool(pair_fp.get("green_enabled", pair_channels.get("fp_green", False))))
        self.fp_green_ch = QSpinBox()
        self.fp_green_ch.setRange(1, 32)
        self.fp_green_ch.setValue(int(pair_fp.get("green_channel", 6)))
        self.fp_green_carrier = QDoubleSpinBox()
        self.fp_green_carrier.setRange(1.0, 9999.0)
        self.fp_green_carrier.setDecimals(1)
        self.fp_green_carrier.setSuffix(" Hz")
        self.fp_green_carrier.setValue(float(pair_fp.get("green_carrier_hz", 331.0)))
        self.fp_green_virus = QLineEdit(str(pair_fp.get("green_virus", self.defaults.get("fp_green_virus", ""))))
        self.fp_green_virus.setPlaceholderText("e.g. GCaMP8m / dLight")
        self.fp_green_region = QLineEdit(str(pair_fp.get("green_region", self.defaults.get("fp_region", ""))))
        self.fp_green_region.setPlaceholderText("e.g. DMS")
        ch_grid.addWidget(self.chk_fp_green, 2, 0)
        ch_grid.addWidget(QLabel("Ch:"), 2, 1)
        ch_grid.addWidget(self.fp_green_ch, 2, 2)
        ch_grid.addWidget(self.fp_green_carrier, 2, 3)
        ch_grid.addWidget(self.fp_green_virus, 2, 4)
        ch_grid.addWidget(self.fp_green_region, 2, 5)
        ch_grid.addWidget(QLabel("Column headers: Ch | Carrier | Virus / Sensor | Brain Region"), 3, 2, 1, 4)

        self.fp_lowpass = QDoubleSpinBox()
        self.fp_lowpass.setRange(0.1, 200.0)
        self.fp_lowpass.setDecimals(2)
        self.fp_lowpass.setSuffix(" Hz")
        self.fp_lowpass.setValue(float(pair_fp.get("lowpass_hz", 10.0)))
        self.fp_output_hz = QDoubleSpinBox()
        self.fp_output_hz.setRange(1.0, 2000.0)
        self.fp_output_hz.setDecimals(1)
        self.fp_output_hz.setSuffix(" Hz")
        self.fp_output_hz.setValue(float(pair_fp.get("output_hz", 100.0)))
        ch_grid.addWidget(QLabel("FP low-pass:"), 4, 0)
        ch_grid.addWidget(self.fp_lowpass, 4, 1)
        ch_grid.addWidget(QLabel("FP output rate:"), 4, 2)
        ch_grid.addWidget(self.fp_output_hz, 4, 3)
        root.addWidget(ch_box)

        self.lfp = QLineEdit(str((pair or {}).get("lfp_region") or self.defaults.get("lfp_region", "")))
        form.addRow("LFP region (required when LFP is checked)" if self.is_lfp_only else "LFP region (one region per raw cell when LFP checked)", self.lfp)
        self.video = self.path_field(form, "Session / Video folder (optional for FP without TwoCamera)", True)
        self.ws = self.path_field(form, "Behavior WaveSurfer HDF5", False)
        self.session_id, self.treatment, self.dose, self.date = (QLineEdit() for _ in range(4))
        for label, edit in (("Session ID (acquisition date/time)", self.session_id), ("Treatment", self.treatment),
                            ("Dose (mg/kg)", self.dose), ("Recording date", self.date)):
            form.addRow(label, edit)
        self.video.editingFinished.connect(self.infer_info)
        for chk in (self.chk_lfp, self.chk_fp_red, self.chk_fp_green, self.chk_video):
            chk.toggled.connect(self._update_channel_states)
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
        self.confirmed = QCheckBox("I confirm these recorded channels, WaveSurfer file, and session metadata.")
        root.addWidget(self.confirmed)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        if pair:
            if not self.is_lfp_only:
                self.cell.setCurrentText(pair["raw_cell_id"])
                self.reference_session.setCurrentIndex(max(0, self.reference_session.findData(pair.get("baseline_reference_session_id", ""))))
                if pair.get("baseline_offset_s") is not None:
                    self.reference_offset.setText(str(pair["baseline_offset_s"]))
            self.cell.setEnabled(False)
            self.ws.setText(pair["wavesurfer"])
            self.ws.setReadOnly(True)
            if pair.get("lfp_region"):
                self.lfp.setText(pair["lfp_region"])
            folder_path = pair.get("session_folder") or (str(Path(pair["video"]).parent) if pair.get("video") else "")
            self.video.setText(folder_path)
            self.session_id.setText(pair.get("session_id") or Path(pair["wavesurfer"]).stem)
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
        self._update_channel_states()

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

    def _update_channel_states(self, *_):
        lfp_on = self.chk_lfp.isChecked()
        self.lfp.setEnabled(lfp_on)
        red_on = self.chk_fp_red.isChecked()
        for w in (self.fp_red_ch, self.fp_red_carrier, self.fp_red_virus, self.fp_red_region):
            w.setEnabled(red_on)
        green_on = self.chk_fp_green.isChecked()
        for w in (self.fp_green_ch, self.fp_green_carrier, self.fp_green_virus, self.fp_green_region):
            w.setEnabled(green_on)
        fp_on = red_on or green_on
        self.fp_lowpass.setEnabled(fp_on)
        self.fp_output_hz.setEnabled(fp_on)
        try:
            mode = mode_from_channels(
                vm=self.chk_vm.isChecked(), lfp=lfp_on, fp_red=red_on, fp_green=green_on
            )
            self.mode_label.setText(RECORDING_MODES.get(mode, mode))
        except ValueError:
            self.mode_label.setText("Select at least one recorded channel")

    def infer_info(self):
        folder_text = self.video.text().strip()
        if not folder_text:
            self.chk_video.setChecked(False)
            return
        folder = Path(folder_text)
        has_vid = bool(find_cam0_videos(folder))
        self.chk_video.setChecked(has_vid)
        try:
            info = parse_recording_info(folder.name)
            self.treatment.setText(info.treatment)
            self.dose.setText(info.dose_mg_kg)
            self.date.setText(info.recording_date)
            self.session_id.setText(folder.name.rsplit("_", 1)[-1])
        except ValueError:
            if not self.session_id.text().strip():
                self.session_id.setText(folder.name)

    def confirm(self):
        try:
            lfp_on = self.chk_lfp.isChecked()
            red_on = self.chk_fp_red.isChecked()
            green_on = self.chk_fp_green.isChecked()
            video_on = self.chk_video.isChecked()
            vm_on = self.chk_vm.isChecked()
            mode = mode_from_channels(vm=vm_on, lfp=lfp_on, fp_red=red_on, fp_green=green_on)
            required_fields = [("Behavior WaveSurfer file", self.ws), ("Session ID", self.session_id),
                               ("Treatment", self.treatment), ("Dose (mg/kg)", self.dose), ("Recording date", self.date)]
            if lfp_on:
                required_fields.insert(1, ("LFP region", self.lfp))
            if video_on:
                required_fields.insert(0, ("Video folder", self.video))
            for title, field in required_fields:
                if not field.text().strip():
                    attention(self, f"Enter {title}", field)
                    return
            if not self.confirmed.isChecked():
                raise ValueError("Confirm the pairing before proceeding")
            fp_params = FPDemodParameters(
                red_enabled=red_on,
                red_channel=int(self.fp_red_ch.value()),
                red_carrier_hz=float(self.fp_red_carrier.value()),
                red_virus=self.fp_red_virus.text().strip(),
                red_region=canonical_fp_region(self.fp_red_region.text()),
                green_enabled=green_on,
                green_channel=int(self.fp_green_ch.value()),
                green_carrier_hz=float(self.fp_green_carrier.value()),
                green_virus=self.fp_green_virus.text().strip(),
                green_region=canonical_fp_region(self.fp_green_region.text()),
                lowpass_hz=float(self.fp_lowpass.value()),
                output_hz=float(self.fp_output_hz.value()),
            )
            if red_on or green_on:
                fp_params.validate(20000.0)
            folder_text = self.video.text().strip()
            folder = Path(folder_text) if folder_text else None
            videos = []
            if video_on:
                videos = find_cam0_videos(folder)
                if len(videos) != 1:
                    raise ValueError("The paired folder must contain exactly one *_cam0.avi or *_cam0.mp4")
            elif folder is not None:
                if not folder.is_dir():
                    raise ValueError(f"Session folder does not exist: {folder}")
                if not (folder / "DO3Pulses.csv").is_file():
                    raise ValueError(f"Selected TwoCamera folder is missing DO3Pulses.csv: {folder}")
            if folder is not None:
                try:
                    inferred_mouse = parse_recording_info(folder.name).mouse_id
                except ValueError:
                    inferred_mouse = self.mouse_id  # User-entered metadata for an unrecognized name.
                if inferred_mouse != self.mouse_id:
                    raise ValueError(f"Session folder belongs to {inferred_mouse}, not {self.mouse_id}")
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
                             recording_mode=mode, source_recording_id=Path(self.ws.text()).stem,
                             session_id=safe_component(self.session_id.text(), "Session ID"),
                             video=str(videos[0]) if videos else "",
                             session_folder=str(folder) if folder is not None else "",
                             has_video=bool(video_on),
                             channels=dict(vm=vm_on, lfp=lfp_on, fp_red=red_on, fp_green=green_on, video=video_on),
                             fp_params=asdict(fp_params),
                             wavesurfer=self.ws.text(),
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
            region = self.lfp.text().strip() if lfp_on else ""
            self.pair["lfp_region"] = ("RSC" if region.upper() == "RSP" else region) if region else ""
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
        if self._has_video:
            super().closeEvent(event)
        else:
            QWidget.closeEvent(self, event)
        if event.isAccepted():
            self.review_closed.emit()

    def __init__(self, session, parent=None, video_path=None, allow_accept=False,
                 embedded=False, read_only=False):
        self.aligned_session = session
        self._has_video = has_video(session)
        self.ephys_fields = ephys_fields(session)
        self.fp_channels = fp_channels(session)
        sigs = available_signals(session)
        self.selection_signal = next((s for s in ("vm", "lfp", "fp_red", "fp_green") if s in sigs), "lfp")
        self.playback_path = video_path
        self.saved_file_review = not allow_accept and not read_only
        self.saving_revision = False
        self.pupil_settings_modified = False
        if self._has_video:
            super().__init__(qc_video_result(session, video_path), parent, embedded=embedded)
        else:
            QWidget.__init__(self, parent, Qt.Widget if embedded else Qt.Window)
            self._init_trace_only_layout(session)
        mode_desc = ("No patch — " if not mode_has_vm(session["metadata"].get("recording_mode", "vm_lfp")) else "")
        self.setWindowTitle(f"Infusion QC — {mode_desc}all panels on WaveSurfer time (s)")
        self.ephys_row = QSplitter(Qt.Horizontal)
        self.rows.insertWidget(0, self.ephys_row)
        ws = session["wavesurfer"]
        from .infusion_signals import waveform_sample_count, recording_mode as _rec_mode
        n_ws = waveform_sample_count(ws, _rec_mode(session))
        times = np.arange(n_ws, dtype=float) / float(ws["sampling_rate_hz"])
        view = analysis_view(session)
        infusions = (self.result.session.infusions if self._has_video
                     else pd.DataFrame({RISE: session["infusions"]["measured_WS"]["onset_s"],
                                        FALL: session["infusions"]["measured_WS"]["offset_s"]}))
        for name, field in self.ephys_fields.items():
            unit = "mV" if name == "vm" else "uV"
            plot = pg.PlotWidget()
            plot.setTitle("Vm" if name == "vm" else "LFP")
            plot.setLabel("left", unit)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            self.curves[name] = plot.plot(times, view["wavesurfer"][field], pen="w", connect="finite")
            self.ephys_row.addWidget(plot)
            self.plots[name] = plot
            plot.getViewBox().sigXRangeChanged.connect(self.sync_x_range)
            plot.scene().sigMouseClicked.connect(partial(self.trace_clicked, plot))
            for _, pulse in infusions.iterrows():
                plot.addItem(pg.LinearRegionItem([pulse[RISE], pulse[FALL]], movable=False, brush=(220, 50, 50, 50)))
            playhead = pg.InfiniteLine(self.times[0] if self._has_video else 0.0, pen=pg.mkPen("#ffd166", width=2))
            self.playheads[name] = playhead
            plot.addItem(playhead)
        for fp_sig in self.fp_channels:
            color = "red" if fp_sig == "fp_red" else "green"
            ch = view["fiber_photometry"]["channels"][color]
            plot = pg.PlotWidget()
            plot.setTitle(f"FP {color.capitalize()} ({ch['virus']} | {ch['brain_region']})")
            plot.setLabel("left", ch.get("native_unit", "V"))
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            pen = pg.mkPen("#ff6b6b" if color == "red" else "#51cf66", width=1.5)
            self.curves[fp_sig] = plot.plot(np.asarray(ch["time_s"], float), np.asarray(ch["envelope"], float), pen=pen, connect="finite")
            self.ephys_row.addWidget(plot)
            self.plots[fp_sig] = plot
            plot.getViewBox().sigXRangeChanged.connect(self.sync_x_range)
            plot.scene().sigMouseClicked.connect(partial(self.trace_clicked, plot))
            for _, pulse in infusions.iterrows():
                plot.addItem(pg.LinearRegionItem([pulse[RISE], pulse[FALL]], movable=False, brush=(220, 50, 50, 50)))
            playhead = pg.InfiniteLine(self.times[0] if self._has_video else 0.0, pen=pg.mkPen("#ffd166", width=2))
            self.playheads[fp_sig] = playhead
            plot.addItem(playhead)
        for plot in self.plots.values():
            plot.setLabel("bottom", "WaveSurfer time", units="s")
        self.overlay_legend.setToolTip("Camera hardware gaps retain their duration on the fitted WS clock. Red shading is measured WS channel 4 infusion TTL.")
        self.overlay_legend.setText(self.overlay_legend.text() + "<br>Behavior / piezo z = (value − pre-infusion mean) / pre-infusion SD; Vm/LFP/FP use demodulated physical units.")
        link = session["metadata"].get("baseline_reference", {})
        if link.get("role") == "followup":
            self.overlay_legend.setText(self.overlay_legend.text() +
                f"<br>Linked baseline: {link['session_id']}, -60 to 0 s before its first measured DO2.")
        for name in ("pupil", "whisker", "face"):
            if name in self.plots:
                for item in self.plots[name].items():
                    if isinstance(item, pg.LinearRegionItem) and "host_elapsed_s" in item.toolTip():
                        item.setToolTip(item.toolTip().replace("host_elapsed_s", "WaveSurfer time (display-only adapter)"))
        a = session["alignment"]
        sync = a["DO3_matches"]
        if self._has_video:
            self.status.setText(f"{len(self.times):,} frames | DO3 {sync['inlier_count']}/{sync['matched_count']} pairs | "
                                f"RMS {sync['accepted_rms_s']*1000:.3f} ms | DO2 max error "
                                f"{a['DO2_validation']['max_abs_residual_s']*1000:.3f} ms")
        else:
            self.status.setText(f"No video | Duration {n_ws / float(ws['sampling_rate_hz']):.1f} s | "
                                f"DO3 {sync['inlier_count']}/{sync['matched_count']} pairs | "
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
        if self._has_video:
            if not allow_accept:
                self.refine_button.setEnabled(False)
                self.mark_frame_button.hide()
                self.clear_marked_button.hide()
            if read_only:
                self.refine_button.hide()
                self.mark_frame_button.hide()
                self.clear_marked_button.hide()
                self.pupil_p_spin.setEnabled(False)
                self.geometry_fix_check.setEnabled(False)
                self.axis_ratio_spin.setEnabled(False)
        if read_only:
            self.edit_exclusions_button.hide()
            self.trim_editor.hide()
            image_button.hide()
        if allow_accept:
            self.accept_button = QPushButton("Accept combined QC and add this session to the intermediate dataset")
            self.accept_button.clicked.connect(self.accept_qc)
            self.layout().addWidget(self.accept_button)
        self.rows.setSizes([260, 260, 260] if self._has_video else [340, 220])
        if self._has_video:
            self.plots["pupil"].setXRange(self.times[0], self.times[-1], padding=.01)
        else:
            self.plots[self.selection_signal].setXRange(0.0, recording_duration(session), padding=.01)
        self.refresh_exclusions()

    def _init_trace_only_layout(self, session):
        """Initialize trace-only InfusionQC dialog when no video file was saved."""
        self.resize(1380, 820)
        self.result = None
        self.plots, self.curves, self.playheads = {}, {}, {}
        self.times = np.array([0.0, recording_duration(session)], dtype=float)
        self.frame = -1
        self.cursor_time_s = 0.0
        self._syncing_x = False
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.overlay_legend = QLabel("Red shading: measured WS channel 4 infusion TTL.")
        self.overlay_legend.setWordWrap(True)
        layout.addWidget(self.overlay_legend)
        self.rows = QSplitter(Qt.Vertical)
        layout.addWidget(self.rows, 1)
        self.units = QComboBox()
        self.units.addItem("Z-score", "z")
        self.units.addItem("Raw units", "raw")
        self.ttl_text = QPlainTextEdit()
        self.ttl_text.setReadOnly(True)
        self.ttl_text.setMaximumHeight(55)
        if has_piezo(session):
            piezo_row = QSplitter(Qt.Horizontal)
            self.rows.addWidget(piezo_row)
            piezo_plot = pg.PlotWidget()
            piezo_plot.setTitle("Harp Piezo")
            piezo_plot.setLabel("left", "Piezo (z)")
            piezo_plot.setDownsampling(auto=True, mode="peak")
            piezo_plot.setClipToView(True)
            samples = analysis_view(session)["piezo_samples"]
            self.curves["piezo"] = piezo_plot.plot(
                samples["ws_time_s"].to_numpy(float), samples["piezo_z"].to_numpy(float),
                pen=pg.mkPen((220, 130, 230)), connect="finite",
            )
            piezo_row.addWidget(piezo_plot)
            self.plots["piezo"] = piezo_plot
            piezo_plot.getViewBox().sigXRangeChanged.connect(self.sync_x_range)
            piezo_plot.scene().sigMouseClicked.connect(partial(self.trace_clicked, piezo_plot))
            for on, off in zip(session["infusions"]["measured_WS"]["onset_s"], session["infusions"]["measured_WS"]["offset_s"]):
                piezo_plot.addItem(pg.LinearRegionItem([float(on), float(off)], movable=False, brush=(220, 50, 50, 50)))
            playhead = pg.InfiniteLine(0.0, pen=pg.mkPen("#ffd166", width=2))
            self.playheads["piezo"] = playhead
            piezo_plot.addItem(playhead)
            ctrl_box = QWidget()
            ctrl_layout = QVBoxLayout(ctrl_box)
            ctrl_layout.addWidget(QLabel("Piezo display units"))
            ctrl_layout.addWidget(self.units)
            ctrl_layout.addWidget(self.ttl_text)
            ctrl_layout.addStretch(1)
            piezo_row.addWidget(ctrl_box)
            self.units.currentIndexChanged.connect(self.draw_traces)
        else:
            layout.addWidget(self.ttl_text)

    def sync_x_range(self, view_box, x_range):
        if self._has_video:
            super().sync_x_range(view_box, x_range)
            return
        if getattr(self, "_syncing_x", False):
            return
        self._syncing_x = True
        try:
            for plot in self.plots.values():
                if plot.getViewBox() is not view_box:
                    plot.getViewBox().setXRange(*x_range, padding=0)
        finally:
            self._syncing_x = False

    def trace_clicked(self, plot, event):
        if hasattr(self, "trim_editor") and self.trim_editor.select_region.isChecked() and plot is self.plots[self.selection_signal]:
            return  # Dragging a selection must not seek underneath.
        if self._has_video:
            super().trace_clicked(plot, event)
        if event.button() == Qt.LeftButton and plot.getViewBox().sceneBoundingRect().contains(event.scenePos()):
            x = float(plot.getViewBox().mapSceneToView(event.scenePos()).x())
            self.cursor_time_s = x
            if not self._has_video:
                for line in self.playheads.values():
                    line.setValue(x)
                self.update_video_exclusion_status()

    def apply_pupil_settings(self, settings=None):
        settings = dict(settings or self.current_pupil_settings())
        for widget, key in (
            (self.pupil_p_spin, "pupil_close_p"),
            (self.geometry_fix_check, "pupil_geometry_fix"),
            (self.axis_ratio_spin, "pupil_axis_ratio_thresh"),
        ):
            if key in settings:
                widget.blockSignals(True)
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(settings[key]))
                else:
                    widget.setValue(float(settings[key]))
                widget.blockSignals(False)
        self.axis_ratio_spin.setEnabled(self.geometry_fix_check.isChecked())
        recompute_aligned_session_pupil(self.aligned_session, settings)
        self.pupil_settings_modified = True
        self.refresh_exclusions()
        self._refresh_closed_spans()
        self.update_closure()
        if self.frame >= 0:
            self.seek(self.frame, force=True)
        self.pupil_settings_changed.emit(dict(self.aligned_session["video"]["cam0"].get("pupil_settings", {})))

    def has_unsaved_exclusions(self):
        return (
            "qc_exclusion_draft" in self.aligned_session
            or self.trim_editor.changed_since_save
            or getattr(self, "pupil_settings_modified", False)
        )

    def update_exclusion_summary(self):
        session = self.aligned_session
        count = len(session.get("qc_exclusions", {}).get("intervals", []))
        draft = " | TABLE HAS UNAPPLIED EDITS" if "qc_exclusion_draft" in session else ""
        warnings = session.get("analysis_data", {}).get("warnings", [])
        self.exclusion_summary.setText(f"{count} applied exclusion interval(s){draft}. Raw data/timestamps are retained."
                                       + ("\n" + "; ".join(warnings) if warnings else ""))

    def refresh_exclusions(self):
        view = analysis_view(self.aligned_session)
        if self._has_video:
            self.result = qc_video_result(self.aligned_session, self.playback_path)
            self._refresh_closed_spans()
        self.draw_traces()
        ws = self.aligned_session["wavesurfer"]
        from .infusion_signals import waveform_sample_count, recording_mode as _rec_mode
        n_ws = waveform_sample_count(ws, _rec_mode(self.aligned_session))
        times = np.arange(n_ws, dtype=float) / float(ws["sampling_rate_hz"])
        for name, field in self.ephys_fields.items():
            self.curves[name].setData(times, view["wavesurfer"][field])
        for fp_sig in self.fp_channels:
            color = "red" if fp_sig == "fp_red" else "green"
            ch = view["fiber_photometry"]["channels"][color]
            self.curves[fp_sig].setData(np.asarray(ch["time_s"], float), np.asarray(ch["envelope"], float))
        self.update_analysis_connections((*self.ephys_fields, *self.fp_channels))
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
                from .infusion_signals import waveform_sample_count, recording_mode as _rec_mode
                n_ws = waveform_sample_count(ws, _rec_mode(self.aligned_session))
                times = np.arange(n_ws, dtype=float) / float(ws["sampling_rate_hz"])
                values = ws["vm_mV" if name == "vm" else "lfp_uV"]
            elif name in ("fp_red", "fp_green"):
                color = "red" if name == "fp_red" else "green"
                ch = self.aligned_session["fiber_photometry"]["channels"][color]
                times = np.asarray(ch["time_s"], float)
                values = np.asarray(ch["envelope"], float)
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
            if name not in ("vm", "lfp", "fp_red", "fp_green"):
                excluded &= data.in_ws_coverage.to_numpy(dtype=bool)
            values = np.where(excluded, values, np.nan)
            self.raw_exclusion_curves[name] = self.plots[name].plot(times, values,
                pen=pg.mkPen((180, 180, 180, 150)), connect="finite")

    def update_video_exclusion_status(self):
        if not self._has_video:
            seconds = self.cursor_time_s
            excluded = set()
            for interval in self.aligned_session.get("qc_exclusions", {}).get("intervals", []):
                if interval["start_s"] <= seconds < interval["end_s"]:
                    excluded.update(SCOPE_SIGNALS[interval["scope"]])
            excluded.intersection_update(available_signals(self.aligned_session))
            label = ", ".join(sorted(excluded)) if excluded else "none at cursor"
            self.ttl_text.setPlainText(f"Cursor: {seconds:.3f} WS s\nQC exclusions: {label}")
            return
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
        if not self._has_video:
            if "piezo" in self.plots:
                raw = self.units.currentIndex() == 1
                samples = analysis_view(self.aligned_session)["piezo_samples"]
                vals = samples["voltage_v" if raw else "piezo_z"].to_numpy(float)
                self.curves["piezo"].setData(samples["ws_time_s"].to_numpy(float), vals, connect="finite")
                self.plots["piezo"].setLabel("left", "Piezo (V)" if raw else "Piezo (z)")
                self.update_analysis_connections(("piezo",))
            if hasattr(self, "trim_editor"):
                self.draw_exclusion_overlays()
            return
        # The base viewer owns only behavior signals; Vm/LFP/FP never become z-scores.
        ephys = {k: self.plots.pop(k) for k in ("vm", "lfp", "fp_red", "fp_green") if k in self.plots}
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

    def seek(self, frame, force=False):
        if not self._has_video:
            return
        super().seek(frame, force=force)
        if self.frame >= 0:
            self.cursor_time_s = float(self.times[self.frame])
        self.readout.setText(self.readout.text().replace("Session ", "WaveSurfer "))
        self.ttl_text.setText(self.ttl_text.toPlainText().replace("Session", "WaveSurfer"))
        self.update_video_exclusion_status()

    def show_alignment(self):
        a = self.aligned_session["alignment"]
        matches = a["DO3_matches"]
        if a.get("mode") == "wavesurfer_only" or not matches.get("matched_count"):
            QMessageBox.information(self, "Clock alignment diagnostics", a.get("limitation", "WaveSurfer-only session."))
            return
        dialog = QDialog(self)
        dialog.resize(1050, 750)
        dialog.setWindowTitle("Clock alignment diagnostics")
        layout = QVBoxLayout(dialog)
        fit = a["clock_transforms"]["session_to_ws"]
        camera = a["clock_transforms"].get("camera_to_session")
        cam_line = (f"Camera→PC fit RMS {1000*camera['rms_s']:.3f} ms (includes PC jitter/transport latency)\n"
                    if camera else "Video: not recorded\n")
        vid_cov = a["coverage"].get("video", {}).get("unavailable_count", 0)
        piezo_cov = a["coverage"].get("piezo", {}).get("unavailable_count", 0)
        text = QLabel(f"WS = {fit['slope']:.10f} × session_s + {fit['offset_s']:.6f} s; drift {fit['drift_ppm']:.3f} ppm\n"
                      f"{cam_line}Outside WS: {vid_cov} frames, {piezo_cov} piezo samples\n{a['limitation']}")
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
        qc.pupil_settings_changed.connect(self._on_qc_pupil_settings_changed)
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
        self.lfp_region_default = QLineEdit()
        form.addRow("Default LFP region", self.lfp_region_default)
        self.fp_region_default = QLineEdit()
        form.addRow("Default FP brain region", self.fp_region_default)
        self.fp_red_virus_default = QLineEdit()
        form.addRow("Default FP Red virus", self.fp_red_virus_default)
        self.fp_green_virus_default = QLineEdit()
        form.addRow("Default FP Green virus", self.fp_green_virus_default)
        self.mouse_notes = QPlainTextEdit()
        form.addRow("Mouse notes", self.mouse_notes)
        self.import_button = self.button(layouts[0], "Import recording sheet — select and confirm an Information row...", self.import_sheet)
        layouts[0].addWidget(QLabel("No raw-cell ID or LFP region is required here. Raw IDs come from filenames."))
        self.button(layouts[0], "Unpatched (LFP / Fiber Photometry only) — skip patch stages and go to Session pairing", lambda: self.tabs.setCurrentIndex(3))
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
        self.button(layouts[3], "Add unpatched recordings (FP only / LFP only / LFP + FP)…", self.add_lfp_files)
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
            mode = pair.get("recording_mode", "vm_lfp")
            unpatched = not mode_has_vm(mode)
            fp_params = pair.get("fp_params") or {}
            fp_tags = []
            if fp_params.get("red_enabled"):
                fp_tags.append(f"R:{fp_params.get('red_virus','?')}/{fp_params.get('red_region','?')}")
            if fp_params.get("green_enabled"):
                fp_tags.append(f"G:{fp_params.get('green_virus','?')}/{fp_params.get('green_region','?')}")
            reg_str = pair.get("lfp_region", "")
            if fp_tags:
                reg_str = (reg_str + " | " if reg_str else "") + ", ".join(fp_tags)
            folder_display = (Path(pair["session_folder"]).name if pair.get("session_folder")
                              else Path(pair["video"]).parent.name if pair.get("video")
                              else "(WS only)")
            values = [RECORDING_MODES.get(mode, mode) if unpatched else pair["raw_cell_id"],
                      pair.get("session_id", ""), folder_display,
                      Path(pair["wavesurfer"]).name, f"{info.get('treatment', '')} {info.get('dose_mg_kg', '')} mg/kg",
                      reg_str,
                      "Not applicable" if unpatched else "Not recorded" if pair.get("ramp_status", {}).get("pre") == "not_recorded" else "\n".join(Path(p).stem.rsplit("_", 1)[-1] for p in pair.get("pre", [])),
                      "Not applicable" if unpatched else "Not recorded" if pair.get("ramp_status", {}).get("post") == "not_recorded" else "\n".join(Path(p).stem.rsplit("_", 1)[-1] for p in pair.get("post", [])),
                      "Yes" if pair.get("explicitly_confirmed") else "No — edit",
                      pair.get("alignment_status", "not processed")]
            for col, value in enumerate(values):
                self.pair_table.setItem(row, col, read_only_item(value))
            for col, value in ((2, pair.get("video") or pair.get("session_folder") or ""), (3, pair["wavesurfer"]),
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
        self.lfp_region_default.setText(str(selected["values"].get("lfp_region_default", "")))
        self.fp_region_default.setText(str(selected["values"].get("fp_region_default", "")))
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
                                               whole_cell=self.whole_region.text().strip(),
                                               dvdt_threshold_mV_ms=20., ap_trough_window_ms=15., selected_current_pA=-200.,
                                               sag_peak_window_s=[0., .1], sag_steady_window_s=[.4, .5]))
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
            self.work(lambda log, cancel: cell_from_characterization(
                      raw, recordings, settings["cell_type"],
                      dict(whole_cell=settings["whole_cell"], lfp=None), settings["selected_current_pA"],
                      settings.get("peak_height_mV"), settings.get("dvdt_threshold_mV_ms", 20.),
                      sag_peak_window_s=settings.get("sag_peak_window_s", (0., .1)),
                      sag_steady_window_s=settings.get("sag_steady_window_s", (.4, .5)),
                      resistance_parameters=settings.get("resistance_parameters"),
                      ap_trough_window_ms=settings.get("ap_trough_window_ms", 15.),
                      membrane_parameters=settings.get("membrane_parameters")),
                      partial(self.review_resistance, raw))
        else:
            self.review_resistance(raw, draft["cell"])

    def review_resistance(self, raw, cell):
        draft = self.cell_drafts[raw]
        draft["cell"] = cell
        meta = cell["metadata"]
        settings = self.roster[raw].get("settings", {})
        dialog = IntrinsicQC(flatten_sweeps(cell["characterization"]["recordings"]), "resistance", self,
                             meta["cell_type"], meta["selected_current_pA"], draft.get("resistance_decisions"),
                             dvdt_threshold=meta.get("dvdt_threshold_mV_ms", 20.),
                             sag_peak_window_s=meta.get("sag_peak_window_s", settings.get("sag_peak_window_s", (0., .1))),
                             sag_steady_window_s=meta.get("sag_steady_window_s", settings.get("sag_steady_window_s", (.4, .5))),
                             resistance_parameters=meta.get("resistance_parameters", settings.get("resistance_parameters")),
                             ap_trough_window_ms=meta.get("ap_trough_window_ms", settings.get("ap_trough_window_ms", 15.)),
                             membrane_parameters=meta.get("membrane_parameters", settings.get("membrane_parameters")))
        dialog.setWindowTitle(f"Raw cell {raw}: characterization & per-sweep resistance QC")
        accepted = self.run_review(dialog)
        draft["resistance_decisions"] = dialog.decisions()
        if not accepted:
            self.finish_item("paused", advance=False)
            return
        if dialog.characterization_result is not None:
            cell["intrinsic_properties"]["characterization"] = dialog.characterization_result
        cell["intrinsic_properties"]["membrane_resistance"] = dialog.calculation
        from .infusion_resistance import analyze_resistance
        res_params = dialog.resistance_parameters()
        cell["intrinsic_properties"]["resistance_analysis"] = analyze_resistance(
            cell["characterization"]["recordings"], meta["cell_type"],
            draft["resistance_decisions"], meta["selected_current_pA"], parameters=res_params)
        if hasattr(dialog, "global_dvdt"):
            meta["dvdt_threshold_mV_ms"] = float(dialog.global_dvdt.value())
            self.roster[raw]["settings"]["dvdt_threshold_mV_ms"] = float(dialog.global_dvdt.value())
        peak_win, steady_win = dialog.sag_windows()
        meta["ap_trough_window_ms"] = dialog.trough_window_ms()
        self.roster[raw]["settings"]["ap_trough_window_ms"] = dialog.trough_window_ms()
        meta["sag_peak_window_s"] = list(peak_win)
        meta["sag_steady_window_s"] = list(steady_win)
        meta["resistance_parameters"] = asdict(res_params)
        from .infusion_membrane import analyze_membrane
        mem_params = dialog.membrane_parameters()
        cell["intrinsic_properties"]["membrane_analysis"] = analyze_membrane(
            cell["characterization"]["recordings"], meta["cell_type"],
            cell["intrinsic_properties"]["resistance_analysis"], parameters=mem_params)
        meta["membrane_parameters"] = asdict(mem_params)
        self.roster[raw]["settings"]["membrane_parameters"] = asdict(mem_params)
        self.roster[raw]["settings"]["sag_peak_window_s"] = list(peak_win)
        self.roster[raw]["settings"]["sag_steady_window_s"] = list(steady_win)
        self.roster[raw]["settings"]["resistance_parameters"] = asdict(res_params)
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
            if raw is not None and mode_has_vm(pair.get("recording_mode", "vm_lfp")):
                pair["lfp_region"] = self.dataset["cells"][raw]["metadata"]["brain_regions"].get("lfp") or pair.get("lfp_region", "")
            defaults = dict(
                lfp_region=self.lfp_region_default.text().strip(),
                fp_region=self.fp_region_default.text().strip(),
                fp_red_virus=self.fp_red_virus_default.text().strip(),
                fp_green_virus=self.fp_green_virus_default.text().strip(),
            )
            dialog = PairingDialog(self.dataset["cells"], self.mouse.text(), self, pair, self.ramp_pool,
                                   self.pairs[:row], defaults=defaults)
            if dialog.exec_() == QDialog.Accepted:
                self.confirm_pair(row, dialog.pair)
        except Exception:
            self.error(traceback.format_exc())

    def confirm_pair(self, row, pair):
        if self.pair_is_processed(row):
            raise ValueError("Recording type and pairing are locked after processing starts")
        old_patched = mode_has_vm(self.pairs[row].get("recording_mode", "vm_lfp"))
        new_patched = mode_has_vm(pair.get("recording_mode", "vm_lfp"))
        if old_patched != new_patched:
            raise ValueError("Remove the unprocessed row and add it under the correct patched/unpatched type")
        for i, other in enumerate(self.pairs):
            if i == row:
                continue
            if other["wavesurfer"] == pair["wavesurfer"] or (other["raw_cell_id"], other.get("session_id")) == (pair["raw_cell_id"], pair["session_id"]):
                raise ValueError("This behavior recording / session already has a pairing")
            if other.get("video") and pair.get("video") and Path(other["video"]).resolve() == Path(pair["video"]).resolve():
                raise ValueError("This video is already paired to another recording")
        raw = pair["raw_cell_id"]
        region = pair.get("lfp_region", "")
        mode = pair.get("recording_mode", "vm_lfp")
        if not mode_has_vm(mode):
            if raw is not None or (mode_has_lfp(mode) and not region.strip()):
                raise ValueError("Unpatched LFP pairings require an LFP region and no raw cell ID")
            pair["ramp_status"] = dict(pre="not_applicable", post="not_applicable")
            self.pairs[row] = pair
            self.unsaved_changes = True
            self.update_status()
            return
        if mode_has_lfp(mode):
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
            if mode_has_vm(mode):
                self.require_patched_cell(pair["raw_cell_id"])
                for period in ("pre", "post"):
                    absent = pair.get("ramp_status", {}).get(period) == "not_recorded"
                    if absent and pair.get(period):
                        raise ValueError(f"{period.upper()} is Not recorded but still has selected files")
                    if not absent and not pair.get(period):
                        raise ValueError(f"Select {period.upper()} ramps or explicitly confirm Not recorded")
            elif pair.get("raw_cell_id") is not None or pair.get("pre") or pair.get("post"):
                raise ValueError("Unpatched sessions have no cell ID or patch ramps")
            if mode_has_lfp(mode) and not pair.get("lfp_region"):
                raise ValueError("Enter LFP region for every recording with LFP enabled")

    def start_ramps(self):
        if not self.idle_for_edit():
            return
        try:
            self.validate_pairings()
            items = [(row, period) for row, pair in enumerate(self.pairs)
                     if mode_has_vm(pair.get("recording_mode", "vm_lfp")) for period in ("pre", "post")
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
                   if mode_has_vm(pair.get("recording_mode", "vm_lfp")) for period in ("pre", "post")):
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
        if mode_has_vm(draft["pair"].get("recording_mode", "vm_lfp")):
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
                mode = pair.get("recording_mode", "vm_lfp")
                fp_raw = pair.get("fp_params")
                fp_enabled = bool(fp_raw and (fp_raw.get("red_enabled") or fp_raw.get("green_enabled")))
                if fp_enabled or mode_has_fp(mode) or mode not in {"vm_lfp", "lfp_only"}:
                    fp_cfg = FPDemodParameters(**fp_raw) if fp_raw else FPDemodParameters()
                    has_folder = bool(pair.get("session_folder") or pair.get("video"))
                    recording = read_behavior_recording(
                        pair["wavesurfer"],
                        include_vm=mode_has_vm(mode),
                        include_lfp=mode_has_lfp(mode),
                        fp_params=fp_cfg,
                        require_do3=has_folder,
                        require_do2=False,
                        cancel=cancel,
                        log=log,
                    )
                elif mode == "lfp_only":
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
        pair = draft["pair"]
        if not pair.get("has_video", bool(pair.get("video"))):
            self.align_without_video_session(draft)
        else:
            self.start_tracking(draft)

    def align_without_video_session(self, pending):
        pair = pending["pair"]
        def work(log, cancel):
            log("Aligning WaveSurfer and session logs (no video)...")
            check_cancel(cancel)
            metadata = dict(pair["recording_info"], source_pairing=pair, ws_clock_at_run_start=pending["ws_run_clock"])
            metadata.update(
                recording_mode=pair.get("recording_mode", "fp_only"),
                lfp_region=pair.get("lfp_region", ""),
                source_recording_id=Path(pair["wavesurfer"]).stem,
            )
            if not mode_has_vm(metadata["recording_mode"]):
                metadata["intrinsic_status"] = "not_applicable_no_patch"
            folder = pair.get("session_folder") or None
            session = build_aligned_session(
                None, None, pending["wavesurfer"], None, metadata,
                pending["parameters"], session_folder=folder,
            )
            return restore_exclusions(session, pending)
        self.work(work, self.review_alignment)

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
            pupil_cfg = self.bridge.current_pupil_settings()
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
                                                pending["parameters"], tracking_metadata, pupil_settings=pupil_cfg)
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
        self.bridge.pair = self.pending["pair"]
        self.bridge.aligned_session = session
        if has_video(session):
            for name, value in self.pending.get("tracking_context", {}).items():
                setattr(self.bridge, name, value)
            self.bridge.result = qc_video_result(session)
            self.bridge.set_busy(False)
            self.bridge.open_aligned_qc(session, allow_accept=True)
        else:
            qc = InfusionQC(session, self, None, allow_accept=True)
            qc.review_closed.connect(lambda: self.alignment_closed(session))
            qc.accepted.connect(lambda: self.accept_session(session))
            self.bridge.qc_windows.append(qc)
            qc.setAttribute(Qt.WA_DeleteOnClose)
            qc.destroyed.connect(partial(self.bridge.forget_qc, qc))
            qc.show()
            qc.raise_()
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
            mode = pair.get("recording_mode", "vm_lfp")
            if mode == "lfp_only":
                add_lfp_session(self.dataset, pair["session_id"], session)
            elif mode in {"fp_only", "lfp_fp"}:
                add_fp_session(self.dataset, pair["session_id"], session)
            else:
                add_session(self.dataset, pair["raw_cell_id"], pair["session_id"], session,
                            pending["ramps"]["pre"], pending["ramps"]["post"])
                if pair.get("baseline_reference_session_id"):
                    self.dataset["metadata"]["schema_version"] = "infusion_intermediate_v5"
            self.unsaved_changes = True
            self.bridge.close_qc_windows()
            self.bridge.can_refine = False
            self.bridge.pair = None
            self.pending = None
            self.finish_item("accepted")
            self.save_status.setText("Accepted sessions are in memory. Save / reopen publishes patched, LFP-only, and FP sessions together.")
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
        if any(has_video(session) and (session["video"]["cam0"]["source_paths"].get("cache_dir") or "").lower().startswith(str(cache_root).lower())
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
        sessions = {(f"Cell {cell_id}" if cell_id is not None else RECORDING_MODES.get(session.get("metadata", {}).get("recording_mode", "lfp_only"), "Unpatched")) + f" / {session_id}":
                    (cell_id, session_id, session) for cell_id, session_id, session in iter_sessions(dataset)}
        label, ok = QInputDialog.getItem(self, "Saved session", "Select QC", list(sessions), 0, False)
        if not ok:
            return
        cell_id, session_id, session = sessions[label]
        video = None
        if has_video(session):
            paths = session["video"]["cam0"]["source_paths"]
            video = paths.get("source_video") or paths.get("local_video")
            if not Path(video).is_file():
                video, _ = QFileDialog.getOpenFileName(self, "Locate the same cam0 video for playback (no retracking)", "", video_file_filter())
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

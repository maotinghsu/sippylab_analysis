"""Qt workflow and five-panel QC for standalone infusion recordings."""
import codecs
from dataclasses import asdict
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QThread, QProcess, QProcessEnvironment, QTimer, pyqtSignal
from PyQt5.QtGui import QPainterPath, QColor
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                            QLineEdit, QFileDialog, QInputDialog, QMessageBox,
                            QPlainTextEdit, QProgressBar, QDialog, QComboBox,
                            QSplitter, QSlider, QGraphicsPathItem, QCheckBox, QFormLayout)

from .video_session import (load_session, tracking_candidates, validate_tracking,
                            analyze_session, save_result, atomic_json, read_json,
                            video_identity, RISE, FALL)
from .pupil_face_qc import DLC_QC_BODY_COLORS
from .video_storage import (DEFAULT_CACHE_ROOT, RecordingInfo, parse_recording_info,
                            stage_recording, reserve_session_folder, reserve_run,
                            publish_tracking, copy_verified, cleanup_cache, cache_lock)

from .video_dlc import check_dlc_environment, dlc_process_environment, DLCUnavailable, unavailable_message

COLORS = dict(pupil=(220, 130, 30), whisker=DLC_QC_BODY_COLORS["Whisker_1"],
              face=DLC_QC_BODY_COLORS["face_2"], piezo=(220, 130, 230))
QC_BODY_PARTS = ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right", "Whisker_1", "face_2")


class RecordingInfoDialog(QDialog):
    """Confirm inferred treatment/dose and allow readable metadata corrections."""
    def __init__(self, folder_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Recording details and output folder")
        layout = QVBoxLayout(self)
        try:
            inferred = asdict(parse_recording_info(folder_name))
            message = "Check the recording details inferred from the folder name."
        except ValueError as error:
            inferred = {}
            message = str(error)
        layout.addWidget(QLabel(message))
        form = QFormLayout()
        self.fields = {}
        for key, label in (("treatment", "Treatment"), ("dose_mg_kg", "Dosage (mg/kg)"),
                           ("recording_date", "Recording date (YYYY-MM-DD)"), ("mouse_id", "Mouse ID")):
            edit = QLineEdit(inferred.get(key, ""))
            self.fields[key] = edit
            form.addRow(label, edit)
        layout.addLayout(form)
        self.folder_preview = QLabel()
        layout.addWidget(self.folder_preview)
        for edit in self.fields.values():
            edit.textChanged.connect(self.update_preview)
        buttons = QHBoxLayout()
        accept = QPushButton("Use these details")
        accept.clicked.connect(self.confirm)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(accept)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        self.update_preview()

    def read_info(self):
        return RecordingInfo(**{key: edit.text().strip() for key, edit in self.fields.items()})

    def update_preview(self, *_):
        try:
            self.folder_preview.setText(f"Save under: {self.read_info().relative_folder}")
        except ValueError:
            self.folder_preview.setText("Enter valid details to preview the output folder.")

    def confirm(self):
        try:
            self.info = self.read_info()
        except ValueError as error:
            QMessageBox.warning(self, "Recording details", str(error))
            return
        self.accept()


class Task(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)
    log = pyqtSignal(str)

    def __init__(self, function, parent):
        super().__init__(parent)
        self.function = function

    def run(self):
        try:
            value = self.function(self.log.emit, self.isInterruptionRequested)
            if self.isInterruptionRequested():
                raise InterruptedError("Cancelled.")
            self.result.emit(value)
        except InterruptedError as exc:
            self.error.emit(str(exc))
        except Exception:
            self.error.emit(traceback.format_exc())


class ModeDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("sippylab — analysis type")
        self.mode = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Which analysis would you like to run?"))
        for label, mode in (("Videos only", "video"), ("Videos with WaveSurfer — infusion", "infusion"),
                            ("Infusion group analysis — saved intermediates", "infusion_group"),
                            ("Previous intermediate / analysis workflows", "wavesurfer")):
            button = QPushButton(label)
            button.setMinimumHeight(48)
            button.clicked.connect(lambda checked=False, value=mode: self.choose(value))
            layout.addWidget(button)
        self.resize(440, 180)

    def choose(self, mode):
        self.mode = mode
        self.accept()


class SafeZonesDialog(QDialog):
    """Draw the same three cleanup zones, inside the existing Qt event loop."""
    def __init__(self, video, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tracking safe zones — draw once for this session")
        cap = cv2.VideoCapture(str(video))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError("Cannot read the first video frame for safe zones.")
        self.height, self.width = frame.shape[:2]
        self.bounds, self.zone_index = {}, 0
        self.zones = ["Pupil", "face", "Whisker"]
        layout = QVBoxLayout(self)
        self.label = QLabel()
        layout.addWidget(self.label)
        self.canvas = pg.GraphicsLayoutWidget()
        self.view = self.canvas.addViewBox(lockAspect=True, invertY=True)
        self.view.addItem(pg.ImageItem(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), axisOrder="row-major"))
        self.roi = pg.RectROI((self.width * .25, self.height * .25),
                              (self.width * .5, self.height * .5), pen="y")
        self.view.addItem(self.roi)
        layout.addWidget(self.canvas)
        controls = QHBoxLayout()
        for label, action in (("Use this box", self.use_box),
                              ("Skip this zone", self.skip_zone), ("Cancel", self.reject)):
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(action)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.update_label()
        self.resize(850, 700)

    def update_label(self):
        self.label.setText(f"{self.zone_index + 1}/3: Drag and resize the yellow box around "
                           f"{self.zones[self.zone_index]}. Include its full range of movement.")

    def use_box(self):
        pos, size = self.roi.pos(), self.roi.size()
        x0, y0 = max(0, int(pos.x())), max(0, int(pos.y()))
        x1, y1 = min(self.width, int(pos.x() + size.x())), min(self.height, int(pos.y() + size.y()))
        if x1 <= x0 or y1 <= y0:
            QMessageBox.warning(self, "Invalid box", "Place a nonempty box inside the image.")
            return
        self.bounds[self.zones[self.zone_index]] = dict(x_min=x0, x_max=x1, y_min=y0, y_max=y1)
        self.next_zone()

    def skip_zone(self):
        self.next_zone()

    def next_zone(self):
        self.zone_index += 1
        if self.zone_index == len(self.zones):
            self.accept()
        else:
            self.update_label()


def frame_at_time(times, seconds):
    """Last frame available at this session time (never a future frame)."""
    return int(np.clip(np.searchsorted(times, seconds, side="right") - 1, 0, len(times) - 1))


def infusion_label(seconds, infusions):
    if infusions.empty:
        return f"Session {seconds:.3f} s\nInfusion TTL: unavailable"
    active = infusions[(infusions[RISE] <= seconds) & (seconds < infusions[FALL])]
    if len(active):
        pulse, state = active.iloc[0], "ON"
    else:
        upcoming = infusions[infusions[RISE] > seconds]
        pulse = upcoming.iloc[0] if len(upcoming) else infusions.iloc[-1]
        state = "OFF"
    return (f"Session {seconds:.3f} s | Infusion TTL {state}\n"
            f"Start {pulse[RISE]:.6f} s | End {pulse[FALL]:.6f} s")


class VideoQC(QWidget):
    refine_requested = pyqtSignal()

    def __init__(self, result, parent=None, embedded=False):
        super().__init__(parent, Qt.Widget if embedded else Qt.Window)
        self.result = result
        self.times = result.metrics.host_elapsed_s.to_numpy()
        self.frame = -1
        self.cap = cv2.VideoCapture(str(result.session.video))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Cannot open the video for QC.")
        self.setWindowTitle(f"Video QC — {result.session.video.stem}")
        self.resize(1500, 940)
        root = QVBoxLayout(self)
        report = result.session.report
        self.status = QLabel(f"{report['decoded_frames']:,} frames verified | "
                             f"{len(report['camera']['gaps'])} camera-clock gaps | "
                             "Click a trace to seek.")
        self.status.setToolTip("\n".join(report["warnings"]))
        root.addWidget(self.status)
        # Keep overlay meanings visible outside the plots so they do not hide data.
        self.overlay_legend = QLabel(
            '<span style="color: #e6aa1e">Yellow dashed boundaries / shaded band</span>: '
            'camera timing gap from camera_timestamp_ns (possible missing frames; not PC jitter)'
            '<br><span style="color: #ffd166">Solid yellow line</span>: current video frame time'
            ' &nbsp; | &nbsp; <span style="color: #f04646">Red shading</span>: infusion TTL ON'
            ' &nbsp; | &nbsp; <span style="color: #b0b0b0">Grey shading</span>: eye closed (pupil only)')
        self.overlay_legend.setWordWrap(True)
        self.overlay_legend.setStyleSheet("background-color: #202020; color: white; padding: 6px;")
        self.overlay_legend.setToolTip(
            "Dashed yellow boundaries come from gaps in camera_timestamp_ns, not host timestamp jitter. "
            "The solid yellow line follows the displayed frame's host_elapsed_s in every trace.")
        root.addWidget(self.overlay_legend)
        warnings = list(report["warnings"])
        for name, baseline in result.baseline.items():
            if not baseline["available"]:
                warnings.append(f"{name}: {baseline['reason']}; use Raw units to inspect.")
        if warnings:
            warning_label = QLabel("\n".join(warnings))
            warning_label.setWordWrap(True)
            warning_label.setStyleSheet("color: #a65b00")
            root.addWidget(warning_label)
        self.rows = QSplitter(Qt.Vertical)
        self.top = QSplitter(Qt.Horizontal)
        self.bottom = QSplitter(Qt.Horizontal)
        self.rows.addWidget(self.top)
        self.rows.addWidget(self.bottom)
        root.addWidget(self.rows, 1)
        self.plots, self.curves, self.playheads = {}, {}, {}
        self.syncing_x = False
        for name in ("pupil", "whisker", "face", "piezo"):
            plot = pg.PlotWidget()
            plot.setTitle(name.capitalize())
            plot.setLabel("bottom", "Session time", units="s")
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.showGrid(x=True, y=True, alpha=.15)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            self.plots[name] = plot
            (self.bottom if name == "piezo" else self.top).addWidget(plot)
            self.curves[name] = plot.plot(pen=pg.mkPen(COLORS[name], width=1), connect="finite")
            # Explicit ranges: setXLink aligns pixels, which gives unequal time
            # windows when the bottom row has wider panels than the top row.
            plot.getViewBox().sigXRangeChanged.connect(self.sync_x_range)
            for _, pulse in result.session.infusions.iterrows():
                region = pg.LinearRegionItem([pulse[RISE], pulse[FALL]], movable=False,
                                             brush=(220, 50, 50, 50), pen=(240, 70, 70, 170))
                region.setZValue(-5)
                plot.addItem(region)
            if name != "piezo":
                for gap in report["camera"]["gaps"]:
                    region = pg.LinearRegionItem([gap["host_start_s"], gap["host_end_s"]],
                                                 movable=False, brush=(230, 170, 30, 45),
                                                 pen=pg.mkPen((230, 170, 30, 160), style=Qt.DashLine))
                    region.setToolTip(
                        f"Camera timing gap (camera_timestamp_ns): {gap['interval_s'] * 1000:.3f} ms\n"
                        f"Display position (host_elapsed_s): {gap['host_start_s']:.6f}-{gap['host_end_s']:.6f} s\n"
                        f"Estimated missing acquisitions: {gap['estimated_missing']}")
                    region.setZValue(-4)
                    plot.addItem(region)
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffd166", width=2))
            line.setToolTip("Current video frame time (host_elapsed_s); follows playback and seeking.")
            plot.addItem(line)
            self.playheads[name] = line
            plot.scene().sigMouseClicked.connect(lambda event, p=plot: self.trace_clicked(p, event))
        # One graphics path shades all blink intervals, avoiding thousands of Qt items.
        self.closure_shading = QGraphicsPathItem()
        self.closure_shading.setBrush(QColor(150, 150, 150, 55))
        self.closure_shading.setPen(pg.mkPen(None))
        self.closure_shading.setZValue(-10)
        self.plots["pupil"].addItem(self.closure_shading, ignoreBounds=True)
        closed = result.metrics.eye_closed.to_numpy(dtype=bool)
        changes = np.diff(np.r_[False, closed, False].astype(int))
        self.closed_spans = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
        self.plots["pupil"].getViewBox().sigYRangeChanged.connect(self.update_closure)
        self.video_canvas = pg.GraphicsLayoutWidget()
        self.bottom.addWidget(self.video_canvas)
        self.video_view = self.video_canvas.addViewBox(lockAspect=True, invertY=True)
        self.video_image = pg.ImageItem(axisOrder="row-major")
        self.video_view.addItem(self.video_image)
        self.scatter = pg.ScatterPlotItem(size=8, pen=pg.mkPen(None))
        self.video_view.addItem(self.scatter)
        self.ttl_text = pg.TextItem(anchor=(1, 1), color="w", fill=(0, 0, 0, 185))
        self.video_view.addItem(self.ttl_text)
        self.legend_text = pg.TextItem(text="Pupil: orange | Whisker: blue | face_2: green",
                                       anchor=(0, 0), color="w", fill=(0, 0, 0, 160))
        self.video_view.addItem(self.legend_text)
        self.legend_text.setPos(3, 3)
        self.top.setSizes([500, 500, 500])
        self.bottom.setSizes([750, 750])
        self.rows.setSizes([430, 430])
        controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle)
        controls.addWidget(self.play)
        for title, step in (("Previous frame", -1), ("Next frame", 1)):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, delta=step: self.step(delta))
            controls.addWidget(button)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(self.times) - 1)
        self.slider.valueChanged.connect(self.scrub)
        controls.addWidget(self.slider, 1)
        self.speed = QComboBox()
        self.speed.addItems(["0.1×", "0.25×", "0.5×", "1×", "2×"])
        self.speed.setCurrentIndex(3)
        self.speed.currentIndexChanged.connect(self.pause)
        controls.addWidget(self.speed)
        self.units = QComboBox()
        self.units.addItems(["Baseline z-score", "Raw units"])
        self.units.currentIndexChanged.connect(self.draw_traces)
        controls.addWidget(self.units)
        self.refine_button = QPushButton("Refine tracking")
        self.refine_button.setEnabled(parent is not None and getattr(parent, "can_refine", False))
        self.refine_button.clicked.connect(self.refine_requested.emit)
        controls.addWidget(self.refine_button)
        root.addLayout(controls)
        self.readout = QLabel()
        root.addWidget(self.readout)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.advance)
        self.draw_traces()
        self.plots["pupil"].setXRange(self.times[0], self.times[-1], padding=.01)
        self.seek(0)

    def draw_traces(self, *_):
        raw = self.units.currentIndex() == 1
        for name, plot in self.plots.items():
            data = self.result.piezo if name == "piezo" else self.result.metrics
            time_col = "harp_elapsed_s" if name == "piezo" else "host_elapsed_s"
            value_col = ("voltage_v" if name == "piezo" else name + "_px") if raw else name + "_z"
            values = data[value_col].to_numpy(dtype=float).copy()
            if name == "piezo" and self.result.session.report["piezo"]:
                for gap in self.result.session.report["piezo"]["gaps"]:
                    values[gap["after_row"] + 1] = np.nan
            self.curves[name].setData(data[time_col].to_numpy(dtype=float), values)
            unit = ("V" if name == "piezo" else "pixels") if raw else "baseline z-score"
            label = {"pupil": "Diameter", "face": "face_2 displacement",
                     "whisker": "Whisker_1 displacement", "piezo": "Voltage"}[name]
            plot.setLabel("left", f"{label} ({unit})")
            plot.enableAutoRange(axis="y", enable=True)
        self.update_closure()

    def sync_x_range(self, source, bounds):
        if self.syncing_x:
            return
        self.syncing_x = True
        try:
            for plot in self.plots.values():
                if plot.getViewBox() is not source:
                    plot.setXRange(bounds[0], bounds[1], padding=0)
        finally:
            self.syncing_x = False

    def update_closure(self, *_):
        lo, hi = self.plots["pupil"].viewRange()[1]
        path = QPainterPath()
        for first, end in self.closed_spans:
            right = self.times[end] if end < len(self.times) else self.times[-1]
            path.addRect(float(self.times[first]), lo, float(right - self.times[first]), hi - lo)
        self.closure_shading.setPath(path)

    def trace_clicked(self, plot, event):
        if event.button() != Qt.LeftButton or not plot.getViewBox().sceneBoundingRect().contains(event.scenePos()):
            return
        self.pause()
        self.seek(frame_at_time(self.times, plot.getViewBox().mapSceneToView(event.scenePos()).x()))

    def seek(self, frame):
        frame = int(np.clip(frame, 0, len(self.times) - 1))
        if frame == self.frame:
            return
        # A sequential read avoids codec seeks for stepping; otherwise explicitly seek.
        if frame != self.frame + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.cap.read()
        if not ok:
            self.pause()
            self.readout.setText(f"Unable to decode frame {frame}; playback stopped.")
            return
        self.frame = frame
        self.video_image.setImage(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), autoLevels=False, levels=(0, 255))
        row = self.result.tracking.iloc[frame]
        scorer = self.result.tracking.columns[0][0]
        spots = []
        for bp in QC_BODY_PARTS:
            x, y = row[(scorer, bp, "x")], row[(scorer, bp, "y")]
            if np.isfinite(x) and np.isfinite(y):
                color = COLORS["pupil" if bp.startswith("Pupil") else "whisker" if bp.startswith("Whisker") else "face"]
                spots.append(dict(pos=(x, y), brush=pg.mkBrush(color)))
        self.scatter.setData(spots)
        seconds = self.times[frame]
        self.ttl_text.setText(infusion_label(seconds, self.result.session.infusions))
        self.ttl_text.setPos(image.shape[1] - 4, image.shape[0] - 4)
        for line in self.playheads.values():
            line.setValue(seconds)
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.readout.setText(f"Frame {frame:,} / {len(self.times) - 1:,} | Session {seconds:.6f} s")

    def scrub(self, frame):
        self.pause()
        self.seek(frame)

    def step(self, delta):
        self.pause()
        self.seek(self.frame + delta)

    def pause(self, *_):
        self.timer.stop()
        self.play.setText("Play")

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        else:
            if self.frame == len(self.times) - 1:
                self.seek(0)
            self.play_origin = time.monotonic()
            self.session_origin = self.times[self.frame]
            self.play.setText("Pause")
            self.timer.start()

    def advance(self):
        speed = [0.1, 0.25, 0.5, 1., 2.][self.speed.currentIndex()]
        target = self.session_origin + (time.monotonic() - self.play_origin) * speed
        self.seek(frame_at_time(self.times, target))
        if target >= self.times[-1]:
            self.pause()

    def closeEvent(self, event):
        self.pause()
        self.cap.release()
        super().closeEvent(event)


class VideoWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("sippylab — videos only")
        self.resize(1000, 740)
        self.jobs, self.qc_windows = [], []
        self.process = None
        self.cancelled = False
        self.close_pending = False
        self.result = None
        self.busy = False
        self.can_refine = False
        self.worker_action = None
        self.qc_cache_context = None
        self.napari_cache_context = None
        self.inference_config = None
        self._dlc_probe_pending = False
        self._operation_outcome = 0
        self._analysis_context = None
        self._restore_qc = False
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Analyze a cam0 recording, its infusion timestamps, and piezo trace."))
        self.source = self.path_row(layout, "Recording folder", self.select_source)
        self.output = self.path_row(layout, "Save analyzed data in", self.select_output)
        self.cache_root = self.path_row(layout, "Local video cache", self.select_cache)
        self.cache_root.setText(os.environ.get("SIPPYLAB_VIDEO_CACHE", str(DEFAULT_CACHE_ROOT)))
        default_python = Path(sys.prefix).parent / "DEEPLABCUT" / "python.exe"
        self.dlc_python = self.path_row(layout, "DLC Python (optional)", self.select_python)
        self.dlc_python.setText(os.environ.get("SIPPYLAB_DLC_PYTHON", str(default_python)))
        self.dlc_python.setToolTip("Optional for preview and analysis of saved data. Required only for tracking, labeling and training.")
        layout.addWidget(QLabel("Saved data and completed tracking can be previewed without DeepLabCut.\n"
                               "The DLC environment and model are checked only when tracking or refinement is requested."))
        self.model_config = self.path_row(layout, "Trained DLC config (tracking only)", self.select_model_config)
        self.model_config.setText(os.environ.get("WHISKER_DLC_CONFIG",
                                  r"C:\DLC\Pupil_Whisker_movement-MTH-2026-01-07\config.yaml"))
        buttons = QHBoxLayout()
        self.start_button = QPushButton("Analyze / reopen QC")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        self.qc_button = QPushButton("Show QC")
        self.qc_button.clicked.connect(self.show_qc)
        self.qc_button.setEnabled(False)
        self.preview = QCheckBox("Open QC when finished")
        self.preview.setChecked(True)
        self.retrack = QCheckBox("New tracking / redraw ROIs")
        self.cleanup_button = QPushButton("Clean local cache")
        self.cleanup_button.setEnabled(False)
        self.cleanup_button.clicked.connect(self.clean_local_cache)
        for widget in (self.start_button, self.cancel_button, self.qc_button, self.preview):
            buttons.addWidget(widget)
        layout.addLayout(buttons)
        layout.addWidget(self.retrack)
        layout.addWidget(self.cleanup_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        layout.addWidget(self.log_view, 1)

    def path_row(self, layout, label, action):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit()
        row.addWidget(edit, 1)
        button = QPushButton("Browse…")
        button.clicked.connect(action)
        row.addWidget(button)
        layout.addLayout(row)
        return edit

    def select_source(self):
        if self.busy:
            return
        initial = self.source.text() or str(Path(__file__).resolve().parents[2] / "example" / "Videos")
        path = QFileDialog.getExistingDirectory(self, "Select the recording folder", initial)
        if path:
            self.source.setText(path)
            if not self.output.text():
                self.select_output()

    def select_output(self):
        if self.busy:
            return
        path = QFileDialog.getExistingDirectory(self, "Where should analyzed data be saved?", self.output.text())
        if path:
            self.output.setText(path)

    def select_python(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "DEEPLABCUT Python", self.dlc_python.text(), "Python (python.exe)")
        if path:
            self.dlc_python.setText(path)

    def select_cache(self):
        if self.busy:
            return
        path = QFileDialog.getExistingDirectory(self, "Local video cache", self.cache_root.text())
        if path:
            self.cache_root.setText(path)

    def select_model_config(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Trained DLC project config", self.model_config.text(),
                                             "DLC config (*.yaml *.yml)")
        if path:
            self.model_config.setText(path)

    def log(self, message):
        self.log_view.appendPlainText(str(message))

    def set_busy(self, busy):
        self.busy = busy
        self.start_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.qc_button.setEnabled(not busy and self.result is not None)
        self.retrack.setEnabled(not busy)
        self.cleanup_button.setEnabled(not busy and self.result is not None
                                       and self.result.session.cache_dir is not None)
        for edit in (self.source, self.output, self.dlc_python, self.cache_root, self.model_config):
            edit.setReadOnly(busy)
        self.progress.setRange(0, 0 if busy else 1)
        self.progress.setValue(0 if busy else 1)

    def task(self, function, success):
        job = Task(function, self)
        self.jobs.append(job)
        job.log.connect(self.log)
        job.result.connect(lambda value: success(value) if not self.cancelled else self.discard_cancelled_result())
        job.error.connect(self.failed)
        job.finished.connect(lambda: self.release_job(job))
        job.start()
        return job

    def release_job(self, job):
        self.jobs.remove(job)
        job.deleteLater()

    def remember_analysis_context(self):
        # Staging needs the viewer's cache lock released. Retain its data so a
        # failed replacement can restore the recording available for inspection.
        keys = ("result", "session", "output_dir", "current_tracking_path", "current_tracking_metadata",
                "inference_config", "can_refine", "aligned_session", "active_cache_root", "legacy_output")
        if self._analysis_context is None:
            self._analysis_context = {key: (hasattr(self, key), getattr(self, key, None)) for key in keys}
            self._restore_qc = bool(self.qc_windows)

    def restore_analysis_context(self):
        previous, self._analysis_context = self._analysis_context, None
        for key, (existed, value) in (previous or {}).items():
            if existed:
                setattr(self, key, value)
            elif hasattr(self, key):
                delattr(self, key)
        reopen, self._restore_qc = self._restore_qc, False
        if previous and reopen and not self.qc_windows:
            self.show_qc()

    def discard_cancelled_result(self):
        self.restore_analysis_context()
        self.set_busy(False)

    def tracking_cancelled(self):
        self.restore_analysis_context()
        self.set_busy(False)

    def dlc_unavailable(self, action, message):
        # Refinement is an optional action on an existing review. Rejecting it
        # must not turn an otherwise usable infusion review into a failed item.
        optional_review = action in {"prepare", "labels", "retrain"} and self.result is not None and self._analysis_context is None
        if self.napari_cache_context is not None:
            self.napari_cache_context.__exit__(None, None, None)
            self.napari_cache_context = None
        if optional_review:
            self._operation_outcome += 1
            self.log(message)
            self.set_busy(False)
            if not self.cancelled:
                QMessageBox.warning(self, "Tracking dependency unavailable", message)
        else:
            self.failed(message)

    def require_dlc(self, action, continuation):
        """Check only requested DLC operations, without importing DLC into Qt."""
        if self._dlc_probe_pending:
            return
        self.cancelled = False
        python = self.dlc_python.text().strip()
        if not Path(python).is_file():
            self.dlc_unavailable(action, unavailable_message(f"Python executable not found: {python or '(not selected)'}"))
            return
        self._dlc_probe_pending = True
        self.set_busy(True)
        self.log(f"Checking optional DLC environment for {action}: {python}")
        def check(log, cancel):
            try:
                check_dlc_environment(python, action, cancel)
            except DLCUnavailable as error:
                return str(error)
            return None
        def ready(error):
            self._dlc_probe_pending = False
            if error:
                self.dlc_unavailable(action, error)
                return
            try:
                continuation()
            except Exception:
                self.failed(traceback.format_exc())
        job = self.task(check, ready)
        job.finished.connect(lambda: setattr(self, "_dlc_probe_pending", False))

    def start(self):
        if self.busy:
            return
        if self.retrack.isChecked():
            self.require_dlc("track", self.start_after_dlc_check)
        else:
            self.start_ready()

    def start_after_dlc_check(self):
        configuration = self.inference_config or self.model_config.text()
        if not Path(configuration).is_file():
            self.dlc_unavailable("track", f"Trained DLC config not found: {configuration}\nExisting analyzed data remains available.")
            return
        self.set_busy(False)
        self.start_ready()

    def start_ready(self):
        if self.busy:
            return
        if not self.source.text():
            self.select_source()
        if not self.output.text():
            self.select_output()
        if not self.source.text() or not self.output.text():
            return
        folder = Path(self.source.text())
        videos = sorted(folder.glob("*_cam0.avi"))
        if not videos:
            QMessageBox.warning(self, "No cam0 video", "This folder contains no *_cam0.avi file.")
            return
        video = videos[0]
        if len(videos) > 1:
            name, ok = QInputDialog.getItem(self, "Select cam0 video", "Video", [p.name for p in videos], 0, False)
            if not ok:
                return
            video = folder / name
        details = RecordingInfoDialog(folder.name, self)
        if details.exec_() != QDialog.Accepted:
            return
        info = details.info
        output_root = Path(self.output.text()).resolve()
        cache_root = Path(self.cache_root.text()).resolve()
        if output_root == cache_root or cache_root in output_root.parents:
            QMessageBox.warning(self, "Output folder", "Choose a durable output folder outside the local cache.")
            return
        self.remember_analysis_context()
        self.close_qc_windows()  # Release the QC cache lock before staging/reopening.
        self.active_cache_root = cache_root
        self.legacy_output = output_root / folder.name
        self.cancelled = False
        self.set_busy(True)
        self.log(f"Original video: {video}\nGUI interpreter: {sys.executable}\nDLC interpreter: {self.dlc_python.text()}")

        def prepare(log, cancel):
            local_video, cache, source_identity = stage_recording(video, cache_root, info, log, cancel)
            output = reserve_session_folder(output_root, info, source_identity)
            with cache_lock(cache):
                session = load_session(local_video, log, cancel, source_identity, cache, asdict(info))
            return session, output
        self.task(prepare, self.prepared_session_ready)

    def prepared_session_ready(self, prepared):
        session, self.output_dir = prepared
        saved_model = read_json(self.output_dir / "inference_model.json", {})
        self.inference_config = None
        if saved_model.get("project_config") == self.model_config.text():
            self.inference_config = saved_model.get("config")
        self.log(f"Local video: {session.video}\nOutput: {self.output_dir}")
        self.session_ready(session)

    def session_ready(self, session):
        self.session = session
        try:
            if self.retrack.isChecked():
                self.new_tracking()
                return
            candidates, problems = tracking_candidates(self.output_dir, session, getattr(self, "legacy_output", None))
            for problem in problems:
                self.log(problem)
            if not candidates:
                self.new_tracking()
                return
            selected = 0
            if len(candidates) > 1 or candidates[0][1] is None:
                choices = [str(path) + (" [confirm already cleaned]" if meta is None else " [completed]")
                           for path, meta in candidates]
                choices.append("Run new tracking")
                label, ok = QInputDialog.getItem(self, "Existing tracking",
                                                "Select matching CLEANED tracking, or run new tracking:", choices, 0, False)
                if not ok:
                    self.tracking_cancelled()
                    return
                selected = choices.index(label)
                if selected == len(candidates):
                    self.new_tracking()
                    return
            path, metadata = candidates[selected]
            self.begin_analysis(path, metadata or dict(legacy_cleaned_selected=True, source=str(path)))
        except Exception:
            self.failed(traceback.format_exc())

    def new_tracking(self):
        self.require_dlc("track", self.new_tracking_ready)

    def new_tracking_ready(self):
        configuration = self.inference_config or self.model_config.text()
        if not Path(configuration).is_file():
            self.dlc_unavailable("track", f"Trained DLC config not found:\n{configuration}\n"
                        "Select the current model's config.yaml in the Trained DLC config field.")
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        roi_file = self.output_dir / "safe_zones.json"
        saved = read_json(roi_file, {})
        if saved.get("video_identity") == self.session.identity and not self.retrack.isChecked():
            bounds = saved["bounds"]
            self.log("Reusing saved safe zones.")
        else:
            dialog = SafeZonesDialog(self.session.video, self)
            if dialog.exec_() != QDialog.Accepted:
                self.tracking_cancelled()
                return
            bounds = dialog.bounds
            atomic_json(roi_file, dict(video_identity=self.session.identity, bounds=bounds))
        self.close_qc_windows()
        self.tracking_destination = reserve_run(self.session.cache_dir / "tracking")
        request = dict(video=str(self.session.video), destination=str(self.tracking_destination),
                       cache_dir=str(self.session.cache_dir), video_identity=self.session.identity,
                       frames=len(self.session.frames), bounds=bounds, config=configuration,
                       project_config=self.model_config.text())
        if self.inference_config:
            request["config"] = self.inference_config
            selected_model = read_json(self.output_dir / "inference_model.json", {})
            request["project_config"] = selected_model.get("project_config", self.inference_config)
            if selected_model.get("shuffle") is not None:
                request["shuffle"] = selected_model["shuffle"]
        self.launch_worker("track", request)

    def launch_worker(self, action, request):
        """Start one isolated DLC action with readable request and log files."""
        self.worker_action = action
        request_folder = reserve_run(self.session.cache_dir / "requests", prefix=action)
        request_path = request_folder / "request.json"
        atomic_json(request_path, request)
        self.worker_request_folder = request_folder
        self.worker_log = request_folder / "worker.log"
        script_name = "run_video_tracking.py" if action == "track" else "run_video_refinement.py"
        script = Path(__file__).resolve().parents[1] / script_name
        self.start_process([str(script), str(request_path)])

    def start_process(self, arguments):
        """Qt owns each child directly, including napari, for reliable lifetime handling."""
        python = Path(self.dlc_python.text())
        if not python.is_file():
            self.dlc_unavailable(self.worker_action, unavailable_message(f"Python executable not found: {python}"))
            return
        process = QProcess(self)
        self.process = process
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        env = QProcessEnvironment()
        for key, value in dlc_process_environment(self.worker_action).items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self.read_worker_log)
        process.finished.connect(self.worker_finished)
        process.errorOccurred.connect(self.process_error)
        process.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        self.log(f"Starting {self.worker_action} with {python}")
        process.start(str(python), ["-u"] + arguments)

    def read_worker_log(self):
        if self.process is None:
            return
        text = self.decoder.decode(bytes(self.process.readAllStandardOutput()))
        if text:
            self.log(text.rstrip())
            with self.worker_log.open("a", encoding="utf-8") as stream:
                stream.write(text)

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            process, self.process = self.process, None
            if process:
                process.deleteLater()
            if self.napari_cache_context is not None:
                self.napari_cache_context.__exit__(None, None, None)
                self.napari_cache_context = None
            self.dlc_unavailable(self.worker_action, unavailable_message("Could not start the selected DLC Python process."))

    def worker_finished(self, exit_code, exit_status):
        self.read_worker_log()
        process, self.process = self.process, None
        if process:
            process.deleteLater()
        if self.napari_cache_context is not None:
            self.napari_cache_context.__exit__(None, None, None)
            self.napari_cache_context = None
        if self.cancelled:
            self.log("Operation cancelled. Incomplete results will not be reused.")
            self.discard_cancelled_result()
            return
        if exit_code != 0 or exit_status != QProcess.NormalExit:
            self.failed(f"{self.worker_action} failed (exit {exit_code}). Previous tracking remains available.\nLog: {self.worker_log}")
            return
        try:
            if self.worker_action in ("prepare", "labels", "retrain"):
                self.save_worker_log(self.log, lambda: False)
            if self.worker_action == "track":
                self.task(self.publish_worker_tracking, self.tracking_published)
            elif self.worker_action == "prepare":
                self.prepared_refinement = read_json(self.refinement_destination / "complete.json")
                if not self.prepared_refinement:
                    raise ValueError("Refinement preparation did not complete.")
                self.open_napari()
            elif self.worker_action == "labels":
                self.offer_retraining()
            elif self.worker_action == "retrain":
                trained = read_json(self.training_destination / "complete.json", {})
                if not trained.get("trained"):
                    raise ValueError("Training/evaluation did not complete; retaining previous model selection.")
                self.inference_config = trained["project_config"]
                atomic_json(self.output_dir / "inference_model.json",
                            dict(config=self.inference_config, project_config=self.inference_config,
                                 shuffle=self.prepared_refinement["shuffle"]))
                self.log("Training and evaluation completed. Tracking again with the new model.")
                self.new_tracking()
        except Exception:
            self.failed(traceback.format_exc())

    def publish_worker_tracking(self, log, cancel):
        with cache_lock(self.session.cache_dir):
            path, metadata = publish_tracking(self.tracking_destination, self.output_dir, log, cancel)
            self.save_worker_log(log, cancel)
        return path, metadata

    def save_worker_log(self, log, cancel):
        destination = reserve_run(self.output_dir / "requests", prefix=self.worker_action)
        for source in self.worker_request_folder.iterdir():
            if source.is_file():
                copy_verified(source, destination / source.name, log, cancel)
        action_folder = None
        if self.worker_action == "prepare":
            action_folder = self.refinement_destination
        elif self.worker_action == "retrain":
            action_folder = self.training_destination
        if action_folder:
            for name in ("complete.json", "inference_config.yaml", "project_before_training.yaml"):
                if (action_folder / name).is_file():
                    copy_verified(action_folder / name, destination / name, log, cancel)

    def tracking_published(self, tracking):
        path, metadata = tracking
        self.begin_analysis(path, metadata)

    def refine_tracking(self):
        """Prepare this QC's raw tracking for human correction in napari."""
        if self.busy or not self.can_refine:
            return
        self.require_dlc("prepare", self.refine_tracking_ready)

    def refine_tracking_ready(self):
        metadata = read_json(self.current_tracking_path.parent / "complete.json", {})
        project = metadata.get("project_config") or metadata.get("config")
        if not project or not Path(project).is_file():
            self.dlc_unavailable("prepare", "Refinement requires the original DLC project config on this PC.\n"
                                 "Existing analyzed data can still be opened and previewed.")
            return
        self.close_qc_windows()
        self.cancelled = False
        self.set_busy(True)
        try:
            self.refinement_destination = reserve_run(self.session.cache_dir / "refinement", "prepare")
            request = dict(action="prepare", video=str(self.session.video),
                           tracking_run=str(self.current_tracking_path.parent),
                           destination=str(self.refinement_destination), cache_dir=str(self.session.cache_dir))
            self.launch_worker("prepare", request)
        except Exception:
            self.failed(traceback.format_exc())

    def open_napari(self):
        self.require_dlc("labels", self.open_napari_ready)

    def open_napari_ready(self):
        if not Path(self.prepared_refinement["labeled_folder"]).is_dir():
            self.dlc_unavailable("labels", "Saved label folder is unavailable on this PC. Existing analyzed data remains available.")
            return
        self.worker_action = "labels"
        context = ExitStack()
        try:
            context.enter_context(cache_lock(self.session.cache_dir))
            context.enter_context(cache_lock(self.prepared_refinement["project_folder"]))
        except Exception:
            context.close()
            raise
        self.napari_cache_context = context
        self.cancel_button.setEnabled(False)
        self.log("In napari: correct points, save CollectedData, then close the window. "
                 "Delete a point only when it is genuinely not visible.")
        self.start_process(["-m", "whisker_dlc.refine_launch", self.prepared_refinement["labeled_folder"]])

    def offer_retraining(self):
        answer = QMessageBox.question(self, "Refinement saved",
                                      "Merge labels, retrain, and evaluate the DLC model now?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            self.log("Labels retained. Retraining skipped; existing analysis is unchanged.")
            self.set_busy(False)
            return
        self.require_dlc("retrain", self.retrain_ready)

    def retrain_ready(self):
        required = [Path(self.prepared_refinement["project_config"]),
                    self.refinement_destination / "complete.json", self.current_tracking_path.parent / "model_config.yaml"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.dlc_unavailable("retrain", "Training requires the saved refinement and model files:\n" + "\n".join(missing))
            return
        # A saved inference config selects the old iteration if training fails or
        # is cancelled after DLC has advanced the live project's iteration.
        self.inference_config = str(self.current_tracking_path.parent / "model_config.yaml")
        atomic_json(self.output_dir / "inference_model.json",
                    dict(config=self.inference_config, project_config=self.prepared_refinement["project_config"],
                         shuffle=self.prepared_refinement["shuffle"]))
        self.training_destination = reserve_run(self.session.cache_dir / "refinement", "train")
        request = dict(action="retrain", prepared_manifest=str(self.refinement_destination / "complete.json"),
                       destination=str(self.training_destination), cache_dir=str(self.session.cache_dir))
        self.cancel_button.setEnabled(True)
        self.launch_worker("retrain", request)

    def begin_analysis(self, path, metadata):
        if self.session.cache_dir and Path(self.session.cache_dir) in Path(path).parents:
            self.task(lambda log, cancel: publish_tracking(Path(path).parent, self.output_dir, log, cancel),
                      self.tracking_published)
            return
        self.current_tracking_path = Path(path)
        self.current_tracking_metadata = metadata
        self.can_refine = bool(self.session.cache_dir and metadata.get("raw_file")
                               and (Path(path).parent / "model_config.yaml").is_file())
        def work(log, cancel):
            log(f"Validating and analyzing tracking: {path}")
            expected_local = self.session.local_identity or self.session.identity
            if video_identity(self.session.video) != expected_local:
                raise ValueError("Local video changed after validation.")
            tracking = validate_tracking(path, self.session)
            result = analyze_session(self.session, tracking, metadata.get("cleanup"))
            self.output_dir.mkdir(parents=True, exist_ok=True)
            save_result(result, self.output_dir, path, metadata, cancel)
            return result
        self.task(work, self.analysis_ready)

    def analysis_ready(self, result):
        self.close_qc_windows()
        self._analysis_context = None
        self._restore_qc = False
        self.result = result
        self.set_busy(False)
        self.qc_button.setEnabled(True)
        self.log(f"Analysis saved: {result.output}")
        if self.preview.isChecked():
            self.show_qc()

    def show_qc(self):
        if self.result is None:
            return
        try:
            if self.result.session.cache_dir and self.qc_cache_context is None:
                context = cache_lock(self.result.session.cache_dir)
                context.__enter__()
                self.qc_cache_context = context
            qc = VideoQC(self.result, self)
            qc.refine_requested.connect(self.refine_tracking)
            self.qc_windows.append(qc)
            qc.setAttribute(Qt.WA_DeleteOnClose)
            qc.destroyed.connect(partial(self.forget_qc, qc))
            qc.show()
            qc.raise_()
            qc.activateWindow()
        except Exception:
            # A failed viewer construction must not leave the cache locked when
            # no QC window is using it (for example, if the video cannot open).
            if not self.qc_windows:
                self.release_qc_cache()
            self.failed(traceback.format_exc())

    def forget_qc(self, window, *_):
        if window in self.qc_windows:
            self.qc_windows.remove(window)
        if not self.qc_windows:
            self.release_qc_cache()

    def release_qc_cache(self):
        if self.qc_cache_context is not None:
            self.qc_cache_context.__exit__(None, None, None)
            self.qc_cache_context = None

    def close_qc_windows(self):
        for window in list(self.qc_windows):
            window.close()
        self.release_qc_cache()

    def clean_local_cache(self):
        if self.busy or self.result is None or not self.result.session.cache_dir:
            return
        cache = self.result.session.cache_dir
        answer = QMessageBox.question(self, "Clean this session's local cache",
                                      f"Remove cached video and temporary files from:\n{cache}\n\n"
                                      "Saved analysis, server recordings, and DLC project videos are retained.",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.close_qc_windows()
        self.cancelled = False
        self.set_busy(True)
        self.cancel_button.setEnabled(False)
        cache_root = getattr(self, "active_cache_root", Path(self.cache_root.text()))
        self.task(lambda log, cancel: cleanup_cache(cache, cache_root, self.output_dir), self.cache_cleaned)

    def cache_cleaned(self, _):
        self.result = None
        self.can_refine = False
        self.set_busy(False)
        self.log("Removed this session's cached video and temporary work. "
                 "The video can be copied again from its original recording folder.")

    def failed(self, error):
        self._operation_outcome += 1
        self.restore_analysis_context()
        self.log(error)
        self.set_busy(False)
        if not self.cancelled:
            QMessageBox.warning(self, "Video analysis stopped", error)

    def cancel(self):
        if self.worker_action == "labels" and self.process and self.process.state() != QProcess.NotRunning:
            self.log("Save and close napari to finish refinement before leaving this session.")
            return
        self.cancelled = True
        self.cancel_button.setEnabled(False)
        for job in self.jobs:
            job.requestInterruption()
        if self.process and self.process.state() != QProcess.NotRunning:
            self.process.kill()
        self.log("Cancelling…")

    def closeEvent(self, event):
        running = any(job.isRunning() for job in self.jobs)
        running |= self.process is not None and self.process.state() != QProcess.NotRunning
        if running:
            self.cancel()
            event.ignore()
            if self.worker_action == "labels":
                return
            if not self.close_pending:
                self.close_pending = True
                self.close_timer = QTimer(self)
                self.close_timer.setInterval(100)
                self.close_timer.timeout.connect(self.close)
                self.close_timer.start()
            return
        if self.close_pending:
            self.close_timer.stop()
        self.close_qc_windows()
        super().closeEvent(event)

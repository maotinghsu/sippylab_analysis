"""Synchronized group QC with reversible, group-only pupil blink editing."""
from PyQt5.QtCore import Qt, QByteArray, pyqtSignal
from PyQt5.QtGui import QPainterPath, QColor
from PyQt5.QtWidgets import (QPushButton, QMenu, QDockWidget, QHBoxLayout, QFileDialog,
                            QMessageBox, QScrollArea, QGraphicsPathItem)
from pathlib import Path
import numpy as np
import pyqtgraph as pg

from .infusion_gui import InfusionQC
from .infusion_figure_gui import DockWorkspace
from .infusion_pupil_cleanup_gui import PupilBlinkEditor
from .infusion_pupil_cleanup import mask_runs
from .infusion_group_pupil import interpolation_overlay


class GroupTrackingPreview(InfusionQC):
    pupil_cleanup_changed = pyqtSignal(object)

    def __init__(self, session, settings, parent=None, video_path=None, validator=None, row=None):
        super().__init__(session, parent, video_path, embedded=False, read_only=True)
        self.validator = validator
        signal_order = [name for name in ("vm", "lfp", "pupil", "whisker", "face", "piezo") if name in self.plots]
        self.workspace = DockWorkspace(settings, "tracking_popup_"+"_".join(signal_order), self)
        self.rows.hide()
        self.workspace_scroll = QScrollArea()
        self.workspace_scroll.setWidgetResizable(True)
        self.workspace_scroll.setWidget(self.workspace)
        self.qc_content.insertWidget(0, self.workspace_scroll)
        video = self.workspace.add_panel("Video", self.video_canvas)
        previous = None
        for name in signal_order:
            plot = self.plots[name]
            plot.setMinimumHeight(110)
            plot.setTitle(None)
            if name != "piezo":
                plot.hideAxis("bottom")
            dock = self.workspace.add_panel(name.upper(), plot)
            if previous is None:
                self.workspace.splitDockWidget(video, dock, Qt.Horizontal)
            else:
                self.workspace.splitDockWidget(previous, dock, Qt.Vertical)
            previous = dock
        self.pupil_editor = PupilBlinkEditor(session, settings, row, validator, self)
        editor_scroll = QScrollArea()
        editor_scroll.setWidgetResizable(True)
        editor_scroll.setWidget(self.pupil_editor)
        editor_scroll.setMinimumWidth(390)
        blink_dock = self.workspace.add_panel('Pupil blink cleanup', editor_scroll)
        self.workspace.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea)
        self.workspace.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.workspace.addDockWidget(Qt.RightDockWidgetArea, blink_dock)
        blink_dock.setMaximumWidth(540)
        plot = self.plots['pupil']
        self.pupil_original = plot.plot(pen=pg.mkPen('#aaaaaa', width=1))
        self.pupil_fill = plot.plot(pen=pg.mkPen('#00d5ed', width=2, style=Qt.DashLine))
        self.pupil_removal = QGraphicsPathItem()
        self.pupil_removal.setBrush(QColor(50, 160, 220, 45))
        self.pupil_removal.setPen(pg.mkPen(None))
        self.pupil_removal.setZValue(-9)
        plot.addItem(self.pupil_removal, ignoreBounds=True)
        self.blink_selection = pg.LinearRegionItem([self.times[0], min(self.times[-1], self.times[0]+.5)],
            bounds=(self.times[0], self.times[-1]), brush=(0, 210, 230, 30))
        self.blink_selection.setZValue(20)
        plot.addItem(self.blink_selection)
        self.blink_selection.hide()
        self.blink_selection.sigRegionChanged.connect(
            lambda: self.pupil_editor.set_selection(*self.blink_selection.getRegion()))
        self.pupil_editor.set_selection(*self.blink_selection.getRegion())
        self.pupil_editor.selection_requested.connect(self.toggle_blink_selection)
        self.pupil_editor.interval_selected.connect(self.select_blink)
        self.pupil_editor.previewed.connect(self.render_pupil_cleanup)
        self.pupil_editor.applied.connect(self.pupil_cleanup_changed)
        self.pupil_editor.overlay_changed.connect(self.render_pupil_cleanup)
        plot.getViewBox().sigYRangeChanged.connect(self.draw_pupil_removal)
        self.render_pupil_cleanup()
        # PNG captures the complete viewer; keep its individual panels inside it.
        for dock in self.workspace.docks:
            dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable)
        menu_button = QPushButton("Panels", self)
        menu = QMenu(menu_button)
        for dock in self.workspace.docks:
            menu.addAction(dock.toggleViewAction())
        menu.addAction("Reset layout", self.workspace.reset_layout)
        menu_button.setMenu(menu)
        bar = QHBoxLayout()
        bar.addWidget(menu_button)
        self.snapshot_button = QPushButton("Save current combined QC view as PNG...", self)
        self.snapshot_button.clicked.connect(self.save_snapshot)
        bar.addWidget(self.snapshot_button)
        bar.addStretch()
        self.layout().insertLayout(0, bar)
        self.workspace.finish()
        geometry = settings.store.value("workspace_layouts_v1/tracking_geometry")
        if geometry:
            self.restoreGeometry(QByteArray.fromBase64(str(geometry).encode("ascii")))

    def draw_traces(self, *_):
        super().draw_traces()
        if hasattr(self, 'pupil_editor'):
            self.render_pupil_cleanup()

    def render_pupil_cleanup(self, *_):
        data = self.pupil_editor.display_data
        field = 'pupil_px' if self.units.currentIndex() == 1 else 'pupil_z'
        def draw(curve, values):
            connections = data['connections'].copy()
            connections[:-1] &= np.isfinite(values[:-1]) & np.isfinite(values[1:])
            curve.setData(data['ws_time_s'], values, connect=connections, autoDownsample=False)
        draw(self.curves['pupil'], data[field])
        draw(self.pupil_original, data['original_'+field])
        self.pupil_original.setVisible(self.pupil_editor.original.isChecked())
        draw(self.pupil_fill, interpolation_overlay(data[field], data['interpolated_'+field]))
        if 'eye_closed' in data:
            closed = np.asarray(data['eye_closed'], dtype=bool)
            changes = np.diff(np.r_[False, closed, False].astype(int))
            self.closed_spans = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
            self.update_closure()
        if hasattr(self, 'pupil_p_spin'):
            active_p = self.pupil_editor.active_pupil_close_p()
            if abs(self.pupil_p_spin.value() - active_p) > 1e-6:
                self.pupil_p_spin.blockSignals(True)
                self.pupil_p_spin.setValue(active_p)
                self.pupil_p_spin.blockSignals(False)
                if self.frame >= 0:
                    self.seek(self.frame, force=True)
        self.draw_pupil_removal()

    def draw_pupil_removal(self, *_):
        data = self.pupil_editor.display_data
        bottom, top = self.plots['pupil'].getViewBox().viewRange()[1]
        path = QPainterPath()
        times = data['ws_time_s']
        for first, last in mask_runs(data['removed']):
            # Split shading at camera gaps too; never imply a filled acquisition gap.
            breaks = np.r_[first, np.flatnonzero(data['gaps'][first+1:last])+first+1, last]
            for a, b in zip(breaks[:-1], breaks[1:]):
                end = times[b] if b < len(times) and not data['gaps'][b] else times[b-1]
                path.addRect(float(times[a]), bottom, float(end-times[a]), top-bottom)
        self.pupil_removal.setPath(path)

    def select_blink(self, start, end):
        if start >= end:
            return
        margin = max(.5, end-start)
        self.plots['pupil'].setXRange(start-margin, end+margin, padding=0)
        self.blink_selection.setRegion((start, end))
        self.pupil_editor.select.setChecked(True)

    def toggle_blink_selection(self, enabled):
        if enabled:
            left, right = self.plots['pupil'].getViewBox().viewRange()[0]
            start, end = self.blink_selection.getRegion()
            if end < left or start > right:
                left, right = max(left, self.times[0]), min(right, self.times[-1])
                if left < right:
                    center, width = (left+right)/2, min(.5, (right-left)/2)
                    self.blink_selection.setRegion((center-width/2, center+width/2))
        self.blink_selection.setVisible(enabled)

    def save_snapshot(self):
        self.pause()
        try:
            if self.pupil_editor.has_draft():
                raise ValueError('Apply or Reset the pupil blink edits before saving a QC snapshot.')
            if self.validator:
                self.validator()
            path, _ = QFileDialog.getSaveFileName(self, "Save current tracking view", "tracking.png", "PNG (*.png)")
            if not path:
                return
            if self.validator:
                self.validator()
            if not Path(path).suffix:
                path += ".png"
            if not self.grab().save(path, "PNG"):
                raise OSError(f"Could not save {path}")
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Tracking snapshot", str(error))

    def closeEvent(self, event):
        self.workspace.settings.store.setValue("workspace_layouts_v1/tracking_geometry",
                                               bytes(self.saveGeometry().toBase64()).decode("ascii"))
        self.workspace.save_layout()
        super().closeEvent(event)

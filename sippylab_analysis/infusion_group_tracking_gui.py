"""Movable panels for the group's read-only synchronized video popup."""
from PyQt5.QtCore import Qt, QByteArray
from PyQt5.QtWidgets import QPushButton, QMenu, QDockWidget, QHBoxLayout, QFileDialog, QMessageBox
from pathlib import Path

from .infusion_gui import InfusionQC
from .infusion_figure_gui import DockWorkspace


class GroupTrackingPreview(InfusionQC):
    def __init__(self, session, settings, parent=None, video_path=None, validator=None):
        super().__init__(session, parent, video_path, embedded=False, read_only=True)
        self.validator = validator
        signal_order = [name for name in ("vm", "lfp", "pupil", "whisker", "face", "piezo") if name in self.plots]
        self.workspace = DockWorkspace(settings, "tracking_popup_"+"_".join(signal_order), self)
        self.rows.hide()
        self.qc_content.insertWidget(0, self.workspace)
        video = self.workspace.add_panel("Video", self.video_canvas)
        previous = None
        for name in signal_order:
            plot = self.plots[name]
            plot.setTitle(None)
            if name != "piezo":
                plot.hideAxis("bottom")
            dock = self.workspace.add_panel(name.upper(), plot)
            if previous is None:
                self.workspace.splitDockWidget(video, dock, Qt.Horizontal)
            else:
                self.workspace.splitDockWidget(previous, dock, Qt.Vertical)
            previous = dock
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

    def save_snapshot(self):
        self.pause()
        try:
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

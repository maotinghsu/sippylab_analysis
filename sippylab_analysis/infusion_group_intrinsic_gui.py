"""Cell-level saved-test browsers embedded in the infusion group window."""
from copy import deepcopy

from .infusion_figure_gui import FigurePopup, dockify
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
                            QPushButton, QPlainTextEdit)

from .infusion_group_intrinsic import load_saved_cell_test, saved_test_figure, test_summary
from .infusion_group_traces import check_source


def cell_identity(row):
    return tuple(row.get(k) for k in ("path", "file_size", "file_mtime_ns", "raw_cell_id")) if row else None


class SavedCellTestPreview(QWidget):
    def __init__(self, kind, owner):
        super().__init__(owner)
        self.kind, self.owner = kind, owner
        self.rows, self.data, self.figure = [], None, None
        self.generation = 0
        self.popup = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        note = QLabel("Browse saved cell tests before or after group analysis. Values and QC decisions are read-only. "
                      "Use Preview / Save figure to adjust and export the figure.")
        note.setWordWrap(True)
        root.addWidget(note)
        source_controls = QHBoxLayout()
        root.addLayout(source_controls)
        self.dataset, self.cell = QComboBox(), QComboBox()
        self.dataset.setMinimumContentsLength(35)
        source_controls.addWidget(QLabel("Dataset / revision"))
        source_controls.addWidget(self.dataset, 2)
        source_controls.addWidget(QLabel("Raw cell"))
        source_controls.addWidget(self.cell, 1)
        self.load_button = QPushButton("Load saved tests")
        source_controls.addWidget(self.load_button)
        sweep_controls = QHBoxLayout()
        root.addLayout(sweep_controls)
        self.recording, self.sweep, self.view = QComboBox(), QComboBox(), QComboBox()
        for label, combo in (("Recording", self.recording), ("Sweep", self.sweep), ("View", self.view)):
            sweep_controls.addWidget(QLabel(label))
            sweep_controls.addWidget(combo, 1)
        self.view.addItem("Sweep traces", "sweep")
        if kind == "intrinsic":
            self.view.addItem("Saved F–I (all cell sweeps)", "fi")
        self.status = QLabel("Load a dataset to browse saved cell tests.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        root.addWidget(self.summary)
        self.plot_layout = QVBoxLayout()
        root.addLayout(self.plot_layout, 1)
        owner.edit_controls.extend((self.dataset, self.cell, self.load_button, self.recording, self.sweep, self.view))
        self.dataset.currentIndexChanged.connect(self.dataset_changed)
        self.cell.currentIndexChanged.connect(self.cell_changed)
        self.recording.currentIndexChanged.connect(self.recording_changed)
        self.sweep.currentIndexChanged.connect(self.draw)
        self.view.currentIndexChanged.connect(self.draw)
        self.load_button.clicked.connect(self.load)
        self.preview_button = QPushButton("Preview / Save figure...")
        self.preview_button.clicked.connect(self.open_figure)
        self.plot_layout.addWidget(self.preview_button)
        if kind == "intrinsic":
            self.view.addItem("Overlay all saved sweeps", "overlay")
            self.overlay_button = QPushButton("Preview / Save all sweeps...")
            self.overlay_button.clicked.connect(self.open_overlay)
            self.plot_layout.addWidget(self.overlay_button)
        self.workspace = dockify(root, owner.settings, kind, (self.plot_layout,))

    def clear_plot(self):
        if self.popup is not None:
            self.popup.invalidate()
        if self.figure is not None:
            self.figure.clear()
            self.figure = None

    def open_overlay(self):
        self.view.setCurrentIndex(self.view.findData("overlay"))
        self.draw()
        self.open_figure()

    def open_figure(self):
        if self.figure is None or self.data is None:
            self.status.setText("Load saved tests before opening a figure.")
            return
        try:
            check_source(self.data["source"])
        except (ValueError, OSError) as error:
            self.clear_data()
            self.owner.show_error(str(error))
            return
        if self.popup is None:
            self.popup = FigurePopup(self.owner.settings, self.owner.figure_layout_changed, self.owner)
        source = dict(self.data["source"])
        title = f"{source['mouse_id']} / neuron {source['raw_cell_id']} | {self.kind} | {self.recording.currentText()} / {self.sweep.currentText()}"
        if self.view.currentData() == "overlay":
            title = f"{source['mouse_id']} / neuron {source['raw_cell_id']} | All saved characterization sweeps"
        self.popup.set_figure(self.figure, self.kind+"|"+str(self.view.currentData()), title,
                              lambda: check_source(source))
        self.popup.show()
        self.popup.raise_()

    def clear_data(self):
        self.generation += 1
        self.data = None
        for combo in (self.recording, self.sweep):
            combo.blockSignals(True)
            combo.clear()
            combo.blockSignals(False)
        self.summary.clear()
        self.clear_plot()

    def set_catalog(self, rows):
        previous = self.dataset.currentData()
        self.rows = [dict(row) for row in rows if row.get("raw_cell_id") is not None]
        self.dataset.blockSignals(True)
        self.dataset.clear()
        for path in dict.fromkeys(row["path"] for row in self.rows):
            row = next(row for row in self.rows if row["path"] == path)
            self.dataset.addItem(f"{row['mouse_id']} | {path}", path)
            self.dataset.setItemData(self.dataset.count()-1, path, Qt.ToolTipRole)
        index = self.dataset.findData(previous)
        if index >= 0:
            self.dataset.setCurrentIndex(index)
        self.dataset.blockSignals(False)
        self.dataset_changed()

    def dataset_changed(self, *_):
        previous = self.cell.currentData()
        previous = previous.get("raw_cell_id") if previous else None
        self.cell.blockSignals(True)
        self.cell.clear()
        seen = set()
        for row in self.rows:
            raw = row["raw_cell_id"]
            if row["path"] == self.dataset.currentData() and raw not in seen:
                seen.add(raw)
                self.cell.addItem(f"{raw} | {row.get('cell_type', '')}", row)
                if raw == previous:
                    self.cell.setCurrentIndex(self.cell.count()-1)
        self.cell.blockSignals(False)
        self.cell_changed()

    def cell_changed(self, *_):
        self.clear_data()
        row = self.cell.currentData()
        self.status.setText(
            f"Selected raw cell {row['raw_cell_id']}. Click Load saved tests."
            if row else "No patched cells in the loaded datasets. These tests are not applicable to LFP-only recordings.")

    def load(self, *_):
        if self.owner.worker is not None:
            return
        row = deepcopy(self.cell.currentData())
        if row is None:
            return
        self.clear_data()
        generation = self.generation
        self.status.setText("Loading saved cell tests…")

        def ready(data):
            if generation != self.generation or cell_identity(row) != cell_identity(self.cell.currentData()):
                return
            try:
                check_source(row)
            except (ValueError, OSError) as error:
                self.status.setText(str(error))
                self.owner.show_error(str(error))
                return
            self.data = data
            self.recording.blockSignals(True)
            self.recording.clear()
            self.recording.addItems(list(data["recordings"]))
            self.recording.blockSignals(False)
            self.status.setText("Saved tests loaded. Summary values and sweep decisions have not been recalculated."
                               if data["recordings"] else "No saved recordings for this test; inspect the saved summary / skip reason below.")
            self.recording_changed()

        def work(log, cancel):
            return load_saved_cell_test(row, self.kind, cancel)

        def failed(message):
            if generation == self.generation:
                self.clear_data()
                self.status.setText(message.splitlines()[-1])

        self.owner.task(work, ready, failed)

    def recording_changed(self, *_):
        self.sweep.blockSignals(True)
        self.sweep.clear()
        if self.data is not None:
            self.sweep.addItems(list(self.data["recordings"].get(self.recording.currentText(), {}).get("sweeps", {})))
        self.sweep.blockSignals(False)
        self.draw()

    def draw(self, *_):
        self.clear_plot()
        if self.data is None:
            return
        try:
            check_source(self.data["source"])
            recording, sweep = self.recording.currentText(), self.sweep.currentText()
            self.summary.setPlainText(test_summary(self.data, recording, sweep))
            self.figure = saved_test_figure(self.data, recording, sweep, self.view.currentData())
        except (ValueError, OSError) as error:
            self.clear_data()
            self.status.setText(str(error))
            self.owner.show_error(str(error))
            return
        if self.popup is not None and self.popup.isVisible():
            self.open_figure()

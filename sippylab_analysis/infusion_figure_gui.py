"""Popup figure editor and persistent movable application panels."""
from copy import deepcopy
from pathlib import Path
import hashlib

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt5.QtCore import Qt, QByteArray, QTimer
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QDoubleSpinBox, QSpinBox, QComboBox, QCheckBox, QScrollArea,
    QFileDialog, QMessageBox, QDockWidget, QMenu, QGroupBox, QTableWidget, QPlainTextEdit,
    QTabWidget)

from .infusion_figure_layout import (prepare_figure, capture_layout, apply_layout,
    figure_legends, save_exact_figure)


class DockWorkspace(QMainWindow):
    """A QWidget-hosted dock area, with state stored outside the repository."""
    def __init__(self, settings, key, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Widget)
        self.settings, self.key, self.docks = settings, key, []
        self.setDockNestingEnabled(True)
        self._default_state = None

    def add_panel(self, title, widget):
        dock = QDockWidget(title, self)
        dock.setObjectName(f"panel_{len(self.docks)}")
        dock.setWidget(widget)
        self.addDockWidget(Qt.TopDockWidgetArea, dock)
        if self.docks:
            self.splitDockWidget(self.docks[-1], dock, Qt.Vertical)
        self.docks.append(dock)
        return dock

    def finish(self):
        self._default_state = self.saveState()
        value = self.settings.store.value("workspace_layouts_v1/"+self.key)
        if value:
            self.restoreState(QByteArray.fromBase64(str(value).encode("ascii")))

    def save_layout(self):
        self.settings.store.setValue("workspace_layouts_v1/"+self.key,
                                     bytes(self.saveState().toBase64()).decode("ascii"))
        self.settings.store.sync()

    def reset_layout(self):
        if self._default_state is not None:
            self.restoreState(self._default_state)
        for dock in self.docks:
            dock.setFloating(False)
            dock.show()
        self.save_layout()


def dockify(layout, settings, key, fixed_layouts=()):
    """Retain widget identities/connections while moving logical sections into docks."""
    host = DockWorkspace(settings, key)
    controls = QWidget()
    controls_layout = QVBoxLayout(controls)
    panels, fixed = [], []
    while layout.count():
        item = layout.takeAt(0)
        widget, child = item.widget(), item.layout()
        if child is not None:
            child.setParent(None)
        if child in fixed_layouts:
            fixed.append(child)
        elif widget is not None and isinstance(widget, (QGroupBox, QTableWidget, QPlainTextEdit, QTabWidget)):
            title = (widget.title() if isinstance(widget, QGroupBox) else
                     "Recordings / results" if isinstance(widget, QTableWidget) else
                     "Summary" if isinstance(widget, QPlainTextEdit) else "Figure selection")
            panels.append((title, widget))
        elif child is not None:
            controls_layout.addLayout(child)
        elif widget is not None:
            controls_layout.addWidget(widget)
    bar = QHBoxLayout()
    menu_button = QPushButton("Panels")
    menu = QMenu(menu_button)
    menu_button.setMenu(menu)
    reset = QPushButton("Reset layout")
    reset.clicked.connect(host.reset_layout)
    bar.addWidget(menu_button)
    bar.addWidget(reset)
    bar.addStretch()
    layout.addLayout(bar)
    for child in fixed:
        layout.addLayout(child)
    if controls_layout.count():
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        host.add_panel("Controls", scroll)
    for title, widget in panels:
        host.add_panel(title, widget)
    for dock in host.docks:
        menu.addAction(dock.toggleViewAction())
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setWidget(host)
    host.scroll_area = scroll
    layout.addWidget(scroll, 1)
    host.finish()
    return host


class FigureToolbar(NavigationToolbar2QT):
    def __init__(self, canvas, parent, save_callback):
        self._disposed = False
        # Inserting this toolbar into a layout changes its Qt parent to the body.
        self._save_callback = save_callback
        super().__init__(canvas, parent)

    def save_figure(self, *args):
        if not self._disposed:
            self._save_callback()

    def set_message(self, message):
        if not self._disposed:
            super().set_message(message)

    def dispose(self):
        """Matplotlib callbacks outlive Qt children, especially on reused figures."""
        self._disposed = True
        self._save_callback = None
        for name in ("_id_press", "_id_release", "_id_drag"):
            self.canvas.mpl_disconnect(getattr(self, name, None))
        for name in ("_pan_info", "_zoom_info"):
            info = getattr(self, name, None)
            if info is not None:
                self.canvas.mpl_disconnect(info.cid)
                setattr(self, name, None)
        if self.canvas.widgetlock.isowner(self):
            self.canvas.widgetlock.release(self)
        self.canvas.toolbar = None


class FigureCanvas(FigureCanvasQTAgg):
    def resizeEvent(self, event):
        # Qt's integer viewport pixels must not round the requested export inches.
        inches = self.figure.get_size_inches().copy()
        super().resizeEvent(event)
        self.figure.set_size_inches(inches, forward=False)


class FigurePopup(QMainWindow):
    def __init__(self, settings, changed=None, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.Window, True)
        self.resize(1150, 850)
        self.settings, self.changed = settings, changed
        self.figure = self.canvas = self.toolbar = None
        self.validator = None
        self.config = self.defaults = None
        self._updating = False
        self._drag = None
        self._callback_ids = []
        self._window_key = None
        self.body = QWidget()
        self.setCentralWidget(self.body)
        self.root = QVBoxLayout(self.body)
        self.identity = QLabel()
        self.identity.setWordWrap(True)
        self.root.addWidget(self.identity)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.root.addWidget(self.scroll, 1)
        editor = QWidget()
        form = QFormLayout(editor)
        self.width, self.height = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.width, self.height):
            spin.setRange(1, 40)
            spin.setDecimals(2)
            spin.valueChanged.connect(self.size_changed)
        self.dpi = QSpinBox()
        self.dpi.setRange(72, 1200)
        self.dpi.setValue(300)
        self.dpi.valueChanged.connect(self.size_changed)
        form.addRow("Figure width (in)", self.width)
        form.addRow("Figure height (in)", self.height)
        form.addRow("Export DPI", self.dpi)
        self.zoom = QSpinBox()
        self.zoom.setRange(20, 200)
        self.zoom.setValue(100)
        self.zoom.valueChanged.connect(self.resize_canvas)
        form.addRow("Preview zoom (%)", self.zoom)
        fit = QPushButton("Fit figure to window")
        fit.clicked.connect(self.fit_preview)
        form.addRow(fit)
        self.elements = QComboBox()
        self.elements.currentIndexChanged.connect(self.element_changed)
        form.addRow("Panel / annotation", self.elements)
        self.geometry = []
        for label in ("Left / X", "Bottom / Y", "Width", "Height"):
            spin = QDoubleSpinBox()
            spin.setRange(0, 1)
            spin.setDecimals(4)
            spin.setSingleStep(.01)
            spin.valueChanged.connect(self.position_changed)
            self.geometry.append(spin)
            form.addRow(label, spin)
        self.edit = QCheckBox("Drag selected panel / annotation")
        form.addRow(self.edit)
        note = QLabel("Positions are fractions of the figure. Drag near a panel's lower-right corner to resize. "
                      "Window resizing leaves export dimensions unchanged. Layouts are remembered for this figure type.")
        note.setWordWrap(True)
        form.addRow(note)
        reset = QPushButton("Reset figure layout")
        reset.clicked.connect(self.reset_layout)
        self.save_button = QPushButton("Save figure…")
        self.save_button.clicked.connect(self.save_figure)
        form.addRow(reset)
        form.addRow(self.save_button)
        self.editor_dock = QDockWidget("Figure size and panel layout", self)
        self.editor_dock.setObjectName("figure_layout_editor")
        self.editor_dock.setWidget(editor)
        self.addDockWidget(Qt.RightDockWidgetArea, self.editor_dock)
        self.resizeDocks([self.editor_dock], [330], Qt.Horizontal)
        self.menuBar().addMenu("Panels").addAction(self.editor_dock.toggleViewAction())
        self._default_window_state = self.saveState()
        self.invalidate()

    def set_figure(self, fig, family, title, validator=None):
        self.save_window_layout()
        self.invalidate()
        self.validator = validator
        self.figure = fig
        self.canvas = FigureCanvas(fig)
        if not hasattr(fig, "_default_layout"):
            prepare_figure(fig, family, self.settings.load_figure_layouts())
        else:
            apply_layout(fig, self.settings.load_figure_layouts().get(fig._layout_key))
        window_key = "figure_windows_v1/"+hashlib.sha256(fig._layout_key.encode()).hexdigest()
        if window_key != self._window_key:
            self._window_key = window_key
            self.restoreState(self._default_window_state)
            for suffix, restore in (("geometry", self.restoreGeometry), ("state", self.restoreState)):
                saved = self.settings.store.value(window_key+"/"+suffix)
                if saved:
                    restore(QByteArray.fromBase64(str(saved).encode("ascii")))
        self.defaults = deepcopy(fig._default_layout)
        self.config = capture_layout(fig, getattr(fig, "_export_dpi", 300))
        self.config["family"] = family
        self.setWindowTitle(title)
        self.identity.setText(title)
        self.scroll.setWidget(self.canvas)
        self.toolbar = FigureToolbar(self.canvas, self, self.save_figure)
        self.root.insertWidget(1, self.toolbar)
        self.elements.blockSignals(True)
        self.elements.clear()
        for i, ax in enumerate(fig.axes):
            self.elements.addItem(f"{'Colorbar' if hasattr(ax, '_colorbar') else 'Panel'} {i+1}: {ax.get_ylabel()}", ("axes", i))
        for i, text in enumerate(fig.texts):
            self.elements.addItem(f"Title / caption {i+1}", ("texts", i))
        for i, legend in enumerate(figure_legends(fig)):
            self.elements.addItem(f"Legend {i+1}", ("legends", i))
        self.elements.blockSignals(False)
        self._updating = True
        self.width.setValue(self.config["width"])
        self.height.setValue(self.config["height"])
        self.dpi.setValue(self.config["dpi"])
        self._updating = False
        self.element_changed()
        self.save_button.setEnabled(True)
        self.editor_dock.widget().setEnabled(True)
        for event, method in (("button_press_event", self.press), ("motion_notify_event", self.motion),
                              ("button_release_event", self.release)):
            self._callback_ids.append(self.canvas.mpl_connect(event, method))
        self.resize_canvas()
        QTimer.singleShot(0, self.fit_preview)

    def invalidate(self):
        self.save_button.setEnabled(False)
        self.editor_dock.widget().setEnabled(False)
        self.identity.setText("Preview unavailable. Load or recalculate the selected figure.")
        if self.canvas is not None:
            for callback in self._callback_ids:
                self.canvas.mpl_disconnect(callback)
            self.canvas._draw_pending = False
        self._callback_ids = []
        if self.toolbar is not None:
            self.toolbar.dispose()
            self.toolbar.close()
            self.toolbar.deleteLater()
            self.toolbar = None
        old = self.scroll.takeWidget()
        if old is not None:
            old.close()
            old.deleteLater()
        self.figure = self.canvas = self.config = None
        self._drag = None

    def resize_canvas(self, *_):
        if self.figure is None:
            return
        dpi = self.zoom.value()
        self.figure.set_dpi(dpi)
        self.canvas.setFixedSize(round(self.figure.get_figwidth()*dpi), round(self.figure.get_figheight()*dpi))
        self.canvas.draw_idle()

    def fit_preview(self):
        if self.figure is None:
            return
        viewport = self.scroll.viewport().size()
        scale = min((viewport.width()-4)/self.figure.get_figwidth(),
                    (viewport.height()-4)/self.figure.get_figheight())
        self.zoom.setValue(max(20, min(100, int(scale))))

    def commit(self):
        if self.figure is None or not apply_layout(self.figure, self.config):
            return False
        self.settings.save_figure_layout(self.figure._layout_key, self.config)
        if self.changed:
            self.changed()
        self.resize_canvas()
        return True

    def size_changed(self, *_):
        if self._updating or self.config is None:
            return
        self.config.update(width=self.width.value(), height=self.height.value(), dpi=self.dpi.value())
        self.commit()

    def element_changed(self, *_):
        if self.config is None or self.elements.currentData() is None:
            return
        kind, index = self.elements.currentData()
        values = self.config[kind][index]
        self._updating = True
        for i, spin in enumerate(self.geometry):
            spin.setEnabled(i < len(values))
            spin.setValue(values[i] if i < len(values) else 0)
        self._updating = False

    def position_changed(self, *_):
        if self._updating or self.config is None:
            return
        kind, index = self.elements.currentData()
        values = [s.value() for s in self.geometry[:4 if kind == "axes" else 2]]
        if kind == "axes":
            values[2] = max(.001, min(values[2], 1-values[0]))
            values[3] = max(.001, min(values[3], 1-values[1]))
            values[0] = min(values[0], 1-values[2])
            values[1] = min(values[1], 1-values[3])
        self.config[kind][index] = values
        self.commit()
        self.element_changed()

    def press(self, event):
        if not self.edit.isChecked() or self.figure is None or event.button != 1 or self.toolbar.mode:
            return
        kind, index = self.elements.currentData()
        artist = (self.figure.axes[index] if kind == "axes" else
                  self.figure.texts[index] if kind == "texts" else figure_legends(self.figure)[index])
        bounds = artist.get_window_extent(self.canvas.get_renderer())
        if not bounds.expanded(1.1, 1.1).contains(event.x, event.y):
            return
        resize = kind == "axes" and abs(event.x-bounds.x1) < 16 and abs(event.y-bounds.y0) < 16
        self._drag = (event.x, event.y, deepcopy(self.config[kind][index]), resize)

    def motion(self, event):
        if self._drag is None or self.figure is None:
            return
        kind, index = self.elements.currentData()
        x, y, values, resize = self._drag
        dx, dy = (event.x-x)/self.figure.bbox.width, (event.y-y)/self.figure.bbox.height
        values = list(values)
        if resize:
            top = values[1]+values[3]
            values[2] = max(.01, min(1-values[0], values[2]+dx))
            values[1] = max(0, min(top-.01, values[1]+dy))
            values[3] = top-values[1]
        else:
            values[0] = max(0, min(1-(values[2] if kind == "axes" else 0), values[0]+dx))
            values[1] = max(0, min(1-(values[3] if kind == "axes" else 0), values[1]+dy))
        self.config[kind][index] = values
        apply_layout(self.figure, self.config)
        self.element_changed()
        self.canvas.draw_idle()

    def release(self, event):
        if self._drag is not None:
            self._drag = None
            self.commit()

    def reset_layout(self):
        if self.figure is None:
            return
        self.config = deepcopy(self.defaults)
        self._updating = True
        self.width.setValue(self.config["width"])
        self.height.setValue(self.config["height"])
        self.dpi.setValue(self.config["dpi"])
        self._updating = False
        self.commit()
        self.element_changed()

    def save_figure(self):
        if self.figure is None:
            return
        if not self.validate_source():
            return
        try:
            path, selected = QFileDialog.getSaveFileName(self, "Save figure", "figure.png", "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;Adobe Illustrator (*.ai)")
            if not path:
                return
            if not self.validate_source():
                return
            if not Path(path).suffix:
                path += ".ai" if selected.startswith("Adobe Illustrator") else ".svg" if selected.startswith("SVG") else ".pdf" if selected.startswith("PDF") else ".png"
            save_exact_figure(self.figure, path, self.dpi.value())
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Figure export", str(error))

    def validate_source(self):
        try:
            if self.validator:
                self.validator()
            return True
        except (ValueError, OSError) as error:
            self.invalidate()
            QMessageBox.warning(self, "Reload the source recording", str(error))
            return False

    def save_window_layout(self):
        if self._window_key is None:
            return
        for suffix, value in (("geometry", self.saveGeometry()), ("state", self.saveState())):
            self.settings.store.setValue(self._window_key+"/"+suffix, bytes(value.toBase64()).decode("ascii"))
        self.settings.store.sync()

    def closeEvent(self, event):
        # A closed preview can be raised again without recomputing its data.
        self.save_window_layout()
        event.accept()

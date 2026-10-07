"""Category navigation and saved-recording previews for the infusion group window."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QGroupBox,
                            QLabel, QComboBox, QPushButton)

from .infusion_group import GroupParameters
from .infusion_group_ramps import row_identity
from .infusion_group_traces import load_lfp_preview, load_ramp_preview
from .infusion_group_pupil import load_pupil_dynamics, pupil_figure
from .infusion_group_plots import make_figure


CATEGORIES = {
    "qc": ("QC", (("tracking", "Tracking / video"), ("ap_traces", "AP removal"),
                    ("movement_qc", "Movement detection QC"), ("movement_detail", "Individual movement QC"))),
    "movement": ("Movement-related analysis", (("pupil", "Pupil dynamics"),
                    ("movement_rates", "Whisker / face intervals"), ("movement_results", "Movement groups"))),
    "infusion": ("Infusion-aligned Vm/LFP analysis", (("intervals", "Vm / firing-rate intervals"),
                    ("vm", "Moving summaries / compare"), ("power", "Power / heatmaps"),
                    ("variability", "PRE / POST SD"))),
    "intrinsic": ("Intrinsic property analysis", (("ramp", "Ramp rheobase"),
                    ("intrinsic", "Intrinsic properties"), ("optopatch", "Optopatch"),
                    ("traces", "Vm / LFP preview"))),
}


def row_label(row):
    return (f"{row['mouse_id']} / {row['recording_date']} / neuron {row['raw_cell_id'] or 'LFP'} / "
            f"{row['session_id']} / {Path(row['path']).name}")


class CategoryWorkflow:
    def build_categories(self, root):
        self.results = {}
        self.pages, self.page_widgets, self.category_widgets, self.category_tabs = {}, {}, {}, {}
        self.page_categories = {}
        self.datasets_box = QGroupBox("Shared dataset selection — click to expand / collapse")
        self.datasets_box.setCheckable(True)
        self.datasets_box.setChecked(True)
        box_layout = QVBoxLayout(self.datasets_box)
        self.dataset_content = QWidget()
        box_layout.addWidget(self.dataset_content)
        self.pages["datasets"] = QVBoxLayout(self.dataset_content)
        self.datasets_box.toggled.connect(self.dataset_content.setVisible)
        root.addWidget(self.datasets_box)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        for category, (title, pages) in CATEGORIES.items():
            widget = QWidget()
            self.category_widgets[category] = widget
            outer = QVBoxLayout(widget)
            self.tabs.addTab(widget, title)
            navigation = QTabWidget()
            self.category_tabs[category] = navigation
            outer.addWidget(navigation, 1)
            for key, label in pages:
                page = QWidget()
                navigation.addTab(page, label)
                self.page_widgets[key] = page
                self.page_categories[key] = category
                self.pages[key] = QVBoxLayout(page)
        self.tabs.currentChanged.connect(self.category_changed)

    def active_category(self):
        return next((key for key, widget in self.category_widgets.items()
                     if widget is self.tabs.currentWidget()), "qc")

    def current_page(self):
        navigation = self.category_tabs[self.active_category()]
        return next(key for key, widget in self.page_widgets.items() if widget is navigation.currentWidget())

    def show_page(self, key):
        category = self.page_categories[key]
        self.tabs.setCurrentWidget(self.category_widgets[category])
        self.category_tabs[category].setCurrentWidget(self.page_widgets[key])

    def result_for_page(self, key):
        return self.results.get(self.page_categories.get(key))

    def category_changed(self, *_):
        category = self.active_category()
        self.result = self.results.get(category)
        if hasattr(self, "save_button"):
            self.run_button.setEnabled(self.worker is None and category != "qc")
            self.run_button.setText("Run " + CATEGORIES[category][0] if category != "qc" else "Select an analysis tab to run")
            self.save_button.setText("Save this category’s results…")
            self.save_button.setEnabled(self.result is not None and self.worker is None
                and (category != "movement" or not self._movement_group_dirty)
                and (category != "infusion" or self._display_valid))

    def add_category_extras(self):
        self.edit_controls.append(self.tabs)
        for category in ("movement", "infusion", "intrinsic"):
            outer = self.category_widgets[category].layout()
            actions = QHBoxLayout()
            run = QPushButton("Run " + CATEGORIES[category][0])
            run.clicked.connect(lambda checked=False, key=category: self.analyze(category=key))
            save = QPushButton("Save this category…")
            save.clicked.connect(self.save)
            actions.addWidget(run)
            actions.addWidget(save)
            if category in {"movement", "infusion"}:
                qc = QPushButton("Review movement QC" if category == "movement" else "Review AP removal")
                qc.clicked.connect(lambda checked=False, key=category: self.jump_to_qc(key))
                actions.addWidget(qc)
                self.edit_controls.append(qc)
            outer.insertLayout(0, actions)
            self.edit_controls.extend([run, save])
        pupil = self.pages["pupil"]
        pupil.addWidget(QLabel("Inspect saved pupil dynamics and measured infusion timing. "
                              "No event detection, video file or movement approval is required."))
        self.pupil_record, self.pupil_mode = QComboBox(), QComboBox()
        self.pupil_mode.addItem("Native pupil diameter (pixels)", False)
        self.pupil_mode.addItem("Saved pupil z-score", True)
        pupil.addWidget(self.pupil_record)
        pupil.addWidget(self.pupil_mode)
        self.pupil_record.currentIndexChanged.connect(lambda: self.clear_preview("pupil"))
        self.pupil_mode.currentIndexChanged.connect(lambda: self.clear_preview("pupil"))
        view = QVBoxLayout()
        pupil.addLayout(view)
        self.preview_layouts["pupil"] = view
        self.edit_controls.extend([self.pupil_record, self.pupil_mode])
        self.trace_view = QComboBox()
        self.trace_view.addItem("Recorded Vm / filtered LFP", "recorded")
        self.trace_view.addItem("LFP before / after filtering", "lfp_filter")
        self.pages["traces"].insertWidget(1, self.trace_view)
        button = QPushButton("Edit LFP band-pass settings…")
        button.clicked.connect(lambda: self.show_page("power"))
        self.pages["traces"].insertWidget(2, button)
        self.edit_controls.extend([self.trace_view, button])
        self.trace_view.currentIndexChanged.connect(lambda: self.clear_preview("traces"))
        self.selectors["traces"].currentIndexChanged.connect(lambda: self.clear_preview("traces"))
        self.build_ramp_link_controls()
        self.category_changed()

    def jump_to_qc(self, category):
        page = self.current_page()
        choice = self.individual_selectors.get(page, self.selectors.get(page))
        choice = choice.currentData() if choice is not None else None
        result = self.results.get(category)
        row = (result["records"][choice["index"]]["metadata"] if result and choice
               and choice.get("kind", "").startswith(("individual", "movement_individual")) else None)
        target = self.movement_record if category == "movement" else self.selectors["ap_traces"]
        if row:
            for i in range(target.count()):
                if row_identity(target.itemData(i)) == row_identity(row):
                    target.setCurrentIndex(i)
                    break
            if category == "movement" and choice.get("movement_type"):
                self.movement_type.setCurrentIndex(self.movement_type.findData(choice["movement_type"]))
        self.show_page("movement_qc" if category == "movement" else "ap_traces")

    def refresh_native_previews(self):
        self.clear_preview("pupil")
        for selector in (self.pupil_record, self.selectors["traces"], self.ramp_link_record):
            previous = selector.currentData()
            selector.blockSignals(True)
            selector.clear()
            for row in self.rows:
                if selector is self.ramp_link_record and row["raw_cell_id"] is None:
                    continue
                selector.addItem(row_label(row), row_identity(row))
            if previous is not None:
                selector.setCurrentIndex(max(0, selector.findData(previous)))
            selector.blockSignals(False)
        self.ramp_link_record_changed()
        self.ramp_period_changed()

    def native_row(self, selector):
        identity = selector.currentData()
        return next((row for row in self.rows if row_identity(row) == identity), None)

    def load_pupil(self):
        row = self.native_row(self.pupil_record)
        if row is None or self.worker is not None:
            return
        normalized = self.pupil_mode.currentData()
        def ready(data):
            self.show_figure("pupil", pupil_figure(data, normalized))
            self.status.setText("Pupil dynamics loaded; gaps and saved exclusions retained.")
        self._preview_requested.add("pupil")
        self.task(lambda log, cancel: load_pupil_dynamics(row, cancel), ready)

    def load_native_trace(self):
        row = self.native_row(self.selectors["traces"])
        if row is None or self.worker is not None:
            return
        full, start, end = self.trace_controls["traces"]
        bounds = None if full.isChecked() else (start.value(), end.value())
        if bounds is not None and bounds[0] >= bounds[1]:
            self.show_error("Trace start must be before trace end")
            return
        # A native preview depends only on filtering, not on unrelated analysis periods.
        p = GroupParameters(lfp_filter_enabled=self.filter_enabled.isChecked(),
            lfp_low_hz=self.spins["lfp_low_hz"].value(), lfp_high_hz=self.spins["lfp_high_hz"].value())
        choice = dict(kind="trace", view=self.trace_view.currentData(), index=0, signal="vm",
                      title=row_label(row))
        def ready(data):
            context = dict(parameters=asdict(p), display_settings=deepcopy(self.display_settings),
                           records=[dict(signals=data["signals"])])
            fig = make_figure(context, choice, data)
            fig._preview_source = row
            self.show_figure("traces", fig)
            self.status.setText("Native trace preview loaded. " + data["time_label"])
        self._preview_requested.add("traces")
        self.task(lambda log, cancel: load_lfp_preview(row, p, bounds, cancel), ready)

    def build_ramp_link_controls(self):
        group = QGroupBox("Following ramps — group-only source assignment")
        form = QVBoxLayout(group)
        form.addWidget(QLabel("Following uses the original recording’s PRE and this recording’s saved POST. "
                             "Its own PRE is ignored. Saved infusion timing is unchanged."))
        self.ramp_link_record, self.ramp_link_source = QComboBox(), QComboBox()
        form.addWidget(self.ramp_link_record)
        form.addWidget(self.ramp_link_source)
        apply = QPushButton("Apply ramp source")
        form.addWidget(apply)
        apply.clicked.connect(self.apply_ramp_link)
        self.ramp_link_record.currentIndexChanged.connect(self.ramp_link_record_changed)
        self.pages["ramp"].insertWidget(1, group)
        self.edit_controls.extend([self.ramp_link_record, self.ramp_link_source, apply])

    def is_following_ramp(self, row):
        return bool(row.get("ramp_reference") or row.get("baseline_reference", {}).get("role") == "followup")

    def ramp_link_record_changed(self, *_):
        row = self.native_row(self.ramp_link_record)
        self.ramp_link_source.clear()
        self.ramp_link_source.addItem("Use saved role / source", None)
        if row is None:
            return
        fields = ("mouse_id", "recording_date", "raw_cell_id", "treatment", "dose_mg_kg", "vm_region", "cell_type")
        for source in self.rows:
            if (row_identity(source) != row_identity(row) and not self.is_following_ramp(source)
                    and all(source.get(k) == row.get(k) for k in fields)):
                self.ramp_link_source.addItem("Following of: " + row_label(source), row_identity(source))
                if tuple(row.get("ramp_reference", ())) == row_identity(source):
                    self.ramp_link_source.setCurrentIndex(self.ramp_link_source.count()-1)

    def apply_ramp_link(self):
        row = self.native_row(self.ramp_link_record)
        if row is None:
            return
        source = self.ramp_link_source.currentData()
        if source is None:
            row.pop("ramp_reference", None)
        else:
            row["ramp_reference"] = list(source)
        self.invalidate(categories={"intrinsic"})
        self.ramp_period_changed()
        self.status.setText("Ramp source applied to this group selection; source datasets and infusion timing are unchanged.")

    def ramp_candidate_rows(self):
        following = self.ramp_period.currentText() == "Following"
        return [row for row in self.rows if row["raw_cell_id"] is not None
                and self.is_following_ramp(row) == following]

    def ramp_period_changed(self, *_):
        previous = self.ramp_mouse.currentText()
        with QSignalBlocker(self.ramp_mouse):
            self.ramp_mouse.clear()
            self.ramp_mouse.addItems(sorted({row["mouse_id"] for row in self.ramp_candidate_rows()}))
            index = self.ramp_mouse.findText(previous)
            if index >= 0:
                self.ramp_mouse.setCurrentIndex(index)
        self.ramp_mouse_changed()

    def ramp_mouse_changed(self, *_):
        previous = self.ramp_neuron.currentText()
        with QSignalBlocker(self.ramp_neuron):
            self.ramp_neuron.clear()
            self.ramp_neuron.addItems(sorted({row["raw_cell_id"] for row in self.ramp_candidate_rows()
                if row["mouse_id"] == self.ramp_mouse.currentText()}))
            index = self.ramp_neuron.findText(previous)
            if index >= 0:
                self.ramp_neuron.setCurrentIndex(index)
        self.ramp_neuron_changed()

    def ramp_neuron_changed(self, *_):
        self.ramp_data = None
        self.ramp_sweep.clear()
        self.clear_preview("ramp_individual")

    def load_native_ramps(self):
        if self.worker is not None:
            return
        rows = [row for row in self.ramp_candidate_rows() if row["mouse_id"] == self.ramp_mouse.currentText()
                and row["raw_cell_id"] == self.ramp_neuron.currentText()]
        period = "pre" if self.ramp_period.currentText() == "PRE" else "post"
        def load(log, cancel):
            return [(row, load_ramp_preview(row, cancel)) for row in rows]
        def ready(items):
            self.ramp_data = items
            with QSignalBlocker(self.ramp_sweep):
                self.ramp_sweep.clear()
                for index, (row, data) in enumerate(items):
                    for sweep, info in data[period].get("sweeps", {}).items():
                        label = f"{row['recording_date']} / {row['session_id']} / {sweep} — " + ("accepted" if info.get("accepted") else "rejected")
                        self.ramp_sweep.addItem(label, (index, sweep))
            self.draw_native_ramp()
            self.status.setText("Saved ramp sweeps loaded; choose one sweep to preview its original thresholds and QC."
                                if self.ramp_sweep.count() else "No saved raw ramp sweeps for this cell and period.")
        self._preview_requested.add("ramp_individual")
        self.task(load, ready)

    def draw_native_ramp(self, *_):
        selection = self.ramp_sweep.currentData()
        if self.ramp_data is None or selection is None:
            return
        index, sweep = selection
        row, data = self.ramp_data[index]
        choice = dict(kind="ramp_trace", index=0, signal="vm", title=row_label(row),
                      period=self.ramp_period.currentText().lower(), sweep=sweep)
        context = dict(parameters=asdict(GroupParameters()), display_settings=deepcopy(self.display_settings))
        fig = make_figure(context, choice, data)
        fig._preview_source = row
        self.show_figure("ramp", fig, "individual")

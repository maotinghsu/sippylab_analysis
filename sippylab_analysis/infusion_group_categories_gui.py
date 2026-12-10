"""Category navigation and saved-recording previews for the infusion group window."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QGroupBox,
                            QLabel, QComboBox, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
                            QFileDialog, QCheckBox)

from .infusion_group import GroupParameters
from .infusion_group_ramps import row_identity
from .infusion_group_ramp_exclusions import RampGroupExclusions, ramp_period_identity
from .infusion_group_traces import load_lfp_preview, load_ramp_preview
from .infusion_group_pupil import load_pupil_dynamics, pupil_figure, export_pupil
from .infusion_pupil_comparison_gui import PupilComparisonPanel
from .infusion_group_plots import make_figure


CATEGORIES = {
    "qc": ("QC", (("tracking", "Tracking / video"), ("ap_traces", "AP removal"),
                    ("movement_qc", "Movement detection QC"), ("movement_detail", "Individual movement QC"))),
    "movement": ("Movement-related analysis", (("pupil", "Pupil dynamics"),
                    ("movement_rates", "Whisker / face intervals"), ("movement_results", "Movement groups"))),
    "infusion": ("Infusion-aligned Vm/LFP analysis", (("intervals", "Vm / firing-rate intervals"),
                    ("vm", "Moving summaries / compare"), ("power", "Power / heatmaps"),
                    ("variability", "PRE / POST SD"),
                    ("recording_intervals", "Post-infusion recording intervals"))),
    "intrinsic": ("Intrinsic property analysis", (("ramp", "Ramp rheobase"),
                    ("resistance", "Passive membrane properties"), ("intrinsic", "Intrinsic properties"), ("optopatch", "Optopatch"),
                    ("traces", "Vm / LFP preview"))),
    "fp": ("Fiber photometry analysis", (("fp_individual", "Individual & bleaching fit"),
                    ("fp_group", "Group time-course & bins"), ("fp_compare", "Compare groups"),
                    ("fp_movement", "Movement-aligned FP"), ("fp_dual", "Dual-channel (Red vs. Green)"))),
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
            navigation.currentChanged.connect(self.category_changed)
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

    def pupil_comparison_active(self):
        return (hasattr(self, 'pupil_comparison') and self.active_category() == 'movement'
                and self.current_page() == 'pupil'
                and self.pupil_tabs.currentWidget() is self.pupil_comparison)

    def resistance_active(self):
        return (hasattr(self, "resistance_panel") and self.active_category() == "intrinsic"
                and self.current_page() == "resistance")

    def category_changed(self, *_):
        category = self.active_category()
        self.result = self.results.get(category)
        if hasattr(self, "save_button"):
            if self.resistance_active():
                self.run_button.setEnabled(self.worker is None)
                self.run_button.setText("Run passive membrane analysis")
                self.save_button.setText("Export resistance results…")
                self.save_button.setEnabled(self.resistance_panel.result is not None and self.worker is None)
                return
            if self.pupil_comparison_active():
                self.run_button.setEnabled(self.worker is None)
                self.run_button.setText('Run cocaine − saline pupil comparison')
                self.save_button.setText('Export pupil comparison...')
                self.save_button.setEnabled(self.pupil_comparison.result is not None and self.worker is None)
                return
            self.run_button.setEnabled(self.worker is None and category != "qc")
            self.run_button.setText("Run " + CATEGORIES[category][0] if category != "qc" else "Select an analysis tab to run")
            self.save_button.setText("Save this category’s results…")
            self.save_button.setEnabled(self.result is not None and self.worker is None
                and (category != "movement" or not self._movement_group_dirty)
                and (category != "infusion" or self._display_valid))

    def add_category_extras(self):
        self.edit_controls.append(self.tabs)
        for category in ("movement", "infusion", "intrinsic", "fp"):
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
        pupil_tabs = QTabWidget()
        self.pupil_tabs = pupil_tabs
        self.pages["pupil"].addWidget(pupil_tabs)
        single_pupil = QWidget()
        pupil_tabs.addTab(single_pupil, 'Single recording')
        pupil = QVBoxLayout(single_pupil)
        pupil_help = QLabel("Inspect pupil dynamics and measured infusion timing. Applied blink cleanup from "
                            "QC > Tracking / video is shared with these figures and data exports. "
                            "No video file or movement approval is required to load pupil dynamics.")
        pupil_help.setWordWrap(True)
        pupil.addWidget(pupil_help)
        self.pupil_record, self.pupil_mode = QComboBox(), QComboBox()
        self.pupil_mode.addItem("Native pupil diameter (pixels)", False)
        self.pupil_mode.addItem("Saved pupil z-score", True)
        pupil.addWidget(self.pupil_record)
        pupil.addWidget(self.pupil_mode)
        self.pupil_export_button = QPushButton('Export pupil samples and blink settings (CSV + JSON)...')
        self.pupil_export_button.clicked.connect(self.export_pupil_samples)
        pupil.addWidget(self.pupil_export_button)
        self.pupil_record.currentIndexChanged.connect(lambda: self.clear_preview("pupil"))
        self.pupil_mode.currentIndexChanged.connect(lambda: self.clear_preview("pupil"))
        view = QVBoxLayout()
        pupil.addLayout(view)
        self.preview_layouts["pupil"] = view
        self.edit_controls.extend([self.pupil_record, self.pupil_mode, self.pupil_export_button])
        self.pupil_comparison = PupilComparisonPanel(self)
        pupil_tabs.addTab(self.pupil_comparison, 'Cocaine − Saline')
        pupil_tabs.currentChanged.connect(self.category_changed)
        self.trace_view = QComboBox()
        self.trace_view.addItem("Recorded Vm / filtered LFP", "recorded")
        self.trace_view.addItem("LFP before / after filtering", "lfp_filter")
        self.pages["traces"].insertWidget(1, self.trace_view)
        trace_filter_bar = QWidget()
        trace_filter_row = QHBoxLayout(trace_filter_bar)
        trace_filter_row.setContentsMargins(0, 0, 0, 0)
        self.trace_filter_enabled = QCheckBox("Band-pass LFP (zero phase)")
        self.trace_filter_enabled.setChecked(self.filter_enabled.isChecked())
        self.trace_filter_enabled.toggled.connect(self.sync_lfp_filter_enabled)
        trace_filter_row.addWidget(self.trace_filter_enabled)
        trace_filter_row.addWidget(QLabel("LFP low cutoff (Hz)"))
        self.trace_lfp_low_spin = self.add_analysis_spin(trace_filter_row, "lfp_low_hz", .01, 10000, shared=True)
        trace_filter_row.addWidget(QLabel("High cutoff (Hz)"))
        self.trace_lfp_high_spin = self.add_analysis_spin(trace_filter_row, "lfp_high_hz", .02, 10000, shared=True)
        trace_filter_row.addStretch(1)
        self.pages["traces"].insertWidget(2, trace_filter_bar)
        self.edit_controls.extend([self.trace_view, self.trace_filter_enabled])
        self.trace_view.currentIndexChanged.connect(lambda: self.clear_preview("traces"))
        self.selectors["traces"].currentIndexChanged.connect(lambda: self.clear_preview("traces"))
        self.build_ramp_link_controls()
        self.build_ramp_exclusion_controls()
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
        video_rows = [r for r in self.rows if r.get("has_video", True)]
        self.pupil_comparison.set_catalog(video_rows)
        self.pupil_comparison.set_excluded_mice(self._group_exclusions.excluded_mouse_ids)
        for selector in (self.pupil_record, self.selectors["traces"], self.ramp_link_record):
            previous = selector.currentData()
            selector.blockSignals(True)
            selector.clear()
            for row in self.rows:
                if selector is self.pupil_record and not row.get("has_video", True):
                    continue
                if selector is self.selectors["traces"] and not (row.get("has_vm", True) or row.get("has_lfp", True)):
                    continue
                if selector is self.ramp_link_record and (row["raw_cell_id"] is None or not row.get("has_vm", True)):
                    continue
                selector.addItem(row_label(row), row_identity(row))
            if previous is not None:
                selector.setCurrentIndex(max(0, selector.findData(previous)))
            selector.blockSignals(False)
        self.ramp_link_record_changed()
        self.ramp_period_changed()
        self.refresh_ramp_exclusion_controls()

    def native_row(self, selector):
        identity = selector.currentData()
        return next((row for row in self.rows if row_identity(row) == identity), None)

    def load_pupil(self):
        row = self.native_row(self.pupil_record)
        if row is None or self.worker is not None:
            return
        normalized = self.pupil_mode.currentData()
        cleanup = self.settings.load_pupil_cleanup(row)
        def ready(data):
            if asdict(cleanup) != asdict(self.settings.load_pupil_cleanup(row)):
                self.clear_preview('pupil')
                self.status.setText('Blink settings changed during loading. Reload the pupil preview.')
                return
            self.show_figure("pupil", pupil_figure(data, normalized))
            self.status.setText("Pupil dynamics loaded with applied blink settings; camera gaps and exclusions retained.")
        self._preview_requested.add("pupil")
        cache = getattr(self, "_analysis_cache", None)
        self.task(lambda log, cancel: load_pupil_dynamics(row, cancel, cleanup, cache=cache), ready)

    def pupil_cleanup_applied(self, row):
        self.clear_preview('pupil')
        self.pupil_comparison.cleanup_changed(row)
        self.status.setText(f"Pupil blink cleanup saved for {row['session_id']}. Reload pupil dynamics to view the applied trace.")

    def export_pupil_samples(self):
        row = self.native_row(self.pupil_record)
        if row is None or self.worker is not None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export pupil samples and blink settings',
                                             'pupil_cleanup.csv', 'CSV (*.csv)')
        if not path:
            return
        cleanup = self.settings.load_pupil_cleanup(row)
        def save(log, cancel):
            data = load_pupil_dynamics(row, cancel, cleanup, cache=getattr(self, "_analysis_cache", None))
            return export_pupil(data, path)
        self.task(save, lambda saved: self.status.setText(f'Saved pupil samples: {saved} and companion JSON'))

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
        p = GroupParameters(lfp_filter_enabled=self.trace_filter_enabled.isChecked(),
            lfp_low_hz=self.trace_lfp_low_spin.value(), lfp_high_hz=self.trace_lfp_high_spin.value())
        if p.lfp_filter_enabled and (p.lfp_low_hz <= 0 or p.lfp_low_hz >= p.lfp_high_hz):
            self.show_error("LFP bandpass cutoffs must satisfy 0 < low < high (Hz)")
            return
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
        cache = getattr(self, "_analysis_cache", None)
        self.task(lambda log, cancel: load_lfp_preview(row, p, bounds, cancel, cache=cache), ready)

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
        self.refresh_ramp_exclusion_controls()
        self.status.setText("Ramp source applied to this group selection; source datasets and infusion timing are unchanged.")

    def build_ramp_exclusion_controls(self):
        group = QGroupBox("Ramp group exclusions")
        layout = QVBoxLayout(group)
        layout.setSpacing(8)
        note = QLabel("Check timepoints to exclude from ramp groups, including DS. Following uses original PRE; comparisons require both sides.\n"
            "Mouse/cell exclusions still apply. Saved values and sweep previews remain available.")
        note.setWordWrap(True)
        note.setMinimumHeight(2 * note.fontMetrics().height())
        layout.addWidget(note)
        self.ramp_exclusion_table = QTableWidget(0, 7)
        self.ramp_exclusion_table.setHorizontalHeaderLabels(["Mouse / date / neuron", "Recording", "Treatment / dose",
            "Original source", "Exclude PRE", "Exclude POST", "Exclude Following"])
        header = self.ramp_exclusion_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        for column, width in ((0, 225), (1, 200), (2, 160)):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
            self.ramp_exclusion_table.setColumnWidth(column, width)
        self.ramp_exclusion_table.setMinimumHeight(140)
        self.ramp_exclusion_table.setMaximumHeight(250)
        self.ramp_exclusion_table.itemChanged.connect(self.ramp_exclusion_changed)
        layout.addWidget(self.ramp_exclusion_table)
        self.ramp_exclusion_summary = QLabel("Ramp exclusions: none.")
        layout.addWidget(self.ramp_exclusion_summary)
        clear = QPushButton("Clear ramp exclusions")
        clear.clicked.connect(self.clear_ramp_exclusions)
        layout.addWidget(clear)
        self.pages["ramp"].insertWidget(2, group)
        self.edit_controls.extend([self.ramp_exclusion_table, clear])

    def refresh_ramp_exclusion_controls(self):
        identities = {ramp_period_identity(row, period) for row in self.rows
                      if row["raw_cell_id"] is not None for period in ("pre", "post")}
        self._ramp_exclusions = RampGroupExclusions(tuple(identity for identity in self._ramp_exclusions.excluded_periods
                                                       if identity in identities))
        table = self.ramp_exclusion_table
        with QSignalBlocker(table):
            table.setRowCount(len(self.rows))
            for index, row in enumerate(self.rows):
                following = self.is_following_ramp(row)
                reference = row.get("ramp_reference") or (
                    (row["path"], row["raw_cell_id"], row.get("baseline_reference", {}).get("session_id")) if following else None)
                source = next((candidate for candidate in self.rows if row_identity(candidate) == tuple(reference)), None) if reference else None
                source_label = row_label(source) if source else "Source not selected" if following else "This recording"
                values = [f"{row['mouse_id']} / {row['recording_date']} / {row['raw_cell_id'] or 'LFP only'}",
                          row["session_id"], f"{row['treatment']} / {row['dose_mg_kg']} mg/kg", source_label]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    item.setToolTip(value + "\n" + row["path"])
                    table.setItem(index, column, item)
                for column, period, applicable in ((4, "pre", not following), (5, "post", not following), (6, "post", following)):
                    recorded = row["raw_cell_id"] is not None and row.get("ramp_" + period) == "recorded"
                    item = QTableWidgetItem()
                    if applicable and recorded:
                        identity = ramp_period_identity(row, period)
                        item.setData(Qt.UserRole, identity)
                        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                        item.setCheckState(Qt.Checked if identity in self._ramp_exclusions.excluded_periods else Qt.Unchecked)
                        item.setToolTip("Checked: exclude this saved measurement from ramp groups.")
                    else:
                        item.setFlags(Qt.NoItemFlags)
                        item.setText("Ignored" if following and period == "pre" else "Not recorded" if applicable else "—")
                    table.setItem(index, column, item)
        count = len(self._ramp_exclusions.excluded_periods)
        self.ramp_exclusion_summary.setText(f"Ramp exclusions: {count} saved timepoints. Re-run Intrinsic property analysis after changes.")

    def ramp_exclusion_changed(self, item):
        identity = item.data(Qt.UserRole)
        if identity is None:
            return
        excluded = set(self._ramp_exclusions.excluded_periods)
        identity = tuple(identity)
        if item.checkState() == Qt.Checked:
            excluded.add(identity)
        else:
            excluded.discard(identity)
        self._ramp_exclusions = RampGroupExclusions(tuple(excluded))
        self.refresh_ramp_exclusion_controls()
        self.invalidate(categories={"intrinsic"}, preserve_movement_qc=True)
        self.status.setText("Ramp exclusions changed. Run Intrinsic property analysis again to refresh ramp groups.")

    def clear_ramp_exclusions(self):
        self._ramp_exclusions = RampGroupExclusions()
        self.refresh_ramp_exclusion_controls()
        self.invalidate(categories={"intrinsic"}, preserve_movement_qc=True)
        self.status.setText("Ramp exclusions cleared. Run Intrinsic property analysis again to refresh ramp groups.")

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
            cache = getattr(self, "_analysis_cache", None)
            return [(row, load_ramp_preview(row, cancel, cache=cache)) for row in rows]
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

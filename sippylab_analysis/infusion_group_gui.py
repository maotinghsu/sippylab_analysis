"""Read-only group analysis, including on-demand LFP filter inspection."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QTabWidget,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QCheckBox, QGroupBox, QSpinBox)

from .video_gui import Task
from .infusion_group import GroupParameters, read_catalog, discover_datasets, analyze_datasets, validate_selection
from .infusion_group_plots import (figure_choices, make_figure, save_group_results, HeatmapDisplay,
    movement_review_figure, movement_detail_figure, choice_level)
from .infusion_group_traces import load_lfp_preview, load_ap_preview, load_ramp_preview, check_source
from .infusion_group_settings import GroupSettings
from .infusion_group_intrinsic_gui import SavedCellTestPreview
from .infusion_group_ap import APRemovalParameters, parameters_for_row, recording_key
from .infusion_group_movement import (MOVEMENT_TYPES, MovementParameters, load_movement_review,
    MovementGroupParameters, build_movement_groups, load_movement_detail, review_signature)
from .infusion_dataset import load_dataset, get_session
from .infusion_gui import InfusionQC
from .video_storage import video_identity


class InfusionGroupWindow(QWidget):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle("Infusion group analysis — saved intermediates")
        self.resize(1300, 880)
        self.rows, self.paths, self.result = [], [], None
        self.worker = None
        self._rendering = False
        self.figures = {}
        self.settings = GroupSettings(settings)
        self._applied_parameters, restored_display = self.settings.load()
        self._restoring = False
        self.ramp_data = None
        self.display_settings = dict(heatmaps={s: asdict(HeatmapDisplay.for_signal(s)) for s in ("vm", "lfp")})
        self._display_valid = True
        self._return_tab = None
        self._movement_data = None
        self._movement_group_parameters = self.settings.load_movement_group()
        self._movement_group_dirty = False
        self.tracking_preview = None
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self.pages = {}
        for key, title in (("datasets", "1 Datasets"), ("tracking", "2 Tracking / video"),
                           ("ap_traces", "3 AP removal"),
                           ("movement_qc", "4 Movement detection QC"),
                           ("movement_detail", "5 Individual movement QC"),
                           ("movement_results", "6 Movement groups"),
                           ("vm", "7 Moving summaries / compare"), ("power", "8 Power / heatmaps"),
                           ("variability", "9 Pre/post SD"), ("intrinsic", "10 Intrinsic properties"),
                           ("optopatch", "11 Optopatch"), ("ramp", "12 Ramp rheobase"),
                           ("traces", "13 Vm / LFP traces")):
            widget = QWidget()
            self.tabs.addTab(widget, title)
            self.pages[key] = QVBoxLayout(widget)
        datasets = self.pages["datasets"]
        datasets.addWidget(QLabel("Select saved infusion HDF5s, not raw WaveSurfer files.\n"
            "Vm uses cells; LFP uses mice. Duplicate revisions start unchecked: select ONE version of each recording."))
        buttons = QHBoxLayout()
        datasets.addLayout(buttons)
        self.edit_controls = []
        for text, action in (("Add intermediate files…", self.add_files), ("Discover folder…", self.add_folder), ("Clear selection", self.clear)):
            button = QPushButton(text)
            button.clicked.connect(action)
            buttons.addWidget(button)
            self.edit_controls.append(button)
        self.table = QTableWidget(0, 15)
        self.table.setHorizontalHeaderLabels(["Vm", "LFP", "Ramp", "Movement", "Mouse", "Date", "Cell", "Type", "Treatment / dose", "Vm / LFP region", "PRE ramp", "POST ramp", "Recording", "Version conflict", "Source file"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self.invalidate)
        datasets.addWidget(self.table, 1)
        tracking = self.pages["tracking"]
        tracking.addWidget(QLabel("Read-only synchronized video, saved DLC points, Vm/LFP and movement traces. "
                                  "The original cam0 video must be available; no tracking runs here."))
        self.tracking_selector = QComboBox()
        tracking.addWidget(self.tracking_selector)
        tracking_button = QPushButton("Load selected saved session")
        tracking_button.clicked.connect(self.load_tracking_preview)
        tracking.addWidget(tracking_button)
        self.tracking_view = QVBoxLayout()
        tracking.addLayout(self.tracking_view, 1)
        self.edit_controls.extend([self.tracking_selector, tracking_button])
        self.spins = {}
        self.shared_spins = {}
        self.period_spins = {}
        review = QPushButton("Review AP removal before analysis")
        review.clicked.connect(lambda: self.tabs.setCurrentIndex(list(self.pages).index("ap_traces")))
        datasets.addWidget(review)
        self.edit_controls.append(review)
        self.run_button = QPushButton("Analyze selected recordings — Vm, LFP, movement and ramps")
        self.run_button.clicked.connect(self.analyze)
        datasets.addWidget(self.run_button)
        self.edit_controls.extend([self.table, self.run_button])
        reset = QPushButton("Reset analysis and display defaults")
        reset.clicked.connect(self.reset_defaults)
        datasets.addWidget(reset)
        self.edit_controls.append(reset)
        self.selectors, self.individual_selectors, self.preview_layouts = {}, {}, {}
        self.split_tabs = {"vm", "power", "ramp", "movement_results"}
        self._movement_figure_choices = []
        self.trace_controls = {}
        for key in ("vm", "power", "variability", "ramp", "traces", "ap_traces", "movement_results"):
            layout = self.pages[key]
            if key == "movement_results":
                self.movement_results_note = QLabel(
                    "Select Movement for the recordings in Datasets, review all four event types "
                    "for each recording, then click Analyze selected recordings to build the groups.")
                self.movement_results_note.setWordWrap(True)
                layout.addWidget(self.movement_results_note)
                movement_run = QPushButton("Analyze selected recordings to build movement groups")
                movement_run.clicked.connect(self.analyze)
                layout.addWidget(movement_run)
                self.edit_controls.append(movement_run)
                controls = QHBoxLayout()
                layout.addLayout(controls)
                controls.addWidget(QLabel("Minimum events per cell/mouse and PRE/POST period"))
                self.movement_min_events = QSpinBox()
                self.movement_min_events.setRange(1, 1000000)
                self.movement_min_events.setValue(self._movement_group_parameters.min_events_per_unit_period)
                self.movement_min_events.valueChanged.connect(self.movement_group_criteria_changed)
                controls.addWidget(self.movement_min_events)
                apply = QPushButton("Apply minimum to movement groups")
                apply.clicked.connect(self.apply_movement_group_minimum)
                controls.addWidget(apply)
                self.edit_controls.extend([self.movement_min_events, apply])
            if key == "vm":
                self.add_period_controls(layout, key)
                controls = QHBoxLayout()
                layout.addLayout(controls)
                controls.addWidget(QLabel("Moving window (s)"))
                self.add_analysis_spin(controls, "moving_window_s", .1, 86400)
                controls.addWidget(QLabel("Step (s)"))
                self.add_analysis_spin(controls, "moving_step_s", .01, 86400)
                controls.addWidget(QLabel("Minimum valid coverage"))
                self.add_analysis_spin(controls, "min_coverage", .01, 1)
                band = QHBoxLayout()
                layout.addLayout(band)
                band.addWidget(QLabel("Moving power band (Hz)"))
                self.add_analysis_spin(band, "bin_power_low_hz", .01, 10000)
                band.addWidget(QLabel("to"))
                self.add_analysis_spin(band, "bin_power_high_hz", .02, 10000)
                band.addStretch(1)
                button = QPushButton("Apply / recalculate moving summaries")
                button.clicked.connect(lambda: self.recalculate("vm"))
                controls.addWidget(button)
                self.edit_controls.append(button)
                self.moving_method_label = QLabel()
                self.moving_method_label.setWordWrap(True)
                layout.addWidget(self.moving_method_label)
                note = QLabel("The shared PRE period supplies the baseline for moving mean, power and firing rate; "
                              "POST does not change these moving curves. Hann timing and LFP preprocessing are set in step 7. "
                              "Centered windows do not cross QC exclusions.")
                note.setWordWrap(True)
                layout.addWidget(note)
            if key == "variability":
                controls = QHBoxLayout()
                layout.addLayout(controls)
                for name, label, limits in (("sd_pre_start_s", "PRE start", (-86400, 0)),
                        ("sd_pre_end_s", "PRE end", (-86400, 0)),
                        ("sd_post_start_s", "POST start", (0, 86400)),
                        ("sd_post_end_s", "POST end", (0, 86400))):
                    controls.addWidget(QLabel(label + " (s)"))
                    self.add_analysis_spin(controls, name, *limits)
                button = QPushButton("Apply / recalculate SD")
                button.clicked.connect(lambda: self.recalculate("variability"))
                controls.addWidget(button)
                self.edit_controls.append(button)
                layout.addWidget(QLabel("SD-only periods: PRE is relative to FIRST infusion onset; POST is relative to FINAL infusion end. "
                                       "Other comparisons use the shared periods in steps 6/7 and minimum coverage set in step 6."))
            if key == "power":
                self.add_period_controls(layout, key)
                spectral = QHBoxLayout()
                layout.addLayout(spectral)
                spectral.addWidget(QLabel("Hann window (s)"))
                self.add_analysis_spin(spectral, "spectral_window_s", .1, 600)
                spectral.addWidget(QLabel("Spectral step (s)"))
                self.add_analysis_spin(spectral, "spectral_step_s", .01, 600)
                spectral.addStretch(1)
                self.filter_enabled = QCheckBox("Enable LFP band-pass (zero phase)")
                self.filter_enabled.setChecked(GroupParameters().lfp_filter_enabled)
                self.filter_enabled.toggled.connect(self.invalidate)
                self.filter_enabled.toggled.connect(self.update_method_label)
                filter_controls = QHBoxLayout()
                layout.addLayout(filter_controls)
                filter_controls.addWidget(self.filter_enabled)
                filter_controls.addWidget(QLabel("LFP low cutoff (Hz)"))
                self.add_analysis_spin(filter_controls, "lfp_low_hz", .01, 10000)
                filter_controls.addWidget(QLabel("High cutoff (Hz)"))
                self.add_analysis_spin(filter_controls, "lfp_high_hz", .02, 10000)
                self.edit_controls.append(self.filter_enabled)
                for prefix, label in (("vm_frequency", "Vm frequency range"), ("lfp_frequency", "LFP frequency range"),
                                      ("comparison_power", "Shared PRE / POST power band")):
                    controls = QHBoxLayout()
                    layout.addLayout(controls)
                    controls.addWidget(QLabel(label + " (Hz)"))
                    for suffix in ("low_hz", "high_hz"):
                        self.add_analysis_spin(controls, prefix+"_"+suffix, .01, 10000)
                button = QPushButton("Apply / recalculate spectra and power")
                button.clicked.connect(lambda: self.recalculate("power"))
                layout.addWidget(button)
                self.edit_controls.append(button)
                self.method_label = QLabel()
                self.method_label.setWordWrap(True)
                layout.addWidget(self.method_label)
                self.add_heatmap_controls(layout)
            if key == "ramp":
                self.ramp_require_three = QCheckBox("Require all three accepted ramp sweeps per side")
                self.ramp_require_three.setChecked(GroupParameters().ramp_require_three)
                self.ramp_require_three.toggled.connect(self.invalidate)
                layout.addWidget(self.ramp_require_three)
                self.edit_controls.append(self.ramp_require_three)
                self.ramp_table = QTableWidget(0, 8)
                self.ramp_table.setHorizontalHeaderLabels(["Mouse / cell", "Session", "PRE (pA)", "PRE accepted", "POST (pA)", "POST accepted", "Paired eligible", "Reason"])
                self.ramp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
                self.ramp_table.horizontalHeader().setStretchLastSection(True)
                self.ramp_table.setMaximumHeight(180)
                layout.addWidget(self.ramp_table)
                controls = QHBoxLayout()
                self.ramp_preview_controls = controls
                self.ramp_period, self.ramp_sweep = QComboBox(), QComboBox()
                self.ramp_period.addItems(["PRE", "POST"])
                controls.addWidget(self.ramp_period)
                controls.addWidget(self.ramp_sweep, 1)
                self.ramp_load = QPushButton("Load selected recording's ramp sweeps")
                controls.addWidget(self.ramp_load)
                self.ramp_load.clicked.connect(self.load_ramps)
                self.ramp_period.currentIndexChanged.connect(self.ramp_period_changed)
                self.ramp_sweep.currentIndexChanged.connect(self.draw_ramp)
                self.edit_controls.extend([self.ramp_period, self.ramp_sweep, self.ramp_load])
            if key in self.split_tabs:
                sections = QTabWidget()
                layout.addWidget(sections, 1)
                for level in ("group", "individual"):
                    page = QWidget()
                    sections.addTab(page, level.title())
                    section = QVBoxLayout(page)
                    if key == "movement_results":
                        self.add_movement_result_controls(section, level)
                    if key == "ramp" and level == "individual":
                        section.addLayout(self.ramp_preview_controls)
                    selector = QComboBox()
                    selector.setMinimumContentsLength(50)
                    selector.currentIndexChanged.connect(
                        lambda index, tab=key, selected_level=level: self.preview(tab, selected_level))
                    section.addWidget(selector)
                    (self.selectors if level == "group" else self.individual_selectors)[key] = selector
                    self.edit_controls.append(selector)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts[key if level == "group" else key+"_individual"] = view
                if key == "vm":
                    page = QWidget()
                    sections.addTab(page, "Compare")
                    section = QVBoxLayout(page)
                    section.addWidget(QLabel("Overlay two group or individual curves with the same signal and metric."))
                    self.moving_compare_first = QComboBox()
                    self.moving_compare_second = QComboBox()
                    for label, selector in (("First curve", self.moving_compare_first),
                                            ("Second curve", self.moving_compare_second)):
                        section.addWidget(QLabel(label))
                        selector.setMinimumContentsLength(50)
                        section.addWidget(selector)
                        self.edit_controls.append(selector)
                    self.moving_compare_first.currentIndexChanged.connect(self.populate_moving_second)
                    self.moving_compare_second.currentIndexChanged.connect(self.preview_moving_compare)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts["vm_compare"] = view
            else:
                selector = QComboBox()
                selector.setMinimumContentsLength(50)
                selector.currentIndexChanged.connect(lambda index, tab=key: self.preview(tab))
                layout.addWidget(selector)
                self.selectors[key] = selector
                self.edit_controls.append(selector)
            if key == "traces":
                controls = QHBoxLayout()
                layout.addLayout(controls)
                self.trace_all = QCheckBox("Full recording")
                self.trace_all.setChecked(True)
                controls.addWidget(self.trace_all)
                self.trace_start, self.trace_end = QDoubleSpinBox(), QDoubleSpinBox()
                for label, spin, initial in (("Start (s)", self.trace_start, -10), ("End (s)", self.trace_end, 10)):
                    spin.setRange(-86400, 86400)
                    spin.setDecimals(3)
                    spin.setValue(initial)
                    controls.addWidget(QLabel(label))
                    controls.addWidget(spin)
                self.trace_button = QPushButton("Load / refresh traces")
                self.trace_button.clicked.connect(self.load_trace)
                controls.addWidget(self.trace_button)
                layout.addWidget(QLabel("Range is relative to first infusion onset. Zooming here does not change analysis windows.\n"
                    "Every native sample is plotted. Enter a shorter range and reload for detail. "
                    "Filtering always uses the full valid segments."))
                self.edit_controls.extend([self.trace_all, self.trace_start, self.trace_end, self.trace_button])
                self.trace_controls[key] = (self.trace_all, self.trace_start, self.trace_end)
            if key == "ap_traces":
                self.add_ap_controls(layout)
                controls = QHBoxLayout()
                layout.addLayout(controls)
                full, start, end = QCheckBox("Full recording"), QDoubleSpinBox(), QDoubleSpinBox()
                full.setChecked(True)
                controls.addWidget(full)
                for label, spin, value in (("Start (s)", start, -10), ("End (s)", end, 10)):
                    spin.setRange(-86400, 86400)
                    spin.setDecimals(3)
                    spin.setValue(value)
                    controls.addWidget(QLabel(label))
                    controls.addWidget(spin)
                button = QPushButton("Apply and preview")
                button.clicked.connect(self.apply_ap_preview)
                controls.addWidget(button)
                self.trace_controls[key] = (full, start, end)
                self.edit_controls.extend([full, start, end, button])
                layout.addWidget(QLabel("Raw Vm above AP-removed Vm; every native sample, matching voltage scales.\n"
                    "Time is relative to first infusion onset. AP removal uses full finite segments before cropping. Vm is unavailable for LFP-only recordings."))
            if key not in self.split_tabs:
                preview = QVBoxLayout()
                layout.addLayout(preview, 1)
                self.preview_layouts[key] = preview
        self.build_movement_qc()
        self.saved_test_previews = {}
        for kind in ("intrinsic", "optopatch"):
            preview = SavedCellTestPreview(kind, self)
            self.pages[kind].addWidget(preview)
            self.saved_test_previews[kind] = preview
        self.status = QLabel("Load intermediate datasets to begin.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(105)
        root.addWidget(self.log)
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.save_figures = QCheckBox("Save PNG + SVG figures")
        self.save_figures.setChecked(True)
        controls.addWidget(self.save_figures)
        self.save_button = QPushButton("Save new group-analysis run…")
        self.save_button.clicked.connect(self.save)
        self.save_button.setEnabled(False)
        controls.addWidget(self.save_button)
        self.stop_button = QPushButton("Stop current operation")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        controls.addWidget(self.stop_button)
        self.update_method_label()
        self.restore_controls(self._applied_parameters, restored_display)

    def add_movement_result_controls(self, layout, level):
        controls = QHBoxLayout()
        layout.addLayout(controls)
        if level == "group":
            controls.addWidget(QLabel("Event type"))
            self.movement_group_type = QComboBox()
            self.movement_group_type.currentIndexChanged.connect(self.refresh_movement_group_choices)
            controls.addWidget(self.movement_group_type)
            self.edit_controls.append(self.movement_group_type)
            return
        controls.addWidget(QLabel("Recording"))
        self.movement_result_record = QComboBox()
        self.movement_result_record.currentIndexChanged.connect(self.movement_result_record_changed)
        controls.addWidget(self.movement_result_record, 1)
        controls.addWidget(QLabel("Event type"))
        self.movement_result_type = QComboBox()
        self.movement_result_type.currentIndexChanged.connect(self.refresh_movement_individual_choices)
        controls.addWidget(self.movement_result_type)
        self.edit_controls.extend([self.movement_result_record, self.movement_result_type])
        events = QHBoxLayout()
        layout.addLayout(events)
        events.addWidget(QLabel("Individual event number"))
        self.movement_result_event_number = QSpinBox()
        self.movement_result_event_number.setRange(0, 0)
        events.addWidget(self.movement_result_event_number)
        load = QPushButton("Load individual event")
        load.clicked.connect(self.load_movement_result_event)
        events.addWidget(load)
        self.edit_controls.extend([self.movement_result_event_number, load])

    def refresh_movement_group_choices(self, *_):
        selector = self.selectors.get("movement_results")
        if selector is None:
            return
        name = self.movement_group_type.currentData()
        selector.blockSignals(True)
        selector.clear()
        for choice in self._movement_figure_choices:
            if choice_level(choice) == "group" and choice["movement_type"] == name:
                selector.addItem(choice["title"], choice)
        selector.blockSignals(False)
        self.preview("movement_results", "group")

    def refresh_movement_individual_choices(self, *_):
        selector = self.individual_selectors.get("movement_results")
        if selector is None:
            return
        index, name = self.movement_result_record.currentData(), self.movement_result_type.currentData()
        selector.blockSignals(True)
        selector.clear()
        for choice in self._movement_figure_choices:
            if choice_level(choice) == "individual" and choice["index"] == index and choice["movement_type"] == name:
                selector.addItem(choice["title"], choice)
        selector.blockSignals(False)
        events = ([] if self.result is None or index is None or name is None else
                  [event for event in self.result["records"][index]["movement"]["events"] if event["type"] == name])
        self.movement_result_event_number.setRange(1 if events else 0, len(events))
        self.preview("movement_results", "individual")

    def movement_result_record_changed(self, *_):
        index = self.movement_result_record.currentData()
        self.movement_result_type.blockSignals(True)
        self.movement_result_type.clear()
        if self.result is not None and index is not None:
            for name, info in self.result["records"][index]["movement"]["types"].items():
                if info["review"] == "approved":
                    self.movement_result_type.addItem(name.replace("_", " ").title(), name)
        self.movement_result_type.blockSignals(False)
        self.refresh_movement_individual_choices()

    def load_movement_result_event(self):
        index, name = self.movement_result_record.currentData(), self.movement_result_type.currentData()
        if self.result is None or index is None or name is None or self.worker is not None:
            return
        events = [event for event in self.result["records"][index]["movement"]["events"] if event["type"] == name]
        number = self.movement_result_event_number.value()
        if not 1 <= number <= len(events):
            return
        record = self.result["records"][index]
        row = record["metadata"]
        when = events[number-1]["ws_time_s"]
        parameters = MovementParameters(**self.result["movement_parameters"])
        group_parameters = GroupParameters(**self.result["parameters"])
        def ready(detail):
            title = f"{row['mouse_id']} / {row['session_id']} | {name.replace('_', ' ')} | event {number}/{len(events)}"
            self.show_figure("movement_results", movement_detail_figure(detail, title), "individual")
            self.status.setText("Individual movement event loaded from the saved recording.")
        self.task(lambda log, cancel: load_movement_detail(row, parameters, group_parameters, when, cancel), ready)

    def movement_group_criteria_changed(self, *_):
        self._movement_group_dirty = True
        self.save_button.setEnabled(False)
        if self.result is not None:
            for key in ("movement_results", "movement_results_individual"):
                self.clear_preview(key)
        self.movement_results_note.setText("Minimum changed. Apply it to refresh movement groups and exports.")

    def apply_movement_group_minimum(self):
        parameters = MovementGroupParameters(self.movement_min_events.value())
        parameters.validate()
        self._movement_group_parameters = parameters
        self.settings.save_movement_group(parameters)
        self._movement_group_dirty = False
        if self.result is None:
            self.movement_results_note.setText("Minimum saved. Analyze selected recordings to build movement groups.")
            return
        self.result["movement_group_parameters"] = asdict(parameters)
        self.result["movement_groups"] = build_movement_groups(self.result["records"], parameters)
        self.populate_movement_results()
        self.save_button.setEnabled(self.worker is None and self._display_valid)
        self.status.setText(f"Movement groups recalculated with at least {parameters.min_events_per_unit_period} events per unit and period.")

    def populate_movement_results(self):
        self._movement_figure_choices = [choice for choice in figure_choices(self.result)
                                         if choice["tab"] == "movement_results"]
        self.movement_group_type.blockSignals(True)
        self.movement_group_type.clear()
        for name in MOVEMENT_TYPES:
            if any(choice_level(choice) == "group" and choice["movement_type"] == name
                   for choice in self._movement_figure_choices):
                self.movement_group_type.addItem(name.replace("_", " ").title(), name)
        self.movement_group_type.blockSignals(False)
        self.movement_result_record.blockSignals(True)
        self.movement_result_record.clear()
        for index, record in enumerate(self.result["records"]):
            if record.get("movement"):
                meta = record["metadata"]
                self.movement_result_record.addItem(f"{meta['mouse_id']} / {meta['session_id']}", index)
        self.movement_result_record.blockSignals(False)
        self.refresh_movement_group_choices()
        self.movement_result_record_changed()
        count = sum(choice_level(choice) == "group" for choice in self._movement_figure_choices)
        if count:
            self.movement_results_note.setText(
                f"{count} movement group figures are ready. Group and Individual have separate previews; "
                "choose an event type, then choose a figure or individual event.")
        elif any(row.get("include_movement") for row in self.result["selection"]):
            self.movement_results_note.setText("No movement groups were produced. Check the log and QC decisions.")
        else:
            self.movement_results_note.setText("Select Movement in Datasets, review its event types, and analyze again.")

    def build_movement_qc(self):
        layout = self.pages["movement_qc"]
        layout.addWidget(QLabel("Select Movement in the Datasets table, then review each event type. "
                                "Approvals are tied to the saved file revision and the criteria below."))
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.movement_record = QComboBox()
        self.movement_record.setMinimumContentsLength(42)
        self.movement_record.currentIndexChanged.connect(self.movement_record_changed)
        self.movement_type = QComboBox()
        for name in MOVEMENT_TYPES:
            self.movement_type.addItem(name.replace("_", " ").title(), name)
        self.movement_type.currentIndexChanged.connect(self.movement_type_changed)
        controls.addWidget(QLabel("Recording"))
        controls.addWidget(self.movement_record, 1)
        controls.addWidget(QLabel("Event type"))
        controls.addWidget(self.movement_type)
        self.edit_controls.extend([self.movement_record, self.movement_type])
        form = QFormLayout()
        layout.addLayout(form)
        labels = (("threshold_z", "Movement threshold (z)", .01, 100),
                  ("min_iti_s", "Minimum event separation (s)", 0, 60),
                  ("baseline_s", "Quiet baseline duration (s)", .01, 60),
                  ("baseline_max_z", "Quiet baseline maximum mean (z)", -100, 100),
                  ("epoch_pre_s", "Event preview/analysis before onset (s)", .01, 60),
                  ("epoch_post_s", "Event preview/analysis after onset (s)", .01, 60),
                  ("epoch_baseline_start_s", "Epoch baseline start (s)", -60, -.001),
                  ("epoch_baseline_end_s", "Epoch baseline end (s)", -60, -.001))
        saved = self.settings.load_movement()
        self.movement_spins = {}
        self._movement_restoring = True
        for key, label, low, high in labels:
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(low, high)
            spin.setValue(saved[key])
            spin.valueChanged.connect(self.movement_criteria_changed)
            form.addRow(label, spin)
            self.movement_spins[key] = spin
            self.edit_controls.append(spin)
        self._movement_restoring = False
        actions = QHBoxLayout()
        layout.addLayout(actions)
        preview = QPushButton("Detect and preview events")
        preview.clicked.connect(self.load_movement_qc)
        approve = QPushButton("Approve this type")
        approve.clicked.connect(lambda: self.movement_decision("approved"))
        reject = QPushButton("Reject this type")
        reject.clicked.connect(lambda: self.movement_decision("rejected"))
        for button in (preview, approve, reject):
            actions.addWidget(button)
            self.edit_controls.append(button)
        self.movement_note = QLabel("Select a recording to review movement detection.")
        self.movement_note.setWordWrap(True)
        layout.addWidget(self.movement_note)
        view = QVBoxLayout()
        layout.addLayout(view, 1)
        self.preview_layouts["movement_qc"] = view

        detail = self.pages["movement_detail"]
        detail.addWidget(QLabel("Open a detected event from the Movement detection QC tab. "
                                "Panel order: Vm, LFP, pupil, whisker, face; missing Vm is omitted."))
        controls = QHBoxLayout()
        detail.addLayout(controls)
        self.movement_event_number = QSpinBox()
        self.movement_event_number.setRange(0, 0)
        self.movement_event_number.setEnabled(False)
        controls.addWidget(QLabel("Event number"))
        controls.addWidget(self.movement_event_number)
        detail_button = QPushButton("Load individual movement")
        detail_button.clicked.connect(self.load_movement_detail)
        controls.addWidget(detail_button)
        self.edit_controls.extend([self.movement_event_number, detail_button])
        self.movement_detail_note = QLabel("Detected events will appear after QC preview loads.")
        detail.addWidget(self.movement_detail_note)
        view = QVBoxLayout()
        detail.addLayout(view, 1)
        self.preview_layouts["movement_detail"] = view

    def movement_parameters(self):
        return MovementParameters(**{key: spin.value() for key, spin in self.movement_spins.items()})

    def movement_criteria_changed(self, *_):
        if self._movement_restoring:
            return
        self._movement_data = None
        self.clear_preview("movement_qc")
        self.clear_preview("movement_detail")
        self.movement_event_number.setRange(0, 0)
        self.movement_event_number.setEnabled(False)
        try:
            parameters = self.movement_parameters()
            parameters.validate()
            self.settings.save_movement(parameters)
            self.movement_record_changed()
            self.invalidate()
        except ValueError as error:
            self.movement_note.setText(str(error))
            self.result = None
            self.save_button.setEnabled(False)

    def refresh_movement_records(self):
        if not hasattr(self, "movement_record") or self.table.rowCount() != len(self.rows):
            return
        previous = self.movement_record.currentData()
        previous_key = ((previous["path"], previous["raw_cell_id"], previous["session_id"])
                        if previous else None)
        self.movement_record.blockSignals(True)
        self.movement_record.clear()
        for index, row in enumerate(self.rows):
            if self.table.item(index, 3).checkState() == Qt.Checked:
                self.movement_record.addItem(f"{row['mouse_id']} / {row['session_id']}", row)
                if (row["path"], row["raw_cell_id"], row["session_id"]) == previous_key:
                    self.movement_record.setCurrentIndex(self.movement_record.count()-1)
        self.movement_record.blockSignals(False)
        self.movement_record_changed()

    def movement_record_changed(self, *_):
        self._movement_data = None
        self.clear_preview("movement_qc")
        self.clear_preview("movement_detail")
        self.movement_event_number.setRange(0, 0)
        self.movement_event_number.setEnabled(False)
        row = self.movement_record.currentData()
        if row is None:
            self.movement_note.setText("Select Movement for a recording in the Datasets table.")
            return
        try:
            parameters = self.movement_parameters()
            parameters.validate()
            row["movement_reviews"] = self.settings.load_movement_reviews(row, parameters)
            self.movement_record.setItemData(self.movement_record.currentIndex(), row)
            for source in self.rows:
                if (source["path"], source["raw_cell_id"], source["session_id"]) == (row["path"], row["raw_cell_id"], row["session_id"]):
                    source["movement_reviews"] = row["movement_reviews"]
            statuses = [f"{name.replace('_', ' ')}: {row['movement_reviews'].get(name, {}).get('status', 'pending')}"
                        for name in MOVEMENT_TYPES]
            self.movement_note.setText(" | ".join(statuses))
        except ValueError as error:
            self.movement_note.setText(str(error))

    def load_movement_qc(self, checked=False):
        row = self.movement_record.currentData()
        if row is None or self.worker is not None:
            return
        try:
            parameters = self.movement_parameters()
            parameters.validate()
        except ValueError as error:
            self.show_error(str(error))
            return
        def ready(data):
            self._movement_data = data
            self._movement_row_signature = review_signature(row, parameters)
            self.movement_type_changed()
            self.status.setText("Detected movement events. Inspect markers and each individual event before approval.")
        self.task(lambda log, cancel: load_movement_review(row, parameters, cancel), ready)

    def movement_type_changed(self, *_):
        data = self._movement_data
        if data is None:
            return
        name = self.movement_type.currentData()
        self.show_figure("movement_qc", movement_review_figure(data, name))
        count = len(data["onsets"][name])
        self.movement_event_number.setRange(1 if count else 0, count)
        self.movement_event_number.setEnabled(bool(count))
        self.clear_preview("movement_detail")
        self.movement_detail_note.setText(f"{count} detected {name.replace('_', ' ')} events; choose an event number and load it.")

    def movement_decision(self, status):
        row = self.movement_record.currentData()
        if row is None or self._movement_data is None:
            self.show_error("Detect and preview this recording before recording a QC decision")
            return
        parameters = self.movement_parameters()
        if review_signature(row, parameters) != self._movement_row_signature:
            self.show_error("Movement criteria or source revision changed; preview again")
            return
        try:
            check_source(row)
        except (OSError, ValueError) as error:
            self.show_error(str(error))
            return
        name = self.movement_type.currentData()
        reviews = self.settings.save_movement_review(row, parameters, name, status)
        row["movement_reviews"] = reviews
        self.movement_record.setItemData(self.movement_record.currentIndex(), row)
        for source in self.rows:
            if (source["path"], source["raw_cell_id"], source["session_id"]) == (row["path"], row["raw_cell_id"], row["session_id"]):
                source["movement_reviews"] = deepcopy(reviews)
        self.invalidate(preserve_movement_qc=True)
        self.movement_note.setText(" | ".join(f"{kind.replace('_', ' ')}: {reviews.get(kind, {}).get('status', 'pending')}"
                                               for kind in MOVEMENT_TYPES))
        self.status.setText(f"{name.replace('_', ' ').title()} {status}; analyze again to update group results.")
        self.movement_results_note.setText(
            "QC decision saved. Click Analyze selected recordings to build or refresh the movement groups.")

    def load_movement_detail(self, checked=False):
        row, data = self.movement_record.currentData(), self._movement_data
        name = self.movement_type.currentData()
        if row is None or data is None or self.worker is not None or not len(data["onsets"][name]):
            return
        parameters = self.movement_parameters()
        index = data["onsets"][name][self.movement_event_number.value()-1]
        when = float(data["time_s"][index])
        group_parameters = self.parameters()
        def ready(detail):
            title = f"{row['mouse_id']} / {row['session_id']} | {name.replace('_', ' ')} | {when:.3f} s"
            self.show_figure("movement_detail", movement_detail_figure(detail, title))
            self.status.setText("Individual movement preview loaded on the saved WaveSurfer clock.")
        self.task(lambda log, cancel: load_movement_detail(row, parameters, group_parameters, when, cancel), ready)

    def restore_controls(self, parameters, display):
        self._restoring = True
        for control in self.edit_controls:
            control.blockSignals(True)
        try:
            for key, spin in self.spins.items():
                spin.setValue(parameters[key])
            for key, peers in self.shared_spins.items():
                for peer in peers:
                    peer.setValue(parameters[key])
            self.filter_enabled.setChecked(parameters["lfp_filter_enabled"])
            self.ramp_require_three.setChecked(parameters["ramp_require_three"])
            common = display["heatmaps"]["vm"]
            self.heatmap_full.setChecked(common["full_range"])
            self.heatmap_start.setValue(common["start_s"])
            self.heatmap_end.setValue(common["end_s"])
            for signal, colors in self.heatmap_colors.items():
                config = display["heatmaps"][signal]
                colors["auto"].setChecked(config["auto_color"])
                colors["low"].setValue(config["color_min"])
                colors["high"].setValue(config["color_max"])
                colors["bin"].setValue(config["frequency_bin_hz"])
        finally:
            for control in self.edit_controls:
                control.blockSignals(False)
        self.update_heatmap_display()
        self.update_method_label()
        self._restoring = False

    def add_ap_controls(self, layout):
        self.ap_spins = {}
        self._ap_updating = False
        basic = QHBoxLayout()
        layout.addLayout(basic)
        advanced = QGroupBox("Advanced AP boundary searches")
        advanced.setCheckable(True)
        advanced.setChecked(False)
        advanced_body = QWidget()
        advanced_form = QHBoxLayout(advanced_body)
        advanced_layout = QVBoxLayout(advanced)
        advanced_layout.addWidget(advanced_body)
        advanced_body.setVisible(False)
        advanced.toggled.connect(advanced_body.setVisible)
        layout.addWidget(advanced)
        for key, label in (("dvdt_threshold", "dV/dt (mV/ms)"), ("pre_buffer_ms", "Before onset (ms)"),
                           ("post_buffer_ms", "After recovery (ms)"), ("min_separation_ms", "Separation (ms)"),
                           ("onset_search_ms", "Onset search (ms)"), ("peak_search_ms", "Peak search (ms)"),
                           ("recovery_search_ms", "Recovery search (ms)")):
            box = QDoubleSpinBox()
            box.setDecimals(3)
            box.setRange(0 if "buffer" in key else .001, 10000)
            box.setValue(getattr(APRemovalParameters(), key))
            box.valueChanged.connect(self.ap_parameters_changed)
            target = advanced_form if "search" in key else basic
            target.addWidget(QLabel(label))
            target.addWidget(box)
            self.ap_spins[key] = box
            self.edit_controls.append(box)
        reset = QPushButton("Reset to cell-type defaults")
        reset.clicked.connect(self.reset_ap)
        layout.addWidget(reset)
        self.edit_controls.append(reset)
        self.ap_note = QLabel("Select a Vm recording to review AP removal before analysis.")
        self.ap_note.setWordWrap(True)
        layout.addWidget(self.ap_note)

    def refresh_ap_records(self):
        if "ap_traces" not in self.selectors or self.table.rowCount() != len(self.rows):
            return
        selector = self.selectors["ap_traces"]
        previous = selector.currentData()
        previous_key = recording_key(previous) if previous else None
        selector.blockSignals(True)
        selector.clear()
        for i, row in enumerate(self.rows):
            if (row["raw_cell_id"] is not None and
                    (self.table.item(i, 0).checkState() == Qt.Checked or
                     self.table.item(i, 3).checkState() == Qt.Checked)):
                selector.addItem(f"{row['mouse_id']} / {row['raw_cell_id']} / {row['session_id']}", row)
                if recording_key(row) == previous_key:
                    selector.setCurrentIndex(selector.count()-1)
        selector.blockSignals(False)
        current = selector.currentData()
        if current is None or recording_key(current) != previous_key:
            self.ap_record_changed()

    def ap_record_changed(self):
        self.clear_preview("ap_traces")
        row = self.selectors["ap_traces"].currentData()
        self._ap_updating = True
        try:
            parameters = parameters_for_row(row) if row else APRemovalParameters()
            for key, spin in self.ap_spins.items():
                spin.setValue(getattr(parameters, key))
                spin.setEnabled(row is not None)
        finally:
            self._ap_updating = False
        self.ap_note.setText("Settings apply only to this recording; firing rates use these same detections. Apply and preview to inspect." if row else "No selected Vm recording. LFP-only recordings do not need AP removal.")

    def ap_parameters_changed(self, *_):
        if self._ap_updating:
            return
        selector = self.selectors["ap_traces"]
        row = selector.currentData()
        if row is None:
            return
        parameters = APRemovalParameters(**{k: spin.value() for k, spin in self.ap_spins.items()})
        parameters.validate()
        # QComboBox may copy dictionaries; update the canonical catalog row too.
        for source in self.rows:
            if recording_key(source) == recording_key(row):
                source["ap_removal"] = asdict(parameters)
        row["ap_removal"] = asdict(parameters)
        selector.setItemData(selector.currentIndex(), row)
        self.clear_preview("ap_traces")
        self.invalidate()
        self.ap_note.setText("AP settings changed for this recording. Apply and preview to inspect; downstream results need reanalysis.")

    def reset_ap(self):
        row = self.selectors["ap_traces"].currentData()
        if row is None:
            return
        self._ap_updating = True
        for key, value in asdict(APRemovalParameters.for_cell_type(row["cell_type"])).items():
            self.ap_spins[key].setValue(value)
        self._ap_updating = False
        self.ap_parameters_changed()

    def apply_ap_preview(self, checked=False):
        row = self.selectors["ap_traces"].currentData()
        if row is None or self.worker is not None:
            return
        full, start, end = self.trace_controls["ap_traces"]
        bounds = None if full.isChecked() else (start.value(), end.value())
        if bounds is not None and bounds[0] >= bounds[1]:
            self.show_error("Trace start must be before trace end")
            return
        self.settings.save_ap(row, parameters_for_row(row))
        choice = dict(kind="trace", view="ap_removed", index=0,
                      title=f"{row['mouse_id']} / {row['raw_cell_id']} / {row['session_id']} | AP removal")
        context = dict(parameters=asdict(self.parameters()))
        def ready(data):
            self.show_figure("ap_traces", make_figure(context, choice, data))
            info = data["ap_removal"]
            reasons = sorted({reason for flag in info["flags"] for reason in flag.split("; ") if reason})
            labels = dict(onset_search_limit="Onset not found within search limit",
                          recovery_search_limit="Recovery not found within search limit",
                          missing_interpolation_anchor="Cut lacks valid samples on both sides")
            self.ap_note.setText(f"{len(info['peak_indices'])} detected APs; {info['flagged_spikes']} flagged. "
                                 + ("Flags: " + "; ".join(labels.get(r, r) for r in reasons) if reasons else "All detected cuts have valid boundaries and anchors."))
            self.status.setText("AP preview uses the same settings and native samples as downstream analysis.")
        self.status.setText("Loading native Vm and applying this recording's AP settings…")
        self.task(lambda log, cancel: load_ap_preview(row, bounds=bounds, cancel=cancel), ready)

    def reset_defaults(self):
        self.settings.reset()
        self._applied_parameters, display = self.settings.load()
        self.restore_controls(self._applied_parameters, display)
        self._movement_restoring = True
        for key, value in asdict(MovementParameters()).items():
            self.movement_spins[key].setValue(value)
        self._movement_restoring = False
        self.movement_min_events.setValue(MovementGroupParameters().min_events_per_unit_period)
        self._movement_group_parameters = MovementGroupParameters()
        self._movement_group_dirty = False
        self.movement_record_changed()
        self.invalidate()

    def remember_settings(self):
        if not self._restoring and self._display_valid:
            self.settings.save(self._applied_parameters, self.display_settings)

    def add_period_controls(self, layout, tab):
        group = QGroupBox("Shared PRE / POST / linked follow-up comparison periods")
        layout.addWidget(group)
        rows = QVBoxLayout(group)
        self.period_spins[tab] = {}
        for period, reference, start_key, end_key, limits in (
                ("PRE", "from first infusion onset", "pre_start_s", "pre_end_s", (-86400, 0)),
                ("POST", "from final infusion end", "post_start_s", "post_end_s", (0, 86400)),
                ("FOLLOW-UP", "from later recording start", "followup_start_s", "followup_end_s", (0, 86400))):
            row = QHBoxLayout()
            rows.addLayout(row)
            row.addWidget(QLabel(f"{period} ({reference})"))
            for label, name in (("Start (s)", start_key), ("End (s)", end_key)):
                row.addWidget(QLabel(label))
                self.period_spins[tab][name] = self.add_analysis_spin(row, name, *limits, shared=True)
            row.addStretch(1)

    def add_analysis_spin(self, layout, key, low, high, shared=False):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setValue(getattr(GroupParameters(), key))
        if shared:
            self.shared_spins.setdefault(key, []).append(spin)
            spin.valueChanged.connect(lambda value, name=key, source=spin:
                                      self.shared_spin_changed(name, source, value))
            self.spins.setdefault(key, spin)
        else:
            if key in self.spins:
                raise ValueError(f"Duplicate analysis control: {key}")
            spin.valueChanged.connect(self.invalidate)
            self.spins[key] = spin
        if key in {"moving_window_s", "moving_step_s", "min_coverage", "bin_power_low_hz",
                   "bin_power_high_hz", "spectral_window_s", "spectral_step_s", "lfp_low_hz", "lfp_high_hz"}:
            spin.valueChanged.connect(self.update_method_label)
        layout.addWidget(spin)
        self.edit_controls.append(spin)
        return spin

    def shared_spin_changed(self, key, source, value):
        for peer in self.shared_spins[key]:
            if peer is not source:
                blocker = QSignalBlocker(peer)
                peer.setValue(value)
                del blocker
        self.invalidate()

    def recalculate(self, tab):
        self._return_tab = tab
        self.analyze()

    def add_heatmap_controls(self, layout):
        time = QHBoxLayout()
        layout.addLayout(time)
        self.heatmap_full = QCheckBox("Full heatmap time range")
        self.heatmap_full.setChecked(True)
        time.addWidget(self.heatmap_full)
        self.heatmap_start, self.heatmap_end = QDoubleSpinBox(), QDoubleSpinBox()
        for label, spin, value in (("Start (s)", self.heatmap_start, -60), ("End (s)", self.heatmap_end, 60)):
            spin.setRange(-86400, 86400)
            spin.setDecimals(3)
            spin.setValue(value)
            time.addWidget(QLabel(label))
            time.addWidget(spin)
        self.heatmap_colors = {}
        for signal, units in (("vm", "mV²/Hz"), ("lfp", "µV²/Hz")):
            row = QHBoxLayout()
            layout.addLayout(row)
            row.addWidget(QLabel(f"{signal.upper()} colors ({units})"))
            auto = QCheckBox("Automatic limits")
            auto.setChecked(True)
            scale = QComboBox()
            scale.addItem("Linear", "linear")
            width = QDoubleSpinBox()
            width.setRange(.01, 10000)
            width.setDecimals(3)
            width.setValue(1.)
            row.addWidget(QLabel("Heatmap bin width (Hz)"))
            row.addWidget(width)
            row.addWidget(auto)
            row.addWidget(scale)
            low, high = QDoubleSpinBox(), QDoubleSpinBox()
            defaults = HeatmapDisplay.for_signal(signal)
            for label, spin, value in (("Minimum", low, defaults.color_min), ("Maximum", high, defaults.color_max)):
                spin.setRange(0 if signal == "vm" else -1e12, 1e12)
                spin.setDecimals(8)
                spin.setValue(value)
                row.addWidget(QLabel(label))
                row.addWidget(spin)
            self.heatmap_colors[signal] = dict(auto=auto, scale=scale, low=low, high=high, bin=width)
        layout.addWidget(QLabel("Heatmaps only: time is relative to first infusion onset. Auto colors use visible data. "
                               "Heatmap bin width combines native frequency bins; it does not change the Hann window or band power."))
        controls = [self.heatmap_full, self.heatmap_start, self.heatmap_end]
        controls += [widget for colors in self.heatmap_colors.values() for widget in colors.values()]
        self.edit_controls.extend(controls)
        for control in controls:
            if isinstance(control, QCheckBox):
                control.toggled.connect(self.update_heatmap_display)
            elif isinstance(control, QComboBox):
                control.currentIndexChanged.connect(self.update_heatmap_display)
            else:
                control.valueChanged.connect(self.update_heatmap_display)
        self.heatmap_control_state()

    def heatmap_control_state(self):
        enabled = self.worker is None
        for spin in (self.heatmap_start, self.heatmap_end):
            spin.setEnabled(enabled and not self.heatmap_full.isChecked())
        for colors in self.heatmap_colors.values():
            for key in ("low", "high"):
                colors[key].setEnabled(enabled and not colors["auto"].isChecked())

    def update_heatmap_display(self, *_):
        self.heatmap_control_state()
        try:
            settings = {}
            for signal, colors in self.heatmap_colors.items():
                config = HeatmapDisplay(full_range=self.heatmap_full.isChecked(), start_s=self.heatmap_start.value(),
                    end_s=self.heatmap_end.value(), auto_color=colors["auto"].isChecked(),
                    color_min=colors["low"].value(), color_max=colors["high"].value(), scale=colors["scale"].currentData(),
                    frequency_bin_hz=colors["bin"].value())
                config.validate(signal)
                window = self.result["parameters"]["spectral_window_s"] if self.result is not None else self.spins["spectral_window_s"].value()
                if config.frequency_bin_hz + 1e-9 < 1/window:
                    raise ValueError(f"Heatmap bin width must be at least the native spacing ({1/window:g} Hz)")
                settings[signal] = asdict(config)
        except ValueError as error:
            self._display_valid = False
            self.save_button.setEnabled(False)
            self.status.setText(str(error))
            return
        self._display_valid = True
        self.display_settings = dict(heatmaps=settings)
        self.remember_settings()
        if self.result is not None:
            self.result["display_settings"] = deepcopy(self.display_settings)
            for level, selectors in (("group", self.selectors), ("individual", self.individual_selectors)):
                choice = selectors["power"].currentData()
                if choice is not None and choice["kind"] in {"heatmap", "individual"}:
                    self.preview("power", level)
            self.save_button.setEnabled(self.worker is None and not self._movement_group_dirty)
            self.status.setText("Heatmap display updated; numerical results are unchanged.")

    def update_method_label(self, *_):
        window, step = self.spins["spectral_window_s"].value(), self.spins["spectral_step_s"].value()
        overlap = f"{100*(1-step/window):g}% overlap" if step <= window else "INVALID: step exceeds window"
        filtering = (f"LFP edge guard: {3/self.spins['lfp_low_hz'].value():g} s per segment end; power near cutoffs is attenuated."
                     if self.filter_enabled.isChecked() else "LFP filter disabled: SD/power use unfiltered LFP.")
        self.moving_method_label.setText(
            f"Centered {self.spins['moving_window_s'].value():g}-second moving window / "
            f"{self.spins['moving_step_s'].value():g}-second step; "
            f"minimum valid coverage {self.spins['min_coverage'].value():.0%}. "
            "Mean voltage, Vm firing rate (AP count / valid seconds) and "
            f"{self.spins['bin_power_low_hz'].value():g}–{self.spins['bin_power_high_hz'].value():g} Hz power "
            "subtract each recording's shared PRE baseline. Absolute values and baselines are exported.")
        self.method_label.setText(
            f"Power: Hann {window:g} s / step {step:g} s; {overlap}; "
            f"nominal native frequency spacing: {1/window:g} Hz. "
            "PRE/POST power: Vm in mV²; LFP in µV². Vm uses applied per-recording AP settings.\n"
            "These periods and processing settings also affect other analysis steps; "
            "the shared minimum valid coverage is set in step 6. " + filtering)

    def parameters(self):
        return GroupParameters(**{key: spin.value() for key, spin in self.spins.items()},
            lfp_filter_enabled=self.filter_enabled.isChecked(), ramp_require_three=self.ramp_require_three.isChecked())

    def invalidate(self, *_, preserve_movement_qc=False):
        if self._rendering:
            return
        self.result = None
        self.save_button.setEnabled(False)
        self.ramp_table.setRowCount(0)
        self.ramp_data = None
        self.ramp_sweep.clear()
        for key in self.selectors:
            if key != "ap_traces":
                self.selectors[key].clear()
                self.clear_preview(key)
        for key, selector in self.individual_selectors.items():
            selector.clear()
            self.clear_preview(key+"_individual")
        self.moving_compare_first.clear()
        self.moving_compare_second.clear()
        self.clear_preview("vm_compare")
        self._movement_figure_choices = []
        self.refresh_ap_records()
        if not preserve_movement_qc:
            self.refresh_movement_records()
        self.movement_results_note.setText(
            "Select Movement in Datasets, review every event type for each selected recording, "
            "then click Analyze selected recordings to build the groups.")
        self.status.setText("Selection/parameters changed. Analyze to refresh results.")

    def clear_preview(self, key):
        layout = self.preview_layouts[key]
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:
                widget.close()
                widget.deleteLater()
        if key in self.figures:
            self.figures.pop(key).clear()

    def task(self, function, completed, failed=None):
        if self.worker is not None:
            return
        for control in self.edit_controls:
            control.setEnabled(False)
        self.save_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        worker = Task(function, self)
        self.worker = worker
        worker.log.connect(self.log.appendPlainText)
        worker.result.connect(completed)
        worker.error.connect(self.show_error)
        if failed is not None:
            worker.error.connect(failed)
        worker.finished.connect(self.finished)
        worker.start()

    def finished(self):
        worker, self.worker = self.worker, None
        for control in self.edit_controls:
            control.setEnabled(True)
        self.heatmap_control_state()
        self.stop_button.setEnabled(False)
        self.save_button.setEnabled(self.result is not None and self._display_valid
                                    and not self._movement_group_dirty)
        if worker is not None:
            worker.deleteLater()

    def show_error(self, text):
        self.log.appendPlainText(text)
        self.status.setText(text.splitlines()[-1])
        if "Cancelled" not in text:
            QMessageBox.warning(self, "Group analysis needs attention", text)

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select infusion intermediate datasets", "", "HDF5 (*.h5)")
        if paths:
            self.load_paths(paths)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Discover saved infusion datasets")
        if folder:
            current = list(self.paths)
            self.task(lambda log, cancel: read_catalog(current + discover_datasets(folder), log, cancel), self.catalog_ready)

    def load_paths(self, paths):
        combined = list(dict.fromkeys(self.paths + list(paths)))
        self.task(lambda log, cancel: read_catalog(combined, log, cancel), self.catalog_ready)

    def catalog_ready(self, rows):
        previous = {(row["path"], row["raw_cell_id"], row["session_id"]):
                    [self.table.item(i, col).checkState() == Qt.Checked for col in (0, 1, 2, 3)]
                    for i, row in enumerate(self.rows)}
        for row in rows:
            key = (row["path"], row["raw_cell_id"], row["session_id"])
            if key in previous and not row["version_conflict"]:
                row["include_vm"], row["include_lfp"], row["include_ramp"], row["include_movement"] = previous[key]
        self.invalidate()
        for row in rows:
            prior = next((r for r in self.rows if recording_key(r) == recording_key(row)), None)
            if row["raw_cell_id"] is not None:
                row["ap_removal"] = deepcopy(prior["ap_removal"]) if prior and "ap_removal" in prior else asdict(self.settings.load_ap(row))
        self.rows = rows
        self.clear_tracking_preview()
        self.tracking_selector.clear()
        for row in rows:
            self.tracking_selector.addItem(
                f"{row['mouse_id']} / cell {row['raw_cell_id'] or 'LFP'} / {row['session_id']} / {Path(row['path']).name}",
                (row["path"], row["raw_cell_id"], row["session_id"]))
        self.paths = list(dict.fromkeys(row["path"] for row in rows))
        self._rendering = True
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable if signal in {"lfp", "movement"} or row["raw_cell_id"] is not None else Qt.NoItemFlags)
                item.setCheckState(Qt.Checked if row.get("include_"+signal, False) else Qt.Unchecked)
                self.table.setItem(index, col, item)
            values = [row["mouse_id"], row["recording_date"], row["raw_cell_id"] or "—", row["cell_type"] or "LFP only",
                f"{row['treatment']} / {row['dose_mg_kg']} mg/kg", f"{row['vm_region'] or '—'} / {row['lfp_region']}",
                row["ramp_pre"], row["ramp_post"], row["session_id"], "Choose one revision" if row["version_conflict"] else "", row["path"]]
            for col, value in enumerate(values, 4):
                item = QTableWidgetItem(str(value))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(str(value))
                self.table.setItem(index, col, item)
        self._rendering = False
        self.refresh_ap_records()
        self.refresh_movement_records()
        self.status.setText(f"Loaded {len(rows)} recordings from {len(self.paths)} files. Review Vm/LFP/ramp/movement selections.")
        for preview in self.saved_test_previews.values():
            preview.set_catalog(rows)

    def clear(self):
        self.catalog_ready([])

    def clear_tracking_preview(self):
        if self.tracking_preview is not None:
            self.tracking_preview.close()
            self.tracking_preview.deleteLater()
            self.tracking_preview = None

    def load_tracking_preview(self):
        key = self.tracking_selector.currentData()
        if key is None or self.worker is not None:
            return
        row = next(r for r in self.rows if (r["path"], r["raw_cell_id"], r["session_id"]) == key)
        def load(log, cancel):
            check_source(row)
            dataset = load_dataset(row["path"])
            session = get_session(dataset, row["raw_cell_id"], row["session_id"])
            camera = session["video"]["cam0"]
            original = Path(camera["source_paths"].get("source_video") or camera["source_identity"]["path"])
            if not original.is_file():
                return session, None
            identity = video_identity(original)
            if any(identity[field] != camera["source_identity"][field]
                   for field in ("size", "edge_sha256")):
                raise ValueError("Original video no longer matches the saved tracking identity")
            return session, str(original)
        def ready(prepared):
            session, video = prepared
            if video is None:
                video, _ = QFileDialog.getOpenFileName(self, "Locate original cam0 video", "", "Video (*.avi)")
                if not video:
                    return
                identity = video_identity(video)
                expected = session["video"]["cam0"]["source_identity"]
                if any(identity[field] != expected[field] for field in ("size", "edge_sha256")):
                    self.show_error("Selected video does not match the saved tracking identity")
                    return
            self.clear_tracking_preview()
            try:
                self.tracking_preview = InfusionQC(session, self, video, embedded=True, read_only=True)
                self.tracking_view.addWidget(self.tracking_preview)
                self.status.setText(f"Saved video/tracking preview: {row['session_id']}")
            except Exception as error:
                self.show_error(str(error))
        self.task(load, ready)

    def analyze(self):
        try:
            parameters = self.parameters()
            parameters.validate()
            movement_parameters = self.movement_parameters()
            movement_parameters.validate()
            movement_group_parameters = MovementGroupParameters(self.movement_min_events.value())
            movement_group_parameters.validate()
            self.update_heatmap_display()
            if not self._display_valid:
                raise ValueError("Correct the heatmap display controls before analysis")
            rows = deepcopy(self.rows)
            for index, row in enumerate(rows):
                for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                    row["include_"+signal] = self.table.item(index, col).checkState() == Qt.Checked
                if row["include_movement"]:
                    row["movement_reviews"] = self.settings.load_movement_reviews(row, movement_parameters)
                    signature = review_signature(row, movement_parameters)
                    pending = [name for name in MOVEMENT_TYPES if row["movement_reviews"].get(name, {}).get("signature") != signature]
                    if pending:
                        raise ValueError(f"Movement QC pending for {row['session_id']}: {', '.join(pending)}")
            validate_selection(rows)
        except ValueError as error:
            self.show_error(str(error))
            return
        self.invalidate()
        self.status.setText("Analyzing saved data; no tracking or training will run.")
        self.movement_results_note.setText("Analyzing selected recordings and building movement groups…")
        self.task(lambda log, cancel: analyze_datasets(rows, parameters, log, cancel, movement_parameters,
            movement_group_parameters), self.analysis_ready)

    def analysis_ready(self, result):
        self.result = result
        self._movement_group_dirty = False
        self._movement_group_parameters = MovementGroupParameters(**result.get("movement_group_parameters", {}))
        self.movement_min_events.blockSignals(True)
        self.movement_min_events.setValue(self._movement_group_parameters.min_events_per_unit_period)
        self.movement_min_events.blockSignals(False)
        self.settings.save_movement_group(self._movement_group_parameters)
        self._applied_parameters = result["parameters"]
        self.remember_settings()
        self.result["display_settings"] = deepcopy(self.display_settings)
        self.ramp_table.setRowCount(0)
        for record in result["records"]:
            if "ramp" not in record:
                continue
            meta, ramp = record["metadata"], record["ramp"]
            pre, post = ramp["periods"]["pre"], ramp["periods"]["post"]
            values = [f"{meta['mouse_id']} / {meta['raw_cell_id']}", meta["session_id"],
                      f"{pre['mean_pA']:.3g}", f"{pre['valid_count']}/{pre['expected_count']}",
                      f"{post['mean_pA']:.3g}", f"{post['valid_count']}/{post['expected_count']}",
                      "Yes" if not ramp["reason"] else "No", ramp["reason"]]
            index = self.ramp_table.rowCount()
            self.ramp_table.insertRow(index)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(value)
                self.ramp_table.setItem(index, col, item)
        for key, selector in self.selectors.items():
            if key != "ap_traces":
                selector.clear()
        for selector in self.individual_selectors.values():
            selector.clear()
        for choice in figure_choices(result):
            tab = choice["tab"]
            if tab in {"ap_traces", "movement_results"}:
                continue
            selectors = (self.individual_selectors if tab in self.split_tabs
                         and choice_level(choice) == "individual" else self.selectors)
            selectors[tab].addItem(choice["title"], choice)
        self.moving_compare_first.blockSignals(True)
        self.moving_compare_first.clear()
        for choice in figure_choices(result):
            if choice["kind"] in {"moving", "individual_moving"}:
                self.moving_compare_first.addItem(choice["title"], choice)
        self.moving_compare_first.blockSignals(False)
        self.populate_moving_second()
        self.populate_movement_results()
        for record in result["records"]:
            row = record["metadata"]
            if "ap_removal" in row:
                self.settings.save_ap(row, parameters_for_row(row))
        self.status.setText(f"Analyzed {len(result['records'])} recordings; {len(result['groups'])} signal/condition groups; "
                            f"{len(result.get('movement_groups', []))} movement groups; "
                            f"{len(result['skipped'])} skipped. Coverage, reasons and statistics are included in exports.")
        self.save_button.setEnabled(self.worker is None and self._display_valid)
        if self._return_tab is not None:
            self.tabs.setCurrentIndex(list(self.pages).index(self._return_tab))
            self._return_tab = None
            return
        for key in ("movement_results", "vm", "power", "variability", "ramp", "traces"):
            if self.selectors[key].count() or self.individual_selectors.get(key) and self.individual_selectors[key].count():
                self.tabs.setCurrentIndex(list(self.pages).index(key))
                break

    def populate_moving_second(self, *_):
        first = self.moving_compare_first.currentData()
        second = self.moving_compare_second
        previous = second.currentData()
        second.blockSignals(True)
        second.clear()
        if first is not None:
            for choice in figure_choices(self.result) if self.result is not None else []:
                if (choice["kind"] in {"moving", "individual_moving"} and choice != first
                        and (choice["signal"], choice["metric"]) == (first["signal"], first["metric"])):
                    second.addItem(choice["title"], choice)
            if previous is not None:
                for index in range(second.count()):
                    if second.itemData(index) == previous:
                        second.setCurrentIndex(index)
                        break
        second.blockSignals(False)
        self.preview_moving_compare()

    def preview_moving_compare(self, *_):
        first = self.moving_compare_first.currentData()
        second = self.moving_compare_second.currentData()
        self.clear_preview("vm_compare")
        if self.result is None or first is None or second is None:
            return
        choice = dict(kind="moving_compare", first=first, second=second)
        try:
            self.show_figure("vm_compare", make_figure(self.result, choice))
        except ValueError as error:
            self.status.setText(str(error))

    def preview(self, tab, level="group"):
        if tab == "ap_traces":
            self.ap_record_changed()
            return
        key = tab+"_individual" if level == "individual" and tab in self.split_tabs else tab
        self.clear_preview(key)
        selectors = self.individual_selectors if level == "individual" and tab in self.split_tabs else self.selectors
        choice = selectors[tab].currentData()
        if self.result is None or choice is None or (tab == "movement_results" and self._movement_group_dirty):
            return
        if tab == "ramp":
            self.ramp_data = None
            self.ramp_sweep.clear()
        try:
            self.show_figure(tab, make_figure(self.result, choice), level)
        except ValueError as error:
            self.status.setText(str(error))

    def show_figure(self, tab, fig, level="group"):
        key = tab+"_individual" if level == "individual" and tab in self.split_tabs else tab
        self.clear_preview(key)
        self.figures[key] = fig
        canvas = FigureCanvasQTAgg(fig)
        self.preview_layouts[key].addWidget(NavigationToolbar2QT(canvas, self))
        self.preview_layouts[key].addWidget(canvas)
        canvas.draw_idle()

    def load_trace(self, checked=False, tab="traces"):
        if tab == "ap_traces":
            self.apply_ap_preview()
            return
        choice = self.selectors[tab].currentData()
        if self.result is None or choice is None or self.worker is not None:
            return
        full, start, end = self.trace_controls[tab]
        bounds = None if full.isChecked() else (start.value(), end.value())
        if bounds is not None and bounds[0] >= bounds[1]:
            self.show_error("Trace start must be before trace end")
            return
        result = self.result
        row = result["records"][choice["index"]]["metadata"]
        self.status.setText("Loading and processing full finite segments at native sampling rate…")
        def ready(data):
            self.show_figure(tab, make_figure(result, choice, data))
            self.status.setText("Trace preview loaded at native sampling rate; gaps retained.")
        loader = load_ap_preview if tab == "ap_traces" else load_lfp_preview
        self.task(lambda log, cancel: loader(row, GroupParameters(**result["parameters"]), bounds, cancel), ready)

    def load_ramps(self):
        choice = self.individual_selectors["ramp"].currentData()
        if self.result is None or choice is None or self.worker is not None:
            return
        if choice["kind"] != "ramp_trace":
            self.status.setText("Choose a recording's Ramp raw sweeps entry before loading.")
            return
        row = self.result["records"][choice["index"]]["metadata"]
        def ready(data):
            self.ramp_data = data
            self.ramp_period_changed()
            self.status.setText("Saved ramp sweeps loaded; reviewed thresholds retained.")
        self.task(lambda log, cancel: load_ramp_preview(row, cancel), ready)

    def ramp_period_changed(self, *_):
        self.ramp_sweep.blockSignals(True)
        self.ramp_sweep.clear()
        if self.ramp_data is not None:
            period = self.ramp_period.currentText().lower()
            self.ramp_sweep.addItems(list(self.ramp_data[period].get("sweeps", {})))
        self.ramp_sweep.blockSignals(False)
        self.draw_ramp()

    def draw_ramp(self, *_):
        if self.ramp_data is None or self.result is None:
            return
        choice = self.individual_selectors["ramp"].currentData()
        if choice is None or choice["kind"] != "ramp_trace":
            return
        choice = dict(choice, period=self.ramp_period.currentText().lower(), sweep=self.ramp_sweep.currentText() or None)
        self.show_figure("ramp", make_figure(self.result, choice, self.ramp_data), "individual")

    def save(self):
        if self.result is None or not self._display_valid or self._movement_group_dirty:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose group-analysis output root")
        if folder:
            result, figures = self.result, self.save_figures.isChecked()
            self.task(lambda log, cancel: save_group_results(result, folder, figures, cancel, log),
                      lambda path: self.status.setText(f"Saved new group-analysis run: {path}"))

    def stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.status.setText("Stopping after the current read/calculation; partial saves remain incomplete.")

    def closeEvent(self, event):
        if self.worker is not None:
            self.stop()
            event.ignore()
            return
        for key in self.preview_layouts:
            self.clear_preview(key)
        self.clear_tracking_preview()
        for preview in self.saved_test_previews.values():
            preview.clear_data()
        event.accept()

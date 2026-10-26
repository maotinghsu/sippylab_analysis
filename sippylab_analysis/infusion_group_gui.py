"""Read-only group analysis, including on-demand LFP filter inspection."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtGui import QColor, QBrush
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QTabWidget,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QCheckBox, QGroupBox, QSpinBox,
    QListWidget, QListWidgetItem)

from .video_gui import Task
from .infusion_group import (GroupParameters, read_catalog, discover_datasets, analyze_datasets,
                             validate_selection, category_selection_rows, RevisionSelectionError)
from .infusion_group_plots import (figure_choices, make_figure, save_group_results, HeatmapDisplay,
    movement_review_figure, movement_detail_figure, choice_level)
from .infusion_group_traces import load_lfp_preview, load_ap_preview, load_ramp_preview, check_source
from .infusion_group_settings import GroupSettings
from .infusion_group_intrinsic_gui import SavedCellTestPreview
from .infusion_group_resistance_gui import ResistancePanel
from .infusion_group_ap import APRemovalParameters, parameters_for_row, recording_key
from .infusion_group_movement import (MOVEMENT_TYPES, MovementParameters, load_movement_review,
    MovementGroupParameters, build_movement_groups, attach_followup_movement_groups, load_movement_detail, review_signature)
from .infusion_dataset import load_dataset, get_session
from .infusion_group_tracking_gui import GroupTrackingPreview
from .infusion_figure_gui import FigurePopup, dockify
from .infusion_group_identity import trial_fields
from .infusion_group_membership import GroupExclusions, cell_identity
from .infusion_group_ramp_exclusions import RampGroupExclusions
from .infusion_group_ramp_comparison import compatible_ramp_groups
from .video_storage import video_identity
from .infusion_group_categories_gui import CategoryWorkflow, CATEGORIES


class InfusionGroupWindow(CategoryWorkflow, QWidget):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle("Infusion group analysis — saved intermediates")
        self.resize(1300, 880)
        self.rows, self.paths, self.result = [], [], None
        self.worker = None
        self._rendering = False
        self._group_exclusions = GroupExclusions()
        self._ramp_exclusions = RampGroupExclusions()
        self.figures = {}
        self.popups = {}
        self._preview_requested = set()
        self.preview_buttons = {}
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
        self.build_categories(root)
        datasets = self.pages["datasets"]
        datasets.addWidget(QLabel("Select saved infusion HDF5s, not raw WaveSurfer files.\n"
            "Vm uses cells; LFP groups use the first selected trial per mouse/treatment/dose (descriptive means/SEM across mice). "
            "Duplicate revisions start unchecked: select ONE version of each recording."))
        buttons = QHBoxLayout()
        datasets.addLayout(buttons)
        self.edit_controls = []
        for text, action in (("Add intermediate files…", self.add_files), ("Discover folder…", self.add_folder), ("Clear selection", self.clear)):
            button = QPushButton(text)
            button.clicked.connect(action)
            buttons.addWidget(button)
            self.edit_controls.append(button)
        self.table = QTableWidget(0, 16)
        self.table.setHorizontalHeaderLabels(["Vm", "LFP", "Ramp", "Movement", "Mouse", "Date", "Cell", "Type", "Treatment / dose", "Vm / LFP region", "PRE ramp", "POST ramp", "Recording trial", "Version conflict", "Source file", "Group exclusion"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self.invalidate)
        datasets.addWidget(self.table, 1)
        self.build_group_exclusion_controls(datasets)
        tracking = self.pages["tracking"]
        tracking.addWidget(QLabel("Read-only synchronized video, saved DLC points, Vm/LFP and movement traces. "
                                  "The original cam0 video must be available; no tracking runs here."))
        self.tracking_selector = QComboBox()
        tracking.addWidget(self.tracking_selector)
        tracking_button = QPushButton("Preview tracking / Save image...")
        tracking_button.clicked.connect(self.load_tracking_preview)
        tracking.addWidget(tracking_button)
        self.tracking_view = QVBoxLayout()
        tracking.addLayout(self.tracking_view, 1)
        self.edit_controls.extend([self.tracking_selector, tracking_button])
        self.spins = {}
        self.shared_spins = {}
        self.period_spins = {}
        review = QPushButton("Review AP removal before analysis")
        review.clicked.connect(lambda: self.show_page("ap_traces"))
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
        self.split_tabs = {"vm", "power", "ramp", "movement_results", "movement_rates", "intervals"}
        self._movement_figure_choices = []
        self.trace_controls = {}
        for key in ("vm", "power", "variability", "ramp", "traces", "ap_traces", "movement_results", "movement_rates", "intervals"):
            layout = self.pages[key]
            if key == "movement_results":
                self.movement_results_note = QLabel(
                    "Select Movement for the recordings in Datasets, review whisker and face events "
                    "for each recording, then click Analyze selected recordings to build the groups.")
                self.movement_results_note.setWordWrap(True)
                layout.addWidget(self.movement_results_note)
                movement_run = QPushButton("Analyze selected recordings to build movement groups")
                movement_run.clicked.connect(lambda: self.analyze(category="movement"))
                layout.addWidget(movement_run)
                self.edit_controls.append(movement_run)
                controls = QHBoxLayout()
                layout.addLayout(controls)
                controls.addWidget(QLabel("Minimum events per Vm cell / LFP trial / rate mouse and PRE/POST period"))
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
                self.add_analysis_spin(controls, "min_coverage", .01, 1, shared=True)
                button = QPushButton("Apply / recalculate moving summaries")
                button.clicked.connect(lambda: self.recalculate("vm"))
                controls.addWidget(button)
                self.edit_controls.append(button)
                self.moving_method_label = QLabel()
                self.moving_method_label.setWordWrap(True)
                layout.addWidget(self.moving_method_label)
                note = QLabel("The shared PRE period supplies the baseline for moving mean and firing rate; "
                              "POST does not change these moving curves. Power uses recorded Vm/LFP in Power / heatmaps. "
                              "Centered windows do not cross QC exclusions.")
                note.setWordWrap(True)
                layout.addWidget(note)
                self.filter_enabled = QCheckBox("LFP band-pass for voltage / SD / movement (zero phase)")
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
                                       "Other comparisons use the shared periods in Moving summaries / Power and minimum coverage set in Moving summaries."))
            if key == "power":
                self.add_period_controls(layout, key)
                spectral = QHBoxLayout()
                layout.addLayout(spectral)
                spectral.addWidget(QLabel("Hann window (s)"))
                self.add_analysis_spin(spectral, "spectral_window_s", .1, 600)
                spectral.addWidget(QLabel("Spectral step (s)"))
                self.add_analysis_spin(spectral, "spectral_step_s", .01, 600)
                spectral.addStretch(1)
                for prefix, label in (("vm_frequency", "Vm frequency range"), ("lfp_frequency", "LFP frequency range"),
                                      ("bin_power", "Unsmoothed power time-course band"),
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
                power_note = QLabel("Group PSD: mean ± SEM across Vm cells or LFP mice (first trial per treatment/dose). "
                                    "Individual: PRE/POST power, averaged PSD, heatmaps, time courses, and linked follow-up power.")
                power_note.setWordWrap(True)
                layout.addWidget(power_note)
                self.add_heatmap_controls(layout)
            if key == "ramp":
                minimum = QHBoxLayout()
                minimum.addWidget(QLabel("Minimum accepted sweeps per side (all qualified sweeps are averaged)"))
                self.ramp_minimum = QSpinBox()
                self.ramp_minimum.setRange(1, 100000)
                self.ramp_minimum.setValue(3)
                self.ramp_minimum.valueChanged.connect(lambda: self.invalidate(categories={"intrinsic"}))
                minimum.addWidget(self.ramp_minimum)
                layout.addLayout(minimum)
                self.edit_controls.append(self.ramp_minimum)
                self.ramp_table = QTableWidget(0, 10)
                self.ramp_table.setHorizontalHeaderLabels(["Mouse / cell", "Session / comparison", "PRE (pA)", "PRE accepted", "POST / Following (pA)", "POST / Following accepted", "Saved pair eligible", "Saved reason", "Group record pair eligible", "Group reason"])
                self.ramp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
                self.ramp_table.horizontalHeader().setStretchLastSection(True)
                layout.addWidget(self.ramp_table)
                controls = QHBoxLayout()
                self.ramp_preview_controls = controls
                self.ramp_period, self.ramp_sweep = QComboBox(), QComboBox()
                self.ramp_period.addItems(["PRE", "POST", "Following"])
                self.ramp_mouse, self.ramp_neuron = QComboBox(), QComboBox()
                for selector, width in ((self.ramp_mouse, 8), (self.ramp_neuron, 6), (self.ramp_sweep, 20)):
                    selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                    selector.setMinimumContentsLength(width)
                self.ramp_mouse.currentIndexChanged.connect(self.ramp_mouse_changed)
                self.ramp_neuron.currentIndexChanged.connect(self.ramp_neuron_changed)
                controls.addWidget(QLabel("PRE / POST / Following"))
                controls.addWidget(self.ramp_period)
                controls.addWidget(QLabel("Mouse ID"))
                controls.addWidget(self.ramp_mouse)
                controls.addWidget(QLabel("Neuron ID"))
                controls.addWidget(self.ramp_neuron)
                controls.addWidget(QLabel("Sweep ID"))
                controls.addWidget(self.ramp_sweep, 1)
                self.ramp_load = QPushButton("Load sweeps")
                controls.addWidget(self.ramp_load)
                self.ramp_load.clicked.connect(self.load_ramps)
                self.ramp_period.currentIndexChanged.connect(self.ramp_period_changed)
                self.ramp_sweep.currentIndexChanged.connect(self.draw_ramp)
                self.edit_controls.extend([self.ramp_period, self.ramp_mouse, self.ramp_neuron, self.ramp_sweep, self.ramp_load])
            if key in {"intervals", "movement_rates"}:
                controls = QHBoxLayout()
                layout.addLayout(controls)
                controls.addWidget(QLabel("Nonoverlapping interval (s)"))
                self.add_analysis_spin(controls, "interval_s" if key == "intervals" else "movement_interval_s", .01, 86400)
                controls.addWidget(QLabel("Minimum valid coverage"))
                self.add_analysis_spin(controls, "min_coverage", .01, 1, shared=True)
                if key == "intervals":
                    self.interval_mode = QComboBox()
                    self.interval_mode.addItem("Absolute values", "absolute")
                    self.interval_mode.addItem("Subtract recording PRE baseline", "delta")
                    self.interval_mode.currentIndexChanged.connect(self.interval_display_changed)
                    controls.addWidget(self.interval_mode)
                    self.edit_controls.append(self.interval_mode)
                note = QLabel("Half-open bins aligned to first measured infusion onset, including PRE and infusion. "
                              "Rates use valid exposure; low-coverage bins are unavailable. "
                              "The PRE/POST event minimum does not apply to these intervals.")
                note.setWordWrap(True)
                layout.addWidget(note)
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
                    if key == "ramp" and level == "individual":
                        selector.hide()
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
                if key == "ramp":
                    page = QWidget()
                    sections.addTab(page, "Compare changes")
                    section = QVBoxLayout(page)
                    self.ramp_compare_note = QLabel("Compare two treatments/doses using each cell's POST − PRE change. "
                        "Region, cell type and ramp timepoint must match. Points: cells; mean ± SEM; "
                        "two-sided Mann–Whitney U for independent groups.")
                    self.ramp_compare_note.setWordWrap(True)
                    section.addWidget(self.ramp_compare_note)
                    self.ramp_compare_first, self.ramp_compare_second = QComboBox(), QComboBox()
                    for label, selector in (("First group", self.ramp_compare_first), ("Second group", self.ramp_compare_second)):
                        section.addWidget(QLabel(label))
                        selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                        selector.setMinimumContentsLength(35)
                        section.addWidget(selector)
                        self.edit_controls.append(selector)
                    self.ramp_compare_first.currentIndexChanged.connect(self.populate_ramp_second)
                    self.ramp_compare_second.currentIndexChanged.connect(self.preview_ramp_compare)
                    self.ramp_compare_status = QLabel("Run Intrinsic property analysis to build ramp groups.")
                    self.ramp_compare_status.setWordWrap(True)
                    section.addWidget(self.ramp_compare_status)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts["ramp_compare"] = view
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
                layout.addWidget(QLabel("Time is infusion-relative when a measured onset or saved link exists; otherwise recording-relative. Zooming here does not change analysis windows.\n"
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
        self.resistance_panel = ResistancePanel(self)
        self.pages["resistance"].addWidget(self.resistance_panel)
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
        self.save_ai = QCheckBox("Also save AI")
        self.save_ai.setToolTip("Save native editable .ai copies using Adobe Illustrator installed on Windows.")
        self.save_figures.toggled.connect(self.save_ai.setEnabled)
        controls.addWidget(self.save_ai)
        self.save_button = QPushButton("Save new group-analysis run…")
        self.save_button.clicked.connect(self.save)
        self.save_button.setEnabled(False)
        controls.addWidget(self.save_button)
        self.stop_button = QPushButton("Stop current operation")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        controls.addWidget(self.stop_button)
        self.add_category_extras()
        self.update_method_label()
        self.restore_controls(self._applied_parameters, restored_display)
        for key, layout in self.preview_layouts.items():
            button = QPushButton("Preview / Save figure...")
            button.clicked.connect(lambda checked=False, name=key: self.open_preview(name))
            layout.addWidget(button)
            self.preview_buttons[key] = button
        # The added ramp panel changes positional dock identities in old saved layouts.
        self.dock_workspaces = [dockify(layout, self.settings, "ramp_v2" if key == "ramp" else key,
                                      tuple(self.preview_layouts.values()))
                                for key, layout in self.pages.items() if key not in {"intrinsic", "optopatch"}]
        self.dock_workspaces.extend(p.workspace for p in self.saved_test_previews.values())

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
        result = self.results.get("movement")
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
        events = ([] if result is None or index is None or name is None else
                  [event for event in result["records"][index]["movement"]["events"] if event["type"] == name])
        self.movement_result_event_number.setRange(1 if events else 0, len(events))
        self.preview("movement_results", "individual")

    def movement_result_record_changed(self, *_):
        result = self.results.get("movement")
        index = self.movement_result_record.currentData()
        self.movement_result_type.blockSignals(True)
        self.movement_result_type.clear()
        if result is not None and index is not None:
            for name, info in result["records"][index]["movement"]["types"].items():
                if info["review"] == "approved":
                    self.movement_result_type.addItem(name.replace("_", " ").title(), name)
        self.movement_result_type.blockSignals(False)
        self.refresh_movement_individual_choices()

    def load_movement_result_event(self):
        result = self.results.get("movement")
        index, name = self.movement_result_record.currentData(), self.movement_result_type.currentData()
        if result is None or index is None or name is None or self.worker is not None:
            return
        events = [event for event in result["records"][index]["movement"]["events"] if event["type"] == name]
        number = self.movement_result_event_number.value()
        if not 1 <= number <= len(events):
            return
        record = result["records"][index]
        row = record["metadata"]
        when = events[number-1]["ws_time_s"]
        parameters = MovementParameters(**result["movement_parameters"])
        group_parameters = GroupParameters(**result["parameters"])
        def ready(detail):
            title = f"{row['mouse_id']} / {row['session_id']} | {name.replace('_', ' ')} | event {number}/{len(events)}"
            self.show_figure("movement_results", movement_detail_figure(detail, title), "individual")
            self.status.setText("Individual movement event loaded from the saved recording.")
        self._preview_requested.add("movement_results_individual")
        self.task(lambda log, cancel: load_movement_detail(row, parameters, group_parameters, when, cancel), ready)

    def movement_group_criteria_changed(self, *_):
        result = self.results.get("movement")
        self._movement_group_dirty = True
        self.category_changed()
        if result is not None:
            for key in ("movement_results", "movement_results_individual"):
                self.clear_preview(key)
        self.movement_results_note.setText("Minimum changed. Apply it to refresh movement groups and exports.")

    def apply_movement_group_minimum(self):
        result = self.results.get("movement")
        parameters = MovementGroupParameters(self.movement_min_events.value())
        parameters.validate()
        self._movement_group_parameters = parameters
        self.settings.save_movement_group(parameters)
        self._movement_group_dirty = False
        if result is None:
            self.movement_results_note.setText("Minimum saved. Analyze selected recordings to build movement groups.")
            return
        result["movement_group_parameters"] = asdict(parameters)
        result["movement_groups"] = build_movement_groups(
            [r for r in result["records"] if not r.get("linked_followup")], parameters,
            result.get("group_exclusions"))
        attach_followup_movement_groups(result["movement_groups"], result["records"],
                                        parameters.min_events_per_unit_period, result.get("group_exclusions"))
        self.populate_movement_results()
        self.save_button.setEnabled(self.worker is None and self._display_valid)
        self.status.setText(f"Movement groups recalculated with at least {parameters.min_events_per_unit_period} events per unit and period.")

    def populate_movement_results(self):
        result = self.results.get("movement")
        self._movement_figure_choices = [choice for choice in figure_choices(result)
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
        for index, record in enumerate(result["records"]):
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
        elif any(row.get("include_movement") for row in result["selection"]):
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
            self.invalidate(categories={"movement"})
        except ValueError as error:
            self.movement_note.setText(str(error))
            self.invalidate(categories={"movement"})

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
        self._preview_requested.add("movement_qc")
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
        self.invalidate(preserve_movement_qc=True, categories={"movement"})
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
        self._preview_requested.add("movement_detail")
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
            self.ramp_minimum.setValue(parameters["ramp_min_accepted_sweeps"])
            self.interval_mode.setCurrentIndex(self.interval_mode.findData(display.get("interval_mode", "absolute")))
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
        self.invalidate(categories={"infusion", "movement"})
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
        context = dict(parameters=asdict(self.parameters()), display_settings=deepcopy(self.display_settings))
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
        self._preview_requested.add("ap_traces")
        self.task(lambda log, cancel: load_ap_preview(row, bounds=bounds, cancel=cancel), ready)

    def reset_defaults(self):
        self.settings.reset()
        from .infusion_resistance import ResistanceParameters
        for key, value in asdict(ResistanceParameters()).items():
            self.resistance_panel.timing[key].setValue(value*1000)
        self.resistance_panel.invalidate()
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
        self.invalidate(categories={"infusion", "movement"})

    def recalculate(self, tab):
        self._return_tab = tab
        self.analyze(category=self.page_categories[tab])

    def interval_display_changed(self, *_):
        self.display_settings["interval_mode"] = self.interval_mode.currentData()
        result = self.results.get("infusion")
        if result is not None:
            result["display_settings"] = deepcopy(self.display_settings)
            self.preview("intervals")
            self.preview("intervals", "individual")
        self.remember_settings()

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
        result = self.results.get("infusion")
        self.heatmap_control_state()
        try:
            settings = {}
            for signal, colors in self.heatmap_colors.items():
                config = HeatmapDisplay(full_range=self.heatmap_full.isChecked(), start_s=self.heatmap_start.value(),
                    end_s=self.heatmap_end.value(), auto_color=colors["auto"].isChecked(),
                    color_min=colors["low"].value(), color_max=colors["high"].value(), scale=colors["scale"].currentData(),
                    frequency_bin_hz=colors["bin"].value())
                config.validate(signal)
                window = result["parameters"]["spectral_window_s"] if result is not None else self.spins["spectral_window_s"].value()
                if config.frequency_bin_hz + 1e-9 < 1/window:
                    raise ValueError(f"Heatmap bin width must be at least the native spacing ({1/window:g} Hz)")
                settings[signal] = asdict(config)
        except ValueError as error:
            self._display_valid = False
            self.category_changed()
            self.status.setText(str(error))
            return
        self._display_valid = True
        self.display_settings.update(heatmaps=settings, figure_layouts=self.settings.load_figure_layouts(),
                                     interval_mode=self.interval_mode.currentData())
        self.remember_settings()
        if result is not None:
            result["display_settings"] = deepcopy(self.display_settings)
            for level, selectors in (("group", self.selectors), ("individual", self.individual_selectors)):
                choice = selectors["power"].currentData()
                if choice is not None and choice["kind"] in {"heatmap", "individual"}:
                    self.preview("power", level)
            self.category_changed()
            self.status.setText("Heatmap display updated; numerical results are unchanged.")

    def update_method_label(self, *_):
        window, step = self.spins["spectral_window_s"].value(), self.spins["spectral_step_s"].value()
        overlap = f"{100*(1-step/window):g}% overlap" if step <= window else "INVALID: step exceeds window"
        filtering = (f"Voltage / SD / movement LFP edge guard: {3/self.spins['lfp_low_hz'].value():g} s per segment end."
                     if self.filter_enabled.isChecked() else "Voltage / SD / movement LFP filter disabled.")
        self.moving_method_label.setText(
            f"Centered {self.spins['moving_window_s'].value():g}-second moving window / "
            f"{self.spins['moving_step_s'].value():g}-second step; "
            f"minimum valid coverage {self.spins['min_coverage'].value():.0%}. "
            "Mean voltage and Vm firing rate (AP count / valid seconds) "
            "subtract each recording's shared PRE baseline. Absolute values and baselines are exported. " + filtering)
        self.method_label.setText(
            f"Power: Hann {window:g} s / step {step:g} s; {overlap}; "
            f"nominal native frequency spacing: {1/window:g} Hz. "
            "Recorded Vm (APs retained) and unfiltered LFP; no moving average. "
            f"Power time courses show one absolute {self.spins['bin_power_low_hz'].value():g}–"
            f"{self.spins['bin_power_high_hz'].value():g} Hz value per Hann window. "
            "PRE/POST power: Vm in mV²; LFP in µV². QC exclusions and nonfinite gaps remain excluded.\n"
            "PRE/POST periods also affect other analysis steps; "
            "the shared minimum valid coverage is set in Moving summaries.")

    def parameters(self):
        return GroupParameters(**{key: spin.value() for key, spin in self.spins.items()},
            lfp_filter_enabled=self.filter_enabled.isChecked(), ramp_min_accepted_sweeps=self.ramp_minimum.value())

    def invalidate(self, *args, preserve_movement_qc=False, categories=None):
        if self._rendering or self._restoring:
            return
        if self.sender() is self.table and args:
            self.highlight_revision_conflicts(())
        if categories is None:
            sender = self.sender()
            name = next((key for key, spin in self.spins.items() if spin is sender), "")
            if sender in getattr(self, "movement_spins", {}).values():
                categories = {"movement"}
            elif sender in getattr(self, "ap_spins", {}).values() or sender is getattr(self, "filter_enabled", None) or name.startswith("lfp_"):
                categories = {"infusion", "movement"}
            elif name == "movement_interval_s":
                categories = {"movement"}
            elif name and name not in {"min_coverage", "pre_start_s", "pre_end_s", "post_start_s", "post_end_s", "followup_start_s", "followup_end_s"}:
                categories = {"infusion"}
            elif sender is self.table and args:
                categories = ({"intrinsic"} if args[0].column() == 2 else {"movement"} if args[0].column() == 3 else {"infusion", "movement"})
            else:
                categories = {"infusion", "movement", "intrinsic"}
        for category in categories:
            self.results.pop(category, None)
        self._preview_requested.clear()
        self.result = self.results.get(self.active_category())
        self._rendering = True
        try:
            for key, selector in self.selectors.items():
                if self.page_categories.get(key) in categories and key != "traces":
                    selector.clear()
                    self.clear_preview(key)
            for key, selector in self.individual_selectors.items():
                if self.page_categories.get(key) in categories and key != "ramp":
                    selector.clear()
                    self.clear_preview(key+"_individual")
            if "intrinsic" in categories:
                self.ramp_table.setRowCount(0)
                with QSignalBlocker(self.ramp_compare_first), QSignalBlocker(self.ramp_compare_second):
                    self.ramp_compare_first.clear()
                    self.ramp_compare_second.clear()
                self.ramp_compare_status.setText("Run Intrinsic property analysis to refresh ramp comparisons.")
                self.clear_preview("ramp_compare")
            if "infusion" in categories:
                self.moving_compare_first.clear()
                self.moving_compare_second.clear()
                self.clear_preview("vm_compare")
                self.clear_preview("traces")
            if "movement" in categories:
                self._movement_figure_choices = []
                self.movement_results_note.setText("Review whisker and face QC, then run Movement-related analysis.")
        finally:
            self._rendering = False
        self.refresh_ap_records()
        if not preserve_movement_qc:
            self.refresh_movement_records()
        self.category_changed()
        self.status.setText("Selection/parameters changed. Re-run the affected analysis category.")

    def clear_preview(self, key):
        if key in self.popups:
            self.popups[key].invalidate()
        if key in self.figures:
            self.figures.pop(key).clear()

    def figure_layout_changed(self):
        self.display_settings["figure_layouts"] = self.settings.load_figure_layouts()
        if self.result is not None:
            self.result["display_settings"] = deepcopy(self.display_settings)

    def open_preview(self, key):
        if key == "pupil":
            self.load_pupil()
            return
        if key == "ramp_individual" and key not in self.figures:
            self.load_ramps()
            return
        if key == "traces":
            self.load_trace()
            return
        if key not in self.figures:
            loaders = {"ap_traces": self.apply_ap_preview, "movement_qc": self.load_movement_qc,
                       "movement_detail": self.load_movement_detail}
            if key in loaders:
                loaders[key]()
            else:
                self.status.setText("Select and load or analyze a recording before previewing its figure.")
            return
        self._display_popup(key)
        if not self.popups[key].validate_source():
            return
        self.popups[key].show()
        self.popups[key].raise_()
        self.popups[key].activateWindow()

    def _display_popup(self, key):
        fig = self.figures[key]
        if key not in self.popups:
            self.popups[key] = FigurePopup(self.settings, self.figure_layout_changed, self)
        if hasattr(fig, "_preview_sources"):
            sources = fig._preview_sources
        elif hasattr(fig, "_preview_source"):
            sources = [fig._preview_source]
        elif key == "ap_traces":
            sources = [self.selectors["ap_traces"].currentData()]
        elif key in {"movement_qc", "movement_detail"}:
            sources = [self.movement_record.currentData()]
        else:
            category = self.page_categories.get(key.replace("_individual", "").replace("_compare", ""))
            result = self.results.get(category)
            sources = [r["metadata"] for r in result["records"]] if result else []
        sources = deepcopy([row for row in sources if row is not None])
        def validate():
            for row in sources:
                check_source(row)
            if hasattr(fig, '_preview_validator'):
                fig._preview_validator()
        title = getattr(fig, "_preview_title", None) or (fig._suptitle.get_text().splitlines()[0]
                 if fig._suptitle else key.replace("_", " ").title())
        self.popups[key].set_figure(fig, getattr(fig, "_layout_family", key), title, validate)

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
        self._preview_requested.clear()
        worker, self.worker = self.worker, None
        for control in self.edit_controls:
            control.setEnabled(True)
        self.heatmap_control_state()
        self.stop_button.setEnabled(False)
        self.category_changed()
        if worker is not None:
            worker.deleteLater()

    def show_error(self, text):
        self.log.appendPlainText(text)
        self.status.setText(text.splitlines()[-1])
        if "Cancelled" not in text:
            QMessageBox.warning(self, "Group analysis needs attention", text)

    def highlight_revision_conflicts(self, row_indices):
        previous = self._rendering
        self._rendering = True
        try:
            for index in getattr(self, "_revision_conflict_rows", ()):
                for column in range(self.table.columnCount()):
                    item = self.table.item(index, column)
                    if item is not None:
                        item.setBackground(QBrush())
            self._revision_conflict_rows = tuple(row_indices)
            for index in row_indices:
                for column in range(self.table.columnCount()):
                    item = self.table.item(index, column)
                    if item is not None:
                        item.setBackground(QColor("#fff0c2"))
        finally:
            self._rendering = previous
        if row_indices:
            self.datasets_box.setChecked(True)
            self.table.setCurrentCell(row_indices[0], 0)
            self.table.scrollToItem(self.table.item(row_indices[0], 0))

    def build_group_exclusion_controls(self, layout):
        self.exclusion_summary = QLabel("Group exclusions: none. DS pools eligible DMS and DLS whole-cell data.")
        self.exclusion_summary.setWordWrap(True)
        layout.addWidget(self.exclusion_summary)
        self.exclusions_box = QGroupBox("Group exclusions — click to expand / collapse")
        self.exclusions_box.setCheckable(True)
        self.exclusions_box.setChecked(False)
        outer = QVBoxLayout(self.exclusions_box)
        content = QWidget()
        outer.addWidget(content)
        controls = QVBoxLayout(content)
        note = QLabel("Checked mice are excluded from all groups. Checked cells are excluded from Vm and ramp groups, "
                      "including DS. Individual results and previews remain available.")
        note.setWordWrap(True)
        controls.addWidget(note)
        columns = QHBoxLayout()
        controls.addLayout(columns)
        self.excluded_mice, self.excluded_cells = QListWidget(), QListWidget()
        for title, widget in (("Exclude mice", self.excluded_mice),
                              ("Exclude cells (mouse / date / raw cell)", self.excluded_cells)):
            column = QVBoxLayout()
            columns.addLayout(column)
            column.addWidget(QLabel(title))
            widget.setMaximumHeight(120)
            column.addWidget(widget)
            widget.itemChanged.connect(self.group_exclusions_changed)
        clear = QPushButton("Clear exclusions")
        clear.clicked.connect(self.clear_group_exclusions)
        controls.addWidget(clear)
        content.setVisible(False)
        self.exclusions_box.toggled.connect(content.setVisible)
        layout.addWidget(self.exclusions_box)
        self.edit_controls.extend([self.exclusions_box, self.excluded_mice, self.excluded_cells, clear])

    def refresh_group_exclusion_controls(self):
        exclusions = self._group_exclusions
        mice = sorted({str(row["mouse_id"]) for row in self.rows})
        cells = sorted({cell_identity(row) for row in self.rows if row["raw_cell_id"] is not None})
        self._group_exclusions = GroupExclusions(
            tuple(mouse for mouse in mice if mouse in exclusions.excluded_mouse_ids),
            tuple(cell for cell in cells if cell in exclusions.excluded_cells))
        for widget, identities, checked in ((self.excluded_mice, mice, self._group_exclusions.excluded_mouse_ids),
                                           (self.excluded_cells, cells, self._group_exclusions.excluded_cells)):
            with QSignalBlocker(widget):
                widget.clear()
                for identity in identities:
                    item = QListWidgetItem(" / ".join(identity) if isinstance(identity, tuple) else identity)
                    item.setData(Qt.UserRole, identity)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if identity in checked else Qt.Unchecked)
                    widget.addItem(item)
        self.update_group_exclusion_status()

    def update_group_exclusion_status(self):
        exclusions = self._group_exclusions
        previous = self._rendering
        self._rendering = True
        try:
            for index, row in enumerate(self.rows):
                text = ("All groups: mouse" if exclusions.reason(row, "rate") else
                        "Whole-cell groups: cell" if exclusions.reason(row, "vm") else "Included")
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(text + "; individual results remain available")
                self.table.setItem(index, 15, item)
        finally:
            self._rendering = previous
        self.exclusion_summary.setText(
            f"Group exclusions: {len(exclusions.excluded_mouse_ids)} mice, {len(exclusions.excluded_cells)} cells. "
            "DS pools eligible DMS and DLS whole-cell data.")

    def group_exclusions_changed(self, *_):
        if self._rendering:
            return
        self._group_exclusions = GroupExclusions(
            tuple(self.excluded_mice.item(i).data(Qt.UserRole) for i in range(self.excluded_mice.count())
                  if self.excluded_mice.item(i).checkState() == Qt.Checked),
            tuple(self.excluded_cells.item(i).data(Qt.UserRole) for i in range(self.excluded_cells.count())
                  if self.excluded_cells.item(i).checkState() == Qt.Checked))
        self.update_group_exclusion_status()
        self.pupil_comparison.set_excluded_mice(self._group_exclusions.excluded_mouse_ids)
        self.resistance_panel.invalidate()
        self.invalidate(preserve_movement_qc=True, categories={"infusion", "movement", "intrinsic"})
        self.status.setText("Group exclusions changed. Run the desired category again to refresh its results.")

    def clear_group_exclusions(self):
        self._group_exclusions = GroupExclusions()
        self.resistance_panel.invalidate()
        self.refresh_group_exclusion_controls()
        self.group_exclusions_changed()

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
                if prior and prior.get("ramp_reference"):
                    row["ramp_reference"] = deepcopy(prior["ramp_reference"])
        self.rows = rows
        self._revision_conflict_rows = ()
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
                row["ramp_pre"], row["ramp_post"], trial_fields(row)["trial_label"], "Choose one revision" if row["version_conflict"] else "", row["path"]]
            for col, value in enumerate(values, 4):
                item = QTableWidgetItem(str(value))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(str(value))
                self.table.setItem(index, col, item)
        self._rendering = False
        self.refresh_group_exclusion_controls()
        self.refresh_ap_records()
        self.refresh_movement_records()
        self.status.setText(f"Loaded {len(rows)} recordings from {len(self.paths)} files. Review Vm/LFP/ramp/movement selections.")
        for preview in self.saved_test_previews.values():
            preview.set_catalog(rows)
        self.resistance_panel.set_catalog(rows)
        self.refresh_native_previews()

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
                self.tracking_preview = GroupTrackingPreview(session, self.settings, self, video,
                                                            validator=lambda: check_source(row), row=row)
                self.tracking_preview.pupil_cleanup_changed.connect(lambda parameters: self.pupil_cleanup_applied(row))
                self.tracking_preview.show()
                self.status.setText(f"Saved video/tracking preview: {row['session_id']}")
            except Exception as error:
                self.show_error(str(error))
        self.task(load, ready)

    def analyze(self, checked=False, category=None):
        category = category or self.active_category()
        if category == "intrinsic" and self.resistance_active():
            self.resistance_panel.run()
            return
        if category == 'movement' and self.pupil_comparison_active():
            self.pupil_comparison.run()
            return
        if category == "qc" or self.worker is not None:
            return
        try:
            parameters = self.parameters()
            movement_parameters = self.movement_parameters() if category == "movement" else MovementParameters()
            movement_group_parameters = MovementGroupParameters(self.movement_min_events.value())
            if category == "movement":
                movement_parameters.validate()
                movement_group_parameters.validate()
            if category == "infusion":
                self.update_heatmap_display()
                if not self._display_valid:
                    raise ValueError("Correct the heatmap display controls before infusion analysis")
            rows = deepcopy(self.rows)
            exclusions = self._group_exclusions
            ramp_exclusions = self._ramp_exclusions
            for index, row in enumerate(rows):
                for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                    row["include_"+signal] = self.table.item(index, col).checkState() == Qt.Checked
            validate_selection(category_selection_rows(rows, category))
            for row in rows:
                if category == "movement" and row["include_movement"]:
                    row["movement_reviews"] = self.settings.load_movement_reviews(row, movement_parameters)
                    signature = review_signature(row, movement_parameters)
                    pending = [name for name in MOVEMENT_TYPES if row["movement_reviews"].get(name, {}).get("signature") != signature]
                    if pending:
                        self.show_page("movement_qc")
                        raise ValueError(f"Movement QC pending for {row['session_id']}: {', '.join(pending)}")
        except RevisionSelectionError as error:
            self.highlight_revision_conflicts(error.row_indices)
            self.show_error(str(error))
            return
        except ValueError as error:
            self.show_error(str(error))
            return
        self.invalidate(categories={category}, preserve_movement_qc=True)
        self.status.setText("Running " + CATEGORIES[category][0] + " from saved data.")
        self.task(lambda log, cancel: analyze_datasets(rows, parameters, log, cancel, movement_parameters,
            movement_group_parameters, analysis_category=category, group_exclusions=exclusions,
            ramp_exclusions=ramp_exclusions), self.analysis_ready)

    def analysis_ready(self, result):
        category = result.get("analysis_category", "all")
        if category == "all":
            for name in ("movement", "intrinsic", "infusion"):
                self.analysis_ready(dict(deepcopy(result), analysis_category=name))
            return
        self.results[category] = result
        self.tabs.setCurrentWidget(self.category_widgets[category])
        self.result = result
        if category == "movement":
            self._movement_group_dirty = False
        self._movement_group_parameters = MovementGroupParameters(**result.get("movement_group_parameters", {}))
        self.movement_min_events.blockSignals(True)
        self.movement_min_events.setValue(self._movement_group_parameters.min_events_per_unit_period)
        self.movement_min_events.blockSignals(False)
        self.settings.save_movement_group(self._movement_group_parameters)
        current = asdict(self.parameters())
        try:
            GroupParameters(**current).validate()
            self._applied_parameters = current
        except ValueError:
            # Persist the valid category while retaining the previous defaults for others.
            owned = ({"ramp_min_accepted_sweeps", "ramp_require_three"} if category == "intrinsic" else
                {"movement_interval_s", "pre_start_s", "pre_end_s", "post_start_s", "post_end_s", "followup_start_s", "followup_end_s", "min_coverage", "lfp_filter_enabled", "lfp_low_hz", "lfp_high_hz"} if category == "movement" else
                set(current) - {"ramp_min_accepted_sweeps", "ramp_require_three", "movement_interval_s"})
            self._applied_parameters.update({k: result["parameters"][k] for k in owned})
        self.remember_settings()
        self.result["display_settings"] = deepcopy(self.display_settings)
        if category == "intrinsic":
            self.ramp_table.setRowCount(0)
        for record in result["records"]:
            if category != "intrinsic" or "ramp" not in record:
                continue
            meta, ramp = record["metadata"], record["ramp"]
            pre, post = ramp["periods"]["pre"], ramp["periods"]["post"]
            values = [f"{meta['mouse_id']} / {meta['raw_cell_id']}", meta["session_id"] + (f" / Following {ramp.get('following_index', 1)}" if ramp.get("ignored_pre") else ""),
                      "Ignored" if ramp.get("ignored_pre") else f"{pre['mean_pA']:.3g}", f"{pre['valid_count']}/{pre['expected_count']}",
                      f"{post['mean_pA']:.3g}", f"{post['valid_count']}/{post['expected_count']}",
                      "Yes" if not ramp["reason"] else "No", ramp["reason"],
                      "Yes" if ramp.get("group_paired_eligible", not ramp["reason"]) else "No", ramp.get("group_reason", "")]
            index = self.ramp_table.rowCount()
            self.ramp_table.insertRow(index)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(value)
                self.ramp_table.setItem(index, col, item)
        self._rendering = True
        for selectors in (self.selectors, self.individual_selectors):
            for key, selector in selectors.items():
                if self.page_categories.get(key) == category and key != "traces":
                    selector.clear()
        for choice in figure_choices(result):
            tab = choice["tab"]
            if tab in {"ap_traces", "movement_results", "traces"} or choice["kind"] in {"ramp_trace", "ramp_compare"}:
                continue
            selectors = (self.individual_selectors if tab in self.split_tabs
                         and choice_level(choice) == "individual" else self.selectors)
            selectors[tab].addItem(choice["title"], choice)
        self._rendering = False
        if category == "intrinsic":
            with QSignalBlocker(self.ramp_compare_first):
                self.ramp_compare_first.clear()
                for choice in figure_choices(result):
                    if choice["kind"] == "rheobase":
                        self.ramp_compare_first.addItem(choice["title"], choice["index"])
            self.populate_ramp_second()
        if category == "infusion":
            self.moving_compare_first.blockSignals(True)
            self.moving_compare_first.clear()
            for choice in figure_choices(result):
                if choice["kind"] in {"moving", "individual_moving"}:
                    self.moving_compare_first.addItem(choice["title"], choice)
            self.moving_compare_first.blockSignals(False)
            self.populate_moving_second()
        if category == "movement":
            self.populate_movement_results()
        for key in self.selectors:
            if self.page_categories.get(key) == category and key != "traces":
                self.preview(key)
                if key in self.individual_selectors and key != "ramp":
                    self.preview(key, "individual")
        for record in result["records"]:
            row = record["metadata"]
            if "ap_removal" in row:
                self.settings.save_ap(row, parameters_for_row(row))
        self.status.setText(f"Analyzed {len(result['records'])} recordings; {len(result['groups'])} signal/condition groups; "
                            f"{len(result.get('movement_groups', []))} movement groups; "
                            f"{len(result['skipped'])} skipped. Coverage, reasons and statistics are included in exports.")
        self.save_button.setEnabled(self.worker is None and self._display_valid)
        if self._return_tab is not None:
            self.show_page(self._return_tab)
            self._return_tab = None
        self.category_changed()

    def populate_ramp_second(self, *_):
        result = self.results.get("intrinsic")
        first_index = self.ramp_compare_first.currentData()
        second = self.ramp_compare_second
        previous = second.currentData()
        with QSignalBlocker(second):
            second.clear()
            if result is not None and first_index is not None:
                first = result["groups"][first_index]
                for choice in figure_choices(result):
                    if choice["kind"] == "rheobase" and compatible_ramp_groups(first, result["groups"][choice["index"]]):
                        second.addItem(choice["title"], choice["index"])
                if previous is not None and second.findData(previous) >= 0:
                    second.setCurrentIndex(second.findData(previous))
        self.preview_ramp_compare()

    def preview_ramp_compare(self, *_):
        result = self.results.get("intrinsic")
        first, second = self.ramp_compare_first.currentData(), self.ramp_compare_second.currentData()
        self.clear_preview("ramp_compare")
        if result is None or first is None or second is None:
            self.ramp_compare_status.setText("Select two different treatments/doses with the same region, cell type and timepoint. "
                                            "Only matching groups appear in the second list.")
            return
        choice = dict(kind="ramp_compare", index=first, second_index=second)
        try:
            self.show_figure("ramp_compare", make_figure(result, choice))
            self.ramp_compare_status.setText("Uses complete cell-level pairs after exclusions. "
                "Each compatible group comparison is also included when saving this category.")
        except ValueError as error:
            self.ramp_compare_status.setText(str(error))

    def populate_moving_second(self, *_):
        result = self.results.get("infusion")
        first = self.moving_compare_first.currentData()
        second = self.moving_compare_second
        previous = second.currentData()
        second.blockSignals(True)
        second.clear()
        if first is not None:
            for choice in figure_choices(result) if result is not None else []:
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
        result = self.results.get("infusion")
        first = self.moving_compare_first.currentData()
        second = self.moving_compare_second.currentData()
        self.clear_preview("vm_compare")
        if result is None or first is None or second is None:
            return
        choice = dict(kind="moving_compare", first=first, second=second)
        try:
            self.show_figure("vm_compare", make_figure(result, choice))
        except ValueError as error:
            self.status.setText(str(error))

    def preview(self, tab, level="group"):
        if self._rendering:
            return
        if tab == "ap_traces":
            self.ap_record_changed()
            return
        if tab == "traces" or (tab == "ramp" and level == "individual"):
            return
        key = tab+"_individual" if level == "individual" and tab in self.split_tabs else tab
        self.clear_preview(key)
        selectors = self.individual_selectors if level == "individual" and tab in self.split_tabs else self.selectors
        choice = selectors[tab].currentData()
        result = self.result_for_page(tab)
        if result is None or choice is None or (tab == "movement_results" and self._movement_group_dirty):
            return
        try:
            self.show_figure(tab, make_figure(result, choice), level)
        except ValueError as error:
            self.status.setText(str(error))

    def show_figure(self, tab, fig, level="group"):
        key = tab+"_individual" if level == "individual" and tab in self.split_tabs else tab
        self.clear_preview(key)
        self.figures[key] = fig
        if key in self.popups or key in self._preview_requested:
            self._display_popup(key)
        if key in self._preview_requested:
            self._preview_requested.discard(key)
            self.popups[key].show()
            self.popups[key].raise_()

    def load_trace(self, checked=False, tab="traces"):
        if tab == "ap_traces":
            self.apply_ap_preview()
        else:
            self.load_native_trace()

    def load_ramps(self):
        self.load_native_ramps()

    def ramp_period_changed(self, *_):
        CategoryWorkflow.ramp_period_changed(self)

    def draw_ramp(self, *_):
        self.draw_native_ramp()

    def save(self):
        if self.resistance_active():
            self.resistance_panel.export()
            return
        if self.pupil_comparison_active():
            self.pupil_comparison.export()
            return
        if self.result is None or (self.active_category() == "infusion" and not self._display_valid) or (self.active_category() == "movement" and self._movement_group_dirty):
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose group-analysis output root")
        if folder:
            self.figure_layout_changed()
            result, figures = deepcopy(self.result), self.save_figures.isChecked()
            ai = figures and self.save_ai.isChecked()
            self.task(lambda log, cancel: save_group_results(result, folder, figures, cancel, log, save_ai=ai),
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
        for workspace in self.dock_workspaces:
            workspace.save_layout()
        for popup in self.popups.values():
            popup.close()
        for key in self.preview_layouts:
            self.clear_preview(key)
        self.clear_tracking_preview()
        for preview in self.saved_test_previews.values():
            if preview.popup is not None:
                preview.popup.close()
            preview.clear_data()
        event.accept()

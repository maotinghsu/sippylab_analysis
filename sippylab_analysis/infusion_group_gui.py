"""Read-only group analysis, including on-demand LFP filter inspection."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtGui import QColor, QBrush
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QTabWidget,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QCheckBox, QGroupBox, QSpinBox,
    QListWidget, QListWidgetItem)

from .video_gui import Task
from .infusion_group import (GroupParameters, read_catalog, discover_datasets, analyze_datasets,
                             validate_selection, category_selection_rows, RevisionSelectionError)
from .infusion_group_cache import SessionAnalysisCache
from .infusion_group_plots import (figure_choices, make_figure, save_group_results, HeatmapDisplay,
    movement_review_figure, movement_detail_figure, choice_level, recording_interval_rows,
    annotate_choice_hierarchy, DEFAULT_COMPARE_STAT_BINS, DEFAULT_TIME_RANGES)
from .infusion_group_traces import load_lfp_preview, load_ap_preview, load_ramp_preview, check_source
from .infusion_group_settings import GroupSettings
from .infusion_group_intrinsic_gui import SavedCellTestPreview
from .infusion_group_resistance_gui import ResistancePanel
from .infusion_group_ap import APRemovalParameters, parameters_for_row, recording_key
from .infusion_group_movement import (MOVEMENT_TYPES, MOVEMENT_POST_MODES, MOVEMENT_POST_MODE_LABELS,
    MovementParameters, load_movement_review,
    MovementGroupParameters, build_movement_groups, attach_followup_movement_groups,
    load_movement_detail, rebaseline_movement_records, reperiod_movement_records,
    review_signature, movement_period_labels)
from .infusion_dataset import load_dataset, get_session
from .infusion_group_tracking_gui import GroupTrackingPreview
from .infusion_figure_gui import FigurePopup, dockify
from .infusion_group_identity import trial_fields
from .infusion_group_membership import (GroupExclusions, cell_identity, lfp_identity,
    FirstCharacterizationCriteria, evaluate_first_characterization, read_first_characterization_metrics,
    is_none_group_value)
from .infusion_group_ramp_exclusions import RampGroupExclusions
from .infusion_group_ramp_comparison import compatible_ramp_groups
from .video_storage import video_identity, video_file_filter
from .infusion_group_categories_gui import CategoryWorkflow, CATEGORIES
from .infusion_group_fp import FPAnalysisParameters, analyze_fp_datasets
from .infusion_group_fp_plots import save_fp_group_results
from .infusion_group_fp_gui import FPAnalysisController


CASCADE_LEVELS = (
    ("recording_type", "Type of recording"),
    ("region", "Brain region"),
    ("cell_type", "Cell type (for Vm)"),
    ("treatment", "Treatment"),
    ("dose_mg_kg", "Dose"),
    ("analysis_label", "Type of analysis"),
)


def _with_shortest_length_choices(choices, kinds):
    """Return full-length choices followed by shortest-recording-matched copies for Compare tabs."""
    expanded = []
    for choice in choices:
        if choice.get("kind") not in kinds:
            continue
        expanded.append(dict(choice))
        short = dict(choice, length_mode="shortest", title=choice["title"] + " (shortest recording)")
        if "analysis_label" in choice:
            short["analysis_label"] = choice["analysis_label"] + " (shortest recording)"
        if "analysis_key" in choice:
            short["analysis_key"] = tuple(choice["analysis_key"]) + ("shortest",)
        expanded.append(short)
    return expanded


def resolve_choice_hierarchy(result, item_data, fallback_title=""):
    """Extract normalized 6-level categorization fields for any backing combo entry."""
    if isinstance(item_data, int) and result is not None:
        groups = result.get("groups", ())
        if 0 <= item_data < len(groups):
            group = groups[item_data]
            labels = group.get("period_labels", ["PRE", "POST"])
            suffix = f" (#{group['following_index']})" if group.get("comparison") == "following" and group.get("following_index", 1) > 1 else ""
            return dict(
                recording_type="Vm",
                region=str(group.get("region") or "—"),
                cell_type=str(group.get("cell_type") or "—"),
                treatment=str(group.get("treatment") or ""),
                dose_mg_kg=f"{group.get('dose_mg_kg', '')} mg/kg",
                analysis_label=" / ".join(labels) + " ramp rheobase" + suffix,
            )
    if isinstance(item_data, dict):
        if "recording_type" in item_data and "analysis_label" in item_data:
            rec_type = str(item_data.get("recording_type") or "Vm")
            cell_type = str(item_data.get("cell_type") or "—") if rec_type == "Vm" else "—"
            analysis_label = str(item_data.get("analysis_label") or fallback_title)
            group = None
            if result is not None and item_data.get("index") is not None and item_data.get("kind") == "rheobase":
                groups = result.get("groups", ())
                if 0 <= item_data["index"] < len(groups):
                    group = groups[item_data["index"]]
                if group and group.get("comparison") == "following" and group.get("following_index", 1) > 1:
                    analysis_label += f" (#{group['following_index']})"
            return dict(
                recording_type=rec_type,
                region=str(item_data.get("region") or "—"),
                cell_type=cell_type,
                treatment=str(item_data.get("treatment") or ""),
                dose_mg_kg=str(item_data.get("dose_mg_kg") or ""),
                analysis_label=analysis_label,
            )
        if result is not None and item_data.get("index") is not None and choice_level(item_data) == "individual":
            records = result.get("records", ())
            if 0 <= item_data["index"] < len(records):
                meta = records[item_data["index"]]["metadata"]
                signal = item_data.get("signal") or "vm"
                rec_type = "Vm" if signal in {"vm", "ramp"} else "LFP" if signal == "lfp" else "Behavior"
                region = (str(meta.get(signal + "_region") or "").strip() or "—") if signal in {"vm", "lfp"} else "All"
                cell_type = (str(meta.get("cell_type") or "").strip() or "—") if rec_type == "Vm" else "—"
                trial = trial_fields(meta)["trial_label"]
                metric = str(item_data.get("metric") or item_data.get("kind") or "curve").replace("_", " ")
                suffix = " (shortest recording)" if item_data.get("length_mode") == "shortest" else ""
                return dict(
                    recording_type=rec_type,
                    region=region,
                    cell_type=cell_type,
                    treatment=str(meta.get("treatment") or ""),
                    dose_mg_kg=f"{meta.get('dose_mg_kg', '')} mg/kg",
                    analysis_label=f"Individual ({trial}) | {metric}{suffix}",
                )
        if result is not None:
            annotated = annotate_choice_hierarchy(result, dict(item_data))
            if "recording_type" in annotated:
                return dict(
                    recording_type=str(annotated.get("recording_type") or "Vm"),
                    region=str(annotated.get("region") or "—"),
                    cell_type=str(annotated.get("cell_type") or "—"),
                    treatment=str(annotated.get("treatment") or ""),
                    dose_mg_kg=str(annotated.get("dose_mg_kg") or ""),
                    analysis_label=str(annotated.get("analysis_label") or fallback_title),
                )
    return dict(
        recording_type="Vm",
        region="—",
        cell_type="—",
        treatment="—",
        dose_mg_kg="—",
        analysis_label=str(fallback_title or ""),
    )


def _group_record_for_choice(result, choice):
    if result is None or not isinstance(choice, dict):
        return None
    idx = choice.get("index")
    if idx is None:
        return None
    kind = choice.get("kind", "")
    if kind == "movement_bins":
        groups = result.get("movement_bin_groups", ())
    elif kind.startswith("movement_"):
        groups = result.get("movement_groups", ())
    else:
        groups = result.get("groups", ())
    return groups[idx] if 0 <= idx < len(groups) else None


def _overlaps_pooled_ds(result, first, second):
    """Avoid pairing a pooled DS group against its own constituent DMS/DLS units of the same condition."""
    if first.get("subgroup") and second.get("subgroup") and first.get("subgroup") != second.get("subgroup"):
        return False
    ga = _group_record_for_choice(result, first)
    gb = _group_record_for_choice(result, second)
    if ga is None or gb is None:
        return False
    regions = {str(ga.get("region", "")), str(gb.get("region", ""))}
    if "DS" not in regions or not (regions & {"DMS", "DLS"}):
        return False
    key_fields = ("signal", "cell_type", "treatment", "dose_mg_kg", "following_index", "comparison", "movement_type")
    if any(ga.get(k, "") != gb.get(k, "") for k in key_fields):
        return False
    units_a = {tuple(u.get("unit", (u.get("mouse_id"),))) for u in ga.get("units", ())}
    units_b = {tuple(u.get("unit", (u.get("mouse_id"),))) for u in gb.get("units", ())}
    if not units_a or not units_b:
        return True
    return units_a.issubset(units_b) or units_b.issubset(units_a)


class CascadingChoiceSelector(QWidget):
    """Six cascading dropdowns synchronized bidirectionally with a hidden backing QComboBox."""

    def __init__(self, backing_combo, result_provider, parent=None):
        super().__init__(parent)
        self.backing_combo = backing_combo
        self._result_provider = result_provider
        self._syncing = False
        self.combos = {}
        self.ordered_combos = []
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        for idx, (field_key, label_text) in enumerate(CASCADE_LEVELS):
            row = idx // 3
            col = (idx % 3) * 2
            lbl = QLabel(label_text)
            combo = QComboBox()
            combo.setMinimumContentsLength(14)
            combo.currentIndexChanged.connect(lambda _=0, level=idx: self._cascade_changed(level))
            grid.addWidget(lbl, row, col)
            grid.addWidget(combo, row, col + 1)
            grid.setColumnStretch(col + 1, 1)
            self.combos[field_key] = combo
            self.ordered_combos.append(combo)
        self.recording_type_combo = self.combos["recording_type"]
        self.region_combo = self.combos["region"]
        self.cell_type_combo = self.combos["cell_type"]
        self.treatment_combo = self.combos["treatment"]
        self.dose_combo = self.combos["dose_mg_kg"]
        self.analysis_combo = self.combos["analysis_label"]
        self.cell_type_combo.setEnabled(False)
        backing_combo._cascading_widget = self
        backing_combo.currentIndexChanged.connect(self._sync_from_backing)
        model = backing_combo.model()
        model.modelReset.connect(self._sync_from_backing)
        model.rowsInserted.connect(self._sync_from_backing)
        model.rowsRemoved.connect(self._sync_from_backing)

    def _backing_entries(self):
        result = self._result_provider()
        entries = []
        for idx in range(self.backing_combo.count()):
            text = self.backing_combo.itemText(idx)
            data = self.backing_combo.itemData(idx)
            meta = resolve_choice_hierarchy(result, data, text)
            vals = tuple(meta[field] for field, _ in CASCADE_LEVELS)
            entries.append((idx, vals))
        return entries

    def _populate_combo(self, combo, options, selected):
        with QSignalBlocker(combo):
            combo.clear()
            for opt in options:
                combo.addItem(opt, opt)
            if selected in options:
                combo.setCurrentIndex(options.index(selected))

    def _sync_from_backing(self, *_):
        if self._syncing:
            return
        self._syncing = True
        try:
            entries = self._backing_entries()
            if not entries:
                for combo in self.ordered_combos:
                    with QSignalBlocker(combo):
                        combo.clear()
                self.cell_type_combo.setEnabled(False)
                return
            current_idx = self.backing_combo.currentIndex()
            if current_idx < 0 or current_idx >= len(entries):
                current_idx = 0
            selected_vals = entries[current_idx][1]
            pool = entries
            for level, combo in enumerate(self.ordered_combos):
                options = list(dict.fromkeys(vals[level] for _, vals in pool))
                choice_val = selected_vals[level] if selected_vals[level] in options else options[0]
                self._populate_combo(combo, options, choice_val)
                pool = [(i, vals) for i, vals in pool if vals[level] == choice_val]
            self.cell_type_combo.setEnabled(selected_vals[0] == "Vm")
        finally:
            self._syncing = False

    def _cascade_changed(self, changed_level):
        if self._syncing:
            return
        entries = self._backing_entries()
        if not entries:
            return
        self._syncing = True
        target_index = None
        try:
            pool = entries
            chosen = []
            for level, combo in enumerate(self.ordered_combos):
                if level <= changed_level:
                    val = combo.currentData()
                    if val is None:
                        val = combo.currentText()
                    matching = [(i, vals) for i, vals in pool if vals[level] == val]
                    if not matching:
                        options = list(dict.fromkeys(vals[level] for _, vals in pool))
                        val = options[0] if options else ""
                        if options:
                            self._populate_combo(combo, options, val)
                        matching = [(i, vals) for i, vals in pool if vals[level] == val]
                    pool = matching
                    chosen.append(val)
                else:
                    options = list(dict.fromkeys(vals[level] for _, vals in pool))
                    prev_val = combo.currentData()
                    val = prev_val if prev_val in options else (options[0] if options else "")
                    self._populate_combo(combo, options, val)
                    pool = [(i, vals) for i, vals in pool if vals[level] == val]
                    chosen.append(val)
            self.cell_type_combo.setEnabled(bool(chosen) and chosen[0] == "Vm")
            if pool:
                target_index = pool[0][0]
        finally:
            self._syncing = False
        if target_index is not None and self.backing_combo.currentIndex() != target_index:
            self.backing_combo.setCurrentIndex(target_index)


class CascadingComparePair(QWidget):
    """Pair of 6-level cascading selectors for 2x2 Group 1 vs Group 2 comparison."""

    def __init__(self, first_combo, second_combo, result_provider,
                 first_label="First group", second_label="Second group", parent=None):
        super().__init__(parent)
        self.first_combo = first_combo
        self.second_combo = second_combo
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        first_box = QGroupBox(first_label)
        first_layout = QVBoxLayout(first_box)
        first_layout.setContentsMargins(6, 4, 6, 4)
        self.first_cascade = CascadingChoiceSelector(first_combo, result_provider)
        first_layout.addWidget(self.first_cascade)
        second_box = QGroupBox(second_label)
        second_layout = QVBoxLayout(second_box)
        second_layout.setContentsMargins(6, 4, 6, 4)
        self.second_cascade = CascadingChoiceSelector(second_combo, result_provider)
        second_layout.addWidget(self.second_cascade)
        layout.addWidget(first_box)
        layout.addWidget(second_box)



class InfusionGroupWindow(CategoryWorkflow, QWidget):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle("Infusion group analysis — saved intermediates")
        self.resize(1300, 880)
        self.rows, self.paths, self.result = [], [], None
        self.worker = None
        self._rendering = False
        self._group_exclusions = GroupExclusions()
        self._auto_excluded_cells = set()
        self._auto_exclusion_reasons = {}
        self._ramp_exclusions = RampGroupExclusions()
        self.figures = {}
        self.popups = {}
        self._preview_requested = set()
        self.preview_buttons = {}
        self.settings = GroupSettings(settings)
        self._applied_parameters, restored_display = self.settings.load()
        self._restoring = False
        self.ramp_data = None
        self._display_valid = True
        self._return_tab = None
        self._movement_data = None
        self._analysis_cache = SessionAnalysisCache()
        self.tab_time_controls = {}
        self.compare_stat_bin_spins = {}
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
        self.display_settings = dict(
            heatmaps={s: asdict(HeatmapDisplay.for_signal(s)) for s in ("vm", "lfp")},
            figure_layouts=self.settings.load_figure_layouts(),
            interval_mode=restored_display.get("interval_mode", "absolute"),
            time_ranges={k: dict(v) for k, v in restored_display.get("time_ranges", DEFAULT_TIME_RANGES).items()},
            compare_stat_bins=dict(restored_display.get("compare_stat_bins", DEFAULT_COMPARE_STAT_BINS)),
        )
        self.table = QTableWidget(0, 18)
        self.table.setHorizontalHeaderLabels(["Vm", "LFP", "Ramp", "Movement", "Mouse", "Date", "Cell", "Type", "Treatment / dose", "Vm / LFP region", "PRE ramp", "POST ramp", "Recording trial", "Version conflict", "Source file", "Group exclusion", "FP", "FP virus / region"])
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
        self.group_cascades, self.compare_pairs, self.compare_selectors = {}, {}, {}
        self.split_tabs = {"vm", "power", "ramp", "movement_results", "movement_rates", "intervals"}
        self._movement_figure_choices = []
        self.trace_controls = {}
        for key in ("vm", "power", "variability", "ramp", "traces", "ap_traces", "movement_results", "movement_rates", "intervals", "recording_intervals"):
            layout = self.pages[key]
            if key == "recording_intervals":
                note = QLabel("Inter-cell infusion intervals within each mouse and recording date: "
                              "calculates the elapsed time between each infused cell and the immediately previous "
                              "infused cell (onset-to-onset and previous offset-to-current onset).")
                note.setWordWrap(True)
                layout.addWidget(note)
                button = QPushButton("Recalculate post-infusion intervals")
                button.clicked.connect(lambda: self.recalculate("recording_intervals"))
                layout.addWidget(button)
                self.edit_controls.append(button)
            if key == "movement_results":
                self.movement_results_note = QLabel(
                    "Select Movement for the recordings in Datasets, review whisker and face events "
                    "for each recording, then click Analyze selected recordings to build the groups. "
                    "PRE uses the full pre-infusion recording; choose either Entire POST or separate "
                    "Early (default 0–1.5 min) and Late (default 1.5 min–end of session) after final infusion offset.")
                self.movement_results_note.setWordWrap(True)
                layout.addWidget(self.movement_results_note)
                movement_run = QPushButton("Analyze selected recordings to build movement groups")
                movement_run.clicked.connect(lambda: self.analyze(category="movement"))
                layout.addWidget(movement_run)
                self.edit_controls.append(movement_run)
                controls = QHBoxLayout()
                layout.addLayout(controls)
                controls.addWidget(QLabel("Minimum events per Vm cell / LFP trial / rate mouse and period"))
                self.movement_min_events = QSpinBox()
                self.movement_min_events.setRange(1, 1000000)
                self.movement_min_events.valueChanged.connect(self.movement_group_criteria_changed)
                controls.addWidget(self.movement_min_events)
                saved_movement = self.settings.load_movement()
                epoch_controls = QHBoxLayout()
                layout.addLayout(epoch_controls)
                epoch_controls.addWidget(QLabel("Event pre onset (s)"))
                self.movement_epoch_pre = QDoubleSpinBox()
                self.movement_epoch_pre.setDecimals(3)
                self.movement_epoch_pre.setRange(0.01, 60.0)
                self.movement_epoch_pre.setSingleStep(0.1)
                self.movement_epoch_pre.setValue(saved_movement["epoch_pre_s"])
                self.movement_epoch_pre.valueChanged.connect(self.movement_group_baseline_changed)
                epoch_controls.addWidget(self.movement_epoch_pre)
                epoch_controls.addWidget(QLabel("post onset (s)"))
                self.movement_epoch_post = QDoubleSpinBox()
                self.movement_epoch_post.setDecimals(3)
                self.movement_epoch_post.setRange(0.01, 60.0)
                self.movement_epoch_post.setSingleStep(0.1)
                self.movement_epoch_post.setValue(saved_movement["epoch_post_s"])
                self.movement_epoch_post.valueChanged.connect(self.movement_group_baseline_changed)
                epoch_controls.addWidget(self.movement_epoch_post)
                epoch_controls.addWidget(QLabel("Vm/LFP baseline start (s)"))
                self.movement_baseline_start = QDoubleSpinBox()
                self.movement_baseline_start.setDecimals(3)
                self.movement_baseline_start.setRange(-60.0, 0.0)
                self.movement_baseline_start.setSingleStep(0.05)
                self.movement_baseline_start.setValue(saved_movement["epoch_baseline_start_s"])
                self.movement_baseline_start.valueChanged.connect(self.movement_group_baseline_changed)
                epoch_controls.addWidget(self.movement_baseline_start)
                epoch_controls.addWidget(QLabel("end (s)"))
                self.movement_baseline_end = QDoubleSpinBox()
                self.movement_baseline_end.setDecimals(3)
                self.movement_baseline_end.setRange(-60.0, 0.0)
                self.movement_baseline_end.setSingleStep(0.05)
                self.movement_baseline_end.setValue(saved_movement["epoch_baseline_end_s"])
                self.movement_baseline_end.valueChanged.connect(self.movement_group_baseline_changed)
                epoch_controls.addWidget(self.movement_baseline_end)
                period_controls = QHBoxLayout()
                layout.addLayout(period_controls)
                period_controls.addWidget(QLabel("Post-infusion period"))
                self.movement_post_mode = QComboBox()
                for mode in MOVEMENT_POST_MODES:
                    self.movement_post_mode.addItem(MOVEMENT_POST_MODE_LABELS[mode], mode)
                self.movement_post_mode.currentIndexChanged.connect(self.movement_post_mode_changed)
                period_controls.addWidget(self.movement_post_mode)
                period_controls.addWidget(QLabel("Early (min after infusion)"))
                self.movement_early_start = QDoubleSpinBox()
                self.movement_early_start.setDecimals(2)
                self.movement_early_start.setRange(0.0, 1440.0)
                self.movement_early_start.setSingleStep(0.25)
                self.movement_early_start.valueChanged.connect(self.movement_group_criteria_changed)
                period_controls.addWidget(self.movement_early_start)
                period_controls.addWidget(QLabel("to"))
                self.movement_early_end = QDoubleSpinBox()
                self.movement_early_end.setDecimals(2)
                self.movement_early_end.setRange(0.01, 1440.0)
                self.movement_early_end.setSingleStep(0.25)
                self.movement_early_end.valueChanged.connect(self.movement_group_criteria_changed)
                period_controls.addWidget(self.movement_early_end)
                period_controls.addWidget(QLabel("Late (min after infusion)"))
                self.movement_late_start = QDoubleSpinBox()
                self.movement_late_start.setDecimals(2)
                self.movement_late_start.setRange(0.0, 1440.0)
                self.movement_late_start.setSingleStep(0.25)
                self.movement_late_start.valueChanged.connect(self.movement_group_criteria_changed)
                period_controls.addWidget(self.movement_late_start)
                period_controls.addWidget(QLabel("to"))
                self.movement_late_to_end = QCheckBox("End of session")
                self.movement_late_to_end.toggled.connect(self.movement_late_to_end_changed)
                period_controls.addWidget(self.movement_late_to_end)
                self.movement_late_end = QDoubleSpinBox()
                self.movement_late_end.setDecimals(2)
                self.movement_late_end.setRange(0.01, 1440.0)
                self.movement_late_end.setSingleStep(0.25)
                self.movement_late_end.valueChanged.connect(self.movement_group_criteria_changed)
                period_controls.addWidget(self.movement_late_end)
                apply = QPushButton("Apply movement group settings")
                apply.clicked.connect(self.apply_movement_group_minimum)
                period_controls.addWidget(apply)
                self._restore_movement_group_controls(self._movement_group_parameters)
                self.edit_controls.extend([
                    self.movement_min_events, self.movement_epoch_pre, self.movement_epoch_post,
                    self.movement_baseline_start, self.movement_baseline_end,
                    self.movement_post_mode,
                    self.movement_early_start, self.movement_early_end, self.movement_late_start,
                    self.movement_late_to_end, self.movement_late_end, apply,
                ])
                self.add_time_range_controls(layout, "movement_results")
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
                note = QLabel("The shared PRE period supplies the baseline for moving mean voltage; "
                              "POST does not change these moving curves. Power uses Vm (recorded or AP-removed, selectable in Power / heatmaps) and unfiltered LFP in Power / heatmaps. "
                              "Centered windows do not cross QC exclusions.")
                note.setWordWrap(True)
                layout.addWidget(note)
                self.filter_enabled = QCheckBox("LFP band-pass for voltage / SD / movement (zero phase)")
                self.filter_enabled.setChecked(GroupParameters().lfp_filter_enabled)
                self.filter_enabled.toggled.connect(self.sync_lfp_filter_enabled)
                filter_controls = QHBoxLayout()
                layout.addLayout(filter_controls)
                filter_controls.addWidget(self.filter_enabled)
                filter_controls.addWidget(QLabel("LFP low cutoff (Hz)"))
                self.add_analysis_spin(filter_controls, "lfp_low_hz", .01, 10000, shared=True)
                filter_controls.addWidget(QLabel("High cutoff (Hz)"))
                self.add_analysis_spin(filter_controls, "lfp_high_hz", .02, 10000, shared=True)
                self.edit_controls.append(self.filter_enabled)
                self.add_time_range_controls(layout, "vm")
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
                vm_power_row = QHBoxLayout()
                layout.addLayout(vm_power_row)
                self.vm_power_remove_ap = QCheckBox("Use AP-removed Vm traces for Vm power / heatmaps (per-recording AP removal)")
                self.vm_power_remove_ap.setChecked(GroupParameters().vm_power_remove_ap)
                self.vm_power_remove_ap.setToolTip(
                    "When checked, Vm spectra, band power time courses, PRE/POST power, and heatmaps "
                    "use AP-removed subthreshold Vm traces (configured in QC > AP removal). "
                    "Unchecked keeps recorded Vm with action potentials retained. LFP is unaffected."
                )
                self.vm_power_remove_ap.toggled.connect(self.vm_power_remove_ap_changed)
                vm_power_row.addWidget(self.vm_power_remove_ap)
                vm_power_row.addStretch(1)
                self.edit_controls.append(self.vm_power_remove_ap)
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
                note_text = (
                    "Half-open bins aligned to first measured infusion onset, including PRE and infusion. "
                    "Rates use valid exposure; low-coverage bins are unavailable. "
                    "Uses only the first infusion per treatment in each mouse (allowing the first recording after switching treatment, e.g. Saline to Cocaine). "
                    "The PRE/Early/Late event minimum does not apply to these intervals."
                    if key == "movement_rates" else
                    "Half-open bins aligned to first measured infusion onset, including PRE and infusion. "
                    "Rates use valid exposure; low-coverage bins are unavailable. "
                    "The PRE/POST event minimum does not apply to these intervals."
                )
                note = QLabel(note_text)
                note.setWordWrap(True)
                layout.addWidget(note)
                self.add_time_range_controls(layout, key)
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
                    if level == "group":
                        selector.hide()
                        section.addWidget(selector)
                        cascade = CascadingChoiceSelector(selector, lambda tab=key: self._result_for_tab(tab))
                        section.addWidget(cascade)
                        self.group_cascades[key] = cascade
                        self.edit_controls.append(cascade)
                    else:
                        section.addWidget(selector)
                        if key == "ramp":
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
                    section.addWidget(QLabel("Compare two groups or curves with non-parametric two-group statistics (Mann–Whitney U / Wilcoxon)."))
                    self.moving_compare_first = QComboBox()
                    self.moving_compare_second = QComboBox()
                    self.moving_compare_first.hide()
                    self.moving_compare_second.hide()
                    section.addWidget(self.moving_compare_first)
                    section.addWidget(self.moving_compare_second)
                    pair = CascadingComparePair(self.moving_compare_first, self.moving_compare_second,
                                                lambda: self._result_for_tab("vm"),
                                                "First group / curve", "Second group / curve")
                    section.addWidget(pair)
                    self.compare_pairs["vm_compare"] = pair
                    self.compare_selectors["vm_compare"] = (self.moving_compare_first, self.moving_compare_second)
                    self.edit_controls.extend([self.moving_compare_first, self.moving_compare_second, pair])
                    self.moving_compare_first.currentIndexChanged.connect(self.populate_moving_second)
                    self.moving_compare_second.currentIndexChanged.connect(self.preview_moving_compare)
                    self.add_compare_stat_bin_control(section, "moving", "Compare stats bin (s)", suffix=" s", minimum=0.01, maximum=3600.0, step=1.0, decimals=2)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts["vm_compare"] = view
                elif key == "intervals":
                    page = QWidget()
                    sections.addTab(page, "Compare")
                    section = QVBoxLayout(page)
                    section.addWidget(QLabel("Compare two fixed-interval curves (uses current Absolute / PRE-subtracted mode) with non-parametric statistics."))
                    self.interval_compare_first = QComboBox()
                    self.interval_compare_second = QComboBox()
                    self.interval_compare_first.hide()
                    self.interval_compare_second.hide()
                    section.addWidget(self.interval_compare_first)
                    section.addWidget(self.interval_compare_second)
                    pair = CascadingComparePair(self.interval_compare_first, self.interval_compare_second,
                                                lambda: self._result_for_tab("intervals"),
                                                "First curve", "Second curve")
                    section.addWidget(pair)
                    self.compare_pairs["intervals_compare"] = pair
                    self.compare_selectors["intervals_compare"] = (self.interval_compare_first, self.interval_compare_second)
                    self.edit_controls.extend([self.interval_compare_first, self.interval_compare_second, pair])
                    self.interval_compare_first.currentIndexChanged.connect(self.populate_interval_second)
                    self.interval_compare_second.currentIndexChanged.connect(self.preview_interval_compare)
                    self.add_compare_stat_bin_control(section, "bins", "Compare stats bin (s)", suffix=" s", minimum=0.01, maximum=3600.0, step=1.0, decimals=2)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts["intervals_compare"] = view
                elif key == "ramp":
                    page = QWidget()
                    sections.addTab(page, "Compare changes")
                    section = QVBoxLayout(page)
                    self.ramp_compare_note = QLabel("Compare two treatments/doses using each cell's POST − PRE change. "
                        "Region, cell type and ramp timepoint must match. Points: cells; mean ± SEM; "
                        "two-sided Mann–Whitney U for independent groups.")
                    self.ramp_compare_note.setWordWrap(True)
                    section.addWidget(self.ramp_compare_note)
                    self.ramp_compare_first, self.ramp_compare_second = QComboBox(), QComboBox()
                    self.ramp_compare_first.hide()
                    self.ramp_compare_second.hide()
                    section.addWidget(self.ramp_compare_first)
                    section.addWidget(self.ramp_compare_second)
                    pair = CascadingComparePair(self.ramp_compare_first, self.ramp_compare_second,
                                                lambda: self._result_for_tab("ramp"),
                                                "First group", "Second group")
                    section.addWidget(pair)
                    self.compare_pairs["ramp_compare"] = pair
                    self.compare_selectors["ramp_compare"] = (self.ramp_compare_first, self.ramp_compare_second)
                    self.edit_controls.extend([self.ramp_compare_first, self.ramp_compare_second, pair])
                    self.ramp_compare_first.currentIndexChanged.connect(self.populate_ramp_second)
                    self.ramp_compare_second.currentIndexChanged.connect(self.preview_ramp_compare)
                    self.ramp_compare_status = QLabel("Run Intrinsic property analysis to build ramp groups.")
                    self.ramp_compare_status.setWordWrap(True)
                    section.addWidget(self.ramp_compare_status)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts["ramp_compare"] = view
                else:
                    compare_key = key + "_compare"
                    page = QWidget()
                    sections.addTab(page, "Compare")
                    section = QVBoxLayout(page)
                    section.addWidget(QLabel("Compare two groups for the same analysis type with non-parametric statistics (Mann–Whitney U / Wilcoxon)."))
                    first_combo, second_combo = QComboBox(), QComboBox()
                    first_combo.hide()
                    second_combo.hide()
                    section.addWidget(first_combo)
                    section.addWidget(second_combo)
                    pair = CascadingComparePair(first_combo, second_combo,
                                                lambda tab=key: self._result_for_tab(tab),
                                                "First group", "Second group")
                    section.addWidget(pair)
                    self.compare_pairs[compare_key] = pair
                    self.compare_selectors[compare_key] = (first_combo, second_combo)
                    setattr(self, f"{key}_compare_first", first_combo)
                    setattr(self, f"{key}_compare_second", second_combo)
                    self.edit_controls.extend([first_combo, second_combo, pair])
                    first_combo.currentIndexChanged.connect(lambda _=0, ck=compare_key: self.populate_compare_second(ck))
                    second_combo.currentIndexChanged.connect(lambda _=0, ck=compare_key: self.preview_compare(ck))
                    if compare_key == "movement_results_compare":
                        self.add_compare_stat_bin_control(section, "movement_trace", "Compare stats bin (s)", suffix=" s", minimum=0.001, maximum=60.0, step=0.01, decimals=3)
                    elif compare_key == "movement_rates_compare":
                        self.add_compare_stat_bin_control(section, "movement_bins", "Compare stats bin (s)", suffix=" s", minimum=0.01, maximum=3600.0, step=1.0, decimals=2)
                    elif compare_key == "power_compare":
                        self.add_compare_stat_bin_control(section, "power_series", "Power time-course stats bin (s)", suffix=" s", minimum=0.01, maximum=3600.0, step=1.0, decimals=2)
                        self.add_compare_stat_bin_control(section, "psd", "PSD stats bin (Hz)", suffix=" Hz", minimum=0.01, maximum=1000.0, step=0.5, decimals=2)
                    view = QVBoxLayout()
                    section.addLayout(view, 1)
                    self.preview_layouts[compare_key] = view
            elif key in {"variability", "recording_intervals"}:
                sections = QTabWidget()
                layout.addWidget(sections, 1)
                group_page = QWidget()
                sections.addTab(group_page, "Group")
                section = QVBoxLayout(group_page)
                selector = QComboBox()
                selector.setMinimumContentsLength(50)
                selector.hide()
                selector.currentIndexChanged.connect(lambda index, tab=key: self.preview(tab))
                section.addWidget(selector)
                cascade = CascadingChoiceSelector(selector, lambda tab=key: self._result_for_tab(tab))
                section.addWidget(cascade)
                self.group_cascades[key] = cascade
                self.selectors[key] = selector
                self.edit_controls.extend([selector, cascade])
                if key == "recording_intervals":
                    selector.currentIndexChanged.connect(self.populate_recording_interval_table)
                    interval_note = QLabel(
                        "Consecutive inter-cell infusion intervals within each mouse and recording date, "
                        "grouped by Vm -> Brain region -> Cell type -> Treatment -> Dose (Mean ± SEM + individual points). "
                        "Exported to post_infusion_intervals.csv and post_infusion_interval_groups.csv."
                    )
                    interval_note.setWordWrap(True)
                    section.addWidget(interval_note)
                    self.recording_interval_table = QTableWidget(0, 14)
                    self.recording_interval_table.setHorizontalHeaderLabels([
                        "Mouse", "Date", "Order", "Current cell", "Previous cell",
                        "Condition", "Previous onset", "Current onset",
                        "Onset-to-onset (min)", "Onset-to-onset (s)",
                        "Prev end-to-onset (min)", "Group status",
                        "Infusion group", "Previous condition",
                    ])
                    self.recording_interval_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
                    self.recording_interval_table.horizontalHeader().setStretchLastSection(True)
                    self.recording_interval_table.setMinimumHeight(140)
                    section.addWidget(self.recording_interval_table)
                view = QVBoxLayout()
                section.addLayout(view, 1)
                self.preview_layouts[key] = view
                compare_key = key + "_compare"
                compare_page = QWidget()
                sections.addTab(compare_page, "Compare")
                compare_section = QVBoxLayout(compare_page)
                compare_section.addWidget(QLabel("Compare two groups with non-parametric two-group statistics (Mann–Whitney U / Wilcoxon)."))
                first_combo, second_combo = QComboBox(), QComboBox()
                first_combo.hide()
                second_combo.hide()
                compare_section.addWidget(first_combo)
                compare_section.addWidget(second_combo)
                pair = CascadingComparePair(first_combo, second_combo,
                                            lambda tab=key: self._result_for_tab(tab),
                                            "First group", "Second group")
                compare_section.addWidget(pair)
                self.compare_pairs[compare_key] = pair
                self.compare_selectors[compare_key] = (first_combo, second_combo)
                setattr(self, f"{key}_compare_first", first_combo)
                setattr(self, f"{key}_compare_second", second_combo)
                self.edit_controls.extend([first_combo, second_combo, pair])
                first_combo.currentIndexChanged.connect(lambda _=0, ck=compare_key: self.populate_compare_second(ck))
                second_combo.currentIndexChanged.connect(lambda _=0, ck=compare_key: self.preview_compare(ck))
                c_view = QVBoxLayout()
                compare_section.addLayout(c_view, 1)
                self.preview_layouts[compare_key] = c_view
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
            if key in {"traces", "ap_traces"}:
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
        self.fp_controller = FPAnalysisController(self)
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
        # The added ramp / trace controls change positional dock identities in old saved layouts.
        dock_keys = {"ramp": "ramp_v2", "traces": "traces_v2", "datasets": "datasets_v2"}
        self.dock_workspaces = [dockify(layout, self.settings, dock_keys.get(key, key),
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
        cache = self._analysis_cache
        self.task(lambda log, cancel: load_movement_detail(row, parameters, group_parameters, when, cancel, cache=cache), ready)

    def movement_group_baseline_changed(self, *_):
        if self._movement_restoring:
            return
        if hasattr(self, "movement_spins"):
            self._movement_restoring = True
            try:
                self.movement_spins["epoch_pre_s"].setValue(self.movement_epoch_pre.value())
                self.movement_spins["epoch_post_s"].setValue(self.movement_epoch_post.value())
                self.movement_spins["epoch_baseline_start_s"].setValue(self.movement_baseline_start.value())
                self.movement_spins["epoch_baseline_end_s"].setValue(self.movement_baseline_end.value())
            finally:
                self._movement_restoring = False
        try:
            mp = self.movement_parameters()
            mp.validate()
            self.settings.save_movement(mp)
        except ValueError:
            pass
        self.movement_group_criteria_changed()

    def movement_group_parameters(self):
        return MovementGroupParameters(
            min_events_per_unit_period=self.movement_min_events.value(),
            early_start_min=self.movement_early_start.value(),
            early_end_min=self.movement_early_end.value(),
            late_start_min=self.movement_late_start.value(),
            late_end_min=None if self.movement_late_to_end.isChecked() else self.movement_late_end.value(),
            post_mode=self.movement_post_mode.currentData() or "early_late",
        )

    def _update_movement_period_controls_state(self):
        if not hasattr(self, "movement_post_mode"):
            return
        split = self.movement_post_mode.currentData() != "post"
        for widget in (self.movement_early_start, self.movement_early_end,
                       self.movement_late_start, self.movement_late_to_end):
            widget.setEnabled(split)
        self.movement_late_end.setEnabled(split and not self.movement_late_to_end.isChecked())

    def _restore_movement_group_controls(self, parameters):
        mgp = MovementGroupParameters.from_value(parameters)
        widgets = (
            self.movement_min_events, self.movement_post_mode,
            self.movement_early_start, self.movement_early_end,
            self.movement_late_start, self.movement_late_to_end, self.movement_late_end,
        )
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self.movement_min_events.setValue(int(mgp.min_events_per_unit_period))
            idx = self.movement_post_mode.findData(mgp.post_mode)
            self.movement_post_mode.setCurrentIndex(idx if idx >= 0 else 0)
            self.movement_early_start.setValue(float(mgp.early_start_min))
            self.movement_early_end.setValue(float(mgp.early_end_min))
            self.movement_late_start.setValue(float(mgp.late_start_min))
            to_end = mgp.late_end_min is None
            self.movement_late_to_end.setChecked(to_end)
            self.movement_late_end.setValue(
                max(3.0, float(mgp.late_start_min) + 1.5) if to_end else float(mgp.late_end_min)
            )
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._update_movement_period_controls_state()

    def movement_post_mode_changed(self, *_):
        self._update_movement_period_controls_state()
        self.movement_group_criteria_changed()

    def movement_late_to_end_changed(self, checked):
        self._update_movement_period_controls_state()
        self.movement_group_criteria_changed()

    def movement_group_criteria_changed(self, *_):
        result = self.results.get("movement")
        self._movement_group_dirty = True
        self.category_changed()
        if result is not None:
            for key in ("movement_results", "movement_results_individual", "movement_results_compare"):
                self.clear_preview(key)
        self.movement_results_note.setText("Minimum, event pre/post window, POST period mode/bounds, or Vm/LFP baseline changed. Apply to refresh movement groups and exports.")

    def apply_movement_group_minimum(self):
        result = self.results.get("movement")
        try:
            parameters = self.movement_group_parameters()
            parameters.validate()
            mp = self.movement_parameters()
            mp.validate()
        except ValueError as error:
            self.show_error(str(error))
            return
        self._movement_group_parameters = parameters
        self.settings.save_movement_group(parameters)
        self.settings.save_movement(mp)
        self._movement_group_dirty = False
        if result is None:
            self.movement_results_note.setText("Movement group settings saved. Analyze selected recordings to build movement groups.")
            return
        prev_mp = result.get("movement_parameters") or {}
        target_epoch = (float(mp.epoch_pre_s), float(mp.epoch_post_s))
        prev_epoch = (
            (float(prev_mp["epoch_pre_s"]), float(prev_mp["epoch_post_s"]))
            if "epoch_pre_s" in prev_mp and "epoch_post_s" in prev_mp
            else None
        )
        needs_reextract = (
            (prev_epoch is not None
             and (abs(prev_epoch[0] - target_epoch[0]) > 1e-6 or abs(prev_epoch[1] - target_epoch[1]) > 1e-6))
            or any(
                r.get("movement") and len(r["movement"].get("trace_time_s", ()))
                and (
                    abs(-float(r["movement"]["trace_time_s"][0]) - target_epoch[0]) > 1e-6
                    or abs(float(r["movement"]["trace_time_s"][-1]) - target_epoch[1]) > 1e-6
                )
                for r in result["records"]
            )
        )
        if needs_reextract:
            has_selected_rows = (
                self.table.rowCount() == len(self.rows)
                and any(self.table.item(idx, 3) is not None and self.table.item(idx, 3).checkState() == Qt.Checked
                        for idx in range(len(self.rows)))
            )
            if has_selected_rows:
                self.analyze(category="movement")
                return
            self._movement_group_dirty = True
            self.category_changed()
            msg = (f"Event window changed (-{mp.epoch_pre_s:g} to +{mp.epoch_post_s:g} s). "
                   "Select recordings and click Analyze selected recordings to rebuild movement epochs.")
            self.movement_results_note.setText(msg)
            self.status.setText(msg)
            return
        target_baseline = (float(mp.epoch_baseline_start_s), float(mp.epoch_baseline_end_s))
        prev_baseline = (
            (float(prev_mp["epoch_baseline_start_s"]), float(prev_mp["epoch_baseline_end_s"]))
            if "epoch_baseline_start_s" in prev_mp and "epoch_baseline_end_s" in prev_mp
            else None
        )
        needs_rebaseline = any(
            r.get("movement") and tuple(r["movement"].get("baseline_window_s", prev_baseline or target_baseline)) != target_baseline
            for r in result["records"]
        )
        if needs_rebaseline or (prev_baseline is not None and prev_baseline != target_baseline):
            try:
                rebaseline_movement_records(result["records"], mp.epoch_baseline_start_s, mp.epoch_baseline_end_s)
            except ValueError as error:
                self.show_error(str(error))
                return
        def _period_tuple(mgp_obj):
            obj = MovementGroupParameters.from_value(mgp_obj)
            return (obj.post_mode, float(obj.early_start_min), float(obj.early_end_min), float(obj.late_start_min),
                    None if obj.late_end_min is None else float(obj.late_end_min))
        expected_periods = {"pre", "post"} if parameters.post_mode == "post" else {"pre", "early", "late"}
        target_periods = _period_tuple(parameters)
        prev_mgp = result.get("movement_group_parameters")
        prev_periods = _period_tuple(prev_mgp) if prev_mgp is not None else None
        needs_reperiod = (
            (prev_periods is not None and prev_periods != target_periods)
            or any(
                r.get("movement") and not r.get("linked_followup")
                and (
                    ("period_parameters" in r["movement"] and _period_tuple(r["movement"]["period_parameters"]) != target_periods)
                    or any(
                        info.get("review") == "approved" and not expected_periods.issubset(info.get("periods", {}))
                        for info in r["movement"].get("types", {}).values()
                    )
                )
                for r in result["records"]
            )
        )
        if needs_reperiod:
            cov = float(result.get("parameters", {}).get("min_coverage", 0.8))
            try:
                reperiod_movement_records(result["records"], parameters, cov)
            except ValueError as error:
                self.show_error(str(error))
                return
        result["movement_parameters"] = asdict(mp)
        result["movement_group_parameters"] = asdict(parameters)
        result["movement_groups"] = build_movement_groups(
            [r for r in result["records"] if not r.get("linked_followup")], parameters,
            result.get("group_exclusions"))
        attach_followup_movement_groups(result["movement_groups"], result["records"],
                                        parameters.min_events_per_unit_period, result.get("group_exclusions"))
        self.populate_movement_results()
        self.save_button.setEnabled(self.worker is None and self._display_valid)
        labels = movement_period_labels(parameters)
        period_desc = (f"{labels['pre']}, {labels['post']}" if parameters.post_mode == "post"
                       else f"{labels['early']}, {labels['late']}")
        self.status.setText(
            f"Movement groups recalculated (min {parameters.min_events_per_unit_period} events; "
            f"{period_desc}; event window -{mp.epoch_pre_s:g} to +{mp.epoch_post_s:g} s; "
            f"Vm/LFP baseline {mp.epoch_baseline_start_s:g} to {mp.epoch_baseline_end_s:g} s)."
        )

    def _result_for_tab(self, tab):
        category = self.page_categories.get(tab.replace("_compare", ""))
        return self.results.get(category) or self.result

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
        first_mr, second_mr = self.compare_selectors["movement_results_compare"]
        with QSignalBlocker(first_mr):
            first_mr.clear()
            for choice in self._movement_figure_choices:
                if choice_level(choice) == "group":
                    first_mr.addItem(choice["title"], choice)
        self.populate_compare_second("movement_results_compare")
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
                  ("epoch_baseline_start_s", "Epoch baseline start (s)", -60, 0.0),
                  ("epoch_baseline_end_s", "Epoch baseline end (s)", -60, 0.0))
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
        self.approve_all_movements_button = QPushButton("Approve all movements")
        self.approve_all_movements_button.setToolTip(
            "Approve Whisker and Face movement detection for all recordings checked for Movement in Datasets."
        )
        self.approve_all_movements_button.clicked.connect(self.approve_all_movements)
        for button in (preview, approve, reject, self.approve_all_movements_button):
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
        sender = self.sender()
        epoch_only = sender in {
            self.movement_spins.get("epoch_pre_s"),
            self.movement_spins.get("epoch_post_s"),
            self.movement_spins.get("epoch_baseline_start_s"),
            self.movement_spins.get("epoch_baseline_end_s"),
        }
        extent_changed = sender in {
            self.movement_spins.get("epoch_pre_s"),
            self.movement_spins.get("epoch_post_s"),
        }
        if epoch_only and hasattr(self, "movement_baseline_start"):
            self._movement_restoring = True
            try:
                self.movement_epoch_pre.setValue(self.movement_spins["epoch_pre_s"].value())
                self.movement_epoch_post.setValue(self.movement_spins["epoch_post_s"].value())
                self.movement_baseline_start.setValue(self.movement_spins["epoch_baseline_start_s"].value())
                self.movement_baseline_end.setValue(self.movement_spins["epoch_baseline_end_s"].value())
            finally:
                self._movement_restoring = False
        if extent_changed:
            self.clear_preview("movement_detail")
        elif not epoch_only:
            self._movement_data = None
            self.clear_preview("movement_qc")
            self.clear_preview("movement_detail")
            self.movement_event_number.setRange(0, 0)
            self.movement_event_number.setEnabled(False)
        try:
            parameters = self.movement_parameters()
            parameters.validate()
            self.settings.save_movement(parameters)
            if epoch_only:
                self.movement_group_criteria_changed()
            else:
                self.movement_record_changed()
                self.invalidate(categories={"movement"})
        except ValueError as error:
            self.movement_note.setText(str(error))
            if epoch_only:
                self.movement_group_criteria_changed()
            else:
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
            if self.table.item(index, 3).checkState() == Qt.Checked and row.get("has_video", True):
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
        cache = self._analysis_cache
        self.task(lambda log, cancel: load_movement_review(row, parameters, cancel, cache=cache), ready)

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

    def approve_all_movements(self, checked=False):
        if self.table.rowCount() == len(self.rows):
            selected_rows = [
                row for index, row in enumerate(self.rows)
                if self.table.item(index, 3) is not None and self.table.item(index, 3).checkState() == Qt.Checked
            ]
        else:
            selected_rows = [row for row in self.rows if row.get("include_movement")]
        if not selected_rows:
            self.show_error("Select Movement for at least one recording in the Datasets table before approving all movements")
            return
        try:
            parameters = self.movement_parameters()
            parameters.validate()
            for row in selected_rows:
                check_source(row)
        except (OSError, ValueError) as error:
            self.show_error(str(error))
            return
        self.settings.save_movement(parameters)
        approved_by_key = {}
        for row in selected_rows:
            reviews = None
            for name in MOVEMENT_TYPES:
                reviews = self.settings.save_movement_review(row, parameters, name, "approved")
            row["movement_reviews"] = deepcopy(reviews)
            approved_by_key[(row["path"], row["raw_cell_id"], row["session_id"])] = deepcopy(reviews)
        for source in self.rows:
            key = (source["path"], source["raw_cell_id"], source["session_id"])
            if key in approved_by_key:
                source["movement_reviews"] = deepcopy(approved_by_key[key])
        for i in range(self.movement_record.count()):
            item = self.movement_record.itemData(i)
            if isinstance(item, dict):
                key = (item["path"], item["raw_cell_id"], item["session_id"])
                if key in approved_by_key:
                    item["movement_reviews"] = deepcopy(approved_by_key[key])
                    self.movement_record.setItemData(i, item)
        self.invalidate(preserve_movement_qc=True, categories={"movement"})
        current = self.movement_record.currentData()
        if isinstance(current, dict) and "movement_reviews" in current:
            self.movement_note.setText(
                " | ".join(f"{kind.replace('_', ' ')}: {current['movement_reviews'].get(kind, {}).get('status', 'pending')}"
                           for kind in MOVEMENT_TYPES)
            )
        else:
            self.movement_note.setText(" | ".join(f"{kind.replace('_', ' ')}: approved" for kind in MOVEMENT_TYPES))
        count = len(selected_rows)
        types_label = ", ".join(kind.replace("_", " ") for kind in MOVEMENT_TYPES)
        self.status.setText(
            f"Approved all movement types ({types_label}) for {count} selected recording{'s' if count != 1 else ''}; "
            "analyze again to update group results."
        )
        self.movement_results_note.setText(
            "All selected movement recordings approved. Click Analyze selected recordings to build or refresh the movement groups."
        )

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
        cache = self._analysis_cache
        self.task(lambda log, cancel: load_movement_detail(row, parameters, group_parameters, when, cancel, cache=cache), ready)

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
            if hasattr(self, "trace_filter_enabled"):
                self.trace_filter_enabled.setChecked(parameters["lfp_filter_enabled"])
            self.vm_power_remove_ap.setChecked(bool(parameters.get("vm_power_remove_ap", False)))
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
            for key, controls in self.tab_time_controls.items():
                tr = display.get("time_ranges", {}).get(key, DEFAULT_TIME_RANGES[key])
                controls["full"].setChecked(bool(tr.get("full", True)))
                controls["start"].setValue(float(tr.get("start_s", DEFAULT_TIME_RANGES[key]["start_s"])))
                controls["end"].setValue(float(tr.get("end_s", DEFAULT_TIME_RANGES[key]["end_s"])))
            for key, spin in self.compare_stat_bin_spins.items():
                spin.setValue(float(display.get("compare_stat_bins", {}).get(key, DEFAULT_COMPARE_STAT_BINS[key])))
        finally:
            for control in self.edit_controls:
                control.blockSignals(False)
        self.update_heatmap_display()
        if hasattr(self, "fp_controller"):
            self.fp_controller.restore_display(display)
        if hasattr(self, "pupil_comparison"):
            self.pupil_comparison.restore_display(display)
        self._update_tab_time_controls_state()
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
        cache = self._analysis_cache
        self.task(lambda log, cancel: load_ap_preview(row, bounds=bounds, cancel=cancel, cache=cache), ready)

    def reset_defaults(self):
        self.settings.reset()
        from .infusion_resistance import ResistanceParameters
        from .infusion_membrane import MembraneParameters
        for key, value in asdict(ResistanceParameters()).items():
            self.resistance_panel.timing[key].setValue(value*1000)
        for key, value in asdict(MembraneParameters()).items():
            if key in self.resistance_panel.membrane_timing:
                self.resistance_panel.membrane_timing[key].setValue(value*1000 if key.endswith('_s') else value)
        self.resistance_panel._timing_edited = False
        self.resistance_panel.invalidate()
        self._applied_parameters, display = self.settings.load()
        self.restore_controls(self._applied_parameters, display)
        self._movement_restoring = True
        for key, value in asdict(MovementParameters()).items():
            self.movement_spins[key].setValue(value)
        if hasattr(self, "movement_baseline_start"):
            self.movement_epoch_pre.setValue(MovementParameters().epoch_pre_s)
            self.movement_epoch_post.setValue(MovementParameters().epoch_post_s)
            self.movement_baseline_start.setValue(MovementParameters().epoch_baseline_start_s)
            self.movement_baseline_end.setValue(MovementParameters().epoch_baseline_end_s)
        self._movement_restoring = False
        self._movement_group_parameters = MovementGroupParameters()
        self._restore_movement_group_controls(self._movement_group_parameters)
        self._movement_group_dirty = False
        defaults = FirstCharacterizationCriteria()
        auto_widgets = (
            self.auto_excl_ap_amp_check, self.auto_excl_ap_amp_spin,
            self.auto_excl_ap_thr_check, self.auto_excl_ap_thr_spin,
            self.auto_excl_res_check, self.auto_excl_res_min_spin,
            self.auto_excl_res_max_spin,
        )
        for widget in auto_widgets:
            widget.blockSignals(True)
        self.auto_excl_ap_amp_check.setChecked(defaults.require_ap_amplitude)
        self.auto_excl_ap_amp_spin.setValue(defaults.min_ap_amplitude_mV)
        self.auto_excl_ap_thr_check.setChecked(defaults.require_ap_threshold)
        self.auto_excl_ap_thr_spin.setValue(defaults.max_ap_threshold_mV)
        self.auto_excl_res_check.setChecked(defaults.require_total_resistance)
        self.auto_excl_res_min_spin.setValue(defaults.min_total_resistance_MOhm)
        self.auto_excl_res_max_spin.setValue(defaults.max_total_resistance_MOhm)
        for widget in auto_widgets:
            widget.blockSignals(False)
        self.pupil_comparison.interval.setValue(1.0)
        self.pupil_comparison.coverage.setValue(80.0)
        if hasattr(self, "fp_controller"):
            self.fp_controller.restore(FPAnalysisParameters())
        self.movement_record_changed()
        self._analysis_cache.clear()
        self.invalidate()

    def remember_settings(self):
        if not self._restoring:
            display = self.display_settings if self._display_valid else self.settings.load()[1]
            self.settings.save(self._applied_parameters, display)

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
        if key in {"lfp_low_hz", "lfp_high_hz"}:
            self.clear_preview("traces")
        self.invalidate(categories={"infusion", "movement"})

    def sync_lfp_filter_enabled(self, checked):
        for box in (getattr(self, "filter_enabled", None), getattr(self, "trace_filter_enabled", None)):
            if box is not None and box.isChecked() != bool(checked):
                with QSignalBlocker(box):
                    box.setChecked(bool(checked))
        self.update_method_label()
        self.clear_preview("traces")
        self.invalidate(categories={"infusion", "movement"})

    def vm_power_remove_ap_changed(self, checked=False):
        self.update_method_label()
        self.invalidate(categories={"infusion"})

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
            self.preview_interval_compare()
        self.remember_settings()

    def add_time_range_controls(self, layout, key, label="Time period (preview/stats)"):
        defaults = DEFAULT_TIME_RANGES[key]
        row = QHBoxLayout()
        layout.addLayout(row)
        full = QCheckBox("Full range")
        full.setChecked(defaults["full"])
        start, end = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, val in ((start, defaults["start_s"]), (end, defaults["end_s"])):
            spin.setRange(-86400.0, 86400.0)
            spin.setDecimals(3)
            spin.setValue(val)
        row.addWidget(QLabel(label))
        row.addWidget(full)
        row.addWidget(QLabel("Start (s)"))
        row.addWidget(start)
        row.addWidget(QLabel("End (s)"))
        row.addWidget(end)
        row.addStretch(1)
        self.tab_time_controls[key] = dict(full=full, start=start, end=end)
        self.edit_controls.extend([full, start, end])
        full.toggled.connect(lambda *_, k=key: self.tab_time_range_changed(k))
        start.valueChanged.connect(lambda *_, k=key: self.tab_time_range_changed(k))
        end.valueChanged.connect(lambda *_, k=key: self.tab_time_range_changed(k))
        self._update_tab_time_controls_state()

    def add_compare_stat_bin_control(self, layout, key, label, suffix=" s", minimum=0.001, maximum=3600.0, step=0.05, decimals=3):
        row = QHBoxLayout()
        layout.addLayout(row)
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(float(DEFAULT_COMPARE_STAT_BINS[key]))
        row.addWidget(QLabel(label))
        row.addWidget(spin)
        row.addStretch(1)
        self.compare_stat_bin_spins[key] = spin
        self.edit_controls.append(spin)
        spin.valueChanged.connect(lambda *_, k=key: self.compare_stat_bin_changed(k))

    def _update_tab_time_controls_state(self):
        enabled = self.worker is None
        for controls in getattr(self, "tab_time_controls", {}).values():
            use_bounds = enabled and not controls["full"].isChecked()
            controls["start"].setEnabled(use_bounds)
            controls["end"].setEnabled(use_bounds)
        if hasattr(self, "fp_controller"):
            self.fp_controller._update_time_controls_state()
        if hasattr(self, "pupil_comparison"):
            self.pupil_comparison._update_time_controls_state()

    def _sync_display_settings_into_results(self):
        snapshot = deepcopy(self.display_settings)
        for res in self.results.values():
            if isinstance(res, dict):
                res["display_settings"] = deepcopy(snapshot)
        if isinstance(self.result, dict):
            self.result["display_settings"] = deepcopy(snapshot)

    def tab_time_range_changed(self, key):
        self._update_tab_time_controls_state()
        if self._restoring:
            return
        controls = self.tab_time_controls[key]
        full = controls["full"].isChecked()
        start_s, end_s = controls["start"].value(), controls["end"].value()
        if not full and end_s <= start_s:
            self._display_valid = False
            self.category_changed()
            self.status.setText("Time period end must be after start")
            return
        self._display_valid = True
        self.display_settings.setdefault("time_ranges", {})[key] = dict(full=full, start_s=start_s, end_s=end_s)
        self.remember_settings()
        self._sync_display_settings_into_results()
        if key == "movement_results" and self.results.get("movement") is not None:
            self.preview("movement_results")
            self.preview_compare("movement_results_compare")
        elif key == "movement_rates" and self.results.get("movement") is not None:
            self.preview("movement_rates")
            self.preview("movement_rates", "individual")
            self.preview_compare("movement_rates_compare")
        elif key == "intervals" and self.results.get("infusion") is not None:
            self.preview("intervals")
            self.preview("intervals", "individual")
            self.preview_interval_compare()
        elif key == "vm" and self.results.get("infusion") is not None:
            self.preview("vm")
            self.preview("vm", "individual")
            self.preview_moving_compare()

    def compare_stat_bin_changed(self, key):
        if self._restoring:
            return
        val = self.compare_stat_bin_spins[key].value()
        if not np.isfinite(val) or val <= 0:
            self._display_valid = False
            self.category_changed()
            self.status.setText("Compare stat bin width must be positive")
            return
        self._display_valid = True
        self.display_settings.setdefault("compare_stat_bins", {})[key] = val
        self.remember_settings()
        self._sync_display_settings_into_results()
        if key == "moving" and self.results.get("infusion") is not None:
            self.preview_moving_compare()
        elif key == "bins" and self.results.get("infusion") is not None:
            self.preview_interval_compare()
        elif key == "movement_trace" and self.results.get("movement") is not None:
            self.preview_compare("movement_results_compare")
        elif key == "movement_bins" and self.results.get("movement") is not None:
            self.preview_compare("movement_rates_compare")
        elif key in {"power_series", "psd"} and self.results.get("infusion") is not None:
            self.preview_compare("power_compare")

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
        self.display_settings.setdefault("time_ranges", {})["power"] = dict(
            full=self.heatmap_full.isChecked(),
            start_s=self.heatmap_start.value(),
            end_s=self.heatmap_end.value(),
        )
        self.remember_settings()
        if result is not None:
            result["display_settings"] = deepcopy(self.display_settings)
            for level, selectors in (("group", self.selectors), ("individual", self.individual_selectors)):
                choice = selectors["power"].currentData()
                if choice is not None and choice["kind"] in {"heatmap", "individual", "power_series", "individual_power_series"}:
                    self.preview("power", level)
            first_power = self.power_compare_first.currentData()
            if first_power is not None and first_power["kind"] in {"heatmap", "power_series"}:
                self.preview_compare("power_compare")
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
            "Mean voltage subtracts each recording's shared PRE baseline. "
            "Absolute values and baselines are exported. " + filtering)
        vm_source = ("AP-removed Vm (per-recording AP removal)"
                     if self.vm_power_remove_ap.isChecked() else "Recorded Vm (APs retained)")
        self.method_label.setText(
            f"Power: Hann {window:g} s / step {step:g} s; {overlap}; "
            f"nominal native frequency spacing: {1/window:g} Hz. "
            f"{vm_source} and unfiltered LFP; no moving average. "
            f"Power time courses show one absolute {self.spins['bin_power_low_hz'].value():g}–"
            f"{self.spins['bin_power_high_hz'].value():g} Hz value per Hann window. "
            "PRE/POST power: Vm in mV²; LFP in µV². QC exclusions and nonfinite gaps remain excluded.\n"
            "PRE/POST periods also affect other analysis steps; "
            "the shared minimum valid coverage is set in Moving summaries.")

    def parameters(self):
        return GroupParameters(**{key: spin.value() for key, spin in self.spins.items()},
            lfp_filter_enabled=self.filter_enabled.isChecked(),
            vm_power_remove_ap=self.vm_power_remove_ap.isChecked(),
            ramp_min_accepted_sweeps=self.ramp_minimum.value())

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
            elif (sender in getattr(self, "ap_spins", {}).values()
                  or sender in {getattr(self, "filter_enabled", None), getattr(self, "trace_filter_enabled", None)}
                  or name.startswith("lfp_")):
                categories = {"infusion", "movement"}
            elif name == "movement_interval_s":
                categories = {"movement"}
            elif name and name not in {"min_coverage", "pre_start_s", "pre_end_s", "post_start_s", "post_end_s", "followup_start_s", "followup_end_s"}:
                categories = {"infusion"}
            elif sender is self.table and args:
                col = args[0].column()
                categories = ({"intrinsic"} if col == 2 else {"movement"} if col == 3
                              else {"fp"} if col == 16 else {"infusion", "movement"})
            else:
                categories = {"infusion", "movement", "intrinsic", "fp"}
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
            if "fp" in categories and hasattr(self, "fp_controller"):
                self.fp_controller.clear()
            if "intrinsic" in categories:
                self.ramp_table.setRowCount(0)
                with QSignalBlocker(self.ramp_compare_first), QSignalBlocker(self.ramp_compare_second):
                    self.ramp_compare_first.clear()
                    self.ramp_compare_second.clear()
                self.ramp_compare_status.setText("Run Intrinsic property analysis to refresh ramp comparisons.")
                self.clear_preview("ramp_compare")
            if "infusion" in categories:
                for ck in ("vm_compare", "intervals_compare", "power_compare", "variability_compare", "recording_intervals_compare"):
                    for combo in self.compare_selectors[ck]:
                        with QSignalBlocker(combo):
                            combo.clear()
                    self.clear_preview(ck)
                self.recording_interval_table.setRowCount(0)
                self.clear_preview("traces")
            if "movement" in categories:
                self._movement_figure_choices = []
                for ck in ("movement_rates_compare", "movement_results_compare"):
                    for combo in self.compare_selectors[ck]:
                        with QSignalBlocker(combo):
                            combo.clear()
                    self.clear_preview(ck)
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
        layouts = self.settings.load_figure_layouts()
        self.display_settings["figure_layouts"] = layouts
        if self.result is not None:
            self.result["display_settings"] = deepcopy(self.display_settings)
        for res in self.results.values():
            if isinstance(res, dict):
                res.setdefault("display_settings", {})["figure_layouts"] = deepcopy(layouts)
        for popup in self.popups.values():
            if not getattr(popup, "_committing", False):
                popup.refresh_style_from_settings()
        for preview in self.saved_test_previews.values():
            if preview.popup is not None and not getattr(preview.popup, "_committing", False):
                preview.popup.refresh_style_from_settings()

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
        self._update_movement_period_controls_state()
        self._update_tab_time_controls_state()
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
        self.exclusions_box = QGroupBox("Group exclusions & 1st characterization criteria — click to expand / collapse")
        self.exclusions_box.setCheckable(True)
        self.exclusions_box.setChecked(True)
        outer = QVBoxLayout(self.exclusions_box)
        content = QWidget()
        outer.addWidget(content)
        controls = QVBoxLayout(content)
        note = QLabel("Checked mice are excluded from all groups. Checked cells are excluded from Vm and ramp groups, "
                      "including DS. Checked LFP entries are excluded from LFP groups only for that mouse and treatment. "
                      "Individual results and previews remain available.")
        note.setWordWrap(True)
        controls.addWidget(note)
        defaults = self.settings.load_first_characterization()
        auto_row = QHBoxLayout()
        controls.addLayout(auto_row)
        self.auto_excl_ap_amp_check = QCheckBox("1st char AP amplitude ≥ (mV)")
        self.auto_excl_ap_amp_check.setChecked(defaults.require_ap_amplitude)
        self.auto_excl_ap_amp_spin = QDoubleSpinBox()
        self.auto_excl_ap_amp_spin.setRange(-1000.0, 1000.0)
        self.auto_excl_ap_amp_spin.setDecimals(1)
        self.auto_excl_ap_amp_spin.setValue(defaults.min_ap_amplitude_mV)
        self.auto_excl_ap_thr_check = QCheckBox("AP threshold ≤ (mV)")
        self.auto_excl_ap_thr_check.setChecked(defaults.require_ap_threshold)
        self.auto_excl_ap_thr_spin = QDoubleSpinBox()
        self.auto_excl_ap_thr_spin.setRange(-1000.0, 1000.0)
        self.auto_excl_ap_thr_spin.setDecimals(1)
        self.auto_excl_ap_thr_spin.setValue(defaults.max_ap_threshold_mV)
        self.auto_excl_res_check = QCheckBox("Total resistance (MΩ)")
        self.auto_excl_res_check.setChecked(defaults.require_total_resistance)
        self.auto_excl_res_min_spin = QDoubleSpinBox()
        self.auto_excl_res_min_spin.setRange(0.0, 100000.0)
        self.auto_excl_res_min_spin.setDecimals(1)
        self.auto_excl_res_min_spin.setValue(defaults.min_total_resistance_MOhm)
        self.auto_excl_res_max_spin = QDoubleSpinBox()
        self.auto_excl_res_max_spin.setRange(0.0, 100000.0)
        self.auto_excl_res_max_spin.setDecimals(1)
        self.auto_excl_res_max_spin.setValue(defaults.max_total_resistance_MOhm)
        self.auto_exclude_button = QPushButton("Auto-exclude failing cells (1st characterization)")
        self.auto_exclude_button.clicked.connect(self.apply_first_characterization_exclusions)
        for check in (self.auto_excl_ap_amp_check, self.auto_excl_ap_thr_check, self.auto_excl_res_check):
            check.toggled.connect(self._save_first_characterization_criteria)
        for spin in (self.auto_excl_ap_amp_spin, self.auto_excl_ap_thr_spin,
                     self.auto_excl_res_min_spin, self.auto_excl_res_max_spin):
            spin.valueChanged.connect(self._save_first_characterization_criteria)
        for widget in (self.auto_excl_ap_amp_check, self.auto_excl_ap_amp_spin,
                       self.auto_excl_ap_thr_check, self.auto_excl_ap_thr_spin,
                       self.auto_excl_res_check, self.auto_excl_res_min_spin):
            auto_row.addWidget(widget)
        auto_row.addWidget(QLabel("to"))
        auto_row.addWidget(self.auto_excl_res_max_spin)
        auto_row.addWidget(self.auto_exclude_button)
        auto_row.addStretch(1)
        self.auto_exclusion_status = QLabel("1st characterization filter: not yet applied.")
        self.auto_exclusion_status.setWordWrap(True)
        controls.addWidget(self.auto_exclusion_status)
        columns = QHBoxLayout()
        controls.addLayout(columns)
        self.excluded_mice, self.excluded_cells, self.excluded_lfp = QListWidget(), QListWidget(), QListWidget()
        for title, widget in (("Exclude mice", self.excluded_mice),
                              ("Exclude cells (mouse / date / raw cell)", self.excluded_cells),
                              ("Exclude LFP (mouse / treatment)", self.excluded_lfp)):
            column = QVBoxLayout()
            columns.addLayout(column)
            column.addWidget(QLabel(title))
            widget.setMaximumHeight(120)
            column.addWidget(widget)
            widget.itemChanged.connect(self.group_exclusions_changed)
        clear = QPushButton("Clear exclusions")
        clear.clicked.connect(self.clear_group_exclusions)
        controls.addWidget(clear)
        content.setVisible(True)
        self.exclusions_box.toggled.connect(content.setVisible)
        layout.addWidget(self.exclusions_box)
        self.edit_controls.extend([
            self.exclusions_box, self.excluded_mice, self.excluded_cells, self.excluded_lfp, clear,
            self.auto_excl_ap_amp_check, self.auto_excl_ap_amp_spin,
            self.auto_excl_ap_thr_check, self.auto_excl_ap_thr_spin,
            self.auto_excl_res_check, self.auto_excl_res_min_spin,
            self.auto_excl_res_max_spin, self.auto_exclude_button,
        ])

    def first_characterization_criteria(self):
        return FirstCharacterizationCriteria(
            require_ap_amplitude=self.auto_excl_ap_amp_check.isChecked(),
            min_ap_amplitude_mV=self.auto_excl_ap_amp_spin.value(),
            require_ap_threshold=self.auto_excl_ap_thr_check.isChecked(),
            max_ap_threshold_mV=self.auto_excl_ap_thr_spin.value(),
            require_total_resistance=self.auto_excl_res_check.isChecked(),
            min_total_resistance_MOhm=self.auto_excl_res_min_spin.value(),
            max_total_resistance_MOhm=self.auto_excl_res_max_spin.value(),
        )

    def _save_first_characterization_criteria(self, *_):
        try:
            criteria = self.first_characterization_criteria()
            criteria.validate()
            self.settings.save_first_characterization(criteria)
        except ValueError:
            pass

    def apply_first_characterization_exclusions(self, checked=False):
        if self.worker is not None:
            return
        try:
            criteria = self.first_characterization_criteria()
            criteria.validate()
            self.settings.save_first_characterization(criteria)
        except ValueError as error:
            self.show_error(str(error))
            return
        rows = deepcopy(self.rows)
        for index, row in enumerate(rows):
            for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                row["include_" + signal] = self.table.item(index, col).checkState() == Qt.Checked
        if not any(row.get("raw_cell_id") is not None for row in rows):
            self.auto_exclusion_status.setText("No whole-cell recordings loaded to evaluate.")
            self.status.setText("No whole-cell recordings loaded to evaluate.")
            return

        def ready(entries):
            current_checked = {
                self.excluded_cells.item(i).data(Qt.UserRole)
                for i in range(self.excluded_cells.count())
                if self.excluded_cells.item(i).checkState() == Qt.Checked
            }
            manual_cells = current_checked - self._auto_excluded_cells
            new_auto_excluded = set()
            reasons_map = {}
            for entry in entries:
                passed, reasons = evaluate_first_characterization(entry, criteria)
                rec_label = entry["recording_id"] or "primary"
                amp = entry["ap_amplitude_mV"]
                thr = entry["ap_threshold_mV"]
                tot = entry["total_resistance_MOhm"]
                metrics_text = (
                    f"1st char ({rec_label}): "
                    f"AP amp={'NaN' if not np.isfinite(amp) else f'{amp:.3g} mV'}, "
                    f"AP thr={'NaN' if not np.isfinite(thr) else f'{thr:.3g} mV'}, "
                    f"Rtotal={'NaN' if not np.isfinite(tot) else f'{tot:.3g} MΩ'}"
                )
                identity = entry["identity"]
                if not passed:
                    new_auto_excluded.add(identity)
                    detail = f"{metrics_text} | Auto-excluded: {'; '.join(reasons)}"
                    reasons_map[identity] = detail
                    self.log.appendPlainText(f"Auto-excluded {' / '.join(identity)}: {'; '.join(reasons)} ({metrics_text})")
                else:
                    reasons_map[identity] = f"{metrics_text} | Passed 1st characterization criteria"
            self._auto_excluded_cells = set(new_auto_excluded)
            self._auto_exclusion_reasons = reasons_map
            combined = tuple(sorted(manual_cells | new_auto_excluded))
            self._group_exclusions = GroupExclusions(
                self._group_exclusions.excluded_mouse_ids,
                combined,
                self._group_exclusions.excluded_lfp,
            )
            self.refresh_group_exclusion_controls()
            summary = (f"1st characterization filter: {len(new_auto_excluded)}/{len(entries)} cells auto-excluded "
                       f"({len(entries) - len(new_auto_excluded)} passed).")
            self.auto_exclusion_status.setText(summary)
            self.group_exclusions_changed()
            self.status.setText(summary + " Run affected categories again to refresh group results.")

        self.status.setText("Evaluating saved 1st characterization properties…")
        self.task(lambda log, cancel: read_first_characterization_metrics(rows, log, cancel), ready)

    def refresh_group_exclusion_controls(self):
        exclusions = self._group_exclusions
        mice = sorted({str(row["mouse_id"]) for row in self.rows})
        cells = sorted({cell_identity(row) for row in self.rows if row["raw_cell_id"] is not None})
        lfp_entries = sorted({
            lfp_identity(row)
            for row in self.rows
            if not is_none_group_value(row.get("treatment")) and not is_none_group_value(row.get("lfp_region"))
        })
        cell_set = set(cells)
        self._auto_excluded_cells &= cell_set
        self._auto_exclusion_reasons = {k: v for k, v in self._auto_exclusion_reasons.items() if k in cell_set}
        self._group_exclusions = GroupExclusions(
            tuple(mouse for mouse in mice if mouse in exclusions.excluded_mouse_ids),
            tuple(cell for cell in cells if cell in exclusions.excluded_cells),
            tuple(entry for entry in lfp_entries if entry in exclusions.excluded_lfp),
        )
        for widget, identities, checked in (
            (self.excluded_mice, mice, self._group_exclusions.excluded_mouse_ids),
            (self.excluded_cells, cells, self._group_exclusions.excluded_cells),
            (self.excluded_lfp, lfp_entries, self._group_exclusions.excluded_lfp),
        ):
            with QSignalBlocker(widget):
                widget.clear()
                for identity in identities:
                    item = QListWidgetItem(" / ".join(identity) if isinstance(identity, tuple) else identity)
                    item.setData(Qt.UserRole, identity)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if identity in checked else Qt.Unchecked)
                    if isinstance(identity, tuple) and len(identity) == 3 and identity in self._auto_exclusion_reasons:
                        item.setToolTip(self._auto_exclusion_reasons[identity])
                    widget.addItem(item)
        self.update_group_exclusion_status()

    def update_group_exclusion_status(self):
        exclusions = self._group_exclusions
        previous = self._rendering
        self._rendering = True
        try:
            for index, row in enumerate(self.rows):
                vm_excl = bool(exclusions.reason(row, "vm"))
                lfp_excl = bool(exclusions.reason(row, "lfp"))
                text = ("All groups: mouse" if exclusions.reason(row, "rate") else
                        "Whole-cell & LFP groups: cell + LFP" if (vm_excl and lfp_excl) else
                        "Whole-cell groups: cell" if vm_excl else
                        "LFP groups: mouse / treatment" if lfp_excl else "Included")
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                tip = text + "; individual results remain available"
                if row["raw_cell_id"] is not None:
                    detail = self._auto_exclusion_reasons.get(cell_identity(row))
                    if detail:
                        tip += "\n" + detail
                item.setToolTip(tip)
                self.table.setItem(index, 15, item)
        finally:
            self._rendering = previous
        self.exclusion_summary.setText(
            f"Group exclusions: {len(exclusions.excluded_mouse_ids)} mice, "
            f"{len(exclusions.excluded_cells)} cells, {len(exclusions.excluded_lfp)} LFP. "
            "DS pools eligible DMS and DLS whole-cell data.")

    def group_exclusions_changed(self, *_):
        if self._rendering:
            return
        self._group_exclusions = GroupExclusions(
            tuple(self.excluded_mice.item(i).data(Qt.UserRole) for i in range(self.excluded_mice.count())
                  if self.excluded_mice.item(i).checkState() == Qt.Checked),
            tuple(self.excluded_cells.item(i).data(Qt.UserRole) for i in range(self.excluded_cells.count())
                  if self.excluded_cells.item(i).checkState() == Qt.Checked),
            tuple(self.excluded_lfp.item(i).data(Qt.UserRole) for i in range(self.excluded_lfp.count())
                  if self.excluded_lfp.item(i).checkState() == Qt.Checked),
        )
        self._auto_excluded_cells &= set(self._group_exclusions.excluded_cells)
        self.update_group_exclusion_status()
        self.pupil_comparison.set_excluded_mice(self._group_exclusions.excluded_mouse_ids)
        self.resistance_panel.invalidate()
        self.invalidate(preserve_movement_qc=True, categories={"infusion", "movement", "intrinsic", "fp"})
        self.status.setText("Group exclusions changed. Run the desired category again to refresh its results.")

    def clear_group_exclusions(self):
        self._group_exclusions = GroupExclusions()
        self._auto_excluded_cells = set()
        self._auto_exclusion_reasons = {}
        self.auto_exclusion_status.setText("1st characterization filter: cleared.")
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
                    ([self.table.item(i, col).checkState() == Qt.Checked for col in (0, 1, 2, 3)],
                     self.table.item(i, 16).checkState() == Qt.Checked if self.table.item(i, 16) is not None else False)
                    for i, row in enumerate(self.rows)}
        for row in rows:
            key = (row["path"], row["raw_cell_id"], row["session_id"])
            if key in previous and not row["version_conflict"]:
                flags, fp_flag = previous[key]
                row["include_vm"], row["include_lfp"], row["include_ramp"], row["include_movement"] = flags
                row["include_fp"] = fp_flag
        self._analysis_cache.clear()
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
            if not row.get("has_video", True):
                continue
            self.tracking_selector.addItem(
                f"{row['mouse_id']} / cell {row['raw_cell_id'] or 'LFP'} / {row['session_id']} / {Path(row['path']).name}",
                (row["path"], row["raw_cell_id"], row["session_id"]))
        self.paths = list(dict.fromkeys(row["path"] for row in rows))
        self._rendering = True
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                item = QTableWidgetItem()
                enabled = ((signal == "vm" and row.get("has_vm", row["raw_cell_id"] is not None))
                           or (signal == "lfp" and row.get("has_lfp", True))
                           or (signal == "ramp" and row["raw_cell_id"] is not None)
                           or (signal == "movement" and row.get("has_video", True)))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable if enabled else Qt.NoItemFlags)
                item.setCheckState(Qt.Checked if row.get("include_"+signal, False) else Qt.Unchecked)
                self.table.setItem(index, col, item)
            values = [row["mouse_id"], row["recording_date"], row["raw_cell_id"] or "—",
                row["cell_type"] or ("FP / LFP" if (row.get("has_fp_red") or row.get("has_fp_green")) else "LFP only"),
                f"{row['treatment']} / {row['dose_mg_kg']} mg/kg", f"{row['vm_region'] or '—'} / {row['lfp_region'] or '—'}",
                row["ramp_pre"], row["ramp_post"], trial_fields(row)["trial_label"], "Choose one revision" if row["version_conflict"] else "", row["path"]]
            for col, value in enumerate(values, 4):
                item = QTableWidgetItem(str(value))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(str(value))
                self.table.setItem(index, col, item)
            fp_item = QTableWidgetItem()
            has_fp = bool(row.get("has_fp_red") or row.get("has_fp_green"))
            fp_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable if has_fp else Qt.NoItemFlags)
            fp_item.setCheckState(Qt.Checked if row.get("include_fp", False) else Qt.Unchecked)
            self.table.setItem(index, 16, fp_item)
            fp_parts = []
            if row.get("has_fp_red"):
                fp_parts.append(f"R:{row.get('fp_red_virus','?')}/{row.get('fp_red_region','?')}")
            if row.get("has_fp_green"):
                fp_parts.append(f"G:{row.get('fp_green_virus','?')}/{row.get('fp_green_region','?')}")
            fp_lbl = "; ".join(fp_parts) if fp_parts else "—"
            fp_lbl_item = QTableWidgetItem(fp_lbl)
            fp_lbl_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            fp_lbl_item.setToolTip(fp_lbl)
            self.table.setItem(index, 17, fp_lbl_item)
        self._rendering = False
        self.refresh_group_exclusion_controls()
        self.refresh_ap_records()
        self.refresh_movement_records()
        self.status.setText(f"Loaded {len(rows)} recordings from {len(self.paths)} files. Review Vm/LFP/ramp/movement/FP selections.")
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
                video, _ = QFileDialog.getOpenFileName(self, "Locate original cam0 video", "", video_file_filter())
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
        if category == "fp":
            self._analyze_fp()
            return
        if category == "qc" or self.worker is not None:
            return
        try:
            parameters = self.parameters()
            try:
                movement_parameters = self.movement_parameters()
                movement_parameters.validate()
            except ValueError:
                if category == "movement":
                    raise
                movement_parameters = MovementParameters()
            movement_group_parameters = self.movement_group_parameters()
            if category == "movement":
                movement_group_parameters.validate()
                self.settings.save_movement(movement_parameters)
                self.settings.save_movement_group(movement_group_parameters)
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
                if row.get("raw_cell_id") is not None:
                    self.settings.save_ap(row, parameters_for_row(row))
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
            ramp_exclusions=ramp_exclusions, cache=self._analysis_cache), self.analysis_ready)

    def _analyze_fp(self):
        if self.worker is not None:
            return
        try:
            fp_params = self.fp_controller.parameters()
            fp_params.validate()
            self.settings.save_fp(fp_params)
            try:
                movement_parameters = self.movement_parameters()
                movement_parameters.validate()
            except ValueError:
                movement_parameters = MovementParameters()
            movement_group_parameters = self.movement_group_parameters()
            movement_group_parameters.validate()
            rows = deepcopy(self.rows)
            for index, row in enumerate(rows):
                for col, signal in enumerate(("vm", "lfp", "ramp", "movement")):
                    row["include_" + signal] = self.table.item(index, col).checkState() == Qt.Checked
                fp_item = self.table.item(index, 16)
                row["include_fp"] = fp_item.checkState() == Qt.Checked if fp_item is not None else False
            validate_selection(category_selection_rows(rows, "fp"))
            exclusions = self._group_exclusions
        except RevisionSelectionError as error:
            self.highlight_revision_conflicts(error.row_indices)
            self.show_error(str(error))
            return
        except ValueError as error:
            self.show_error(str(error))
            return
        self.invalidate(categories={"fp"}, preserve_movement_qc=True)
        self.status.setText("Running Fiber photometry analysis from saved data...")
        self.task(
            lambda log, cancel: analyze_fp_datasets(
                rows, fp_params, group_exclusions=exclusions,
                movement_parameters=movement_parameters,
                movement_group_parameters=movement_group_parameters,
                log=log, cancel=cancel, cache=self._analysis_cache,
            ),
            self._fp_analysis_ready,
        )

    def _fp_analysis_ready(self, result):
        self.results["fp"] = result
        self.tabs.setCurrentWidget(self.category_widgets["fp"])
        self.result = result
        self.fp_controller.populate(result)
        self.status.setText(
            f"Analyzed {len(result['records'])} FP channel recording(s); "
            f"{len(result['groups'])} FP group(s); {len(result['dual_channels'])} dual-channel session(s)."
        )
        self.category_changed()

    def analysis_ready(self, result):
        category = result.get("analysis_category", "all")
        if category == "fp":
            self._fp_analysis_ready(result)
            return
        if category == "all":
            for name in ("movement", "intrinsic", "infusion"):
                self.analysis_ready(dict(deepcopy(result), analysis_category=name))
            return
        self.results[category] = result
        self.tabs.setCurrentWidget(self.category_widgets[category])
        self.result = result
        if category == "movement":
            self._movement_group_dirty = False
            if "movement_parameters" in result:
                loaded_mp = MovementParameters(**result["movement_parameters"])
                loaded_mp.validate()
                self._movement_restoring = True
                try:
                    for key, value in asdict(loaded_mp).items():
                        self.movement_spins[key].setValue(value)
                    if hasattr(self, "movement_baseline_start"):
                        self.movement_epoch_pre.setValue(loaded_mp.epoch_pre_s)
                        self.movement_epoch_post.setValue(loaded_mp.epoch_post_s)
                        self.movement_baseline_start.setValue(loaded_mp.epoch_baseline_start_s)
                        self.movement_baseline_end.setValue(loaded_mp.epoch_baseline_end_s)
                finally:
                    self._movement_restoring = False
                self.settings.save_movement(loaded_mp)
            if "movement_group_parameters" in result:
                self._movement_group_parameters = MovementGroupParameters.from_value(result["movement_group_parameters"])
                self._restore_movement_group_controls(self._movement_group_parameters)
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
            all_choices = figure_choices(result)
            with QSignalBlocker(self.moving_compare_first):
                self.moving_compare_first.clear()
                for choice in _with_shortest_length_choices(all_choices, {"moving", "individual_moving"}):
                    self.moving_compare_first.addItem(choice["title"], choice)
                for choice in all_choices:
                    if choice["kind"] == "mean":
                        self.moving_compare_first.addItem(choice["title"], choice)
            with QSignalBlocker(self.interval_compare_first):
                self.interval_compare_first.clear()
                for choice in _with_shortest_length_choices(all_choices, {"bins", "individual_bins"}):
                    self.interval_compare_first.addItem(choice["title"], choice)
            with QSignalBlocker(self.power_compare_first):
                self.power_compare_first.clear()
                for choice in all_choices:
                    if choice["kind"] in {"power", "psd", "power_series", "heatmap"}:
                        self.power_compare_first.addItem(choice["title"], choice)
            with QSignalBlocker(self.variability_compare_first):
                self.variability_compare_first.clear()
                for choice in all_choices:
                    if choice["kind"] == "sd":
                        self.variability_compare_first.addItem(choice["title"], choice)
            with QSignalBlocker(self.recording_intervals_compare_first):
                self.recording_intervals_compare_first.clear()
                for choice in all_choices:
                    if (choice["kind"] == "recording_intervals" and choice.get("index") is not None
                            and choice.get("subgroup") is not None):
                        self.recording_intervals_compare_first.addItem(choice["title"], choice)
            self.populate_moving_second()
            self.populate_interval_second()
            self.populate_compare_second("power_compare")
            self.populate_compare_second("variability_compare")
            self.populate_compare_second("recording_intervals_compare")
            self.populate_recording_interval_table()
        if category == "movement":
            with QSignalBlocker(self.movement_rates_compare_first):
                self.movement_rates_compare_first.clear()
                for choice in figure_choices(result):
                    if choice["kind"] == "movement_bins":
                        self.movement_rates_compare_first.addItem(choice["title"], choice)
            self.populate_compare_second("movement_rates_compare")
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
        with QSignalBlocker(second):
            second.clear()
            if first is not None and result is not None:
                all_choices = figure_choices(result)
                if first["kind"] == "mean":
                    for choice in all_choices:
                        if choice != first and choice["kind"] == "mean" and not _overlaps_pooled_ds(result, first, choice):
                            second.addItem(choice["title"], choice)
                else:
                    first_mode = first.get("length_mode", "full")
                    for choice in _with_shortest_length_choices(all_choices, {"moving", "individual_moving"}):
                        if (choice != first
                                and (choice["signal"], choice["metric"]) == (first["signal"], first["metric"])
                                and choice.get("length_mode", "full") == first_mode):
                            second.addItem(choice["title"], choice)
                if previous is not None:
                    for index in range(second.count()):
                        if second.itemData(index) == previous:
                            second.setCurrentIndex(index)
                            break
        self.preview_moving_compare()

    def preview_moving_compare(self, *_):
        result = self.results.get("infusion")
        first = self.moving_compare_first.currentData()
        second = self.moving_compare_second.currentData()
        self.clear_preview("vm_compare")
        if result is None or first is None or second is None:
            return
        kind = "paired_metric_compare" if first["kind"] == "mean" else "moving_compare"
        choice = dict(kind=kind, first=first, second=second)
        if kind == "moving_compare":
            choice["length_mode"] = first.get("length_mode", "full")
        try:
            self.show_figure("vm_compare", make_figure(result, choice))
        except ValueError as error:
            self.status.setText(str(error))

    def populate_interval_second(self, *_):
        result = self.results.get("infusion")
        first = self.interval_compare_first.currentData()
        second = self.interval_compare_second
        previous = second.currentData()
        second.blockSignals(True)
        second.clear()
        if first is not None and result is not None:
            first_mode = first.get("length_mode", "full")
            for choice in _with_shortest_length_choices(figure_choices(result), {"bins", "individual_bins"}):
                if (choice != first
                        and (choice["signal"], choice["metric"]) == (first["signal"], first["metric"])
                        and choice.get("length_mode", "full") == first_mode):
                    second.addItem(choice["title"], choice)
            if previous is not None:
                for index in range(second.count()):
                    if second.itemData(index) == previous:
                        second.setCurrentIndex(index)
                        break
        second.blockSignals(False)
        self.preview_interval_compare()

    def preview_interval_compare(self, *_):
        result = self.results.get("infusion")
        first = self.interval_compare_first.currentData()
        second = self.interval_compare_second.currentData()
        self.clear_preview("intervals_compare")
        if result is None or first is None or second is None:
            return
        choice = dict(kind="bins_compare", first=first, second=second, length_mode=first.get("length_mode", "full"))
        try:
            self.show_figure("intervals_compare", make_figure(result, choice))
        except ValueError as error:
            self.status.setText(str(error))

    def _compare_candidate_ok(self, compare_key, result, first, choice):
        if first is None or choice == first:
            return False
        if _overlaps_pooled_ds(result, first, choice):
            return False
        if compare_key == "power_compare":
            return choice["kind"] == first["kind"] and choice.get("signal") == first.get("signal")
        if compare_key == "variability_compare":
            return choice["kind"] == "sd" and choice.get("signal") == first.get("signal")
        if compare_key == "recording_intervals_compare":
            return (choice["kind"] == "recording_intervals"
                    and choice.get("index") is not None
                    and choice.get("subgroup") is not None)
        if compare_key == "movement_rates_compare":
            return choice["kind"] == "movement_bins" and choice.get("movement_type") == first.get("movement_type")
        if compare_key == "movement_results_compare":
            return (choice_level(choice) == "group" and choice["kind"] == first["kind"]
                    and choice.get("movement_type") == first.get("movement_type")
                    and choice.get("signal") == first.get("signal"))
        return False

    def populate_compare_second(self, compare_key):
        first_combo, second_combo = self.compare_selectors[compare_key]
        tab = compare_key.replace("_compare", "")
        result = self.results.get(self.page_categories.get(tab))
        first = first_combo.currentData()
        previous = second_combo.currentData()
        with QSignalBlocker(second_combo):
            second_combo.clear()
            if result is not None and first is not None:
                choices = (self._movement_figure_choices if compare_key == "movement_results_compare"
                           else figure_choices(result))
                for choice in choices:
                    if self._compare_candidate_ok(compare_key, result, first, choice):
                        second_combo.addItem(choice["title"], choice)
                if previous is not None:
                    for index in range(second_combo.count()):
                        if second_combo.itemData(index) == previous:
                            second_combo.setCurrentIndex(index)
                            break
        self.preview_compare(compare_key)

    def preview_compare(self, compare_key):
        first_combo, second_combo = self.compare_selectors[compare_key]
        tab = compare_key.replace("_compare", "")
        result = self.results.get(self.page_categories.get(tab))
        first, second = first_combo.currentData(), second_combo.currentData()
        self.clear_preview(compare_key)
        if result is None or first is None or second is None:
            return
        kind_map = {
            "power": "paired_metric_compare",
            "sd": "paired_metric_compare",
            "psd": "psd_compare",
            "power_series": "power_series_compare",
            "heatmap": "heatmap_compare",
            "recording_intervals": "recording_intervals_compare",
            "movement_bins": "movement_bins_compare",
            "movement_rate": "movement_rate_compare",
            "movement_trace": "movement_trace_compare",
            "movement_heatmap": "movement_heatmap_compare",
        }
        compare_kind = kind_map.get(first["kind"])
        if not compare_kind:
            return
        choice = dict(kind=compare_kind, first=first, second=second, signal=first.get("signal", ""))
        try:
            self.show_figure(compare_key, make_figure(result, choice))
        except ValueError as error:
            self.status.setText(str(error))

    def populate_recording_interval_table(self, *_):
        if not hasattr(self, "recording_interval_table"):
            return
        self.recording_interval_table.setRowCount(0)
        result = self.results.get("infusion")
        if result is None:
            return
        choice = self.selectors["recording_intervals"].currentData()
        group_index = choice.get("index") if choice is not None else None
        subgroup = choice.get("subgroup") if choice is not None else None
        for row in recording_interval_rows(result, group_index, subgroup=subgroup):
            index = self.recording_interval_table.rowCount()
            self.recording_interval_table.insertRow(index)
            status_text = "Included" if row["group_included"] else f"Excluded ({row['group_exclusion_reason']})"
            order_text = (
                f"#{row['infusion_order']}"
                if row.get("infusion_order") and row["role"] == "infusion"
                else "Follow-up"
            )
            prev_cell_text = f"cell {row['previous_cell_id']}" if row.get("previous_cell_id") else "— (1st cell)"
            prev_onset = (
                row["previous_infusion_onset_iso"].split("T")[-1]
                if "T" in str(row.get("previous_infusion_onset_iso", ""))
                else (str(row.get("previous_infusion_onset_iso", "")) or "—")
            )
            curr_onset = (
                row["infusion_onset_iso"].split("T")[-1]
                if "T" in str(row.get("infusion_onset_iso", ""))
                else (str(row.get("infusion_onset_iso", "")) or "—")
            )
            onset_min = (
                f"{row['interval_onset_to_onset_min']:.2f}"
                if np.isfinite(row.get("interval_onset_to_onset_min", np.nan))
                else "—"
            )
            onset_s = (
                f"{row['interval_onset_to_onset_s']:.1f}"
                if np.isfinite(row.get("interval_onset_to_onset_s", np.nan))
                else "—"
            )
            prev_end_min = (
                f"{row['interval_prev_offset_to_onset_min']:.2f}"
                if np.isfinite(row.get("interval_prev_offset_to_onset_min", np.nan))
                else "—"
            )
            infusion_group = str(row.get("infusion_subgroup_label") or "—")
            prev_condition = (
                f"{row['previous_treatment']} {row['previous_dose_mg_kg']} mg/kg"
                if row.get("previous_treatment") else "—"
            )
            values = [
                str(row["mouse_id"]),
                str(row["recording_date"]),
                order_text,
                f"cell {row['raw_cell_id']} ({row['vm_region']} {row['cell_type']})",
                prev_cell_text,
                f"{row['treatment']} {row['dose_mg_kg']} mg/kg",
                prev_onset,
                curr_onset,
                onset_min,
                onset_s,
                prev_end_min,
                status_text,
                infusion_group,
                prev_condition,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(value)
                self.recording_interval_table.setItem(index, col, item)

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
            saver = save_fp_group_results if self.active_category() == "fp" else save_group_results
            self.task(lambda log, cancel: saver(result, folder, figures, cancel, log, save_ai=ai),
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

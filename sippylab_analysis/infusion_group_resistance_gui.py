"""Recording assignments, reanalysis and explicitly selected resistance contrasts."""
from copy import deepcopy
from dataclasses import asdict
import json

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QDoubleSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, QComboBox, QFileDialog)

from .infusion_resistance import ResistanceParameters, METRICS
from .infusion_membrane import MembraneParameters, METRICS as MEMBRANE_METRICS
from .infusion_group_resistance import (discover_resistance_rows, analyze_resistance_rows, validate_rows,
    group_label, compare_resistance_groups, resistance_figure, sweep_figure, validate_result_sources,
    save_resistance_intermediates, recording_identity, GROUP_METRICS, METRIC_LABELS)


class ResistancePanel(QWidget):
    def __init__(self, host):
        super().__init__(host)
        self.host, self.catalog, self.rows, self.result = host, [], [], None
        self.generation, self._loading, self._timing_edited = 0, False, False
        root = QVBoxLayout(self)
        note = QLabel("Select characterization recordings and assign their condition and period. "
            "Times below are measured from current injection onset. Missing results are calculated from saved traces; "
            "Reanalyze recalculates selected cells. Group statistics use one value per cell and only the comparisons you add. "
            "The original intermediate files remain unchanged.")
        note.setWordWrap(True)
        root.addWidget(note)
        load = QPushButton("Load characterization recordings")
        load.clicked.connect(self.load)
        root.addWidget(load)
        self.timing = {}
        self.membrane_timing = {}
        form = QFormLayout()
        try:
            saved = json.loads(host.settings.store.value("resistance_parameters_v1", "{}"))
            defaults = asdict(ResistanceParameters(**saved).validate())
        except (TypeError, ValueError):
            defaults = asdict(ResistanceParameters())
        for key, label in (("baseline_s", "Pre-injection baseline (ms)"), ("series_delay_s", "Series sample after onset (ms)"),
                           ("total_start_s", "Total window start after onset (ms)"), ("total_end_s", "Total window end after onset (ms)")):
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(.001, 100000.)
            spin.setValue(defaults[key]*1000)
            spin.valueChanged.connect(self._timing_spin_changed)
            self.timing[key] = spin
            form.addRow(label, spin)
        try:
            saved_mem = json.loads(host.settings.store.value("membrane_parameters_v1", "{}"))
            mem_defaults = asdict(MembraneParameters(**saved_mem).validate())
        except (TypeError, ValueError):
            mem_defaults = asdict(MembraneParameters())
        for key, label in (("fit_delay_s", "Membrane τ fit delay from onset (ms)"),
                           ("fit_max_s", "Membrane τ fit max window from onset (ms)")):
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(.001, 100000.)
            spin.setValue(mem_defaults[key]*1000)
            spin.valueChanged.connect(self._timing_spin_changed)
            self.membrane_timing[key] = spin
            form.addRow(label, spin)
        r2_spin = QDoubleSpinBox()
        r2_spin.setDecimals(3)
        r2_spin.setRange(0., .999)
        r2_spin.setSingleStep(.05)
        r2_spin.setValue(float(mem_defaults.get("min_r_squared", .9)))
        r2_spin.valueChanged.connect(self._timing_spin_changed)
        self.membrane_timing["min_r_squared"] = r2_spin
        form.addRow("Membrane τ minimum R²", r2_spin)
        root.addLayout(form)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Include", "Mouse / cell / recording / revision", "Date", "Treatment", "Dose (mg/kg)", "Period", "Cell type", "Region"])
        self.table.setMinimumHeight(220)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.setColumnWidth(1, 300)
        self.table.setColumnWidth(2, 115)
        self.table.itemChanged.connect(self.invalidate)
        root.addWidget(self.table)
        actions = QHBoxLayout()
        for label, function in (("Analyze / reuse saved resistance", self.run), ("Reanalyze from saved traces", lambda: self.run(force=True))):
            button = QPushButton(label)
            button.clicked.connect(function)
            actions.addWidget(button)
        root.addLayout(actions)
        self.group, self.record, self.sweep = QComboBox(), QComboBox(), QComboBox()
        self.record.currentIndexChanged.connect(self.record_changed)
        for label, combo, kind in (("Group", self.group, "group"), ("Individual recording", self.record, "individual"), ("Individual sweep", self.sweep, "sweep")):
            line = QHBoxLayout()
            line.addWidget(QLabel(label))
            line.addWidget(combo, 1)
            button = QPushButton("Preview / Save figure…")
            button.clicked.connect(lambda checked=False, k=kind: self.preview(k))
            line.addWidget(button)
            root.addLayout(line)
            combo.currentIndexChanged.connect(lambda *args, k=kind: host.clear_preview("resistance_"+k))
        self.first, self.second, self.metric, self.test = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for metric in GROUP_METRICS:
            self.metric.addItem(METRIC_LABELS.get(metric, metric), metric)
        self.test.addItem("Independent groups", False)
        self.test.addItem("Paired cells / periods", True)
        compare = QFormLayout()
        for label, combo in (("First group", self.first), ("Second group", self.second), ("Measurement", self.metric), ("Comparison", self.test)):
            compare.addRow(label, combo)
        root.addLayout(compare)
        button = QPushButton("Add selected comparison and preview statistics")
        button.clicked.connect(self.compare)
        root.addWidget(button)
        self.comparisons = QComboBox()
        line = QHBoxLayout()
        line.addWidget(self.comparisons, 1)
        preview = QPushButton("Preview selected comparison")
        preview.clicked.connect(lambda: self.preview("comparison"))
        line.addWidget(preview)
        clear = QPushButton("Clear comparisons")
        clear.clicked.connect(self.clear_comparisons)
        line.addWidget(clear)
        root.addLayout(line)
        for label, function in (("Export resistance results…", self.export), ("Save enriched intermediate revisions…", self.save_intermediates)):
            button = QPushButton(label)
            button.clicked.connect(function)
            root.addWidget(button)
        self.status = QLabel("Load intermediate datasets, then load characterization recordings.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        host.edit_controls.append(self)

    def parameters(self):
        return ResistanceParameters(**{k: spin.value()/1000 for k, spin in self.timing.items()}).validate()

    def membrane_parameters(self):
        return MembraneParameters(
            fit_delay_s=self.membrane_timing["fit_delay_s"].value()/1000.,
            fit_max_s=self.membrane_timing["fit_max_s"].value()/1000.,
            min_r_squared=self.membrane_timing["min_r_squared"].value(),
        ).validate()

    def set_catalog(self, catalog):
        self.catalog = deepcopy(catalog)
        self.rows = []
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
        self.invalidate()

    def _timing_spin_changed(self, *_):
        if not self._loading:
            self._timing_edited = True
        self.invalidate()

    def invalidate(self, *_):
        if self._loading:
            return
        self.generation += 1
        self.result = None
        for key in ("group", "individual", "sweep", "comparison"):
            self.host.clear_preview("resistance_"+key)
        for combo in (self.group, self.record, self.sweep, self.first, self.second, self.comparisons):
            with QSignalBlocker(combo):
                combo.clear()
        if hasattr(self, "status"):
            self.status.setText("Selection or timing changed. Run resistance analysis to refresh results.")
        if hasattr(self.host, "save_button"):
            self.host.category_changed()

    def load(self):
        if self.host.worker is not None:
            return
        catalog, generation = deepcopy(self.catalog), self.generation
        self.host.task(lambda log, cancel: discover_resistance_rows(catalog, log, cancel),
            lambda rows: self.populate(rows) if generation == self.generation else None)

    def populate(self, rows):
        # Preserve explicit assignments if the same recording/revision is reloaded.
        previous = {recording_identity(row): row for row in self.selected_rows()}
        self.invalidate()
        self.rows = rows
        self._loading = True
        if not self._timing_edited and rows:
            if not self.host.settings.store.contains("resistance_parameters_v1"):
                for r in rows:
                    saved_res = r.get("saved_resistance_parameters")
                    if isinstance(saved_res, dict) and saved_res:
                        try:
                            rp = ResistanceParameters(**saved_res).validate()
                            for k in self.timing:
                                with QSignalBlocker(self.timing[k]):
                                    self.timing[k].setValue(getattr(rp, k) * 1000.)
                            break
                        except (TypeError, ValueError):
                            pass
            if not self.host.settings.store.contains("membrane_parameters_v1"):
                for r in rows:
                    saved_mem = r.get("saved_membrane_parameters")
                    if isinstance(saved_mem, dict) and saved_mem:
                        try:
                            mp = MembraneParameters(**saved_mem).validate()
                            for k, spin in self.membrane_timing.items():
                                with QSignalBlocker(spin):
                                    spin.setValue(getattr(mp, k) * 1000. if k.endswith("_s") else getattr(mp, k))
                            break
                        except (TypeError, ValueError):
                            pass
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            old = previous.get(recording_identity(row), {})
            for field in ("included", "recording_date", "treatment", "dose_mg_kg", "period"):
                if field in old:
                    row[field] = old[field]
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            check.setCheckState(Qt.Checked if row["included"] else Qt.Unchecked)
            self.table.setItem(i, 0, check)
            values = [f"{row['mouse_id']} / {row['raw_cell_id']} / {row['recording_id']}",
                row["recording_date"], row["treatment"], row["dose_mg_kg"], row["period"], row["cell_type"], row["vm_region"]]
            for column, value in enumerate(values, 1):
                item = QTableWidgetItem(str(value))
                if column in {1, 6, 7}:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setToolTip(row["path"] if column == 1 else "Period labels can be PRE, POST, Following 1, or your own label." if column == 5 else str(value))
                self.table.setItem(i, column, item)
        self._loading = False
        self.status.setText(f"{len(rows)} characterization recordings. Review conditions and assign periods before paired comparisons.")

    def selected_rows(self):
        rows = deepcopy(self.rows)
        for i, row in enumerate(rows):
            row["included"] = self.table.item(i, 0).checkState() == Qt.Checked
            for col, key in ((2, "recording_date"), (3, "treatment"), (4, "dose_mg_kg"), (5, "period")):
                row[key] = self.table.item(i, col).text().strip()
        return rows

    def run(self, checked=False, force=False):
        if self.host.worker is not None:
            return
        try:
            parameters, membrane_params, rows = self.parameters(), self.membrane_parameters(), self.selected_rows()
            validate_rows(rows)
            exclusions = self.host._group_exclusions
            self.invalidate()
            generation = self.generation
            self.host.settings.store.setValue("resistance_parameters_v1", json.dumps(asdict(parameters)))
            self.host.settings.store.setValue("membrane_parameters_v1", json.dumps(asdict(membrane_params)))
            self.host.task(lambda log, cancel: analyze_resistance_rows(rows, parameters, force, exclusions, log,
                lambda: cancel() or generation != self.generation, membrane_parameters=membrane_params),
                lambda result: self.ready(result) if generation == self.generation else None)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def ready(self, result):
        self.result = result
        for i, group in enumerate(result["groups"]):
            for combo in (self.group, self.first, self.second):
                combo.addItem(f"{group_label(group)} | N={group['n']}", i)
        if self.second.count() > 1:
            self.second.setCurrentIndex(1)
        for i, record in enumerate(result["records"]):
            row = record["metadata"]
            self.record.addItem(f"{row['mouse_id']} / {row['raw_cell_id']} / {row['recording_id']} / {row['period']}", i)
        self.record_changed()
        unavailable = sum(bool(r["summary"]["reason"]) for r in result["records"])
        self.status.setText(f"Analyzed {len(result['records'])} recordings; {len(result['groups'])} groups; {unavailable} unavailable. "
                           "Select and add only the comparisons you want to export.")
        self.host.category_changed()

    def record_changed(self, *_):
        with QSignalBlocker(self.sweep):
            self.sweep.clear()
            index = self.record.currentData()
            if self.result is not None and index is not None:
                for key, value in self.result["records"][index]["sweeps"].items():
                    self.sweep.addItem(key + ("" if value["accepted"] else " | "+value["exclusion_reason"]), key)
        self.host.clear_preview("resistance_sweep")

    def validate_result(self):
        if self.result is None:
            raise ValueError("Run resistance analysis first")
        validate_result_sources(self.result)
        if self.result["group_exclusions"] != asdict(self.host._group_exclusions):
            raise ValueError("Group exclusions changed; run resistance analysis again")

    def compare(self):
        try:
            self.validate_result()
            a, b = self.first.currentData(), self.second.currentData()
            if a is None or b is None:
                raise ValueError("Choose two groups")
            comparison = compare_resistance_groups(self.result["groups"][a], self.result["groups"][b], self.metric.currentData(), self.test.currentData())
            self.result["comparisons"].append(comparison)
            self.comparisons.addItem(f"{self.metric.currentText()} | {group_label(comparison['first'])} → {group_label(comparison['second'])}", len(self.result["comparisons"])-1)
            self.comparisons.setCurrentIndex(self.comparisons.count()-1)
            self.preview("comparison")
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def clear_comparisons(self):
        if self.result is not None:
            self.result["comparisons"] = []
        self.comparisons.clear()
        self.host.clear_preview("resistance_comparison")

    def display_figure(self, figure, kind):
        figure._preview_validator = self.validate_result
        key = "resistance_"+kind
        self.host._preview_requested.add(key)
        self.host.show_figure(key, figure)

    def preview(self, kind):
        try:
            self.validate_result()
            if kind == "sweep":
                index, key = self.record.currentData(), self.sweep.currentData()
                if index is None or key is None or self.host.worker is not None:
                    return
                row = self.result["records"][index]["metadata"]
                cached = next(c for c in self.result["cell_analyses"] if (c["metadata"]["path"], c["metadata"]["raw_cell_id"]) == (row["path"], row["raw_cell_id"]))
                mem_analysis = cached.get("membrane_analysis")
                self.host.task(lambda log, cancel: sweep_figure(row, key, cached["analysis"], cancel, membrane_analysis=mem_analysis), lambda fig: self.display_figure(fig, kind))
                return
            selector = {"group": self.group, "individual": self.record, "comparison": self.comparisons}[kind]
            index = selector.currentData()
            if index is not None:
                self.display_figure(resistance_figure(self.result, kind, index), kind)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def export(self):
        if self.host.worker is not None:
            return
        try:
            self.validate_result()
            folder = QFileDialog.getExistingDirectory(self, "Choose resistance group output root")
            if folder:
                from .infusion_group_resistance import save_resistance_results
                result, figures = deepcopy(self.result), self.host.save_figures.isChecked()
                layouts, ai = self.host.settings.load_figure_layouts(), self.host.save_ai.isChecked() and figures
                self.host.task(lambda log, cancel: save_resistance_results(result, folder, figures, cancel, log,
                    save_ai=ai, figure_layouts=layouts), lambda path: self.status.setText(f"Saved resistance results: {path}"))
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def save_intermediates(self):
        if self.host.worker is not None:
            return
        try:
            self.validate_result()
            folder = QFileDialog.getExistingDirectory(self, "Choose output root for NEW intermediate revisions")
            if folder:
                result = deepcopy(self.result)
                self.host.task(lambda log, cancel: save_resistance_intermediates(result, folder, cancel, log),
                    lambda paths: self.status.setText("Saved new intermediate revisions:\n"+"\n".join(paths)))
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

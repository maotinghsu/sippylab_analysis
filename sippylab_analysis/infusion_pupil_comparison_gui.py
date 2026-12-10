"""Independent mouse-pair selection and preview/export controls for pupil analysis."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QComboBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, QPushButton,
    QFileDialog, QCheckBox)

from .infusion_group_ap import recording_key
from .infusion_group_plots import DEFAULT_TIME_RANGES
from .infusion_pupil_comparison import (PupilComparisonParameters, eligible_recording, treatment,
    validate_pairs, analyze_pupil_pairs, comparison_figure, validate_result_sources, save_pupil_comparison)


class PupilComparisonPanel(QWidget):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.rows, self.result, self.generation = [], None, 0
        self.excluded_mice = ()
        self._loading = False
        root = QVBoxLayout(self)
        note = QLabel('Choose one cocaine and one saline recording from the same mouse. '
            'Both align to their first measured infusion onset. Subtract saved pupil z-scores '
            'after applied blink cleanup, then average differences equally across mice. '
            'Recordings without their own infusion onset are unavailable. No movement QC approval is required.')
        note.setWordWrap(True)
        root.addWidget(note)
        form = QFormLayout()
        self.cocaine_dose, self.saline_dose = QComboBox(), QComboBox()
        form.addRow('Cocaine dose (mg/kg)', self.cocaine_dose)
        form.addRow('Saline dose (mg/kg)', self.saline_dose)
        saved_pupil = host.settings.load_pupil_comparison()
        self.interval, self.coverage = QDoubleSpinBox(), QDoubleSpinBox()
        self.interval.setRange(.001, 3600)
        self.interval.setDecimals(3)
        self.interval.setValue(float(saved_pupil["interval_s"]))
        self.interval.setSuffix(' s')
        self.coverage.setRange(1., 100.)
        self.coverage.setValue(float(saved_pupil["min_coverage"]) * 100.)
        self.coverage.setSuffix(' %')
        form.addRow('Bin width', self.interval)
        form.addRow('Minimum valid coverage per recording', self.coverage)
        pupil_tr = DEFAULT_TIME_RANGES["pupil"]
        time_row = QHBoxLayout()
        self.time_full = QCheckBox('Full range')
        self.time_full.setChecked(pupil_tr["full"])
        self.time_start, self.time_end = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, val in ((self.time_start, pupil_tr["start_s"]), (self.time_end, pupil_tr["end_s"])):
            spin.setRange(-86400., 86400.)
            spin.setDecimals(3)
            spin.setSuffix(' s')
            spin.setValue(val)
        time_row.addWidget(self.time_full)
        time_row.addWidget(QLabel('Start'))
        time_row.addWidget(self.time_start)
        time_row.addWidget(QLabel('End'))
        time_row.addWidget(self.time_end)
        form.addRow('Time period (preview)', time_row)
        root.addLayout(form)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Include', 'Mouse', 'Cocaine recording', 'Saline recording', 'Status'])
        self.table.setMinimumHeight(180)
        for col in (0, 1, 4):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        for col in (2, 3):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.Stretch)
        root.addWidget(self.table)
        run = QPushButton('Run cocaine − saline pupil comparison')
        run.clicked.connect(self.run)
        root.addWidget(run)
        previews = QHBoxLayout()
        group = QPushButton('Group preview / Save figure...')
        group.clicked.connect(lambda: self.preview())
        self.mouse = QComboBox()
        individual = QPushButton('Mouse preview / Save figure...')
        individual.clicked.connect(lambda: self.preview(self.mouse.currentData()))
        previews.addWidget(group)
        previews.addWidget(self.mouse)
        previews.addWidget(individual)
        root.addLayout(previews)
        export = QPushButton('Export pupil comparison (CSV, JSON, optional figures)...')
        export.clicked.connect(self.export)
        root.addWidget(export)
        self.status = QLabel('Load cocaine and saline recordings, then choose each mouse’s pair.')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.cocaine_dose.currentIndexChanged.connect(self.populate_pairs)
        self.saline_dose.currentIndexChanged.connect(self.populate_pairs)
        self.interval.valueChanged.connect(self.invalidate)
        self.coverage.valueChanged.connect(self.invalidate)
        self.table.itemChanged.connect(self.pair_changed)
        self.mouse.currentIndexChanged.connect(lambda: host.clear_preview('pupil_pair_individual'))
        self.time_full.toggled.connect(self._on_time_range_changed)
        self.time_start.valueChanged.connect(self._on_time_range_changed)
        self.time_end.valueChanged.connect(self._on_time_range_changed)
        host.edit_controls.extend([self, self.time_full, self.time_start, self.time_end])
        self._update_time_controls_state()

    def _update_time_controls_state(self):
        enabled = self.host.worker is None and not self.time_full.isChecked()
        self.time_start.setEnabled(enabled)
        self.time_end.setEnabled(enabled)

    def _active_time_range(self):
        if self.time_full.isChecked():
            return None
        s, e = self.time_start.value(), self.time_end.value()
        return (s, e) if e > s else None

    def restore_display(self, display):
        tr = display.get("time_ranges", {}).get("pupil", DEFAULT_TIME_RANGES["pupil"])
        self._loading = True
        try:
            self.time_full.setChecked(bool(tr.get("full", True)))
            self.time_start.setValue(float(tr.get("start_s", DEFAULT_TIME_RANGES["pupil"]["start_s"])))
            self.time_end.setValue(float(tr.get("end_s", DEFAULT_TIME_RANGES["pupil"]["end_s"])))
        finally:
            self._loading = False
        self._update_time_controls_state()

    def _on_time_range_changed(self, *_):
        self._update_time_controls_state()
        if self._loading:
            return
        if not self.time_full.isChecked() and self.time_end.value() <= self.time_start.value():
            self.status.setText('Pupil time period end must be after start')
            return
        self.host.display_settings.setdefault("time_ranges", {})["pupil"] = dict(
            full=self.time_full.isChecked(),
            start_s=self.time_start.value(),
            end_s=self.time_end.value(),
        )
        self.host.remember_settings()
        if self.result is not None:
            if 'pupil_pair_group' in getattr(self.host, '_preview_requested', set()):
                self.preview(None)
            if 'pupil_pair_individual' in getattr(self.host, '_preview_requested', set()) and self.mouse.currentData() is not None:
                self.preview(self.mouse.currentData())

    def set_catalog(self, rows):
        self.rows = deepcopy(rows)
        self._loading = True
        saved_pupil = self.host.settings.load_pupil_comparison()
        for side in ('cocaine', 'saline'):
            selector = getattr(self, side+'_dose')
            with QSignalBlocker(selector):
                selector.clear()
                selector.addItem('Choose dose...', None)
                doses = sorted({float(row['dose_mg_kg']) for row in rows
                                if treatment(row) == side and eligible_recording(row)})
                for dose in doses:
                    selector.addItem(f'{dose:g}', dose)
                saved_dose = saved_pupil.get(side + '_dose_mg_kg')
                if saved_dose is not None and any(abs(dose - float(saved_dose)) <= 1e-12 for dose in doses):
                    idx = next(i for i, dose in enumerate(doses, 1) if abs(dose - float(saved_dose)) <= 1e-12)
                    selector.setCurrentIndex(idx)
                elif len(doses) == 1:
                    selector.setCurrentIndex(1)
        self._loading = False
        self.populate_pairs()

    def populate_pairs(self, *_):
        if self._loading:
            return
        self._loading = True
        self.table.setRowCount(0)
        doses = {side: getattr(self, side+'_dose').currentData() for side in ('cocaine', 'saline')}
        eligible = [row for row in self.rows if eligible_recording(row)
                    and doses[treatment(row)] == float(row['dose_mg_kg'])]
        for mouse in sorted({row['mouse_id'] for row in eligible}):
            index = self.table.rowCount()
            self.table.insertRow(index)
            choices = {side: [r for r in eligible if r['mouse_id'] == mouse and treatment(r) == side]
                       for side in ('cocaine', 'saline')}
            include = QTableWidgetItem()
            include.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            include.setCheckState(Qt.Checked if all(choices.values()) else Qt.Unchecked)
            self.table.setItem(index, 0, include)
            label = QTableWidgetItem(mouse)
            label.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(index, 1, label)
            for col, side in ((2, 'cocaine'), (3, 'saline')):
                selector = QComboBox()
                selector.setMinimumWidth(170)
                selector.addItem('Choose recording...' if choices[side] else 'No eligible recording', None)
                for row in choices[side]:
                    title = (f"{row['recording_date']} | cell {row['raw_cell_id'] or 'LFP'} | {row['session_id']} | {row['dose_mg_kg']} mg/kg | "
                             f"{Path(row['path']).parent.name}/{Path(row['path']).name}")
                    selector.addItem(title, row)
                    selector.setItemData(selector.count()-1, row['path'], Qt.ToolTipRole)
                if len(choices[side]) == 1:
                    selector.setCurrentIndex(1)
                selector.currentIndexChanged.connect(self.pair_changed)
                self.table.setCellWidget(index, col, selector)
        self._loading = False
        self.pair_changed()

    def pair_changed(self, *_):
        if self._loading:
            return
        with QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                mouse = self.table.item(i, 1).text()
                chosen = all(self.table.cellWidget(i, col).currentData() is not None for col in (2, 3))
                text = ('Mouse excluded from group' if mouse in self.excluded_mice else 'Ready') if chosen else 'Choose both recordings'
                if self.table.item(i, 0).checkState() != Qt.Checked:
                    text = 'Pair unchecked'
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(i, 4, item)
        self.invalidate()

    def invalidate(self, *_):
        self.generation += 1
        self.result = None
        self.mouse.clear()
        for key in ('pupil_pair_group', 'pupil_pair_individual'):
            self.host.clear_preview(key)
        self.status.setText('Pairing or pupil settings changed. Run the pupil comparison to refresh results.')
        self.host.category_changed()

    def set_excluded_mice(self, mice):
        mice = tuple(sorted(mice))
        if mice != self.excluded_mice:
            self.excluded_mice = mice
            self.pair_changed()

    def cleanup_changed(self, row):
        key = recording_key(row)
        if any(recording_key(self.table.cellWidget(i, col).currentData()) == key
               for i in range(self.table.rowCount()) for col in (2, 3)
               if self.table.cellWidget(i, col).currentData() is not None):
            self.invalidate()

    def parameters(self):
        doses = [selector.currentData() for selector in (self.cocaine_dose, self.saline_dose)]
        if None in doses:
            raise ValueError('Choose the cocaine and saline doses')
        return PupilComparisonParameters(*doses, self.interval.value(), self.coverage.value()/100).validate()

    def selections(self):
        pairs = []
        for i in range(self.table.rowCount()):
            pair = dict(mouse_id=self.table.item(i, 1).text(),
                        included=self.table.item(i, 0).checkState() == Qt.Checked)
            pair.update({side: deepcopy(self.table.cellWidget(i, col).currentData())
                         for col, side in ((2, 'cocaine'), (3, 'saline'))})
            pair['cleanup'] = {side: asdict(self.host.settings.load_pupil_cleanup(pair[side]))
                               for side in ('cocaine', 'saline') if pair[side] is not None}
            pairs.append(pair)
        return pairs

    def run(self):
        if self.host.worker is not None:
            return
        try:
            parameters, pairs = self.parameters(), self.selections()
            validate_pairs(pairs, parameters)
            self.host.settings.save_pupil_comparison(asdict(parameters))
        except (ValueError, TypeError) as error:
            self.status.setText(str(error))
            return
        self.invalidate()
        generation = self.generation
        exclusions = dict(excluded_mouse_ids=self.excluded_mice)
        def ready(result):
            if generation != self.generation:
                self.status.setText('Pupil settings changed during calculation. Run again.')
                return
            self.result = result
            try:
                self.validate_result()
            except (ValueError, OSError) as error:
                self.invalidate()
                self.status.setText(str(error))
                return
            for pair in result['pairs']:
                if pair['included']:
                    self.mouse.addItem(pair['mouse_id'], pair['mouse_id'])
            valid = sum(pair['bins'] is not None and pair['bins']['paired_valid'].any() for pair in result['pairs'])
            self.status.setText(f'{valid} mouse pair(s) with eligible bins. Group uses included mice only; N is shown per bin.')
            self.host.category_changed()
        self.host.task(lambda log, cancel: analyze_pupil_pairs(pairs, parameters, exclusions, cancel, log), ready)

    def validate_result(self):
        if self.result is None:
            raise ValueError('Run the pupil comparison first')
        validate_result_sources(self.result)
        for pair in self.result['selection']:
            if pair['included']:
                for side in ('cocaine', 'saline'):
                    if pair['cleanup'][side] != asdict(self.host.settings.load_pupil_cleanup(pair[side])):
                        raise ValueError('Applied blink settings changed; run the pupil comparison again')

    def preview(self, mouse_id=None):
        try:
            self.validate_result()
            key = 'pupil_pair_group' if mouse_id is None else 'pupil_pair_individual'
            fig = comparison_figure(self.result, mouse_id, time_range=self._active_time_range())
            fig._preview_validator = self.validate_result
            self.host._preview_requested.add(key)
            self.host.show_figure(key, fig)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def export(self):
        if self.host.worker is not None:
            return
        try:
            self.validate_result()
            folder = QFileDialog.getExistingDirectory(self, 'Choose pupil comparison output root')
            if not folder:
                return
            self.validate_result()
            result = deepcopy(self.result)
            figures = self.host.save_figures.isChecked()
            ai = figures and self.host.save_ai.isChecked()
            layouts = self.host.settings.load_figure_layouts()
            generation = self.generation
            self.host.task(lambda log, cancel: save_pupil_comparison(result, folder, figures,
                               lambda: cancel() or generation != self.generation, save_ai=ai,
                               figure_layouts=layouts),
                           lambda path: self.status.setText(f'Saved pupil comparison: {path}'))
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

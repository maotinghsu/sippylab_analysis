"""Editable, recording-local blink intervals for the group tracking viewer."""
from copy import deepcopy
from dataclasses import asdict

from PyQt5.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QCheckBox, QDoubleSpinBox, QPushButton, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QHeaderView, QStyledItemDelegate)

from .dlc_kinematics import PUPIL_AXIS_RATIO_THRESH, PUPIL_CLOSE_P
from .infusion_pupil_cleanup import (
    PupilCleanupParameters,
    clean_pupil,
    detected_blinks,
    raw_pupil_from_tracking,
)
from .infusion_trimming import analysis_view


class BlinkTimeDelegate(QStyledItemDelegate):
    def displayText(self, value, locale):
        try:
            return f'{float(value):.6f}'
        except (ValueError, TypeError):
            return str(value)


class PupilBlinkEditor(QWidget):
    previewed = pyqtSignal(object)
    applied = pyqtSignal(object)
    selection_requested = pyqtSignal(bool)
    interval_selected = pyqtSignal(float, float)
    overlay_changed = pyqtSignal()

    def __init__(self, session, settings, row, validator=None, parent=None):
        super().__init__(parent)
        self.session, self.settings, self.row, self.validator = session, settings, row, validator
        self.applied_parameters = settings.load_pupil_cleanup(row) if row is not None else PupilCleanupParameters()
        self.display_data = clean_pupil(session, self.applied_parameters)
        self.applied_parameters = PupilCleanupParameters(**deepcopy(self.display_data['parameters']))
        self.selection = None
        self._custom_pupil_tracking = self.applied_parameters.pupil_close_p is not None
        self.setMinimumWidth(360)
        root = QVBoxLayout(self)
        help_text = QLabel('Remove blink dips, then linearly interpolate between valid samples. '
                          'Gray bands mark saved closures; blue bands mark removal; cyan dashed lines mark interpolation.')
        help_text.setWordWrap(True)
        root.addWidget(help_text)
        self.enabled = QCheckBox('Enable pupil blink cleanup for this recording')
        root.addWidget(self.enabled)
        form = QFormLayout()
        self.pupil_p_spin = QDoubleSpinBox()
        self.pupil_p_spin.setRange(0.05, 0.99)
        self.pupil_p_spin.setDecimals(2)
        self.pupil_p_spin.setSingleStep(0.05)
        self.pupil_p_spin.setToolTip('Per-keypoint DLC likelihood threshold for Pupil_up/down/left/right.')
        form.addRow('Pupil likelihood threshold', self.pupil_p_spin)

        self.geometry_fix_check = QCheckBox('Membrane geometry fix (rescue from valid axis)')
        self.geometry_fix_check.setChecked(True)
        form.addRow('', self.geometry_fix_check)

        self.axis_ratio_spin = QDoubleSpinBox()
        self.axis_ratio_spin.setRange(0.50, 0.98)
        self.axis_ratio_spin.setDecimals(2)
        self.axis_ratio_spin.setSingleStep(0.05)
        self.axis_ratio_spin.setToolTip('Min/max pupil axis ratio threshold for nictitating-membrane detection.')
        form.addRow('Axis ratio threshold', self.axis_ratio_spin)

        self.detect_axis_mismatch_check = QCheckBox('Flag axis mismatch frames as blink intervals')
        self.detect_axis_mismatch_check.setChecked(False)
        form.addRow('', self.detect_axis_mismatch_check)

        self.pre, self.post, self.maximum = QDoubleSpinBox(), QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.pre, self.post):
            spin.setRange(0, 60000)
            spin.setDecimals(1)
            spin.setSingleStep(25)
            spin.setSuffix(' ms')
        self.maximum.setRange(.001, 3600)
        self.maximum.setDecimals(3)
        self.maximum.setSingleStep(.1)
        self.maximum.setSuffix(' s')
        self.maximum.setToolTip('Maximum time between the valid samples on either side, including padding.')
        form.addRow('Before each blink', self.pre)
        form.addRow('After each blink', self.post)
        form.addRow('Maximum interpolation span', self.maximum)
        root.addLayout(form)
        root.addWidget(QLabel('Blink intervals in WaveSurfer seconds (before padding)'))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Use', 'Start (s)', 'End (s)', 'Source'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(150)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        for column in (1, 2):
            self.table.setItemDelegateForColumn(column, BlinkTimeDelegate(self.table))
        root.addWidget(self.table)
        self.select = QCheckBox('Select interval on pupil trace')
        self.select.toggled.connect(self.selection_requested)
        root.addWidget(self.select)
        self.selection_label = QLabel('Drag the cyan selection boundaries to mark a missed blink.')
        self.selection_label.setWordWrap(True)
        root.addWidget(self.selection_label)
        bar = QHBoxLayout()
        self.add_button, self.replace_button = QPushButton('Add selection'), QPushButton('Use selection for row')
        self.add_button.clicked.connect(self.add_selection)
        self.replace_button.clicked.connect(self.replace_selection)
        bar.addWidget(self.add_button)
        bar.addWidget(self.replace_button)
        root.addLayout(bar)
        self.original = QCheckBox('Overlay original pupil trace')
        self.original.toggled.connect(self.overlay_changed)
        root.addWidget(self.original)
        actions = QHBoxLayout()
        for name, callback in [('Preview', self.preview), ('Apply', self.apply), ('Reset', self.reset)]:
            button = QPushButton(name)
            button.clicked.connect(callback)
            actions.addWidget(button)
        root.addLayout(actions)
        restore = QPushButton('Restore saved blink marks and default padding')
        restore.clicked.connect(self.restore_detected)
        root.addWidget(restore)
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        root.addStretch()
        self.set_controls(self.applied_parameters)
        for spin in (self.pre, self.post, self.maximum):
            spin.valueChanged.connect(self.mark_draft)
        self.pupil_p_spin.valueChanged.connect(self._on_pupil_tracking_control_changed)
        self.geometry_fix_check.toggled.connect(self._on_pupil_tracking_control_changed)
        self.axis_ratio_spin.valueChanged.connect(self._on_pupil_tracking_control_changed)
        self.detect_axis_mismatch_check.toggled.connect(self._on_pupil_tracking_control_changed)
        self.enabled.toggled.connect(self.mark_draft)
        self.table.itemChanged.connect(self.table_changed)
        self.table.itemSelectionChanged.connect(self.select_row)
        self.describe('Applied')

    def _session_pupil_defaults(self):
        saved = self.session.get('video', {}).get('cam0', {}).get('pupil_settings', {}) or {}
        return dict(
            pupil_close_p=float(saved.get('pupil_close_p', PUPIL_CLOSE_P)),
            geometry_fix=bool(saved.get('pupil_geometry_fix', True)),
            axis_ratio_thresh=float(saved.get('pupil_axis_ratio_thresh', PUPIL_AXIS_RATIO_THRESH)),
        )

    def active_pupil_close_p(self):
        return float(self.pupil_p_spin.value())

    def _on_pupil_tracking_control_changed(self, *_):
        self._custom_pupil_tracking = True
        self.axis_ratio_spin.setEnabled(self.geometry_fix_check.isChecked() or self.detect_axis_mismatch_check.isChecked())
        self.mark_draft()
        self.overlay_changed.emit()

    def set_controls(self, parameters):
        defaults = self._session_pupil_defaults()
        self._custom_pupil_tracking = parameters.pupil_close_p is not None
        for widget in (self.pupil_p_spin, self.geometry_fix_check, self.axis_ratio_spin, self.detect_axis_mismatch_check):
            widget.blockSignals(True)
        self.pupil_p_spin.setValue(
            float(parameters.pupil_close_p) if parameters.pupil_close_p is not None else defaults['pupil_close_p']
        )
        self.geometry_fix_check.setChecked(
            bool(parameters.geometry_fix) if parameters.pupil_close_p is not None else defaults['geometry_fix']
        )
        self.axis_ratio_spin.setValue(
            float(parameters.axis_ratio_thresh) if parameters.pupil_close_p is not None else defaults['axis_ratio_thresh']
        )
        self.detect_axis_mismatch_check.setChecked(bool(parameters.detect_axis_mismatch))
        for widget in (self.pupil_p_spin, self.geometry_fix_check, self.axis_ratio_spin, self.detect_axis_mismatch_check):
            widget.blockSignals(False)
        self.axis_ratio_spin.setEnabled(self.geometry_fix_check.isChecked() or self.detect_axis_mismatch_check.isChecked())
        self.enabled.setChecked(parameters.enabled)
        self.pre.setValue(parameters.pre_s * 1000)
        self.post.setValue(parameters.post_s * 1000)
        self.maximum.setValue(parameters.max_span_s)
        self.table.setRowCount(0)
        for row in parameters.intervals or []:
            self.append_row(row)

    def append_row(self, row):
        blocker = QSignalBlocker(self.table)
        index = self.table.rowCount()
        self.table.insertRow(index)
        item = QTableWidgetItem()
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if row['enabled'] else Qt.Unchecked)
        self.table.setItem(index, 0, item)
        for col, key in ((1, 'start_s'), (2, 'end_s'), (3, 'source')):
            item = QTableWidgetItem(str(row[key]))
            item.setToolTip(str(row[key]))
            if col == 3:
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(index, col, item)
        del blocker
        if hasattr(self, 'status'):
            self.mark_draft()

    def parameters(self):
        intervals = [dict(start_s=float(self.table.item(i, 1).text()),
                          end_s=float(self.table.item(i, 2).text()),
                          enabled=self.table.item(i, 0).checkState() == Qt.Checked,
                          source=self.table.item(i, 3).text()) for i in range(self.table.rowCount())]
        if self._custom_pupil_tracking:
            return PupilCleanupParameters(
                self.enabled.isChecked(),
                self.pre.value()/1000,
                self.post.value()/1000,
                self.maximum.value(),
                intervals,
                pupil_close_p=float(self.pupil_p_spin.value()),
                geometry_fix=bool(self.geometry_fix_check.isChecked()),
                axis_ratio_thresh=float(self.axis_ratio_spin.value()),
                detect_axis_mismatch=bool(self.detect_axis_mismatch_check.isChecked()),
            ).validate()
        return PupilCleanupParameters(self.enabled.isChecked(), self.pre.value()/1000,
            self.post.value()/1000, self.maximum.value(), intervals).validate()

    def has_draft(self):
        try:
            applied = asdict(self.applied_parameters)
            return asdict(self.parameters()) != applied or self.display_data['parameters'] != applied
        except (TypeError, ValueError):
            return True

    def mark_draft(self, *_):
        self.status.setText('Unapplied edits. Preview to inspect, Apply to save, or Reset to restore applied settings.')

    def table_changed(self, item):
        if item.column() in (1, 2):
            self.table.item(item.row(), 3).setText('manual')
        self.mark_draft()

    def set_selection(self, start, end):
        self.selection = (start, end)
        self.selection_label.setText(f'Selection: {start:.6f} to {end:.6f} WS seconds')

    def add_selection(self):
        if self.selection is not None:
            self.append_row(dict(start_s=self.selection[0], end_s=self.selection[1], source='manual', enabled=True))
            self.table.selectRow(self.table.rowCount()-1)

    def replace_selection(self):
        index = self.table.currentRow()
        if self.selection is not None and index >= 0:
            self.table.item(index, 1).setText(str(self.selection[0]))
            self.table.item(index, 2).setText(str(self.selection[1]))
            # Explicitly edited bounds also authorize missing samples as blink-related.
            self.table.item(index, 3).setText('manual')

    def select_row(self):
        index = self.table.currentRow()
        if index >= 0 and self.table.item(index, 1) is not None and self.table.item(index, 2) is not None:
            try:
                self.interval_selected.emit(float(self.table.item(index, 1).text()),
                                            float(self.table.item(index, 2).text()))
            except ValueError:
                pass

    def describe(self, prefix):
        data = self.display_data
        filled = int(data['interpolated_pupil_px'].sum())
        removed = int(data['removed'].sum())
        skipped = [row['reason'] for row in data['outcomes'] if row['field'] == 'pupil_px' and row['reason']]
        self.status.setText(f'{prefix}: {removed} removed samples; {filled} interpolated; '
                            f'{removed-filled} left unfilled.' + (' ' + '; '.join(sorted(set(skipped))) if skipped else ''))

    def preview(self):
        try:
            if self.validator:
                self.validator()
            self.display_data = clean_pupil(self.session, self.parameters())
            self.describe('Draft preview' if self.has_draft() else 'Applied')
            self.previewed.emit(self.display_data)
            return True
        except (ValueError, TypeError, KeyError, OSError) as error:
            self.status.setText(str(error))
            return False

    def apply(self):
        if not self.preview():
            return
        parameters = PupilCleanupParameters(**deepcopy(self.display_data['parameters']))
        if self.row is not None:
            self.settings.save_pupil_cleanup(self.row, parameters)
        self.applied_parameters = parameters
        self.describe('Applied')
        self.applied.emit(parameters)

    def reset(self):
        self.set_controls(self.applied_parameters)
        self.preview()

    def restore_detected(self):
        if self._custom_pupil_tracking and self.session.get('video', {}).get('cam0', {}).get('tracking') is not None:
            metrics = raw_pupil_from_tracking(
                self.session,
                pupil_close_p=float(self.pupil_p_spin.value()),
                geometry_fix=bool(self.geometry_fix_check.isChecked()),
                axis_ratio_thresh=float(self.axis_ratio_spin.value()),
            )
            intervals = detected_blinks(
                metrics,
                include_axis_mismatch=bool(self.detect_axis_mismatch_check.isChecked()),
            )
            defaults = PupilCleanupParameters(
                enabled=self.enabled.isChecked(),
                intervals=intervals,
                pupil_close_p=float(self.pupil_p_spin.value()),
                geometry_fix=bool(self.geometry_fix_check.isChecked()),
                axis_ratio_thresh=float(self.axis_ratio_spin.value()),
                detect_axis_mismatch=bool(self.detect_axis_mismatch_check.isChecked()),
            )
        else:
            defaults = PupilCleanupParameters(
                enabled=self.enabled.isChecked(),
                intervals=detected_blinks(analysis_view(self.session)['video_metrics']),
            )
        self.set_controls(defaults)
        self.mark_draft()

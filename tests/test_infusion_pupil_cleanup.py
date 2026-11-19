"""Blink cleanup, source isolation, shared previews, and editable group QC."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QSettings, QCoreApplication, QEvent, Qt

from sippylab_analysis.infusion_pupil_cleanup import PupilCleanupParameters, clean_pupil, detected_blinks
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_pupil_cleanup_gui import PupilBlinkEditor
from sippylab_analysis.infusion_group_tracking_gui import GroupTrackingPreview
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_traces import check_source
from sippylab_analysis import infusion_group_pupil as pupil
from test_infusion_batch import app
from test_infusion_workflow import acquisition, aligned_session


def synthetic():
    times = np.array([0., .08, .2, .31, .4, .52, .61, .73, .8, .92, 1.])
    metrics = pd.DataFrame(dict(ws_time_s=times, pupil_px=10+2*times,
        pupil_z=times, eye_closed=False, acquisition_gap_before=False, in_ws_coverage=True))
    metrics.loc[4:5, 'eye_closed'] = True
    metrics.loc[4:5, ['pupil_px', 'pupil_z']] = np.nan
    metrics.loc[3, ['pupil_px', 'pupil_z']] = [2, -4]  # blink leading edge
    metrics.loc[6, ['pupil_px', 'pupil_z']] = [3, -3.5]  # recovery edge
    return dict(analysis_data=dict(video_metrics=metrics), qc_exclusions=dict(intervals=[]),
                infusions=dict(measured_WS=dict(onset_s=[.2], offset_s=[.3])))


def row():
    return dict(path='synthetic.h5', file_size=1, file_mtime_ns=1, mouse_id='M1',
                recording_date='2026-10-09', raw_cell_id='4', session_id='R1', cell_type='D1')


def config(**kwargs):
    return PupilCleanupParameters(enabled=True, **kwargs)


def settings(tmp_path):
    return GroupSettings(QSettings(str(tmp_path/'pupil.ini'), QSettings.IniFormat))


def dispose(widget, app):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_irregular_timestamps_padding_and_source_unchanged():
    session = synthetic()
    original = session['analysis_data']['video_metrics'].copy(deep=True)
    data = clean_pupil(session, config(post_s=.05))
    assert data['removed'].tolist() == [False]*3+[True]*4+[False]*4
    np.testing.assert_allclose(data['pupil_px'], 10+2*data['ws_time_s'])
    np.testing.assert_allclose(data['pupil_z'], data['ws_time_s'])
    np.testing.assert_allclose(data['pupil_z'], (data['pupil_px']-10)/2, atol=1e-14)
    pd.testing.assert_frame_equal(original, session['analysis_data']['video_metrics'])
    np.testing.assert_equal(data['ws_time_s'], original.ws_time_s)
    assert data['interpolated_pupil_px'].sum() == 4


@pytest.mark.parametrize('barrier', ['camera', 'exclusion', 'between_samples', 'coverage', 'missing', 'anchor', 'long'])
def test_never_fill_protected_or_unbounded_intervals(barrier):
    session = synthetic()
    metrics = session['analysis_data']['video_metrics']
    params = config(post_s=.05)
    if barrier == 'camera':
        metrics.loc[5, 'acquisition_gap_before'] = True
    elif barrier in {'exclusion', 'between_samples'}:
        first, last = (.39, .42) if barrier == 'exclusion' else (.43, .44)
        session['qc_exclusions']['intervals'] = [dict(start_s=first, end_s=last, scope='all')]
    elif barrier == 'coverage':
        metrics.loc[4, 'in_ws_coverage'] = False
    elif barrier == 'missing':
        metrics.loc[3, ['pupil_px', 'pupil_z']] = np.nan
    elif barrier == 'anchor':
        metrics.loc[2, ['pupil_px', 'pupil_z']] = np.nan
    else:
        params.max_span_s = .5
    data = clean_pupil(session, params)
    assert not data['interpolated_pupil_px'].any()
    assert np.isnan(data['pupil_px'][data['removed']]).all()
    assert all(item['reason'] for item in data['outcomes'])


def test_overlaps_manual_missing_and_disabled_intervals():
    session = synthetic()
    metrics = session['analysis_data']['video_metrics']
    metrics.loc[3:6, ['pupil_px', 'pupil_z']] = np.nan
    selected = [dict(start_s=.31, end_s=.61, source='manual', enabled=True),
                dict(start_s=.52, end_s=.73, source='manual', enabled=True),
                dict(start_s=.8, end_s=1., source='manual', enabled=False)]
    data = clean_pupil(session, config(pre_s=0, post_s=0, intervals=selected))
    np.testing.assert_allclose(data['pupil_px'], 10+2*data['ws_time_s'])
    assert len(data['outcomes']) == 2  # one merged run, one result per unit
    assert not data['removed'][8:].any()


@pytest.mark.parametrize('bounds', [(-1., .61), (.31, 2.)])
def test_recording_edges_never_extrapolate(bounds):
    data = clean_pupil(synthetic(), config(intervals=[dict(start_s=bounds[0], end_s=bounds[1], source='manual', enabled=True)]))
    assert not data['interpolated_pupil_px'].any()


def test_disabled_and_missing_normalization_preserve_original():
    session = synthetic()
    data = clean_pupil(session)
    assert not data['removed'].any()
    np.testing.assert_equal(data['pupil_px'], data['original_pupil_px'])
    session['analysis_data']['video_metrics']['pupil_z'] = np.nan
    data = clean_pupil(session, config(post_s=.05))
    assert data['interpolated_pupil_px'].any()
    assert not data['interpolated_pupil_z'].any()
    assert np.isnan(data['pupil_z']).all()


def test_detected_blinks_split_at_camera_gaps():
    session = synthetic()
    metrics = session['analysis_data']['video_metrics']
    metrics.loc[5, 'acquisition_gap_before'] = True
    assert len(detected_blinks(metrics)) == 2
    metrics['eye_closed'] = False
    assert detected_blinks(metrics) == []
    assert not clean_pupil(session, config())['removed'].any()


@pytest.mark.parametrize('options', [dict(pre_s=-1), dict(post_s=np.nan), dict(max_span_s=0),
    dict(intervals=[dict(start_s=1., end_s=0., source='manual', enabled=True)])])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        config(**options).validate()


def test_persistence_is_recording_and_revision_specific(tmp_path):
    store = settings(tmp_path)
    params = config(intervals=[dict(start_s=.2, end_s=.4, source='manual', enabled=False)])
    assert not store.load_pupil_cleanup(row()).enabled
    store.save_pupil_cleanup(row(), params)
    assert asdict(store.load_pupil_cleanup(row())) == asdict(params)
    assert not store.load_pupil_cleanup(dict(row(), file_mtime_ns=2)).enabled
    assert not store.load_pupil_cleanup(dict(row(), session_id='R2')).enabled


def patch_load(monkeypatch, session):
    monkeypatch.setattr(pupil, 'check_source', lambda source: None)
    monkeypatch.setattr(pupil, 'load_dataset', lambda path: session)
    monkeypatch.setattr(pupil, 'get_session', lambda dataset, cell, name: dataset)


def test_figures_and_csv_match_shared_cleanup(tmp_path, monkeypatch):
    patch_load(monkeypatch, synthetic())
    data = pupil.load_pupil_dynamics(row(), cleanup=config(post_s=.05))
    path = pupil.export_pupil(data, tmp_path/'clean.csv')
    exported = pd.read_csv(path)
    for field in ('ws_time_s', 'pupil_px', 'pupil_z', 'original_pupil_px', 'removed', 'interpolated_pupil_px'):
        np.testing.assert_allclose(exported[field], data[field], equal_nan=True)
    audit = json.loads(path.with_suffix('.json').read_text())
    assert audit['parameters']['post_s'] == .05
    assert audit['source'] == row()
    for normalized, field in ((False, 'pupil_px'), (True, 'pupil_z')):
        fig = pupil.pupil_figure(data, normalized)
        np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(), data[field])
        assert 'Blink cleanup applied' in fig.axes[0].get_title()
        assert not fig.axes[0].lines[0].get_path().should_simplify
        fig.clear()


def test_editor_preview_apply_reset_and_manual_selection(app, tmp_path):
    store = settings(tmp_path)
    editor = PupilBlinkEditor(synthetic(), store, row())
    try:
        editor.enabled.setChecked(True)
        editor.post.setValue(50)
        assert editor.preview() and editor.has_draft()
        assert not store.load_pupil_cleanup(row()).enabled
        editor.apply()
        assert not editor.has_draft() and store.load_pupil_cleanup(row()).enabled
        editor.post.setValue(100)
        editor.preview()
        editor.post.setValue(50)
        assert editor.has_draft()  # The displayed draft still differs from applied settings.
        editor.reset()
        editor.set_selection(.8, .92)
        editor.add_selection()
        assert editor.table.rowCount() == 2
        assert editor.table.item(1, 3).text() == 'manual'
        editor.reset()
        assert editor.table.rowCount() == 1 and not editor.has_draft()
        editor.table.item(0, 2).setText('bad')
        assert not editor.preview()
        editor.reset()
        editor.enabled.setChecked(False)
        editor.apply()
        np.testing.assert_equal(editor.display_data['pupil_px'], editor.display_data['original_pupil_px'])
    finally:
        dispose(editor, app)


def test_group_qc_cleanup_units_playback_and_source_isolation(app, tmp_path, acquisition):
    session = aligned_session(acquisition)
    metrics = session['video']['cam0']['metrics']
    metrics.loc[40:42, 'eye_closed'] = True
    metrics.loc[40:42, ['pupil_px', 'pupil_z']] = np.nan
    original = metrics.copy(deep=True)
    store = settings(tmp_path)
    viewer = GroupTrackingPreview(session, store, row=row())
    try:
        viewer.resize(1300, 780)
        viewer.show()
        app.processEvents()
        other = {name: curve.yData.copy() for name, curve in viewer.curves.items() if name != 'pupil'}
        editor = viewer.pupil_editor
        changes = []
        viewer.pupil_cleanup_changed.connect(changes.append)
        editor.enabled.setChecked(True)
        editor.apply()
        assert changes and editor.display_data['interpolated_pupil_px'].any()
        for index, field in ((1, 'pupil_px'), (0, 'pupil_z')):
            viewer.units.setCurrentIndex(index)
            np.testing.assert_equal(viewer.curves['pupil'].yData, editor.display_data[field])
        for curve in (viewer.pupil_original, viewer.pupil_fill):
            connects = curve.opts['connect'][:-1]
            finite = np.isfinite(curve.yData[:-1]) & np.isfinite(curve.yData[1:])
            assert not np.any(connects & ~finite)
        for name, values in other.items():
            np.testing.assert_equal(viewer.curves[name].yData, values)
        viewer.seek(50)
        assert all(line.value() == pytest.approx(viewer.times[50]) for line in viewer.playheads.values())
        assert viewer.workspace_scroll.verticalScrollBar().maximum() > 0
        assert any(dock.windowTitle() == 'Pupil blink cleanup' for dock in viewer.workspace.docks)
        viewer.plots['pupil'].setXRange(10, 12, padding=0)
        editor.select.setChecked(True)
        assert 10 < viewer.blink_selection.getRegion()[0] < 12
        pd.testing.assert_frame_equal(metrics, original)
    finally:
        dispose(viewer, app)
    reopened = GroupTrackingPreview(session, store, row=row())
    try:
        assert reopened.pupil_editor.enabled.isChecked()
        np.testing.assert_equal(reopened.curves['pupil'].yData, reopened.pupil_editor.display_data['pupil_z'])
    finally:
        dispose(reopened, app)


def test_apply_invalidates_only_pupil_and_new_preview_loads_applied(app, tmp_path, monkeypatch):
    patch_load(monkeypatch, synthetic())
    window = InfusionGroupWindow(settings=settings(tmp_path).store)
    try:
        source = row()
        window.rows = [source]
        window.pupil_record.addItem('M1', (source['path'], source['raw_cell_id'], source['session_id']))
        old = pupil.pupil_figure(pupil.load_pupil_dynamics(source))
        window.figures['pupil'] = old
        other = object()
        window.results['intrinsic'] = other
        window.settings.save_pupil_cleanup(source, config(post_s=.05))
        window.pupil_cleanup_applied(source)
        assert 'pupil' not in window.figures and window.results['intrinsic'] is other
        # Run the same asynchronous loader synchronously to inspect its final figure.
        window.task = lambda work, ready: ready(work(lambda text: None, lambda: False))
        window.load_pupil()
        values = window.figures['pupil'].axes[0].lines[0].get_ydata()
        np.testing.assert_allclose(values, 10+2*synthetic()['analysis_data']['video_metrics'].ws_time_s)
    finally:
        dispose(window, app)


def test_source_revision_changes_block_apply_and_export(app, tmp_path, monkeypatch):
    path = tmp_path/'source.h5'
    path.write_bytes(b'original')
    source = dict(row(), path=str(path), file_size=path.stat().st_size, file_mtime_ns=path.stat().st_mtime_ns)
    store = settings(tmp_path)
    editor = PupilBlinkEditor(synthetic(), store, source, lambda: check_source(source))
    try:
        data = clean_pupil(synthetic(), config())
        data.update(source=source, time_s=data['ws_time_s'], time_label='WS seconds')
        editor.enabled.setChecked(True)
        path.write_bytes(b'changed revision')
        editor.apply()
        assert not store.load_pupil_cleanup(source).enabled
        assert 'Dataset changed' in editor.status.text()
        with pytest.raises(ValueError, match='Dataset changed'):
            pupil.export_pupil(data, tmp_path/'rejected.csv')
        assert not (tmp_path/'rejected.csv').exists()
    finally:
        dispose(editor, app)


def test_intermediate_and_group_pupil_likelihood_and_geometry_controls(app, tmp_path, acquisition):
    from sippylab_analysis.infusion_gui import InfusionQC
    from sippylab_analysis.infusion_trimming import apply_exclusions, validate_exclusions

    session = aligned_session(acquisition)
    tracking = session['video']['cam0']['tracking']
    scorer = tracking.columns[0][0]
    # Frame 30: nictitating membrane compresses horizontal axis (10 px) vs vertical axis (20 px)
    tracking.loc[30, (scorer, 'Pupil_up', 'x')] = 30.0
    tracking.loc[30, (scorer, 'Pupil_up', 'y')] = 10.0
    tracking.loc[30, (scorer, 'Pupil_down', 'x')] = 30.0
    tracking.loc[30, (scorer, 'Pupil_down', 'y')] = 30.0
    tracking.loc[30, (scorer, 'Pupil_left', 'x')] = 25.0
    tracking.loc[30, (scorer, 'Pupil_left', 'y')] = 20.0
    tracking.loc[30, (scorer, 'Pupil_right', 'x')] = 35.0
    tracking.loc[30, (scorer, 'Pupil_right', 'y')] = 20.0
    for bp in ('Pupil_up', 'Pupil_down', 'Pupil_left', 'Pupil_right'):
        tracking.loc[30, (scorer, bp, 'likelihood')] = 0.85

    # Frame 31: Pupil_left has likelihood 0.35 (between 0.25 and 0.50)
    tracking.loc[31, (scorer, 'Pupil_left', 'likelihood')] = 0.35

    apply_exclusions(session, [dict(start_s=0.1, end_s=0.2, scope='all', reason='artifact')], reviewed=True)
    qc = InfusionQC(session, allow_accept=True)
    try:
        qc.apply_pupil_settings(dict(pupil_close_p=0.50, pupil_geometry_fix=True, pupil_axis_ratio_thresh=0.80))
        assert session['video']['cam0']['metrics'].loc[30, 'pupil_px'] == pytest.approx(20.0)
        validate_exclusions(session)
        qc.apply_pupil_settings(dict(pupil_close_p=0.50, pupil_geometry_fix=False, pupil_axis_ratio_thresh=0.80))
        assert session['video']['cam0']['metrics'].loc[30, 'pupil_px'] == pytest.approx(15.0)
        validate_exclusions(session)
    finally:
        dispose(qc, app)

    # Group analysis viewer: adjust likelihood and geometry fix without mutating session
    saved_metrics = session['video']['cam0']['metrics'].copy(deep=True)
    store = settings(tmp_path)
    viewer = GroupTrackingPreview(session, store, row=row())
    try:
        viewer.units.setCurrentIndex(1)  # Raw units (px)
        editor = viewer.pupil_editor
        editor.geometry_fix_check.setChecked(True)
        editor.pupil_p_spin.setValue(0.50)
        assert editor.preview()
        assert editor.display_data['pupil_px'][30] == pytest.approx(20.0)
        viewer.seek(31, force=True)
        assert len(viewer.scatter.data) == 5  # Pupil_left (0.35 < 0.50) hidden
        editor.pupil_p_spin.setValue(0.25)
        editor.geometry_fix_check.setChecked(False)
        assert editor.preview()
        assert editor.display_data['pupil_px'][30] == pytest.approx(15.0)
        viewer.seek(31, force=True)
        assert len(viewer.scatter.data) == 6  # Pupil_left (0.35 >= 0.25) shown
        pd.testing.assert_frame_equal(session['video']['cam0']['metrics'], saved_metrics)
    finally:
        dispose(viewer, app)

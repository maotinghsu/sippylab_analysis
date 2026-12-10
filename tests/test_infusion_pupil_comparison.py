"""Within-mouse pupil subtraction, eligibility, exports and independent GUI state."""
from copy import deepcopy
from dataclasses import asdict
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
from matplotlib import rc_context
from PIL import Image
from PyQt5.QtCore import QSettings, Qt, QCoreApplication, QEvent

from sippylab_analysis import infusion_pupil_comparison as comparison
from sippylab_analysis import infusion_group_pupil as pupil
from sippylab_analysis.infusion_pupil_comparison import (PupilComparisonParameters, pupil_bins,
    analyze_pupil_pairs, validate_pairs, comparison_figure, save_pupil_comparison)
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_pupil_cleanup import PupilCleanupParameters
from sippylab_analysis.infusion_group_membership import GroupExclusions
from sippylab_analysis.infusion_group import read_catalog
from sippylab_analysis.infusion_dataset import save_dataset
from test_infusion_batch import app, wait_until
from test_infusion_workflow import acquisition, aligned_session, dataset_for


def row(mouse='M1', side='cocaine', source=None, dose=None):
    source = source or side
    return dict(path=source+'.h5', file_size=1, file_mtime_ns=1, mouse_id=mouse,
        recording_date='2026-10-09', raw_cell_id='4', session_id=source,
        source_recording_id=source, treatment=side.title(), dose_mg_kg=str(dose if dose is not None else 10 if side == 'cocaine' else 0),
        cell_type='D1', vm_region='DLS', lfp_region='RSC', has_measured_infusion=True, baseline_reference={},
        include_vm=True, include_lfp=True, include_ramp=False, include_movement=False,
        version_conflict=False, ramp_pre='not_recorded', ramp_post='not_recorded')


def pairs():
    return [dict(mouse_id=mouse, included=True, cocaine=row(mouse), saline=row(mouse, 'saline'),
                 cleanup={side: asdict(PupilCleanupParameters()) for side in ('cocaine', 'saline')}) for mouse in ('M1', 'M2')]


def params(**kwargs):
    return PupilComparisonParameters(10., 0., **kwargs)


def trace(value=0., fs=10., first=-2., last=3.):
    times = np.arange(round(first*fs), round(last*fs)+1)/fs
    return dict(time_s=times, pupil_z=np.full(len(times), value, dtype=float), gaps=np.zeros(len(times), bool),
                interpolated_pupil_z=np.zeros(len(times), bool), exclusion_intervals_s=[],
                measured_onset_s=10., infusion_intervals_s=np.array([[0., 1.]]),
                parameters=asdict(PupilCleanupParameters()), outcomes=[])


def mocked_load(monkeypatch):
    def load(source, cancel=lambda: False, cleanup=None):
        delta = 2 if source['mouse_id'] == 'M1' else 6
        data = trace(3+delta if source['treatment'].lower() == 'cocaine' else 3,
                     fs=20 if source['mouse_id'] == 'M1' else 10)
        data['parameters'] = asdict(cleanup or PupilCleanupParameters())
        return data
    monkeypatch.setattr(comparison, 'load_pupil_dynamics', load)
    monkeypatch.setattr(comparison, 'check_source', lambda source: None)
    return load


def dispose(window, app):
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_subtract_within_mouse_then_equal_mouse_mean(monkeypatch):
    mocked_load(monkeypatch)
    result = analyze_pupil_pairs(pairs(), params())
    assert [pair['mouse_id'] for pair in result['pairs']] == ['M1', 'M2']
    np.testing.assert_allclose(result['pairs'][0]['bins']['difference_z'], 2)
    np.testing.assert_allclose(result['pairs'][1]['bins']['difference_z'], 6)
    np.testing.assert_allclose(result['group']['mean_difference_z'], 4)
    np.testing.assert_allclose(result['group']['sem_difference_z'], 2)
    np.testing.assert_equal(result['group']['n_mice'], np.full(5, 2))


def test_mouse_exclusions_preserve_individual_and_cell_exclusions_do_not_apply(monkeypatch):
    mocked_load(monkeypatch)
    exclusions = GroupExclusions(('M2',), (('M1', '2026-10-09', '4'),))
    result = analyze_pupil_pairs(pairs(), params(), exclusions)
    np.testing.assert_allclose(result['pairs'][1]['bins']['difference_z'], 6)
    np.testing.assert_allclose(result['group']['mean_difference_z'], 2)
    assert np.isnan(result['group']['sem_difference_z']).all()
    assert (result['group']['n_mice'] == 1).all()


def test_group_n_varies_by_paired_eligibility(monkeypatch):
    load = mocked_load(monkeypatch)
    def incomplete(source, *args):
        data = load(source)
        if source['mouse_id'] == 'M2' and source['treatment'] == 'Cocaine':
            data['pupil_z'][(data['time_s'] >= 0) & (data['time_s'] < 1)] = np.nan
        return data
    monkeypatch.setattr(comparison, 'load_pupil_dynamics', incomplete)
    result = analyze_pupil_pairs(pairs(), params())
    group = result['group']
    zero = list(group['index']).index(0)
    assert group['n_mice'][zero] == 1 and group['mean_difference_z'][zero] == 2
    assert np.isnan(group['sem_difference_z'][zero])
    assert group['n_mice'][zero+1] == 2


def test_different_infusion_onsets_and_actual_blink_cleanup(monkeypatch):
    sources = {}
    for side, onset, delta in [('cocaine', 10., 2.), ('saline', 50., 0.)]:
        relative = np.arange(-20, 31)/10
        values = relative+delta
        metrics = pd.DataFrame(dict(ws_time_s=relative+onset, pupil_px=10+values,
            pupil_z=values, eye_closed=False, acquisition_gap_before=False, in_ws_coverage=True))
        metrics.loc[24:25, 'eye_closed'] = True
        metrics.loc[24:25, ['pupil_px', 'pupil_z']] = np.nan
        sources[side+'.h5'] = dict(analysis_data=dict(video_metrics=metrics),
            qc_exclusions=dict(intervals=[]), infusions=dict(measured_WS=dict(onset_s=[onset], offset_s=[onset+1])))
    monkeypatch.setattr(pupil, 'load_dataset', lambda path: sources[path])
    monkeypatch.setattr(pupil, 'get_session', lambda dataset, *args: dataset)
    monkeypatch.setattr(pupil, 'check_source', lambda source: None)
    monkeypatch.setattr(comparison, 'check_source', lambda source: None)
    selected = pairs()[:1]
    selected[0]['cleanup'] = {side: asdict(PupilCleanupParameters(enabled=True, pre_s=0, post_s=0))
                               for side in ('cocaine', 'saline')}
    result = analyze_pupil_pairs(selected, params())
    bins = result['pairs'][0]['bins']
    np.testing.assert_allclose(bins['difference_z'], 2)
    assert bins['cocaine']['interpolated_samples'].sum() == 2
    assert bins['saline']['interpolated_samples'].sum() == 2
    assert result['pairs'][0]['measured_onset_s'] == dict(cocaine=10., saline=50.)
    assert sources['cocaine.h5']['analysis_data']['video_metrics'].pupil_z.isna().sum() == 2


@pytest.mark.parametrize('change,match', [
    ('mouse', 'same mouse|this mouse'), ('treatment', 'correct treatment'), ('dose', 'dose'),
    ('missing', 'choose one'), ('repeat', 'only one'), ('followup', 'measured infusion'), ('no_onset', 'measured infusion')])
def test_invalid_pair_selection(change, match):
    selected = pairs()
    if change == 'mouse':
        selected[0]['saline']['mouse_id'] = 'another'
    elif change == 'treatment':
        selected[0]['saline']['treatment'] = 'Cocaine'
    elif change == 'dose':
        selected[0]['cocaine']['dose_mg_kg'] = '20'
    elif change == 'missing':
        selected[0]['saline'] = None
    elif change == 'repeat':
        selected.append(deepcopy(selected[0]))
    elif change == 'followup':
        selected[0]['cocaine']['baseline_reference'] = dict(role='followup')
    else:
        selected[0]['cocaine']['has_measured_infusion'] = False
    with pytest.raises(ValueError, match=match):
        validate_pairs(selected, params())


def test_duplicate_acquisition_revisions_rejected_before_loading(monkeypatch):
    selected = pairs()[:1]
    selected[0]['saline']['source_recording_id'] = selected[0]['cocaine']['source_recording_id']
    with pytest.raises(ValueError, match='one saved version'):
        analyze_pupil_pairs(selected, params())


def test_bin_boundaries_and_unequal_camera_rates():
    for fs in (10, 37):
        data = trace(fs=fs)
        times = data['time_s']
        data['pupil_z'] = np.floor(times+1e-9)
        bins = pupil_bins(data, np.arange(-2, 3), params())
        np.testing.assert_allclose(bins['mean_z'], np.arange(-2, 3))
        np.testing.assert_allclose(bins['coverage'], 1)
        assert (bins['valid_samples'] == fs).all()


@pytest.mark.parametrize('kind', ['camera', 'qc', 'between_frames'])
def test_protected_gaps_make_bin_unavailable(kind):
    data = trace(5.)
    if kind == 'camera':
        data['gaps'][25] = True
    else:
        data['exclusion_intervals_s'] = [[.4, .6] if kind == 'qc' else [.421, .422]]
    bins = pupil_bins(data, [0, 1], params())
    assert np.isnan(bins['mean_z'][0]) and bins['mean_z'][1] == 5
    assert 'gap or pupil QC' in bins['reason'][0]


def test_blinks_and_missing_z_scores_obey_coverage():
    data = trace(5.)
    data['pupil_z'][24:27] = np.nan
    assert np.isnan(pupil_bins(data, [0], params())['mean_z'][0])
    assert pupil_bins(data, [0], params(min_coverage=.6))['mean_z'][0] == 5
    data['pupil_z'][24:27] = 5
    data['interpolated_pupil_z'][24:27] = True
    bins = pupil_bins(data, [0], params())
    assert bins['interpolated_samples'][0] == 3
    assert bins['coverage'][0] == pytest.approx(1.)
    data['pupil_z'][:] = np.nan
    assert np.isnan(pupil_bins(data, [0], params())['mean_z'][0])


def test_unequal_durations_and_no_extrapolation(monkeypatch):
    def load(source, *args):
        return trace(5, first=-2.3, last=2.7) if source['treatment'] == 'Cocaine' else trace(2, first=-1, last=4)
    monkeypatch.setattr(comparison, 'load_pupil_dynamics', load)
    monkeypatch.setattr(comparison, 'check_source', lambda source: None)
    result = analyze_pupil_pairs(pairs()[:1], params())
    bins = result['pairs'][0]['bins']
    np.testing.assert_equal(bins['index'][bins['paired_valid']], [-1, 0, 1])
    np.testing.assert_allclose(bins['difference_z'][bins['paired_valid']], 3)
    assert np.isnan(bins['difference_z'][~bins['paired_valid']]).all()


def test_missing_actual_onset_and_unchecked_pair_report_reasons(monkeypatch):
    load = mocked_load(monkeypatch)
    def absent(source, *args):
        data = load(source)
        data['measured_onset_s'] = None
        return data
    monkeypatch.setattr(comparison, 'load_pupil_dynamics', absent)
    selected = pairs()
    selected[1].update(included=False, saline=None)
    result = analyze_pupil_pairs(selected, params())
    assert 'measured infusion' in result['pairs'][0]['reason']
    assert result['pairs'][1]['reason'] == 'Pair unchecked'
    assert not len(result['group']['n_mice'])
    fig = comparison_figure(result)
    assert any('No eligible' in text.get_text() for text in fig.axes[0].texts)
    fig.clear()


def test_figures_exports_and_new_run_isolation(monkeypatch, tmp_path):
    mocked_load(monkeypatch)
    result = analyze_pupil_pairs(pairs(), params())
    for mouse in (None, 'M1'):
        fig = comparison_figure(result, mouse)
        assert len(fig.axes) == (4 if mouse is None else 2)
        if mouse:
            np.testing.assert_equal(fig.axes[1].lines[0].get_ydata(), result['pairs'][0]['bins']['difference_z'])
        assert all(not line.get_path().should_simplify for ax in fig.axes for line in ax.lines)
        fig.clear()
    with rc_context({"svg.fonttype": "path", "savefig.bbox": "tight"}):
        first = save_pupil_comparison(result, tmp_path, True)
    assert (first/'complete.json').is_file() and (first/'group.svg').is_file()
    for svg in first.glob('*.svg'):
        root = ET.parse(svg).getroot()
        assert root.findall('.//{http://www.w3.org/2000/svg}text')
        width, height = (float(root.attrib[key].removesuffix('pt')) for key in ('width', 'height'))
        with Image.open(svg.with_suffix('.png')) as image:
            assert image.size == (round(width/72*150), round(height/72*150))
    exported = pd.read_csv(first/'pupil_group_bins.csv')
    np.testing.assert_allclose(exported.mean_difference_z, result['group']['mean_difference_z'])
    mice = pd.read_csv(first/'pupil_mouse_bins.csv')
    np.testing.assert_allclose(mice.difference_z, mice.cocaine_mean_z-mice.saline_mean_z)
    audit = json.loads((first/'pupil_pairing.json').read_text())
    assert audit['selection'][0]['cleanup']['cocaine']['enabled'] is False
    second = save_pupil_comparison(result, tmp_path, False)
    assert first != second and not list(second.glob('*.png'))


def test_changed_source_and_cancel_block_publishing(monkeypatch, tmp_path):
    mocked_load(monkeypatch)
    result = analyze_pupil_pairs(pairs(), params())
    def changed(row):
        raise ValueError('Dataset changed')
    monkeypatch.setattr(comparison, 'check_source', changed)
    with pytest.raises(ValueError, match='Dataset changed'):
        save_pupil_comparison(result, tmp_path, False)
    assert not list(tmp_path.rglob('complete.json'))
    monkeypatch.setattr(comparison, 'check_source', lambda source: None)
    with pytest.raises(Exception, match='ancel'):
        save_pupil_comparison(result, tmp_path, False, lambda: True)
    assert not list(tmp_path.rglob('complete.json'))


def test_gui_ambiguous_pairs_doses_and_selection_reset(app, tmp_path):
    window = InfusionGroupWindow(QSettings(str(tmp_path/'ui.ini'), QSettings.IniFormat))
    try:
        panel = window.pupil_comparison
        rows = [row(), row(side='saline'), row(source='repeat'), row('M2')]
        panel.set_catalog(rows)
        assert panel.cocaine_dose.currentData() == 10
        assert panel.table.cellWidget(0, 2).currentData() is None
        assert panel.table.cellWidget(0, 3).currentData() is not None
        assert panel.table.item(1, 0).checkState() == Qt.Unchecked
        panel.run()
        assert 'choose one cocaine' in panel.status.text()
        panel.table.cellWidget(0, 2).setCurrentIndex(1)
        assert panel.selections()[0]['cocaine']['session_id'] == 'cocaine'
        panel.set_catalog(rows+[row(dose=20)])
        assert panel.cocaine_dose.currentData() is None
        panel.set_catalog([])
        assert panel.table.rowCount() == 0 and panel.result is None
    finally:
        dispose(window, app)


def test_gui_cleanup_and_mouse_exclusions_invalidate_only_pupil(app, tmp_path, monkeypatch):
    mocked_load(monkeypatch)
    window = InfusionGroupWindow(QSettings(str(tmp_path/'ui.ini'), QSettings.IniFormat))
    try:
        panel = window.pupil_comparison
        rows = [row(mouse, side) for mouse in ('M1', 'M2') for side in ('cocaine', 'saline')]
        panel.set_catalog(rows)
        window.task = lambda work, ready: ready(work(lambda text: None, lambda: False))
        panel.run()
        assert panel.result is not None
        window.show_page('pupil')
        window.pupil_tabs.setCurrentWidget(panel)
        assert window.save_button.isEnabled()
        calls = []
        original_run = panel.run
        monkeypatch.setattr(panel, 'run', lambda: calls.append('run'))
        monkeypatch.setattr(panel, 'export', lambda: calls.append('save'))
        window.analyze()
        window.save()
        assert calls == ['run', 'save']
        monkeypatch.setattr(panel, 'run', original_run)
        sentinel = object()
        window.results['intrinsic'] = sentinel
        panel.cleanup_changed(row('different'))
        assert panel.result is not None
        panel.cleanup_changed(rows[0])
        assert panel.result is None and window.results['intrinsic'] is sentinel
        panel.run()
        panel.set_excluded_mice(('M2',))
        assert panel.result is None
        panel.run()
        assert (panel.result['group']['n_mice'] == 1).all()
        panel.interval.setValue(2)
        assert panel.result is None
    finally:
        dispose(window, app)


def test_real_saved_sources_align_and_use_applied_cleanup(app, tmp_path, acquisition):
    session = aligned_session(acquisition)
    dataset = dataset_for(session)
    sessions = dataset['cells']['4']['sessions']
    first = next(iter(sessions))
    saline = deepcopy(sessions[first])
    saline['metadata'].update(treatment='Saline', dose_mg_kg='0', source_recording_id='saline')
    sessions[first]['metadata']['source_recording_id'] = 'cocaine'
    sessions['2026-09-15T15-03-20'] = saline
    saline['video']['cam0']['metrics']['pupil_z'] -= 2
    path = save_dataset(dataset, tmp_path)
    original = path.read_bytes()
    rows = read_catalog([path])
    assert all(r['has_measured_infusion'] for r in rows)
    window = InfusionGroupWindow(QSettings(str(tmp_path/'ui.ini'), QSettings.IniFormat))
    try:
        window.catalog_ready(rows)
        panel = window.pupil_comparison
        panel.run()
        wait_until(app, lambda: window.worker is None)
        assert panel.result is not None
        values = panel.result['pairs'][0]['bins']['difference_z']
        np.testing.assert_allclose(values[np.isfinite(values)], 2)
        assert np.isfinite(values).any()
        assert path.read_bytes() == original
        window.settings.save_pupil_cleanup(rows[0], PupilCleanupParameters(enabled=True))
        with pytest.raises(ValueError, match='blink settings changed'):
            panel.validate_result()
    finally:
        dispose(window, app)

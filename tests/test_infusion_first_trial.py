"""Fixed LFP cohorts, population PSD uncertainty, and individual comparisons."""
from copy import deepcopy
from dataclasses import asdict
import json

import h5py
import numpy as np
import pytest

from sippylab_analysis import infusion_group as analysis
from sippylab_analysis.infusion_group import (GroupParameters, analyze_recording, analyze_followup,
    build_groups, attach_followup_groups)
from sippylab_analysis.infusion_group_identity import select_lfp_trials, trial_fields
from sippylab_analysis.infusion_group_plots import (figure_choices, choice_level, make_figure,
    group_heatmap, HeatmapDisplay, export_tables, save_group_results)
from sippylab_analysis.infusion_figure_layout import save_exact_figure
from test_infusion_group import metadata, numerical_session
from test_infusion_batch import app


def row(source, **updates):
    return dict(metadata(source=source), **updates)


def retained(rows):
    return {item['source_recording_id'] for item in select_lfp_trials(rows) if item['included']}


def test_first_trial_uses_date_then_timestamp_and_preserves_conditions():
    rows = [row('M1_2_0038', acquisition_start='2026-09-14T12:00:00'),
            row('M1_1_0063', acquisition_start='2026-09-14T11:00:00'),
            row('M1_1_0001', recording_date='2026-09-15'),
            row('M1_1_0002', treatment='Saline', dose_mg_kg='0'),
            row('M1_1_0003', dose_mg_kg='20'), row('M2_1_0004', mouse_id='M2')]
    expected = {'M1_1_0063', 'M1_1_0002', 'M1_1_0003', 'M2_1_0004'}
    before = deepcopy(rows)
    assert retained(rows) == retained(list(reversed(rows))) == expected
    assert rows == before


def test_counter_order_ignores_neuron_number_and_followups():
    rows = [row('M1_1_0063'), row('M1_2_0038'),
            row('M1_1_0001', baseline_reference=dict(role='followup')),
            row('M1_1_0002', include_lfp=False)]
    assert retained(rows) == {'M1_2_0038'}
    assert len(select_lfp_trials(rows)) == 2


@pytest.mark.parametrize('sources', [('one', 'two'), ('M1_1_0038', 'M1_2_0038')])
def test_ambiguous_first_trial_requires_single_selection(sources):
    with pytest.raises(ValueError, match='Select only one candidate'):
        select_lfp_trials([row(source) for source in sources])


def sample_result():
    p = GroupParameters(lfp_filter_enabled=False)
    first = analyze_recording(numerical_session(), row('M1_1_0038'), p)
    records = [first, deepcopy(first), deepcopy(first)]
    records[1]['metadata'].update(row('M1_2_0063'))
    records[2]['metadata'].update(row('M2_1_0038', mouse_id='M2'))
    for record, value in zip(records, (2., 100., 10.)):
        record['metadata'].update(trial_fields(record['metadata']))
        data = record['signals']['lfp']
        for field in ('psd', 'pre_psd', 'post_psd'):
            data['spectrum'][field][:] = value
        for period in ('pre', 'post'):
            data['spectrum'][period+'_comparison_power'] = value
            data['windows'][period]['mean'] = value
            data['sd_windows'][period]['sd'] = value
        data['power_series']['power'][:] = value
        data['moving']['mean_delta'][:] = value
    return dict(parameters=asdict(p), records=records, groups=build_groups(records), selection=[], skipped=[])


def test_every_lfp_group_average_and_psd_sem_uses_first_trials():
    result = sample_result()
    group = next(g for g in result['groups'] if g['signal'] == 'lfp')
    assert len(group['units']) == group['mouse_count'] == 2
    for period in ('pre', 'post'):
        np.testing.assert_allclose(group[period+'_psd'], 6.)
        np.testing.assert_allclose(group[period+'_psd_sem'], 4.)
        np.testing.assert_equal(group[period+'_psd_n'], 2)
    for metric in ('mean', 'sd', 'comparison_power'):
        np.testing.assert_allclose(group[metric+'_statistics']['mean'], 6.)
    np.testing.assert_allclose(group['power_series']['mean'], 6.)
    np.testing.assert_allclose(group['power_series']['sem'], 4.)
    np.testing.assert_allclose(group['moving']['metrics']['mean_delta']['mean'], 6.)
    heatmap = group_heatmap(result, group, HeatmapDisplay())
    np.testing.assert_allclose(heatmap['psd'], 6.)
    assert (heatmap['contributing_units'] == 2).all()
    psd_choice = next(c for c in figure_choices(result) if c['kind'] == 'psd' and result['groups'][c['index']]['signal'] == 'lfp')
    fig = make_figure(result, psd_choice)
    assert len(fig.axes[0].collections) == 2
    assert 'SEM across mice' in fig._suptitle.get_text()
    fig.clear()


def test_psd_averages_repeats_within_vm_cells_and_periods_independently():
    result = sample_result()
    for record, value in zip(result['records'], (2., 6., 10.)):
        record['signals']['vm']['spectrum']['pre_psd'][:] = value
        record['signals']['vm']['spectrum']['post_psd'][:] = value
    # Two recordings belong to M1 cell 1, independently of their LFP selection.
    result['records'][1]['signals']['vm']['spectrum']['post_psd'][:] = np.nan
    result['records'][1]['signals']['vm']['spectrum']['post_power'] = np.nan
    vm = next(g for g in build_groups(result['records']) if g['signal'] == 'vm')
    np.testing.assert_allclose(vm['pre_psd'], 7.)  # mean of cell means 4 and 10
    np.testing.assert_allclose(vm['pre_psd_sem'], 3.)
    np.testing.assert_allclose(vm['post_psd'], 6.)  # missing repeat does not erase cell PRE/POST
    np.testing.assert_allclose(vm['post_psd_sem'], 4.)


def test_missing_first_trial_metric_does_not_use_later_trial():
    result = sample_result()
    first = result['records'][0]['signals']['lfp']['spectrum']
    first['pre_psd'][:] = np.nan
    first['pre_power'] = first['pre_comparison_power'] = np.nan
    group = next(g for g in build_groups(result['records']) if g['signal'] == 'lfp')
    np.testing.assert_allclose(group['pre_psd'], 10.)
    assert np.isnan(group['pre_psd_sem']).all()
    np.testing.assert_equal(group['pre_psd_n'], 1)
    np.testing.assert_allclose(group['post_psd'], 6.)


def test_analysis_failure_keeps_fixed_cohort(monkeypatch):
    rows = [row('M1_1_0038'), row('M1_1_0063')]
    monkeypatch.setattr(analysis, 'check_source', lambda row: None)
    monkeypatch.setattr(analysis, 'load_dataset', lambda path: {})
    monkeypatch.setattr(analysis, 'get_session', lambda *args: dict(numerical_session(), metadata={}))
    original = analysis.analyze_recording
    def analyze(session, meta, *args, **kwargs):
        if meta['session_id'] == 'M1_1_0038':
            raise ValueError('No measured infusion')
        return original(session, meta, *args, **kwargs)
    monkeypatch.setattr(analysis, 'analyze_recording', analyze)
    result = analysis.analyze_datasets(rows, GroupParameters(lfp_filter_enabled=False), analysis_category='infusion')
    assert not any(group['signal'] == 'lfp' for group in result['groups'])
    assert any(group['signal'] == 'vm' for group in result['groups'])
    assert len(result['records']) == 1
    assert [item['included'] for item in result['lfp_trial_selection']] == [True, False]


def test_individual_choices_include_both_signals_and_each_followup(tmp_path):
    result = sample_result()
    p = GroupParameters(**result['parameters'])
    for i, offset in enumerate((300., 600.)):
        session = numerical_session()
        session['metadata'] = dict(baseline_reference=dict(role='followup', session_id='M1_2_0063', elapsed_from_infusion_s=offset))
        result['records'].append(analyze_followup(session, row(f'M1_2_followup_{i}'), p,
            result['records'][1], numerical_session()))
    attach_followup_groups(result['groups'], result['records'])
    lfp = next(g for g in result['groups'] if g['signal'] == 'lfp')
    assert 'linked_timepoints' not in lfp  # follow-ups of an excluded source stay individual
    choices = [c for c in figure_choices(result) if c['kind'] in
               {'individual_power', 'individual_psd', 'individual_linked_timepoints'}]
    assert len(choices) == 16
    for choice in choices:
        assert choice_level(choice) == 'individual'
        figure = make_figure(result, choice)
        assert figure.axes
        if choice['kind'] == 'individual_psd':
            assert not figure.axes[0].collections
            spec = result['records'][choice['index']]['signals'][choice['signal']]['spectrum']
            np.testing.assert_equal(figure.axes[0].lines[0].get_ydata(), spec['pre_psd'])
        elif choice['kind'] == 'individual_linked_timepoints':
            assert choice['reference_index'] == 1
            assert len(figure.axes[0].lines[0].get_ydata()) == 3
        for extension in ('png', 'svg', 'pdf'):
            target = tmp_path/f"{choice['kind']}_{choice['signal']}_{choice['index']}.{extension}"
            save_exact_figure(figure, target, dpi=72)
            assert target.stat().st_size > 0
        figure.clear()


def test_exports_include_psd_uncertainty_selection_and_new_figures(tmp_path, monkeypatch):
    result = sample_result()
    tables = export_tables(result)
    assert len(tables['lfp_trial_selection']) == 3
    assert sum(item['included'] for item in tables['lfp_trial_selection']) == 2
    assert all(item['sem'] == 4. and item['n'] == 2 for item in tables['psd_groups'] if item['signal'] == 'lfp')
    from sippylab_analysis import infusion_group_plots as plots
    power_choices = [choice for choice in figure_choices(result) if choice['tab'] == 'power']
    monkeypatch.setattr(plots, 'figure_choices', lambda result: power_choices)
    folder = save_group_results(result, tmp_path, save_figures=True)
    assert (folder/'psd_groups.csv').is_file() and (folder/'lfp_trial_selection.csv').is_file()
    assert json.loads((folder/'complete.json').read_text())['schema'] == 'infusion_group_v14'
    assert list(folder.rglob('*individual_psd.svg')) and list(folder.rglob('*individual_power.svg'))
    with h5py.File(folder/'group_results.h5') as handle:
        assert handle.attrs['schema_version'] == 'infusion_group_v14'
        assert any('pre_psd_sem' in group for group in handle['groups'].values())


@pytest.mark.parametrize('signal', ['vm', 'lfp'])
@pytest.mark.parametrize('kind', ['individual_power', 'individual_psd', 'individual_linked_timepoints'])
def test_individual_gui_popup_toolbar_save(app, tmp_path, monkeypatch, signal, kind):
    from PyQt5.QtCore import QSettings, QCoreApplication, QEvent
    from PIL import Image
    from sippylab_analysis import infusion_group_gui as gui
    result = sample_result()
    session = numerical_session()
    session['metadata'] = dict(baseline_reference=dict(role='followup', session_id='M1_1_0038', elapsed_from_infusion_s=300.))
    result['records'].append(analyze_followup(session, row('M1_1_followup'), GroupParameters(**result['parameters']),
        result['records'][0], numerical_session()))
    monkeypatch.setattr(gui, 'check_source', lambda row: None)
    target = tmp_path/'individual.png'
    monkeypatch.setattr('sippylab_analysis.infusion_figure_gui.QFileDialog.getSaveFileName',
                        lambda *args: (str(target), 'PNG (*.png)'))
    window = gui.InfusionGroupWindow(QSettings(str(tmp_path/'ui.ini'), QSettings.IniFormat))
    try:
        window.analysis_ready(result)
        selector = window.individual_selectors['power']
        index = next(i for i in range(selector.count()) if
            selector.itemData(i)['kind'] == kind and selector.itemData(i)['signal'] == signal)
        selector.setCurrentIndex(index)
        window.open_preview('power_individual')
        popup = window.popups['power_individual']
        assert popup.isVisible() and popup.figure is window.figures['power_individual']
        popup.width.setValue(8.)
        popup.height.setValue(5.)
        popup.dpi.setValue(80)
        popup.toolbar.save_figure()
        with Image.open(target) as saved:
            assert saved.size == (640, 400)
        window.invalidate()
        assert not popup.save_button.isEnabled()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

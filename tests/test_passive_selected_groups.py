import os

import numpy as np
import matplotlib.pyplot as plt

from sippylab_analysis.analysis_helpers import (
    passive_group_output_base,
    passive_movement_output_base,
    path_safe_output_base,
    pool_passive_entries,
    recording_region_output_folders,
)
from sippylab_analysis import analysis_helpers, analysis_plotting
from sippylab_analysis.config import CHORD_LABELS, CHORD_MAP
from sippylab_analysis.analysis_plotting import (
    plot_passive_level_heatmaps,
    plot_passive_level_panels,
    plot_vm_with_stimulus,
)


def _entry(mouse, cell, cell_type, behavior, tone, values):
    return {
        'mouse_id': mouse,
        'cell_counter': cell,
        'cell_type': cell_type,
        'behavior_group': behavior,
        'go_tone': tone,
        'trials': [np.full(11, value, dtype=float) for value in values],
    }


def test_chord_sound_ids_match_acquisition_frequency_bands():
    assert CHORD_MAP == {
        2: 'Chord 1 (4.0-5.7 kHz)',
        3: 'Chord 2 (5.1-7.3 kHz)',
        4: 'Chord 3 (6.5-9.4 kHz)',
        5: 'Chord 4 (8.3-12 kHz)',
        6: 'Chord 5 (10.6-15.3 kHz)',
        7: 'Chord 6 (13.6-19.6 kHz)',
        8: 'Chord 7 (17.4-25 kHz)',
        9: 'Chord 8 (22.2-31.9 kHz)',
    }
    assert CHORD_LABELS == [CHORD_MAP[sound_id]
                            for sound_id in range(2, 10)]


def test_output_hierarchy_places_recording_type_before_brain_region():
    for analysis_name in (
            'GoNoGo_ExpertNaive_Analysis',
            'Whitenoise_Passive_Analysis',
            'Chords_Passive_Analysis'):
        whole, lfp = recording_region_output_folders(
            r'X:\\07-21-2026', analysis_name, 'DMS', ['RSC'])
        assert os.path.normpath(whole) == os.path.normpath(
            rf'X:\\07-21-2026\{analysis_name}\Whole_cell\DMS')
        assert os.path.normpath(lfp['RSC']) == os.path.normpath(
            rf'X:\\07-21-2026\{analysis_name}\LFP\RSC')


def test_selected_chord_output_name_is_compact_and_includes_sample_size():
    naive = {'cell_type': 'D1', 'behavioral_group': 'Naive', 'go_tone': 'All'}
    expert = {'cell_type': 'D1', 'behavioral_group': 'Expert', 'go_tone': 'All'}
    assert passive_group_output_base('Chords', naive, 10) == (
        'Chords_D1_Naive_dVm_by_band_group_n10')
    assert passive_group_output_base('Chords', naive, 10, expert, 8) == (
        'Chords_D1_Naive_vs_D1_Expert_dVm_by_band_group_nA10_nB8')


def test_selected_chord_movement_names_are_compact_and_sample_counted():
    naive = {'cell_type': 'D1', 'behavioral_group': 'Naive', 'go_tone': 'All'}
    expert = {'cell_type': 'D1', 'behavioral_group': 'Expert', 'go_tone': 'All'}
    assert passive_movement_output_base(
        'Chords', 'Tone_aligned', 'Pupil', naive, 10) == (
            'Chords_D1_Naive_Pupil_TA_grp_n10')
    assert passive_movement_output_base(
        'Chords', 'Signal_at_onset', 'PupilDilation', naive, 10,
        expert, 8) == (
            'Chords_D1_Naive_v_D1_Expert_dVm_PupDil_On_'
            'grp_nA10-B8')


def test_csv_output_name_is_shortened_for_a_long_windows_share(monkeypatch):
    monkeypatch.setattr(analysis_helpers.os, 'name', 'nt')
    directory = os.path.join('C:\\', 'dated_lab_share_' * 13)
    base = ('Chords_D1_Naive_vs_D1_Expert_dVm_by_band_group_'
            'nA10_nB8_pvals')
    safe = path_safe_output_base(directory, base, extension='.csv')
    assert len(os.path.normpath(os.path.join(directory, safe + '.csv'))) <= 259
    assert safe != base


def test_chord_panel_titles_only_show_frequency_and_sample_size(monkeypatch):
    captured = []
    monkeypatch.setattr(
        analysis_plotting, 'save_figure_multi',
        lambda fig, *args, **kwargs: captured.append(fig))
    traces_a = {'Chord 1 (4.0-5.7 kHz)': [np.zeros(11), np.ones(11)]}
    traces_b = {'Chord 1 (4.0-5.7 kHz)': [np.ones(11)]}
    plot_passive_level_panels(
        traces_a, list(traces_a), fs=10, baseline_sec=0.5, record_sec=0.5,
        level_traces_b=traces_b, title='small overall title', preview=False,
        save_dir='unused', save_name_base='unused')
    title = captured[0].axes[0].get_title()
    assert title == '4.0-5.7 kHz\n(n=2 vs n=1)'
    assert captured[0].axes[0].title.get_fontsize() == 12
    assert captured[0]._suptitle.get_fontsize() == 14
    assert captured[0].axes[0].lines[1].get_color() == '#1f77b4'
    assert captured[0].axes[0].lines[2].get_color() == '#d62728'


def test_chord_group_a_only_trace_stays_black(monkeypatch):
    captured = []
    monkeypatch.setattr(
        analysis_plotting, 'save_figure_multi',
        lambda fig, *args, **kwargs: captured.append(fig))
    label = 'Chord 1 (4.0-5.7 kHz)'
    plot_passive_level_panels(
        {label: [np.zeros(11), np.ones(11)]}, [label], fs=10,
        baseline_sec=0.5, record_sec=0.5, preview=False,
        save_dir='unused', save_name_base='unused')
    axis = captured[0].axes[0]
    assert axis.get_title() == '4.0-5.7 kHz\n(n=2)'
    assert axis.lines[1].get_color() == 'k'


def test_passive_heatmap_matches_gonogo_colormap_style(monkeypatch):
    captured = []
    monkeypatch.setattr(
        analysis_plotting, 'save_figure_multi',
        lambda fig, *args, **kwargs: captured.append(fig))
    plot_passive_level_heatmaps(
        {'Chord 1 (4.0-5.7 kHz)': [np.linspace(-1, 1, 11)]},
        ['Chord 1 (4.0-5.7 kHz)'], fs=10, baseline_sec=0.5,
        record_sec=0.5, preview=False, save_dir='unused',
        save_name_base='unused')
    axis = captured[0].axes[0]
    assert axis.collections[0].cmap.name == 'bwr'
    assert axis.get_title() == '4.0-5.7 kHz\n(n=1)'
    assert axis.lines[0].get_color() == 'orange'


def test_all_cell_types_pool_within_mouse_before_trial_threshold():
    entries = [
        _entry('M1', 1, 'D1', 'Naive', '5.6 kHz', [1, 2]),
        _entry('M1', 2, 'D2', 'Naive', '5.6 kHz', [3, 4]),
        _entry('M2', 1, 'D1', 'Expert', '11 kHz', [8, 9, 10]),
    ]
    specific = pool_passive_entries(
        entries, {'cell_type': 'D1', 'behavioral_group': 'Naive',
                  'go_tone': 'All'}, min_trials=3)
    assert specific['unit'] == 'cell'
    assert specific['sample_ids'] == []

    pooled = pool_passive_entries(
        entries, {'cell_type': 'All', 'behavioral_group': 'Naive',
                  'go_tone': '5.6 kHz'}, min_trials=3)
    assert pooled['unit'] == 'mouse'
    assert pooled['sample_ids'] == ['M1']
    assert pooled['trial_counts'] == [4]
    np.testing.assert_allclose(pooled['means'][0], 2.5)


def test_lfp_ignores_cell_type_and_uses_animal_unit():
    entries = [
        _entry('M1', 1, 'LFP', 'Expert', '11 kHz', [1, 2]),
        _entry('M1', 2, 'LFP', 'Expert', '11 kHz', [3, 4]),
    ]
    pooled = pool_passive_entries(
        entries, {'cell_type': 'D1', 'behavioral_group': 'Expert',
                  'go_tone': '11 kHz'}, min_trials=4,
        ignore_cell_type=True, animal_unit=True)
    assert pooled['unit'] == 'animal'
    assert pooled['sample_ids'] == ['M1']
    np.testing.assert_allclose(pooled['means'][0], 2.5)


def test_passive_comparison_returns_per_level_pvalues_and_heatmap_ids(tmp_path):
    a = {'L1': [np.zeros(11), np.zeros(11)]}
    b = {'L1': [np.ones(11), np.ones(11) * 2]}
    pvalues = plot_passive_level_panels(
        a, ['L1'], fs=10, baseline_sec=0.5, record_sec=0.5,
        level_traces_b=b, timebin_test='Mann-Whitney', pval_bin_ms=200,
        xlim=(-0.5, 0.5), preview=False, save_figures=False,
        save_dir=str(tmp_path), save_name_base='comparison')
    assert set(pvalues.columns) == {'level', 'time_s', 'p_value', 'test'}
    assert set(pvalues['level']) == {'L1'}

    ordered = plot_passive_level_heatmaps(
        {'L1': [np.zeros(11), np.ones(11)]}, ['L1'], fs=10,
        baseline_sec=0.5, record_sec=0.5,
        row_ids={'L1': ['M1:1', 'M2:1']}, return_order=True,
        preview=False, save_figures=False, save_dir=str(tmp_path),
        save_name_base='heatmap')
    assert set(ordered['L1']) == {'M1:1', 'M2:1'}


def test_vm_stimulus_plot_applies_independent_axis_limits(tmp_path):
    trace = np.linspace(-70, -60, 100)
    stimulus = np.linspace(0, 1, 100)
    fig = plot_vm_with_stimulus(
        [trace], [stimulus], fs=100, stimulus_ylabel='Current (pA)',
        title='axis test', xlim=(0.2, 0.8), vm_ylim=(-75, -55),
        stimulus_ylim=(-0.1, 1.1), save_dir=str(tmp_path),
        save_name_base='axis_test', save_figures=False, preview=False)
    vm_ax, stimulus_ax = fig.axes[:2]
    np.testing.assert_allclose(stimulus_ax.get_xlim(), (0.2, 0.8))
    np.testing.assert_allclose(vm_ax.get_ylim(), (-75, -55))
    np.testing.assert_allclose(stimulus_ax.get_ylim(), (-0.1, 1.1))
    plt.close(fig)

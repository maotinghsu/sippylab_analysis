import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

import run_gui
import sippylab_analysis.pupil_face_qc as pupil_face_qc
import sippylab_analysis.analysis_plotting as analysis_plotting
from sippylab_analysis.pupil_face_analysis import vm_around_onsets
from sippylab_analysis.analysis_helpers import (
    paired_trace_segments, parse_numeric_range, parse_integer_selection,
    current_step_pA, parse_qc_sample_count, randomized_qc_subset,
    BRAIN_REGION_PAIR_SCHEMA, save_figure_multi,
)
from sippylab_analysis.analysis_plotting import plot_vm_with_stimulus


def test_flat_characterization_recording_splits_into_paired_sweeps():
    pairs = paired_trace_segments(
        np.arange(12, dtype=float), np.repeat([-200.0, -175.0], 6),
        segment_samples=6)

    assert len(pairs) == 2
    np.testing.assert_array_equal(pairs[1][0], np.arange(6, 12))
    np.testing.assert_array_equal(pairs[1][1], np.full(6, -175.0))


def test_representative_selection_parsers():
    assert parse_numeric_range('-100:50') == (-100.0, 50.0)
    assert parse_numeric_range('ALL') is None
    assert parse_integer_selection('1,3-4', [1, 2, 3, 4]) == [1, 3, 4]
    assert current_step_pA(np.r_[np.zeros(5), np.full(5, -125)]) == -125


def test_specific_step3_answer_beats_generic_intermediate_dynamic_handler():
    logs = []
    gui_input = run_gui.GuiInput(logs.append)
    gui_input.set_dynamic('whole-cell brain region', lambda: '')
    gui_input.set_answers({'whole-cell brain region to analyze': 'DMS'})

    answer = gui_input(
        "Whole-cell brain region to analyze (choose one from ['DMS', 'pDS']): ")

    assert answer == 'DMS'
    assert logs[-1].endswith("-> 'DMS' (form)")


def test_passive_group_panel_single_cell_does_not_compute_sem():
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        analysis_plotting.plot_passive_level_panels(
            {'80dB': [np.zeros(6)]}, ['80dB'], fs=10,
            baseline_sec=0.2, record_sec=0.3, unit='cell',
            save_figures=False, preview=False)


def test_qc_sample_count_and_randomized_subset():
    assert parse_qc_sample_count('') == 5
    assert parse_qc_sample_count('ALL') is None
    assert parse_qc_sample_count('0') == 0

    candidates = list(range(10))
    selected = randomized_qc_subset(
        candidates, '5', rng=np.random.default_rng(123))
    assert len(selected) == 5
    assert len(set(selected)) == 5
    assert set(selected).issubset(candidates)

    selected_all = randomized_qc_subset(
        candidates, 'ALL', rng=np.random.default_rng(123))
    assert len(selected_all) == len(candidates)
    assert set(selected_all) == set(candidates)


def test_vm_around_onsets_rejects_missing_hdf_scalars_without_crashing():
    assert vm_around_onsets(np.nan, [100], ws_fs=100) == []
    assert vm_around_onsets(3.5, [100], ws_fs=100) == []
    assert vm_around_onsets(np.array(np.nan), [100], ws_fs=100) == []


def test_step7_validates_primary_and_optional_lfp_traces():
    step7_source = run_gui.parse_cells('run_analysis.py')[6].source
    assert "continuous_trace_or_none(\n        _sd.iloc[0].get(primary_trace_column)" in step7_source
    assert "_lfp_array = continuous_trace_or_none(" in step7_source
    assert "skip LFP onset slices (Whole-cell continues)" in step7_source


def test_explicit_qc_selection_bypasses_legacy_per_cell_question(monkeypatch):
    preview_calls = []

    monkeypatch.setattr(
        pupil_face_qc, 'analyze_dlc_sweep',
        lambda *args, **kwargs: {'analysis_ran': True})
    monkeypatch.setattr(
        pupil_face_qc, 'onset_frames_from_result',
        lambda *args, **kwargs: {})
    monkeypatch.setattr(
        pupil_face_qc, 'qc_preview_dlc_sweep',
        lambda *args, **kwargs: preview_calls.append(kwargs))

    def unexpected_question(*args, **kwargs):
        raise AssertionError('explicit randomized sampling must not ask per cell')

    monkeypatch.setattr(pupil_face_qc, '_ask_yes_no', unexpected_question)
    runner = pupil_face_qc.DLCQCRunner(ask_via_qt=False)

    skipped = runner.analyze(object(), [], cell_id='skip', preview=False)
    shown = runner.analyze(object(), [], cell_id='show', preview=True)

    assert skipped['analysis_ran'] and shown['analysis_ran']
    assert len(preview_calls) == 1
    assert preview_calls[0]['title'] == 'DLC QC — cell show'


def test_explicit_lick_qc_selection_bypasses_legacy_question(monkeypatch):
    preview_calls = []
    monkeypatch.setattr(
        pupil_face_qc, 'qc_preview_spontaneous_licks',
        lambda *args, **kwargs: preview_calls.append(kwargs))

    def unexpected_question(*args, **kwargs):
        raise AssertionError('explicit randomized sampling must not ask per cell')

    monkeypatch.setattr(pupil_face_qc, '_ask_yes_no', unexpected_question)
    runner = pupil_face_qc.LickQCRunner(ask_via_qt=False)

    runner.maybe_preview([], [], cell_id='skip', preview=False)
    runner.maybe_preview([], [], cell_id='show', preview=True)

    assert len(preview_calls) == 1
    assert preview_calls[0]['title'] == 'Spontaneous-lick QC — cell show'


def test_representative_vm_plot_is_black_with_stimulus_subplot():
    fig = plot_vm_with_stimulus(
        [np.arange(10)], [np.r_[np.zeros(5), np.ones(5)]], fs=10,
        stimulus_ylabel='Optical stim. (V)', title='Optogenetic response',
        save_figures=False)

    assert len(fig.axes) == 2
    assert len(fig.axes[0].lines) == 1
    assert fig.axes[0].lines[0].get_color() == 'black'
    assert fig.axes[1].get_ylabel() == 'Optical stim. (V)'
    plt.close(fig)


def test_representative_vm_plot_preserves_cropped_absolute_time():
    fig = plot_vm_with_stimulus(
        [np.arange(10)], [np.ones(10)], fs=10, time_start_s=5.0,
        stimulus_ylabel='Optical stim. (V)', title='Time crop',
        save_figures=False)

    np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(),
                               np.arange(10) / 10 + 5.0)
    np.testing.assert_allclose(fig.axes[1].lines[0].get_xdata(),
                               np.arange(10) / 10 + 5.0)
    plt.close(fig)


def test_lfp_group_panel_uses_animal_signal_without_ap_detection(monkeypatch):
    time = np.linspace(-1.0, 2.0, 3001)
    naive = pd.DataFrame({
        'LFP_Hit_all': [[np.sin(time)], [np.sin(time) + 0.2]],
        'Lick_Hit_all': [[np.zeros_like(time)], [np.zeros_like(time)]],
        'Cell_type': ['LFP', 'LFP'],
    })
    expert = pd.DataFrame({
        'LFP_Hit_all': [[np.cos(time)], [np.cos(time) - 0.2]],
        'Lick_Hit_all': [[np.zeros_like(time)], [np.zeros_like(time)]],
        'Cell_type': ['LFP', 'LFP'],
    })

    def unexpected_ap(*args, **kwargs):
        raise AssertionError('LFP must not enter the AP detector')

    monkeypatch.setattr(analysis_plotting, 'firing_rate_psth', unexpected_ap)
    centers, pvals = analysis_plotting.plot_vm_ap_lick_panel(
        naive, expert, outcome_a='Hit', outcome_b='Hit',
        signal_prefix='LFP', signal_ylabel='ΔLFP (µV)',
        sample_unit='animal', include_ap=False, lick_panel=True,
        ws_fs=1000, baseline_sec=1.0, recording_sec=2.0,
        save_figures=False, preview=False)

    assert centers is not None
    assert pvals is not None


def test_saved_figures_wrap_long_titles_and_use_padded_tight_bounds(
        tmp_path, monkeypatch):
    fig, ax = plt.subplots(figsize=(3, 2))
    long_title = ('A deliberately long representative neuronal figure title '
                  'that must remain inside the exported image')
    ax.set_title(long_title)
    calls = []

    def record_save(path, **kwargs):
        calls.append((path, kwargs))

    monkeypatch.setattr(fig, 'savefig', record_save)
    save_figure_multi(
        fig, str(tmp_path), 'long_title', save_figures=True,
        save_svg=True, save_png=True)

    assert '\n' in ax.get_title()
    assert len(calls) == 2
    assert all(kwargs['bbox_inches'] == 'tight' for _, kwargs in calls)
    assert all(kwargs['pad_inches'] == 0.2 for _, kwargs in calls)
    plt.close(fig)


def test_saved_figures_shorten_overlong_windows_paths(monkeypatch):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    calls = []
    monkeypatch.setattr(fig, 'savefig',
                        lambda path, **kwargs: calls.append(path))
    monkeypatch.setattr(run_gui.os, 'name', 'nt')
    long_dir = os.path.join('C:\\', 'nested_' * 27)
    long_base = ('CIN_Expert_Hit_vs_CR_withFirstLickPSTH_Cells_2_'
                 'HitTrials_14_CorrectRejectionTrials_34')

    save_figure_multi(
        fig, long_dir, long_base, save_figures=True,
        save_svg=True, save_png=True)

    assert len(calls) == 2
    assert all(len(os.path.normpath(path)) <= 259 for path in calls)
    assert Path(calls[0]).stem == Path(calls[1]).stem
    assert Path(calls[0]).stem != long_base
    plt.close(fig)


def test_saved_figures_preserve_requested_246_character_path(monkeypatch):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    calls = []
    monkeypatch.setattr(fig, 'savefig',
                        lambda path, **kwargs: calls.append(path))
    monkeypatch.setattr(run_gui.os, 'name', 'nt')
    directory = 'C:\\' + 'd' * 195
    base = 'Vm_D1_exp_Hit_9_D2_exp_Hit_6_deltavm_50_250'

    save_figure_multi(
        fig, directory, base, save_figures=True,
        save_svg=False, save_png=True)

    assert len(os.path.normpath(calls[0])) == 246
    assert Path(calls[0]).stem == base
    plt.close(fig)


def test_gui_maps_intrinsic_opto_and_passive_representative_cells():
    cells = run_gui.parse_cells('run_analysis.py')

    assert 'def _run_passive_lfp_groups' in cells[1].source
    assert 'def _plot_passive_lfp_representative' in cells[1].source
    assert 'def _run_passive_lfp_groups' not in cells[12].source
    assert 'def _plot_passive_lfp_representative' not in cells[16].source
    assert "'figures_generated': 0" in cells[1].source
    assert 'save_analysis_parameters()' in cells[15].source
    assert 'save_analysis_parameters()' in cells[16].source
    assert 'plot_analysis_pipeline' not in cells[15].source
    assert 'plot_analysis_pipeline' not in cells[16].source
    # Passive modes skip GoNoGo cell 3, so their shared signal-prefix state must
    # already be initialized by the common Steps 1-3 cell.
    assert "_group_signal_prefix = 'Vm'" in cells[2].source
    assert "_group_signal_prefix = 'LFP'" in cells[2].source
    assert "_group_signal_prefix = saved['_group_signal_prefix']" in cells[2].source
    assert 'vm_continuous' in cells[11].source
    assert 'Current injection range to plot' in cells[11].source
    assert 'Optopatch' in cells[12].title
    assert 'Optopatch time range to plot' in cells[12].source
    assert '_opto_vm_continuous' in cells[12].source
    assert 'current injection range to plot' in run_gui._INPUT_FORMS
    assert 'optopatch time range to plot' in run_gui._INPUT_FORMS
    assert run_gui.ANALYSIS_MODES['gonogo']['cells'][3:7] == [3, 19, 4, 5]
    assert run_gui.ANALYSIS_MODES['gonogo']['display_steps'][19] == 5
    assert run_gui.ANALYSIS_MODES['gonogo']['display_steps'][4] == 6
    assert run_gui.ANALYSIS_MODES['gonogo']['display_steps'][7] == 9
    assert 'run_representative' in cells[19].source
    assert 'representative outcomes' in cells[19].title.lower()
    assert run_gui.ANALYSIS_MODES['whitenoise']['cells'][-3:] == [13, 15, 17]
    assert run_gui.ANALYSIS_MODES['chords']['cells'][-3:] == [14, 16, 18]


def test_gui_exposes_random_qc_sample_count_for_all_three_modes():
    cells = run_gui.parse_cells('run_analysis.py')

    assert 'Spontaneous-lick QC samples to preview' in cells[5].source
    assert 'GoNoGo QC samples to preview' in cells[6].source
    assert 'Whitenoise QC samples to preview' in cells[15].source
    assert 'Chords QC samples to preview' in cells[16].source
    assert run_gui._INPUT_FORMS['qc samples to preview'] == (
        'QC samples to preview (number or ALL)', 'text', '5')


def test_gonogo_shared_context_is_built_in_steps_1_to_3_and_movement_autobuilds():
    app = QApplication.instance() or QApplication([])
    runner = run_gui.ScriptRunner(str(Path(run_gui.__file__).with_name(
        'run_analysis.py')))
    cells = runner.cells

    assert 'dataset_cells_filtered = dataset_cells[' in cells[2].source
    assert 'included_keys = set(zip(' in cells[2].source
    assert 'dataset_cells_filtered' in cells[4].source
    assert 'dataset_cells_filtered' in cells[5].source
    assert 'dataset_cells_filtered' in cells[6].source
    assert 'build_intrinsic_context' in cells[10].source
    assert 'build_intrinsic_context' in cells[11].source
    assert "rep_mouse = globals().get" in cells[12].source

    combined = run_gui.CombinedTab([
        (runner, cells[6], 8, 'Run QC/datasets'),
        (runner, cells[7], 9, 'Run movement comparison'),
    ])
    by_cell = {tab.cell.index: tab for tab in combined.sub_tabs}
    assert by_cell[7]._auto_prerequisite is by_cell[6]
    assert "analysis_name=f'MovTone_{movement_tone_signal}'" in cells[7].source
    combined.deleteLater()
    app.processEvents()


def test_intrinsic_representative_uses_compact_nonrepresentative_filenames():
    cells = run_gui.parse_cells('run_analysis.py')
    intrinsic_source = cells[11].source
    opto_source = cells[12].source

    assert 'characterization_sweep_records' in intrinsic_source
    assert 'representative_FIcurve' not in intrinsic_source
    assert 'representative_VmSteps' not in intrinsic_source
    assert 'f"{rep_mouse}_C{rep_cell}_{rep_ctype}_FI"' in intrinsic_source
    assert 'f"Char_{_range_tag}_n{n_sweeps}"' in intrinsic_source
    assert 'fi_curve_from_characterization_records' in intrinsic_source
    assert 'ax.set_xlim(-200, 200)' in intrinsic_source
    assert 'float(record[2]) for record in sweep_records' in intrinsic_source
    assert 'representative_Optopatch' not in opto_source
    assert 'f"Opto_{_time_tag}"' in opto_source


def test_step3_gui_populates_dependent_whole_cell_and_lfp_region_choices():
    app = QApplication.instance() or QApplication([])
    master = pd.DataFrame({
        'Mouse_ID': ['M1', 'M1', 'M1', 'M1'],
        'Cell_counter': [1, 2, 3, 4],
        'Brain_Region': [
            ['DMS', 'RSP'], ['DMS', 'DLS'], ['RSC', None], ['RSC', 'RSP']],
        'Brain_Region_Schema': [BRAIN_REGION_PAIR_SCHEMA] * 4,
    })
    runner = run_gui.ScriptRunner(str(Path(run_gui.__file__).with_name(
        'run_analysis.py')))
    runner.ns['full_master_dataset'] = master
    tab = run_gui.CellTab(runner, runner.cells[2], step_no=3)
    tab._refresh_metadata_choices()

    region_box = tab._input_widgets['whole-cell brain region to analyze'][0]
    lfp_box = tab._input_widgets['lfp brain region to analyze'][0]
    cell_box = tab._input_widgets['cell type(s) to analyze'][0]
    regions = [region_box.itemText(i) for i in range(region_box.count())]
    assert regions == ['', 'DMS', 'RSC']
    assert 'Whole-cell brain region' in tab._input_validation_error(
        tab._collect_input_answers())

    region_box.setCurrentText('DMS')
    tab._refresh_metadata_choices(preserve_region=True)
    lfp_regions = [lfp_box.itemText(i) for i in range(lfp_box.count())]
    assert lfp_regions == ['', 'DLS', 'RSC', 'NONE']
    assert 'LFP brain region' in tab._input_validation_error(
        tab._collect_input_answers())
    lfp_box.setCurrentText('RSC')
    assert cell_box.isEnabled()
    assert 'recording type to analyze' not in tab._input_widgets

    answers = tab._collect_input_answers()
    assert answers['whole-cell brain region to analyze'] == 'DMS'
    assert answers['lfp brain region to analyze'] == 'RSC'
    assert 'recording type to analyze' not in answers
    tab.deleteLater()
    app.processEvents()


def test_gui_exposes_lfp_limits_and_independent_mouse_exclusions():
    app = QApplication.instance() or QApplication([])
    settings = run_gui._params_for_cell('run_analysis.py', 1)
    assert settings['gonogo_lfp_min_trials'][1] == 'int'
    assert 'wn_lfp_min_trials' not in settings
    assert 'ch_lfp_min_trials' not in settings
    assert 'passive_lfp_ylim' not in settings
    assert 'passive_lfp_heatmap_vlim' not in settings
    wn_group = run_gui._params_for_cell('run_analysis.py', 13)
    assert wn_group['wn_group_lfp_ylim'][1] == 'tuple_or_none'
    assert wn_group['wn_group_vm_heatmap_vlim'][1] == 'tuple_or_none'
    assert wn_group['wn_group_lfp_heatmap_vlim'][1] == 'tuple_or_none'
    assert wn_group['wn_group_vm_min_trials'][1] == 'int'
    assert wn_group['wn_group_lfp_min_trials'][1] == 'int'
    assert wn_group['wn_group_plot_mode'][1].startswith('choice:')
    assert wn_group['wn_group_a_cell_type'][1] == 'dynamic_cell_type_all'
    assert wn_group['wn_group_a_go_tone'][1].startswith('choice:All')
    ch_group = run_gui._params_for_cell('run_analysis.py', 14)
    assert ch_group['ch_group_lfp_ylim'][1] == 'tuple_or_none'
    assert ch_group['ch_group_vm_heatmap_vlim'][1] == 'tuple_or_none'
    assert ch_group['ch_group_lfp_heatmap_vlim'][1] == 'tuple_or_none'
    assert ch_group['ch_group_vm_min_trials'][1] == 'int'
    assert ch_group['ch_group_lfp_min_trials'][1] == 'int'
    assert ch_group['ch_group_b_cell_type'][1] == 'dynamic_cell_type_all'
    assert ch_group['ch_group_timebin_test'][1].startswith('choice:')
    wn_movement = run_gui._params_for_cell('run_analysis.py', 15)
    assert wn_movement['wn_movement_vm_min_trials'][1] == 'int'
    assert wn_movement['wn_movement_lfp_min_trials'][1] == 'int'
    assert wn_movement['wn_movement_group_a_go_tone'][1].startswith(
        'choice:All')
    ch_movement = run_gui._params_for_cell('run_analysis.py', 16)
    assert ch_movement['ch_movement_vm_min_trials'][1] == 'int'
    assert ch_movement['ch_movement_lfp_min_trials'][1] == 'int'
    assert ch_movement['ch_movement_plot_mode'][1].startswith('choice:')
    intrinsic_axes = run_gui._params_for_cell('run_analysis.py', 10)
    assert intrinsic_axes['intrinsic_fi_xlim'][1] == 'tuple_or_none'
    assert intrinsic_axes['intrinsic_voltage_sag_ylim'][1] == 'tuple_or_none'
    rep_axes = run_gui._params_for_cell('run_analysis.py', 11)
    assert rep_axes['rep_char_current_ylim'][1] == 'tuple_or_none'
    opto_axes = run_gui._params_for_cell('run_analysis.py', 12)
    assert opto_axes['rep_opto_light_ylim'][1] == 'tuple_or_none'
    comparison_params = run_gui._params_for_cell('run_analysis.py', 3)
    assert comparison_params['comparison_lfp_ylim'][1] == 'tuple_or_none'
    assert comparison_params['comparison_lfp_heatmap_vlim'][1] == 'tuple_or_none'
    assert 'comparison_signal' in comparison_params
    firstlick_params = run_gui._params_for_cell('run_analysis.py', 4)
    assert firstlick_params['firstlick_lfp_ylim'][1] == 'tuple_or_none'
    assert 'firstlick_signal' in firstlick_params
    spont_params = run_gui._params_for_cell('run_analysis.py', 5)
    assert spont_params['spont_lick_lfp_ylim'][1] == 'tuple_or_none'
    assert 'spont_lick_timebin_test' in spont_params
    assert 'lfp_onset_heatmap_vlim' in run_gui._params_for_cell(
        'run_analysis.py', 7)
    movement_params = run_gui._params_for_cell('run_analysis.py', 7)
    assert 'movement_family' in movement_params
    assert movement_params['movement_lfp_onset_ylim'][1] == 'tuple_or_none'

    runner = run_gui.ScriptRunner(str(Path(run_gui.__file__).with_name(
        'run_analysis.py')))
    runner.ns['dataset_cells'] = pd.DataFrame({
        'Brain_Region': ['DMS', 'DMS'], 'Cell_type': ['D1', 'D2'],
        'Mouse_ID': ['M1', 'M2']})
    runner.ns['dataset_lfp'] = pd.DataFrame({
        'Brain_Region': ['RSC'], 'Cell_type': ['LFP'], 'Mouse_ID': ['M1']})
    runner.ns['dataset_lfp_by_region'] = {'RSC': runner.ns['dataset_lfp']}
    comparison_tab = run_gui.CellTab(runner, runner.cells[3], step_no=4)
    comparison_tab._refresh_dynamic_choices()
    signal = comparison_tab._param_widgets['comparison_signal'][0]
    lfp_region = comparison_tab._param_widgets['comparison_lfp_region'][0]
    cell_a = comparison_tab._param_widgets['comparison_group_a_cell_type'][0]
    assert not lfp_region.isEnabled() and cell_a.isEnabled()
    signal.setCurrentText('LFP')
    app.processEvents()
    assert lfp_region.isEnabled() and not cell_a.isEnabled()
    assert [lfp_region.itemText(i) for i in range(lfp_region.count())] == ['RSC']
    comparison_tab._param_widgets['comparison_lfp_ylim'][0].setText('-250, 300')
    comparison_tab._param_widgets['comparison_lfp_heatmap_vlim'][0].setText('AUTO')
    comparison_tab._apply_params_to_ns()
    assert runner.ns['comparison_lfp_ylim'] == (-250.0, 300.0)
    assert runner.ns['comparison_lfp_heatmap_vlim'] is None

    firstlick_tab = run_gui.CellTab(runner, runner.cells[4], step_no=6)
    firstlick_tab._refresh_dynamic_choices()
    firstlick_signal = firstlick_tab._param_widgets['firstlick_signal'][0]
    assert firstlick_tab._param_widgets[
        'firstlick_group_a_cell_type'][0].isEnabled()
    firstlick_signal.setCurrentText('LFP')
    app.processEvents()
    assert not firstlick_tab._param_widgets[
        'firstlick_group_a_cell_type'][0].isEnabled()
    assert firstlick_tab._param_widgets['firstlick_lfp_region'][0].isEnabled()

    movement_tab = run_gui.CellTab(runner, runner.cells[7], step_no=9)
    movement_tab._refresh_dynamic_choices()
    family = movement_tab._param_widgets['movement_family'][0]
    assert movement_tab._param_widgets['movement_group_a_outcome'][0].isEnabled()
    assert not movement_tab._param_widgets[
        'movement_group_a_cell_type'][0].isEnabled()
    family.setCurrentText('Signal at movement onset')
    app.processEvents()
    assert not movement_tab._param_widgets[
        'movement_group_a_outcome'][0].isEnabled()
    assert movement_tab._param_widgets[
        'movement_group_a_cell_type'][0].isEnabled()

    passive_tab = run_gui.CellTab(runner, runner.cells[13], step_no=14)
    passive_tab._refresh_dynamic_choices()
    passive_cell_a = passive_tab._param_widgets[
        'wn_group_a_cell_type'][0]
    assert [passive_cell_a.itemText(i)
            for i in range(passive_cell_a.count())] == ['All', 'D1', 'D2']
    passive_mode = passive_tab._param_widgets['wn_group_plot_mode'][0]
    assert passive_tab._param_widgets['wn_group_b_behavior'][0].isEnabled()
    passive_mode.setCurrentText('Group A only')
    app.processEvents()
    assert not passive_tab._param_widgets['wn_group_b_behavior'][0].isEnabled()
    assert not passive_tab._param_widgets['wn_group_timebin_test'][0].isEnabled()

    tab = run_gui.CellTab(runner, runner.cells[2], step_no=3)
    tab._excl_mice.setText('WHOLE1')
    tab._excl_cells.setText('WHOLE1:2')
    tab._lfp_excl_mice.setText('LFP1, LFP2')
    tab._apply_exclusions_to_ns()

    assert runner.ns['EXCLUDE_MICE'] == ['WHOLE1']
    assert runner.ns['EXCLUDE_CELLS'] == [('WHOLE1', 2)]
    assert runner.ns['LFP_EXCLUDE_MICE'] == ['LFP1', 'LFP2']
    comparison_tab.deleteLater()
    firstlick_tab.deleteLater()
    movement_tab.deleteLater()
    passive_tab.deleteLater()
    tab.deleteLater()
    app.processEvents()


def test_section3_exclusions_stay_local_and_override_source_defaults():
    app = QApplication.instance() or QApplication([])
    runner = run_gui.ScriptRunner(str(Path(run_gui.__file__).with_name(
        'run_analysis.py')))
    runner.ns['EXCLUDE_MICE'] = ['GLOBAL']
    tab = run_gui.CellTab(runner, runner.cells[6], step_no=8)
    tab._excl_mice.setText('MTH066, MTH099')
    tab._excl_cells.setText('MTH066:1')
    tab._lfp_excl_mice.setText('MTH101')

    applied = tab._apply_params_to_ns()

    assert runner.ns['EXCLUDE_MICE'] == ['GLOBAL']
    assert runner.ns['SECTION3_EXCLUDE_MICE'] == ['MTH066', 'MTH099']
    assert runner.ns['SECTION32_EXCLUDE_MICE'] == ['MTH066', 'MTH099']
    assert runner.ns['EXCLUDE_CELLS'] == [('MTH066', 1)]
    assert runner.ns['LFP_EXCLUDE_MICE'] == ['MTH101']
    assert {'SECTION3_EXCLUDE_MICE', 'SECTION32_EXCLUDE_MICE',
            'EXCLUDE_CELLS', 'LFP_EXCLUDE_MICE'} <= applied
    source = run_gui._comment_out_assignments(
        runner.cells[6].source, applied)
    assert '# [GUI-override] SECTION3_EXCLUDE_MICE =' in source
    tab.deleteLater()
    app.processEvents()


def test_trim_and_affine_alignment_are_shared_by_requested_steps():
    cells = run_gui.parse_cells('run_analysis.py')
    settings = cells[1].source
    step7 = cells[5].source
    step8 = cells[6].source

    assert 'def _resample_camera_epoch' in settings
    assert 'estimate_cam_ws_alignment' in settings
    assert 'resolve_camera_trim' in settings
    assert "recording_type=('lfp' if is_lfp_recording else 'whole')" in settings
    assert 'resolve_ws_trim' in step7
    assert "recording_type='whole'" in step7
    assert "recording_type='lfp'" in step7
    assert 'estimate_cam_ws_alignment' in step8
    assert 'resolve_camera_trim' in step8
    assert 'video_frame_offset=_cam_trim.start_frame' in step8
    assert 'cam_fs=_cam_fs' in step8
    assert '_resample_camera_epoch(_ep, _cam_fs)' in step8
    assert 'estimate_cam_ws_offset' not in settings
    assert 'estimate_cam_ws_offset' not in step8

    # Source cells 13/14 are the passive group steps; 15/16 are passive DLC
    # movement. They share the validated helpers defined in the settings cell.
    assert '_run_selected_passive_group' in cells[13].source
    assert '_run_selected_passive_group' in cells[14].source
    assert '_passive_movement_analysis' in cells[15].source
    assert '_passive_movement_analysis' in cells[16].source


def test_preview_dialogs_return_canonical_per_cell_regions():
    app = QApplication.instance() or QApplication([])
    intrinsic = run_gui.IntrinsicPreviewDialog(
        np.zeros(20), 10, 1, brain_region_default='RSP')
    (_, _, _), _, whole_region = intrinsic.values()
    assert whole_region == 'RSC'

    pulse = pd.DataFrame({'Wavesurfer': [], 'state_id': []})
    behavior = run_gui.BehaviorPreviewDialog(
        {'Vm': np.zeros(20), 'LFP': np.zeros(20), 'Licks': np.zeros(20)},
        10, pulse, 'GoNoGo', 1, cell_id=1,
        lfp_region_default='RSP')
    (_, _, _), _, keep_lfp, lfp_region = behavior.values()
    assert keep_lfp == 'YES'
    assert lfp_region == 'RSC'

    cached = run_gui.BehaviorPreviewDialog(
        {'Vm': np.zeros(20), 'LFP': np.zeros(20), 'Licks': np.zeros(20)},
        10, pulse, 'Chords', 2, cell_id=1, lfp_region_cached='RSC')
    assert not cached.lfp_region.isReadOnly()
    cached.lfp_region.setText('DLS')
    (_, _, _), _, keep_lfp, lfp_region = cached.values()
    assert keep_lfp == 'YES'
    assert lfp_region == 'DLS'
    intrinsic.deleteLater()
    behavior.deleteLater()
    cached.deleteLater()
    app.processEvents()


def test_behavior_preview_edit_propagates_to_intermediate_cell_cache(monkeypatch):
    returned_regions = iter(['RSC', 'DLS'])
    cached_regions_seen = []
    setter_calls = []

    class FakeDialog:
        def __init__(self, *args, lfp_region_cached=None, **kwargs):
            cached_regions_seen.append(lfp_region_cached)

        def exec_(self):
            return 1

        def values(self):
            return (("YES", 0.0, 1.0), "NO", "YES",
                    next(returned_regions))

    class FakeInput:
        def __init__(self):
            self.dynamic = {}

        def set_dynamic(self, prompt, callback):
            self.dynamic[prompt] = callback

    monkeypatch.setattr(run_gui, 'BehaviorPreviewDialog', FakeDialog)
    ns = {'_set_lfp_region_for_cell':
          lambda cell, region: setter_calls.append((cell, region))}
    gui_input = FakeInput()
    run_gui.install_behavior_preview(ns, gui_input)
    preview = ns['Behavior_ephys_preview']
    pulse = pd.DataFrame({'Wavesurfer': [], 'state_id': []})
    data = {'Vm': np.zeros(2), 'LFP': np.zeros(2), 'Licks': np.zeros(2)}

    preview(data, 10, pulse, 'Whitenoise', cell_id=1)
    preview(data, 10, pulse, 'Chords', cell_id=1,
            lfp_region_cached='RSC')

    assert cached_regions_seen == [None, 'RSC']
    assert setter_calls == [(1, 'RSC'), (1, 'DLS')]


def test_passive_pupil_epochs_nan_mask_closed_eye_frames():
    """Whitenoise/Chords must match GoNoGo blink handling before averaging."""
    source = Path(run_gui.__file__).with_name(
        'run_analysis.py').read_text(encoding='utf-8')
    passive_start = source.index('def _passive_movement_analysis(')
    passive_end = source.index('\n# =========================================================', passive_start)
    passive_source = source[passive_start:passive_end]

    assert "if _sig == 'Pupil' and 'eye_closed' in _mdf.columns" in passive_source
    assert '_trace[_closed] = np.nan' in passive_source
    assert 'if not np.isfinite(_base_seg).any()' in passive_source


def test_matplotlib_preview_waits_for_explicit_next():
    app = QApplication.instance() or QApplication([])
    logs = []
    observed = []
    fig, ax = plt.subplots()
    ax.plot([0, 1])

    def advance_preview():
        # Offscreen canvas initialization may exceed 100 ms in the full suite.
        # Wait for the actual visible preview instead of consuming the only
        # Next event before the dialog has finished opening.
        if (not run_gui._QT_FIGURE_WINDOWS or not run_gui._QT_FIGURE_WINDOWS[0].isVisible()
                or not any('[preview] shown:' in message for message in logs)):
            return
        timer.stop()
        observed.append(True)
        dialog = run_gui._QT_FIGURE_WINDOWS[0]
        dialog._enable_actions()
        dialog._next()

    timer = QTimer()
    timer.timeout.connect(advance_preview)
    timer.start(100)
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(run_gui.close_all_qt_figures)
    watchdog.start(5000)  # Fail the assertions below instead of hanging pytest.

    with run_gui.MatplotlibPreviewPatch(
            {'preview_figures': True}, logs.append):
        plt.show()
    timer.stop()
    watchdog.stop()
    plt.close(fig)  # analysis helpers close their pyplot figure after preview
    app.processEvents()

    assert observed == [True]
    assert run_gui._QT_FIGURE_WINDOWS == []
    assert any('[preview] shown:' in line for line in logs)
    assert any('[preview] closed:' in line for line in logs)

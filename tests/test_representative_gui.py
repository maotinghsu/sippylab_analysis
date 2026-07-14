import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

import run_gui
import sippylab_analysis.pupil_face_qc as pupil_face_qc
from sippylab_analysis.analysis_helpers import (
    paired_trace_segments, parse_numeric_range, parse_integer_selection,
    current_step_pA, parse_qc_sample_count, randomized_qc_subset,
    save_figure_multi,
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


def test_gui_maps_intrinsic_opto_and_passive_representative_cells():
    cells = run_gui.parse_cells('run_analysis.py')

    assert 'vm_continuous' in cells[11].source
    assert 'Current injection range to plot' in cells[11].source
    assert 'Optopatch' in cells[12].title
    assert 'Optopatch time range to plot' in cells[12].source
    assert '_opto_vm_continuous' in cells[12].source
    assert 'current injection range to plot' in run_gui._INPUT_FORMS
    assert 'optopatch time range to plot' in run_gui._INPUT_FORMS
    assert run_gui.ANALYSIS_MODES['gonogo']['cells'][-2:] == [11, 12]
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
        observed.append(bool(run_gui._QT_FIGURE_WINDOWS
                             and run_gui._QT_FIGURE_WINDOWS[0].isVisible()))
        dialog = run_gui._QT_FIGURE_WINDOWS[0]
        dialog._enable_actions()
        dialog._next()

    QTimer.singleShot(100, advance_preview)

    with run_gui.MatplotlibPreviewPatch(
            {'preview_figures': True}, logs.append):
        plt.show()
    plt.close(fig)  # analysis helpers close their pyplot figure after preview
    app.processEvents()

    assert observed == [True]
    assert run_gui._QT_FIGURE_WINDOWS == []
    assert any('[preview] shown:' in line for line in logs)
    assert any('[preview] closed:' in line for line in logs)

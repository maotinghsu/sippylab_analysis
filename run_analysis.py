# -*- coding: utf-8 -*-
"""
run_analysis_opus.py  -  COMBINED MAIN ANALYSIS entry point.

Sections
--------
1. Load .h5 metadata (shared between behavioral and intrinsic analyses)
2. Build pooled cell-level dataset (GoNoGo sweeps)
3. Standalone behavioral characterization  (panels D–F)
4. Vm / AP analysis by selected cell types
5. Intrinsic characterization (panels D, E, F, G, I, K)
   - Runs automatically after pooled_cell_level_summary.csv is saved
   - Uses the same h5 files already loaded in step 1
   - Includes only cells that appear in the CSV
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from contextlib import contextmanager
from itertools import combinations
from scipy.stats import mannwhitneyu, wilcoxon, sem
from PyQt5.QtWidgets import QApplication, QFileDialog

from sippylab_analysis.config import *
from sippylab_analysis.io_utils import merge_h5_files, normalize_bonsai_dataframe
from sippylab_analysis.behavior_alignment import (
    extract_whitenoise_epochs, extract_chord_epochs)
from sippylab_analysis.ephys_processing import find_ap_peaks
from sippylab_analysis.behavior_alignment import extract_trial_epochs, Datanormalizer
from sippylab_analysis.plotting import classify_expertise
from sippylab_analysis.analysis_helpers import (
    safe_array_list, continuous_trace_or_none, paired_trace_segments,
    parse_numeric_range,
    current_step_pA, randomized_qc_subset,
    canonical_brain_region, recording_region_map_from_master,
    recording_region_output_folders,
    annotate_master_with_recording_regions,
    normalize_lfp_trials, compute_lfp_metrics,
    save_figure_multi, path_safe_output_base, passive_group_output_base,
    passive_movement_output_base,
    detect_lick_events, get_first_lick_index,
    first_lick_probability_psth, firing_rate_psth,
    spontaneous_lick_onsets, firstlick_aligned_vm,
    trace_mean_sem, compute_cell_metrics,
    per_bin_mannwhitney, stars_from_p, pool_passive_entries,
    filter_cells, count_trials, add_metrics_to_row,
    dprime, mean_response_time,
    build_cell_tone_assignment_table,
    # intrinsic helpers
    _scalar, _compute_baseline_ap_rate, _parse_fi,
    _recompute_fi_from_sweeps, kruskal_dunn_stats,
    ANALYSIS_WINDOWS, METRICS, METRIC_KEY_MAP, OUTCOME_SUFFIX,
)
from sippylab_analysis.analysis_plotting import (
    plot_vm_ap_lick_panel, paired_plot, unpaired_plot,
    behavior_summary_plot, behavior_metric_plot,
    run_behavioral_characterization,
    scatter_with_mean, plot_fi_curve,
    intrinsic_by_expertise_plot,
    plot_celltype_heatmaps,
    plot_paired_outcome_heatmaps,    # Section 2 shared-cell paired heatmaps
    plot_two_panel_heatmap,          # Section 3.2 independent two-panel heatmaps
    plot_trace_compare_panel,        # Section 3.2 movement/Vm@onset panels
    plot_passive_level_panels,       # Whitenoise/Chords ΔVm-by-level panels
    plot_passive_level_heatmaps,     # Whitenoise/Chords per-cell heatmaps
    plot_vm_with_stimulus,           # representative intrinsic / Optopatch
)
from sippylab_analysis.gonogo_comparison import (
    run_manual_comparison, run_representative,
)
from sippylab_analysis.aligned_comparison import (
    run_aligned_comparison,
)
from sippylab_analysis.intrinsic_context import (
    build_intrinsic_context, characterization_sweep_records,
    deduplicate_characterization_rows, fi_curve_from_characterization_records,
)
from sippylab_analysis.timebase import (
    complete_event_indices, event_rows_in_trim, resolve_camera_trim,
    resolve_ws_trim,
)


# =========================================================
# USER SETTINGS
# =========================================================
app = QApplication.instance() or QApplication([])

print("Select the per-mouse .h5 metadata file(s)...")
h5filepath, _ = QFileDialog.getOpenFileNames(
    None, "Select H5 Metadata File(s)",
    r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace\Individual Folders\Mao-Ting\Go_NoGo\Metadata",
    "H5 Files (*.h5);;All Files (*.*)"
)
final_master_dataset = merge_h5_files(h5filepath)
# Keep the unfiltered merged data as the immutable source for Step 3. This lets
# users rerun Step 3 with another region/type without reloading the H5 files.
full_master_dataset = final_master_dataset.copy()

#%% Output folder & settings
# Ask the user where to save all analysis output. A GUI folder picker pops up
# each run; if it is cancelled, fall back to the folder the selected .h5
# metadata files live in.
_default_savedir = os.path.dirname(h5filepath[0]) if h5filepath else os.getcwd()
base_savedir = QFileDialog.getExistingDirectory(
    None, "Select output directory for analysis figures/CSVs",
    _default_savedir,
)
if not base_savedir:
    base_savedir = _default_savedir
    print(f"No directory selected — saving to .h5 folder: {base_savedir}")
else:
    print(f"Saving analysis output to: {base_savedir}")

# Which analysis to run: 'gonogo' (behavioral Go/NoGo — the full pipeline,
# Sections 1-4), 'whitenoise', or 'chords' (PASSIVE sweeps — ΔVm-by-level panels
# + per-cell heatmaps only; no behavior/lick/DLC). The GUI's Step-1 dropdown sets
# this in the namespace; running the raw script uses the default here.
ANALYSIS_TYPE = 'gonogo'

_ANALYSIS_FOLDER_NAME = {
    'gonogo':     'GoNoGo_ExpertNaive_Analysis',
    'whitenoise': 'Whitenoise_Passive_Analysis',
    'chords':     'Chords_Passive_Analysis',
}.get(ANALYSIS_TYPE, 'GoNoGo_ExpertNaive_Analysis')
analysis_folder = os.path.join(base_savedir, _ANALYSIS_FOLDER_NAME)
os.makedirs(analysis_folder, exist_ok=True)

ws_fs             = 20000
baseline          = 1.0
recording         = 2.0
baseline_sec      = 1.0
recording_sec     = 2.0
lick_threshold    = 0.2
min_ili_sec       = 0.1    # lick refractory / dead-time (s): 100 ms swallows the
                          # piezo ring-down so one lick counts once at its rise
min_trials_per_cell = 5
# LFP uses an animal as the statistical sample. Keep its eligibility thresholds
# independent from Whole-cell so changing an animal-level requirement never
# silently changes a cell-level analysis (or vice versa).
gonogo_lfp_min_trials = 5

# --- Passive Whitenoise / Chords settings (used only when ANALYSIS_TYPE is
# 'whitenoise' or 'chords'). Windows are SHORTER than the GoNoGo task: a brief
# pre-stimulus baseline + a post-stimulus response window, stimulus at t=0.
passive_baseline_sec = 0.2     # pre-stimulus window (s) sliced before each sound
passive_record_sec   = 0.3     # post-stimulus window (s) sliced after each sound
passive_stim_dur_sec = 0.1     # shaded stimulus duration on the panels (s)
# Passive MOVEMENT (DLC) settings — used by the Whitenoise/Chords movement cells.
# MOVEMENT_ONSET_Z / MOVEMENT_BASELINE_WIN are also (re)defined in Section 3.1;
# the settings-cell copies ensure they exist in passive mode, where the Section-3
# cells don't run.
MOVEMENT_ONSET_Z = 3.0
# Per-epoch pre-onset baseline window (s) for the Vm@movement-onset ΔVm — same
# -1.0..-0.5 s convention as the spontaneous-lick analysis.
MOVEMENT_BASELINE_WIN = (-1.0, -0.5)
# Root holding <mouse>_GoodTracking/ DLC good-tracking .h5 files. Same default as
# Section 3.1's DLC_GOODTRACK_ROOT; editable in the GUI settings step. Kept on ONE
# line so the GUI's default-scanner captures the full path (a multi-line implicit
# string concat is only partially read and would break the GUI-editable field).
DLC_GOODTRACK_ROOT = r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace\Individual Folders\Mao-Ting\Go_NoGo\Metadata\NoTreatment"
# NOTE: the representative-cell selectors are NOT here — each passive
# representative step owns its own (wn_rep_* on the Whitenoise representative
# step, ch_rep_* on the Chords representative step) so you pick the cell to
# inspect ON that step, not in settings. See the representative cells below.


# Shared builder for the passive (Whitenoise / Chords) analyses. Defined here in
# the settings cell so BOTH passive cells can use it (each passive #%% cell runs
# on its own in the GUI; a helper defined in another analysis cell would be
# missing in passive mode). Passive sweeps carry NO behavioral outcome / lick /
# DLC — just a Vm response per stimulus LEVEL. For each cell we slice Vm epochs
# around every stimulus into its level bucket, then (a) POOL all trials across
# cells per level (ΔVm trace panels) and (b) keep one per-cell MEAN trace per
# level (heatmaps). Cell type is read from the sweep row (same as Section 1).
# Go-tone labels (TONE_MAP values) used to sub-split the Expert group in Chords.
GO_TONE_LABELS = ['5.6 kHz', '11 kHz']
_GO_TONE_CACHE = {}


def _tone_tag(tone):
    """Filesystem/figure-name-safe tag for a Go-tone label ('5.6 kHz' -> '5p6kHz')."""
    return str(tone).replace(' ', '').replace('.', 'p')


def _group_display(subgroup):
    """Human-readable form of a subgroup tag for FIGURE TITLES only.

    'Expert_5p6kHz' -> 'Expert, 5.6 kHz Go tone'; 'Naive' -> 'Naive'. Paths and
    file names keep the compact tag.
    """
    _s = str(subgroup)
    for _t in GO_TONE_LABELS:
        if _s == f"Expert_{_tone_tag(_t)}":
            return f"Expert, {_t} Go tone"
    return _s


def _passive_group_spec(cell_type, behavior_group, go_tone):
    """Canonical selected passive group used by all four population steps."""
    cell_type = str(cell_type).strip() or 'All'
    behavior_group = str(behavior_group).strip()
    go_tone = str(go_tone).strip() or 'All'
    if behavior_group not in ('Naive', 'Expert'):
        raise ValueError("Passive behavior group must be Naive or Expert")
    if go_tone not in ('All', *GO_TONE_LABELS):
        raise ValueError("Passive Go tone must be All, 5.6 kHz, or 11 kHz")
    return {'cell_type': cell_type, 'behavioral_group': behavior_group,
            'go_tone': go_tone}


def _passive_spec_label(spec, *, ignore_cell_type=False):
    parts = [] if ignore_cell_type else [str(spec['cell_type'])]
    parts.append(str(spec['behavioral_group']))
    if str(spec['go_tone']) != 'All':
        parts.append(f"{spec['go_tone']} Go tone")
    else:
        parts.append('all Go tones')
    return ', '.join(parts)


def _effective_passive_specs(group_a, group_b, plot_mode, *, lfp=False):
    """Return normalized A/B specs, collapsing LFP cell-type-only duplicates."""
    if plot_mode not in ('Group A only', 'Compare A vs B'):
        raise ValueError("plot mode must be 'Group A only' or 'Compare A vs B'")
    a = dict(group_a)
    b = None if plot_mode == 'Group A only' else dict(group_b)
    if b is not None:
        keys = ('behavioral_group', 'go_tone') if lfp else (
            'cell_type', 'behavioral_group', 'go_tone')
        if all(str(a[k]) == str(b[k]) for k in keys):
            if lfp:
                print("  LFP Group A/B differ only by ignored cell type; "
                      "plotting one LFP group.")
                b = None
            else:
                raise ValueError(
                    "Passive Group A and Group B selections are identical; "
                    "choose Group A only or change a selector.")
    return a, b


def _align_passive_pairs(means_a, ids_a, means_b, ids_b):
    """Keep exact shared identities in Group-A order for Wilcoxon."""
    by_b = {str(sample_id): trace
            for sample_id, trace in zip(ids_b, means_b)}
    paired_a, paired_b, shared = [], [], []
    for sample_id, trace in zip(ids_a, means_a):
        key = str(sample_id)
        if key in by_b:
            shared.append(key)
            paired_a.append(trace)
            paired_b.append(by_b[key])
    return paired_a, shared, paired_b, shared.copy()


def _validated_min_trials(value, name):
    """Return a positive integer trial threshold with a useful form error."""
    try:
        threshold = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if threshold < 1:
        raise ValueError(f"{name} must be at least 1")
    return threshold


def _minimum_trials_for_signal(signal, whole_cell_threshold):
    """Select the independent GoNoGo LFP or Whole-cell trial threshold."""
    if str(signal).strip().lower() == 'lfp':
        return _validated_min_trials(
            gonogo_lfp_min_trials, 'gonogo_lfp_min_trials')
    return _validated_min_trials(whole_cell_threshold, 'Whole-cell min_trials')


def _pool_passive_tone_movement_by_mouse(entries, min_trials):
    """Pool tone-aligned movement trials across cells to one mean per mouse.

    ``entries`` contains ``(behavior_subgroup, mouse_id, trials)`` tuples. Trials
    are combined within subgroup and mouse before eligibility is checked, so two
    cells with individually sub-threshold trial counts can jointly contribute
    one valid mouse-level sample.
    """
    threshold = _validated_min_trials(min_trials, 'movement min_trials')
    grouped = {}
    order = []
    for subgroup, mouse, trials in entries:
        key = (str(subgroup), str(mouse))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].extend(safe_array_list(trials))
    pooled = []
    for subgroup, mouse in order:
        trials = grouped[(subgroup, mouse)]
        if len(trials) < threshold:
            continue
        pooled.append((subgroup, mouse,
                       np.nanmean(np.vstack(trials), axis=0)))
    return pooled


def _resample_camera_epoch(epoch, native_fs, output_fs=CAM0_FS,
                           target_n=None):
    """Resample one native-camera epoch onto the common camera output grid.

    Detection and exclusion always happen at ``native_fs``.  Resampling is only
    for cross-recording pooling, where 100-Hz and 200-Hz epochs need a common
    length.  A separately interpolated validity mask preserves blink/missing
    spans as NaN instead of filling them with signal.
    """
    values = np.asarray(epoch, dtype=float).ravel()
    if values.size == 0:
        return values
    native_fs, output_fs = float(native_fs), float(output_fs)
    if native_fs <= 0 or output_fs <= 0:
        raise ValueError("camera sampling rates must be positive")
    n_out = (int(target_n) if target_n is not None else
             int(round(values.size * output_fs / native_fs)))
    if n_out <= 0:
        return np.asarray([], dtype=float)
    if n_out == values.size and np.isclose(native_fs, output_fs):
        return values.copy()
    x_old = np.arange(values.size, dtype=float) / native_fs
    x_new = np.arange(n_out, dtype=float) / output_fs
    valid = np.isfinite(values)
    if not valid.any():
        return np.full(n_out, np.nan)
    filled = np.interp(x_old, x_old[valid], values[valid])
    out = np.interp(x_new, x_old, filled)
    weight = np.interp(x_new, x_old, valid.astype(float))
    out[weight < 0.5] = np.nan
    return out


def _passive_epoch_window(xlim):
    """Return extraction pre/post windows that fully cover a requested xlim.

    The established 0.2 s pre-stimulus and 0.3 s post-stimulus windows remain
    the minimum. A wider display window expands extraction so axes never expose
    an empty region solely because the old fixed slice was shorter.
    """
    try:
        start, end = (float(xlim[0]), float(xlim[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("Passive xlim must contain two finite numbers") from exc
    if not np.isfinite(start) or not np.isfinite(end) or start >= end:
        raise ValueError("Passive xlim must be finite with start < end")
    pre = max(float(passive_baseline_sec), max(0.0, -start))
    post = max(float(passive_record_sec), max(0.0, end))
    return pre, post


def _mouse_go_tone(mouse):
    """The Go tone ('5.6 kHz' / '11 kHz') this mouse was trained on, or None.

    Go/NoGo tone assignment is COUNTERBALANCED per mouse, so the tone is a
    property of the MOUSE, not of a sweep. It is only recorded in the Bonsai
    'Go' state row of that mouse's **GoNoGo** sweeps (Sound ID 29/30 -> TONE_MAP);
    there is no metafile column for it, and passive (Chords / Whitenoise) sweeps
    carry chord/noise Sound IDs instead. So we look it up from the GoNoGo rows of
    `final_master_dataset`, which are present even when ANALYSIS_TYPE != 'gonogo'.

    Returns None when the mouse has no usable GoNoGo sweep (caller skips + logs).
    Cached per mouse — the scan reads a Bonsai frame per sweep.
    """
    _m = str(mouse)
    if _m in _GO_TONE_CACHE:
        return _GO_TONE_CACHE[_m]
    _tone = None
    _rows = final_master_dataset.loc[
        (final_master_dataset['Mouse_ID'].astype(str) == _m)
        & (final_master_dataset['Sweep_type'] == 'GoNoGo')]
    for _, _row in _rows.iterrows():
        _bon_raw = _row.get('Bonsai_StateTransitions')
        if _bon_raw is None:
            continue
        try:
            _bon = normalize_bonsai_dataframe(_bon_raw[0])
        except Exception:
            continue
        if 'Sound' not in _bon.columns or 'state_id' not in _bon.columns:
            continue
        _s = _bon.loc[_bon['state_id'] == 'Go', 'Sound'].dropna()
        if not len(_s):
            continue
        _cand = TONE_MAP.get(int(_s.iloc[0]))
        if _cand in GO_TONE_LABELS:
            _tone = _cand
            break
    _GO_TONE_CACHE[_m] = _tone
    return _tone


def _build_passive_dataset(sweep_type, extract_fn, level_labels,
                           cell_type=None, behavior_group=None, go_tone=None,
                           xlim=(-0.2, 0.3), min_trials=5,
                           pool_all_by_mouse=False, return_ids=False):
    """Build passive per-level Vm epochs from all sweeps of ``sweep_type``.

    Pass ``cell_type`` to restrict to one Cell_type. ``None``/``All`` includes
    every type; with ``pool_all_by_mouse=True`` their trials are combined before
    eligibility and one mouse becomes one statistical sample.

    Pass ``behavior_group`` ('Expert' / 'Naive') to restrict to one behavioral
    group; None includes every group. The group is derived per cell from the
    ``Group`` metadata column via ``classify_expertise`` — the SAME rule GoNoGo
    Section 2 uses — so passive and GoNoGo figures split identically. Cells whose
    Group classifies as 'Other' are dropped when a specific group is requested
    (matching GoNoGo, which only ever loops over Naive/Expert).

    Pass ``go_tone`` ('5.6 kHz' / '11 kHz') to further restrict to mice trained on
    that Go tone (see ``_mouse_go_tone``). Used by Chords to sub-split the Expert
    group. Mice with no derivable Go tone are skipped and named in the log.

    ``min_trials`` is applied independently within each stimulus level after all
    recordings belonging to the statistical sample have been pooled.

    Returns ``(level_trials, level_cell_means, cell_types, n_cells)``. The
    historical variable names are retained for caller compatibility; in LFP
    mode ``level_cell_means`` contains one pooled mean per ANIMAL and ``n_cells``
    is the number of contributing animals.

      level_trials     — {label: [trial arrays pooled across samples]}
      level_cell_means — {label: [one MEAN trace per cell/animal with trials]}
      cell_types       — sorted unique Cell_type strings seen
      n_cells          — number of samples contributing >=1 epoch to any level
    """
    from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
    _epoch_baseline, _epoch_record = _passive_epoch_window(xlim)
    _active_min_trials = _validated_min_trials(
        min_trials, f'{sweep_type} group min_trials')
    _pdata = final_master_dataset.loc[
        final_master_dataset['Sweep_type'] == sweep_type].reset_index(drop=True)
    _pdata = apply_exclusions(
        _pdata, label=f'Passive {sweep_type}',
        recording_type=('lfp' if is_lfp_recording else 'whole'))
    if (cell_type is not None and str(cell_type).casefold() != 'all'
            and not is_lfp_recording):
        _pdata = _pdata[_pdata['Cell_type'].astype(str).str.strip()
                        == str(cell_type).strip()].reset_index(drop=True)
    if behavior_group is not None:
        if 'Group' not in _pdata.columns:
            print(f"  [Passive {sweep_type}] no 'Group' column — cannot split by "
                  f"behavior group; returning 0 cells for {behavior_group}.")
            return ({lbl: [] for lbl in level_labels},
                    {lbl: [] for lbl in level_labels}, [], 0)
        _bg = _pdata['Group'].map(classify_expertise)
        _pdata = _pdata[_bg == str(behavior_group)].reset_index(drop=True)
    if go_tone is not None:
        # Go tone is a MOUSE property (counterbalanced), read from that mouse's
        # GoNoGo sweeps. Mice with no derivable tone are skipped and named.
        _tones = {str(m): _mouse_go_tone(m)
                  for m in _pdata['Mouse_ID'].dropna().unique()}
        _missing = sorted(m for m, t in _tones.items() if t is None)
        if _missing:
            print(f"  [Passive {sweep_type}] no derivable Go tone (no usable "
                  f"GoNoGo sweep) — skipping mice: {', '.join(_missing)}")
        _pdata = _pdata[_pdata['Mouse_ID'].astype(str).map(_tones)
                        == str(go_tone)].reset_index(drop=True)
    level_trials = {lbl: [] for lbl in level_labels}
    level_cell_means = {lbl: [] for lbl in level_labels}
    level_sample_ids = {lbl: [] for lbl in level_labels}
    cell_types = set()
    contributing = set()

    for _mouse in _pdata['Mouse_ID'].dropna().unique():
        _m_data = _pdata.loc[_pdata['Mouse_ID'] == _mouse].reset_index(drop=True)
        _sample_keys = ([None] if (is_lfp_recording or pool_all_by_mouse) else
                        list(_m_data['Cell_counter'].dropna().unique()))
        for _cc in _sample_keys:
            _c_data = (_m_data if _cc is None else
                       _m_data.loc[_m_data['Cell_counter'] == _cc].reset_index(
                           drop=True))
            if _c_data.empty:
                continue
            _ctype = ('LFP' if is_lfp_recording else
                      ('All' if _cc is None else
                       _c_data.iloc[0].get('Cell_type')))
            _sample_id = (str(_mouse) if _cc is None
                          else f"{_mouse}:{int(_cc)}")
            # Accumulate this sample's epochs per level across all of its
            # recordings/sweeps. In LFP mode the sample is the whole animal.
            _cell_by_level = {lbl: [] for lbl in level_labels}
            for _, _row in _c_data.drop_duplicates(
                    ['Cell_counter', 'Sweep_counter']).iterrows():
                _tt = continuous_trace_or_none(
                    _row.get('Trimmed_time'), min_samples=2)
                _vm = continuous_trace_or_none(_row.get('Sweep_ws_Vm'))
                _lfp = continuous_trace_or_none(_row.get('Sweep_ws_LFP'))
                _signal_raw = _lfp if is_lfp_recording else _vm
                if (_tt is None or _signal_raw is None):
                    continue
                try:
                    _trim = resolve_ws_trim(_tt, len(_signal_raw), ws_fs)
                except ValueError as _e:
                    print(f"  [Passive {sweep_type}] {_mouse} cell {_cc}: "
                          f"invalid Trimmed_time ({_e}); sweep skipped")
                    continue
                if is_lfp_recording:
                    _signal_clean = _signal_raw
                    # The passive extractor uses Vm for shared boundary checks;
                    # supply LFP as both the reference and the selected channel.
                    _ws_data = {'Vm': _signal_clean, 'LFP': _signal_clean}
                    _epoch_key = 'lfp'
                else:
                    # AP-clean Vm once per sweep; raw APs otherwise inflate both
                    # the per-cell mean and its across-cell SEM.
                    _signal_clean = remove_aps_and_interpolate(
                        _signal_raw, sampling_rate=ws_fs,
                        cell_type=str(_row.get('Cell_type', '') or ''))[0]
                    _ws_data = {'Vm': _signal_clean}
                    if _lfp is not None:
                        _ws_data['LFP'] = _lfp
                    _epoch_key = 'vm'
                _bon = _row.get('Bonsai_StateTransitions')
                if _bon is None:
                    continue
                _bon_pd = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bon_pd.columns:
                    continue
                _eps = extract_fn(
                    ws_data=_ws_data,
                    timeframe=[_trim.start_sec, _trim.stop_sec],
                    result_dict=_bon_pd, sampling_rate=ws_fs,
                    baseline=_epoch_baseline, record=_epoch_record)
                for _lbl in level_labels:
                    _signal_eps = (_eps.get(_lbl, {}).get(_epoch_key, [])
                                   if _lbl in _eps else [])
                    for _e in _signal_eps:
                        _cell_by_level[_lbl].append(np.asarray(_e, dtype=float))
            # Fold this sample's epochs into pooled + per-sample mean stores.
            # Thresholding happens only after all recordings belonging to an LFP
            # animal have been pooled.
            _has_any = False
            for _lbl in level_labels:
                _trials = _cell_by_level[_lbl]
                if len(_trials) < _active_min_trials:
                    continue
                _has_any = True
                level_trials[_lbl].extend(_trials)
                level_cell_means[_lbl].append(np.nanmean(np.vstack(_trials), axis=0))
                level_sample_ids[_lbl].append(_sample_id)
            if _has_any:
                contributing.add(
                    str(_mouse) if (is_lfp_recording or _cc is None)
                    else (str(_mouse), int(_cc)))
                if _cc is None and not is_lfp_recording:
                    cell_types.update(
                        str(v).strip() for v in
                        _c_data['Cell_type'].dropna().unique() if str(v).strip())
                elif _ctype:
                    cell_types.add(str(_ctype).strip())

    result = (level_trials, level_cell_means,
              sorted(cell_types), len(contributing))
    return (*result, level_sample_ids) if return_ids else result


def _passive_movement_analysis(sweep_type, level_labels, level_id_map, savedir,
                               onset_z=None, mov_ylim=None, vm_ylim=None,
                               mov_xlim=(-0.2, 0.5), vm_xlim=(-0.2, 0.5),
                               split_expert_by_go_tone=False,
                               qc_sample_spec='5', min_trials=5,
                               group_a=None, group_b=None,
                               plot_mode='Group A only',
                               timebin_test='None', bin_ms=50):
    """Passive movement analysis (DLC) for Whitenoise / Chords sweeps.

    ``onset_z`` — spontaneous movement-onset z threshold (Family B). Defaults to
    ``MOVEMENT_ONSET_Z``; the movement steps pass their own editable value.
    ``mov_ylim`` / ``mov_xlim`` — y/x-limits for the Family A movement-by-level
    panels. ``vm_ylim`` / ``vm_xlim`` — y/x-limits for the Family B ΔVm@onset
    panels. All editable on the movement step (like GoNoGo Section 3.2).

    Mirrors Sections 3.1 (build) + 3.2 (viz) but for PASSIVE sweeps and grouped by
    STIMULUS LEVEL instead of GoNoGo outcome. Self-contained (imports its own DLC
    deps) so it works in passive mode where the Section-3 cells don't run.

    Two families, matching 3.2:
      Family A — tone/stimulus-aligned movement (Pupil ΔZ / Whisker / Face),
                 one pooled mean per MOUSE, then mean±SEM across mice.
      Family B — ΔVm around spontaneous movement onsets (z = MOVEMENT_ONSET_Z,
                 tone-excluded), D1 vs D2 across cells + per-cell heatmap.

    Family A is split by BEHAVIOR GROUP and pools trials from every eligible cell
    belonging to the same mouse before applying the trial threshold. Family B is
    split by CELL TYPE x BEHAVIOR GROUP. The group comes from each cell's
    ``Group`` metadata via ``classify_expertise``; cells classifying as 'Other'
    are dropped.

    ``split_expert_by_go_tone`` (Chords) applies ONLY to Family A: further split
    its Expert mice by Go tone -> 'Expert_5p6kHz' / 'Expert_11kHz'. Family B
    always remains plain Naive/Expert, and cells with no derivable Go tone remain
    eligible there.

    ``qc_sample_spec`` is a nonnegative count or ``ALL``. Eligible cells with a
    matching DLC file are shuffled, and only that randomized subset is previewed;
    movement analysis still runs for every eligible cell. The calling cells keep
    the literal ``input()`` prompts used by both terminal and GUI execution.

    ``min_trials`` is owned by the calling movement step. Family A applies it per
    mouse and stimulus level after pooling cells; Family B applies it per cell
    (Whole-cell) or animal after pooling all LFP recordings.

    ``level_id_map``: {Sound ID -> level label} for this sweep type
    (config.DB_MAP or config.CHORD_MAP). ``savedir``: output folder.
    """
    import glob as _g
    from sippylab_analysis import (DLCQCRunner, signal_epochs_by_outcome,
                                   vm_around_onsets, spontaneous_movement_events,
                                   directional_pupil_onsets, analyze_dlc_sweep,
                                   pick_cam0_video, filter_onsets_clean_baseline,
                                   estimate_cam_ws_alignment)
    from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
    _video_cols = [c for c in final_master_dataset.columns if 'video' in c.lower()]

    _onset_z = float(onset_z) if onset_z is not None else float(MOVEMENT_ONSET_Z)
    _active_min_trials = _validated_min_trials(
        min_trials, f'{sweep_type} movement min_trials')
    _pdata = final_master_dataset.loc[
        final_master_dataset['Sweep_type'] == sweep_type].reset_index(drop=True)
    _pdata = apply_exclusions(
        _pdata, label=f'Passive movement {sweep_type}',
        recording_type=('lfp' if is_lfp_recording else 'whole'))
    if _pdata.empty:
        print(f"  [{sweep_type} movement] no {sweep_type} sweeps in dataset — skip")
        return {'tracking_found': 0, 'recordings_analyzed': 0,
                'family_a_traces': 0, 'family_b_traces': 0,
                'figures_generated': 0}
    print(f"  [{sweep_type} movement] DLC root: {DLC_GOODTRACK_ROOT}")

    _OTHER = [s for s in ('GoNoGo', 'Whitenoise', 'Chords') if s != sweep_type]

    def _find_h5(mouse, cell):
        """Locate <mouse>_GoodTracking/<mouse>_cell<N>_<sweep_type>_*.h5.

        Same rule as Section 3.1's _find_dlc_h5: prefer the exact sweep-type
        token; else a legacy (no sweep-type) file; NEVER a different sweep's file.
        """
        folder = os.path.join(DLC_GOODTRACK_ROOT, f"{mouse}_GoodTracking")
        if not os.path.isdir(folder):
            return None, f"no folder {os.path.basename(folder)}"
        cand = _g.glob(os.path.join(
            folder, f"{mouse}_cell{int(cell)}_{sweep_type}_*.h5"))
        if cand:
            return cand[0], "ok"
        allc = _g.glob(os.path.join(folder, f"{mouse}_cell{int(cell)}_*.h5"))
        if not allc:
            return None, f"no {mouse}_cell{int(cell)}_*.h5 in folder"
        legacy = [c for c in allc
                  if not any(f"_{s}_" in os.path.basename(c) for s in _OTHER)]
        if legacy:
            return legacy[0], "legacy (no sweep token)"
        return None, (f"only other-sweep files found "
                      f"({[os.path.basename(x) for x in allc]})")

    _qc_candidates = []
    for _, _qc_row in _pdata.dropna(
            subset=['Mouse_ID', 'Cell_counter']).drop_duplicates(
                ['Mouse_ID', 'Cell_counter']).iterrows():
        _qc_key = (str(_qc_row['Mouse_ID']), int(_qc_row['Cell_counter']))
        if _find_h5(*_qc_key)[0]:
            _qc_candidates.append(_qc_key)
    _qc_selected_order = randomized_qc_subset(
        _qc_candidates, qc_sample_spec)
    _qc_selected = set(_qc_selected_order)
    print(f"  [{sweep_type} QC] randomized preview selection: "
          + (", ".join(f"{m} cell {c}" for m, c in _qc_selected_order)
             if _qc_selected_order else "none"))

    _n_found = _n_ok = 0

    # Analysis runs for every eligible cell; only the randomized subset previews.
    _qc = DLCQCRunner() if DLCQCRunner is not None else None

    # Per-signal, per-level tone-aligned movement. Raw trials remain grouped by
    # source cell here and are pooled across all cells of a mouse after the loop.
    _sig_cols = {'Pupil': 'Z-score_DiameterChange_signed',
                 'Whisker': 'Z-score_Distance', 'Face': 'Z-score_Distance'}
    _sig_df = {'Pupil': 'pupil_df', 'Whisker': 'whisker_df', 'Face': 'face_df'}
    group_a = group_a or _passive_group_spec('All', 'Naive', 'All')
    group_b = group_b or _passive_group_spec('All', 'Expert', 'All')
    group_a, group_b = _effective_passive_specs(
        group_a, group_b, plot_mode, lfp=bool(is_lfp_recording))
    _need_go_tone = any(
        spec is not None and spec.get('go_tone') != 'All'
        for spec in (group_a, group_b))
    _missing_go_tone_mice = set()

    # Entries retain cell identity and raw trials until the selected Group A/B
    # views are materialized. This lets All pool within mouse before thresholding
    # without re-reading tracking data.
    famA = {sig: {lbl: [] for lbl in level_labels} for sig in _sig_cols}
    _FAMB_SIGS = ('PupilDilation', 'PupilConstriction', 'Whisker', 'Face')
    famB = {s: [] for s in _FAMB_SIGS}

    # The slice window around each event must COVER whatever xlim the user asked
    # for, otherwise the trace looks "cut" (data doesn't reach the panel edges).
    # Derive it from the widest requested view across both families (with a small
    # margin), so setting a wider xlim automatically extracts more trace.
    _xlims = [x for x in (mov_xlim, vm_xlim) if x]
    _lo = min((float(x[0]) for x in _xlims), default=-0.2)
    _hi = max((float(x[1]) for x in _xlims), default=0.5)
    _mov_baseline = max(0.2, -_lo)   # seconds sliced BEFORE each event
    _mov_record = max(0.5, _hi)      # seconds sliced AFTER each event
    # Family B ΔVm baselines to a -1.0..-0.5 s PRE-ONSET window (same as the
    # spontaneous-lick analysis), so its clip must reach >= 1.0 s before the
    # onset regardless of the view xlim. Its own pre window is used for BOTH the
    # slice and the plot time-axis so the two stay consistent.
    _famB_baseline = max(_mov_baseline, 1.0)
    for _m in _pdata['Mouse_ID'].dropna().unique():
        for _c in _pdata.loc[_pdata['Mouse_ID'] == _m,
                             'Cell_counter'].dropna().unique():
            _h5, _why = _find_h5(str(_m), int(_c))
            if not _h5:
                print(f"  [{sweep_type} movement] {_m} cell {int(_c)}: "
                      f"no tracking ({_why})")
                continue
            _n_found += 1
            print(f"  [{sweep_type} movement] {_m} cell {int(_c)}: "
                  f"{os.path.basename(_h5)}")
            _sw = _pdata[(_pdata['Mouse_ID'] == _m)
                         & (_pdata['Cell_counter'] == _c)].iloc[0]
            _bon_raw = _sw.get('Bonsai_StateTransitions')
            if _bon_raw is None:
                print(f"      skip: no Bonsai_StateTransitions")
                continue
            _bon = normalize_bonsai_dataframe(_bon_raw[0])
            if 'Sound' not in _bon.columns:
                print(f"      skip: no 'Sound' column in Bonsai")
                continue
            # The movement trace is on the camera clock but tone exclusion and
            # Vm slicing are on the WaveSurfer clock. Recover THIS passive
            # sweep's origin shift from its timestamp-aligned metadata; never
            # substitute zero, which moves events by seconds on real data.
            try:
                _alignment = estimate_cam_ws_alignment(_bon, ws_fs=ws_fs)
            except ValueError as _e:
                print(f"      skip: cannot align camera to WaveSurfer ({_e})")
                continue
            _cam_fs = _alignment.cam_fs
            _ctype = ('LFP' if is_lfp_recording else
                      str(_sw.get('Cell_type', '')).strip())
            # Behavior group (Expert / Naive) from the cell's Group metadata, the
            # same rule GoNoGo uses. 'Other' can't be plotted in either group, so
            # skip before the expensive DLC read.
            _bgroup = classify_expertise(_sw.get('Group'))
            if _bgroup not in ('Expert', 'Naive'):
                print(f"      skip: behavior group {_bgroup!r} "
                      f"(Group={_sw.get('Group')!r}) is neither Expert nor Naive")
                continue
            _gt = _mouse_go_tone(_m) if _need_go_tone else None
            if _need_go_tone and _gt is None:
                _missing_go_tone_mice.add(str(_m))
            try:
                _df_dlc_full = pd.read_hdf(_h5)
            except Exception as _e:
                print(f"      skip: cannot read DLC data ({_e})")
                continue
            _ws_lengths = []
            for _trace_col in ('Sweep_ws_Vm', 'Sweep_ws_LFP', 'Sweep_ws_licks'):
                _trace = continuous_trace_or_none(
                    _sw.get(_trace_col), min_samples=2)
                if _trace is not None:
                    _ws_lengths.append(len(_trace))
            if not _ws_lengths:
                print("      skip: no WaveSurfer trace available for Trimmed_time")
                continue
            try:
                _ws_trim = resolve_ws_trim(
                    _sw.get('Trimmed_time'), max(_ws_lengths), ws_fs)
                _cam_trim = resolve_camera_trim(
                    _ws_trim, _alignment, len(_df_dlc_full))
            except ValueError as _e:
                print(f"      skip: invalid retained interval ({_e})")
                continue
            _cam_ws_offset = _cam_trim.local_offset_ws
            _df_dlc = _df_dlc_full.iloc[
                _cam_trim.start_frame:_cam_trim.stop_frame].reset_index(drop=True)
            _bon = event_rows_in_trim(
                _bon, _ws_trim, cam_start=_cam_trim.start_frame,
                cam_stop=_cam_trim.stop_frame)
            print(f"      [align] {_cam_fs:.3f} Hz, "
                  f"slope={_alignment.slope_ws_per_frame:.6f} ws/frame, "
                  f"residual p95={_alignment.residual_p95_ws:.1f} ws")
            print(f"      [trim] ws={_ws_trim.start_sample}:{_ws_trim.stop_sample} "
                  f"cam={_cam_trim.start_frame}:{_cam_trim.stop_frame}")
            # Passive stimulus events (Wavesurfer samples) + their level labels.
            _ev = _bon.dropna(subset=['Wavesurfer', 'Sound'])
            _ev_ws = _ev['Wavesurfer'].astype(float).tolist()
            _ev_lbl = [level_id_map.get(int(s)) for s in _ev['Sound']]
            _sound_ws = [w for w, l in zip(_ev_ws, _ev_lbl) if l is not None]
            # True per-event CAMERA frames (video-aligned) so QC overlays sit on
            # the same clock as the movement traces + video (WS clock is offset).
            _sound_cam = None
            if 'cam0_index' in _ev.columns:
                _valid = _ev['Sound'].map(
                    lambda s: level_id_map.get(int(s)) is not None)
                _stim = _ev.loc[_valid]
                _ratio = ws_fs / _cam_fs
                _sound_cam = [
                    (float(_r['cam0_index'])
                     if pd.notna(_r['cam0_index'])
                     else (float(_r['Wavesurfer']) - _cam_ws_offset) / _ratio)
                    for _, _r in _stim.iterrows()]
            # Behavior overlay for the QC (include cam0_index so events align to
            # the camera clock, mirroring Section 3.1). Drop non-trial rows.
            _drop_states = {'Lick', 'ManualReward', 'ITIProlonged',
                            'Joystick', 'Annotation'}
            _qc_cols = (['Wavesurfer', 'cam0_index', 'state_id']
                        if 'cam0_index' in _bon.columns
                        else ['Wavesurfer', 'state_id'])
            _beh_df = None
            if 'state_id' in _bon.columns:
                _beh_df = _bon[_qc_cols].copy()
                _beh_df = _beh_df[~_beh_df['state_id'].isin(_drop_states)]
            # Resolve this sweep's cam0 video, matched to the DLC h5 stem so the
            # video panel shows the EXACT sweep's recording (same as Section 3.1).
            _dlc_stem = os.path.splitext(os.path.basename(_h5))[0]
            _vname = _sw.get('Video_name')
            if _vname is None:
                for _vc in _video_cols:
                    if _vc in _sw and _sw.get(_vc) is not None:
                        _vname = _sw.get(_vc); break
            try:
                _cam0_video = pick_cam0_video(_vname, prefer_stem=_dlc_stem)
            except Exception:
                _cam0_video = None
            if _cam0_video and not os.path.exists(_cam0_video):
                print(f"      cam0 video not on disk: {_cam0_video}")
                _cam0_video = None
            elif _cam0_video:
                print(f"      QC video -> {os.path.basename(_cam0_video)}")
            else:
                print(f"      no cam0 video resolved; QC uses 3-panel layout")
            try:
                if _qc is not None:
                    # Analyze every cell, but preview only the randomized QC
                    # sample. Same Section 3.1 layout: video + tracking + overlays
                    # + detected movement onsets marked on each panel.
                    _res = _qc.analyze(_df_dlc, _sound_ws,
                                       behavior_df=_beh_df,
                                       cell_id=f"{_m} cell {int(_c)} ({sweep_type})",
                                       video_path=_cam0_video,
                                       tone_cam_frames=_sound_cam,
                                       cam_fs=_cam_fs, ws_fs=ws_fs,
                                       offset=_cam_ws_offset,
                                       video_frame_offset=_cam_trim.start_frame,
                                       preview=(str(_m), int(_c)) in _qc_selected)
                else:
                    _res = analyze_dlc_sweep(
                        _df_dlc, _sound_ws, tone_cam_frames=_sound_cam,
                        cam_fs=_cam_fs, ws_fs=ws_fs,
                        offset=_cam_ws_offset)
            except Exception as _e:
                print(f"  [{sweep_type} movement] {_m} c{_c}: DLC failed ({_e})")
                continue

            # ---- Family A: movement sliced around each stimulus, by level ----
            for _sig, _col in _sig_cols.items():
                _mdf = _res.get(_sig_df[_sig])
                if _mdf is None or _col not in _mdf.columns:
                    continue
                _trace = _mdf[_col].to_numpy(dtype=float)
                # Match the GoNoGo tone-aligned pupil path: closed-eye samples
                # are missing observations, not zero pupil change. Mask them
                # before baseline subtraction so neither the baseline nor the
                # across-trial/cell mean is biased toward zero. Whisker/face
                # have no eye-closure mask and are left unchanged.
                if _sig == 'Pupil' and 'eye_closed' in _mdf.columns:
                    _closed = _mdf['eye_closed'].to_numpy(dtype=bool)
                    if len(_closed) != len(_trace):
                        raise ValueError(
                            f"{sweep_type} pupil eye_closed length "
                            f"{len(_closed)} != trace length {len(_trace)}")
                    _trace = _trace.copy()
                    _trace[_closed] = np.nan
                # Camera-clock trace: prefer each event's aligned cam0 frame. If
                # one row lacks it, invert the sweep's measured offset; never use
                # the zero-origin ws/ratio conversion. Slice ±window in frames.
                _by_level = {lbl: [] for lbl in level_labels}
                _cam = (_ev['cam0_index'].astype(float).tolist()
                        if 'cam0_index' in _ev.columns else None)
                for _i, (_w, _lbl) in enumerate(zip(_ev_ws, _ev_lbl)):
                    if _lbl is None:
                        continue
                    _cam_i = _cam[_i] if _cam is not None else np.nan
                    _f = (_cam_i if np.isfinite(_cam_i) else
                          (_w - _cam_ws_offset) / (ws_fs / _cam_fs))
                    _pre_n = int(round(_mov_baseline * _cam_fs))
                    _post_n = int(round(_mov_record * _cam_fs))
                    _f = int(round(_f))
                    _f0 = _f - _pre_n
                    _f1 = _f + _post_n + 1
                    if _f0 < 0 or _f1 > len(_trace):
                        continue
                    _seg = _trace[_f0:_f1]
                    _base_seg = _seg[:_pre_n]
                    # Same as signal_epochs_by_outcome (GoNoGo): an epoch with
                    # no open-eye baseline cannot be baseline-corrected.
                    if not np.isfinite(_base_seg).any():
                        continue
                    _base = np.nanmean(_base_seg)
                    _by_level[_lbl].append(_resample_camera_epoch(
                        _seg - _base, _cam_fs,
                        target_n=int(round(
                            (_mov_baseline + _mov_record) * CAM0_FS)) + 1))
                for _lbl in level_labels:
                    # Defer thresholding and averaging until trials from every
                    # cell in this mouse have been combined.
                    if _by_level[_lbl]:
                        famA[_sig][_lbl].append({
                            'cell_type': _ctype,
                            'behavior_group': _bgroup,
                            'go_tone': _gt,
                            'mouse_id': str(_m),
                            'cell_counter': int(_c),
                            'trials': _by_level[_lbl],
                        })

            # ---- Family B: selected signal around spontaneous onsets ----
            _signal_raw = continuous_trace_or_none(
                _sw.get(primary_trace_column))
            if _signal_raw is None:
                continue
            _signal_raw = np.asarray(_signal_raw, dtype=float)[
                _ws_trim.start_sample:min(_ws_trim.stop_sample,
                                          len(_signal_raw))]
            _signal_clean = (_signal_raw if is_lfp_recording else
                             remove_aps_and_interpolate(
                                 _signal_raw,
                                 sampling_rate=ws_fs, cell_type=_ctype)[0])
            try:
                _pdir = directional_pupil_onsets(
                    _res['pupil_df'], _sound_ws, threshold=_onset_z,
                    cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
                _, _, _wh = spontaneous_movement_events(
                    _df_dlc, 'Whisker_1', _sound_ws, threshold=_onset_z,
                    cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
                _, _, _fa = spontaneous_movement_events(
                    _df_dlc, 'face_2', _sound_ws, threshold=_onset_z,
                    cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
            except Exception as _e:
                print(f"  [{sweep_type} movement] {_m} c{_c}: onset detect "
                      f"failed ({_e})")
                continue
            _onsets = {'PupilDilation': _pdir['dilation_ws_indices'],
                       'PupilConstriction': _pdir['constriction_ws_indices'],
                       'Whisker': _wh, 'Face': _fa}
            # Drop onsets whose -1..-0.5 s baseline window contains ANOTHER onset
            # of the SAME signal (contaminates the per-epoch pre-onset baseline).
            for _sk in list(_onsets):
                _onsets[_sk] = complete_event_indices(
                    _onsets[_sk], _ws_trim,
                    pre_sec=_famB_baseline, post_sec=_mov_record)
                _onsets[_sk] = filter_onsets_clean_baseline(
                    _onsets[_sk], baseline_window=MOVEMENT_BASELINE_WIN,
                    ws_fs=ws_fs)
            for _s, _on in _onsets.items():
                # ΔVm baselined PER EPOCH to the -1.0..-0.5 s pre-onset window
                # (MOVEMENT_BASELINE_WIN), same as GoNoGo Section 3.1 + the lick
                # analysis. _famB_baseline (>=1.0 s) makes the clip reach back far
                # enough for that window.
                _local_onsets = [int(o) - _ws_trim.start_sample for o in _on]
                _eps = vm_around_onsets(_signal_clean, _local_onsets,
                                        baseline_sec=_famB_baseline,
                                        record_sec=_mov_record, ws_fs=ws_fs,
                                        delta=True,
                                        baseline_window=MOVEMENT_BASELINE_WIN)
                if _eps:
                    famB[_s].append({
                        'cell_type': _ctype,
                        'behavior_group': _bgroup,
                        'go_tone': _gt,
                        'mouse_id': str(_m),
                        'cell_counter': int(_c),
                        'trials': [np.asarray(e, float) for e in _eps],
                    })
            _n_ok += 1

    # Summary so "nothing appeared" is never a mystery. These are raw
    # identity-bearing entry counts; selected eligible sample counts are saved
    # beside each figure below.
    _famA_mice = sum(len(famA[s][l]) for s in _sig_cols for l in level_labels)
    _famB_cells = sum(len(v) for v in famB.values())
    if _missing_go_tone_mice:
        print(f"  [{sweep_type} movement] no derivable Go tone; specific-tone "
              "groups skip mice: " + ", ".join(sorted(_missing_go_tone_mice)))
    print(f"  [{sweep_type} movement] tracking found for {_n_found} "
          f"recording(s), "
          f"analyzed {_n_ok}; Family A mouse traces={_famA_mice}, "
          f"Family B traces={_famB_cells}")
    if _n_found == 0:
        print(f"  [{sweep_type} movement] NO tracking files matched "
              f"'<mouse>_cell<N>_{sweep_type}_*.h5' under {DLC_GOODTRACK_ROOT}. "
              f"Check DLC_GOODTRACK_ROOT (settings step) and the sweep-type token "
              f"in the filenames.")
        for _m, _c in _pdata[['Mouse_ID', 'Cell_counter']].dropna().drop_duplicates().itertuples(index=False):
            print("      required: " + os.path.join(
                DLC_GOODTRACK_ROOT, f"{_m}_GoodTracking",
                f"{_m}_cell{int(_c)}_{sweep_type}_*.h5"))

    lfp = bool(is_lfp_recording)
    label_a = _passive_spec_label(group_a, ignore_cell_type=lfp)
    label_b = (_passive_spec_label(group_b, ignore_cell_type=lfp)
               if group_b is not None else None)
    # The analysis root already identifies recording type/region. Group details
    # belong in the compact filename, not another long UNC-path directory.
    selected_dir = savedir
    os.makedirs(selected_dir, exist_ok=True)

    def _materialize(entries, spec, *, force_mouse):
        return pool_passive_entries(
            entries, spec, min_trials=_active_min_trials,
            force_mouse=force_mouse, ignore_cell_type=lfp,
            animal_unit=lfp)

    def _prepare_two(a_result, b_result, requested_test):
        if b_result is None:
            return a_result, None, 'None'
        effective = str(requested_test)
        if a_result['unit'] != b_result['unit']:
            print(f"  [{sweep_type} movement] Group A uses "
                  f"{a_result['unit']}s while Group B uses {b_result['unit']}s; "
                  "plotting without inferential statistics.")
            effective = 'None'
        if effective == 'Wilcoxon':
            a_means, a_ids, b_means, b_ids = _align_passive_pairs(
                a_result['means'], a_result['sample_ids'],
                b_result['means'], b_result['sample_ids'])
            if not a_ids:
                raise ValueError(
                    f"{sweep_type} movement Wilcoxon has no exact shared "
                    "sample identities")
            a_result = {**a_result, 'means': a_means, 'sample_ids': a_ids}
            b_result = {**b_result, 'means': b_means, 'sample_ids': b_ids}
        return a_result, b_result, effective

    def _save_selected_panel(family, signal_name, level_order, a_by_level,
                             b_by_level, *, fs, baseline, record, xlim, ylim,
                             ylabel, stim_duration, stim_colors=None):
        nonlocal _figures_generated
        a_means, a_ids, b_means, b_ids = {}, {}, {}, {}
        effective_tests = set()
        sample_rows = []
        sample_ids_a, sample_ids_b = set(), set()
        for level in level_order:
            a_result = a_by_level[level]
            b_result = b_by_level[level] if b_by_level is not None else None
            a_result, b_result, effective = _prepare_two(
                a_result, b_result, timebin_test)
            effective_tests.add(effective)
            a_means[level] = a_result['means']
            a_ids[level] = a_result['sample_ids']
            sample_ids_a.update(str(value)
                                for value in a_result['sample_ids'])
            for sample_id, count in zip(a_result['sample_ids'],
                                        a_result['trial_counts']):
                sample_rows.append({
                    'Family': family, 'Signal': signal_name, 'Level': level,
                    'Panel': 'Group A', 'Sample_ID': sample_id,
                    'Sample_Unit': a_result['unit'], 'Trial_Count': count})
            if b_result is not None:
                b_means[level] = b_result['means']
                b_ids[level] = b_result['sample_ids']
                sample_ids_b.update(str(value)
                                    for value in b_result['sample_ids'])
                for sample_id, count in zip(b_result['sample_ids'],
                                            b_result['trial_counts']):
                    sample_rows.append({
                        'Family': family, 'Signal': signal_name, 'Level': level,
                        'Panel': 'Group B', 'Sample_ID': sample_id,
                        'Sample_Unit': b_result['unit'], 'Trial_Count': count})
        if not any(a_means[level] for level in level_order):
            print(f"  [{sweep_type} movement] {family} {signal_name}: "
                  "Group A has no eligible samples — skip")
            return
        if b_by_level is not None and not any(
                b_means.get(level, []) for level in level_order):
            print(f"  [{sweep_type} movement] {family} {signal_name}: "
                  "Group B has no eligible samples — skip")
            return
        effective_test = ('None' if 'None' in effective_tests
                          else next(iter(effective_tests), 'None'))
        family_folder = ('TA' if family == 'Tone_aligned' else 'On')
        family_dir = os.path.join(selected_dir, family_folder)
        os.makedirs(family_dir, exist_ok=True)
        base = passive_movement_output_base(
            sweep_type, family, signal_name, group_a, len(sample_ids_a),
            group_b, (len(sample_ids_b) if group_b is not None else None),
            lfp=lfp)
        pvalues = plot_passive_level_panels(
            a_means, level_order, fs=fs, baseline_sec=baseline,
            record_sec=record, stim_dur_sec=stim_duration, xlim=xlim,
            ylim=ylim, ylabel=ylabel,
            unit=next(iter(a_by_level.values()))['unit'],
            level_traces_b=(b_means if b_by_level is not None else None),
            label_a=label_a, label_b=(label_b or 'Group B'),
            unit_b=(next(iter(b_by_level.values()))['unit']
                    if b_by_level is not None else None),
            timebin_test=effective_test, pval_bin_ms=int(bin_ms),
            stim_colors=stim_colors,
            title=(f"{sweep_type} {family} {signal_name} — {label_a}"
                   + (f" vs {label_b}" if label_b else '')),
            save_dir=family_dir, save_name_base=base,
            preview=preview_figures, **SAVE_KW)
        pvalue_base = path_safe_output_base(
            family_dir, base + '_pvals', extension='.csv')
        pvalues.to_csv(os.path.join(family_dir, pvalue_base + '.csv'),
                       index=False)
        samples_base = path_safe_output_base(
            family_dir, base + '_samples', extension='.csv')
        pd.DataFrame(sample_rows).to_csv(
            os.path.join(family_dir, samples_base + '.csv'), index=False)
        _figures_generated += 1

    _figures_generated = 0
    for _sig in _sig_cols:
        a_by_level = {level: _materialize(
            famA[_sig][level], group_a, force_mouse=True)
            for level in level_labels}
        b_by_level = ({level: _materialize(
            famA[_sig][level], group_b, force_mouse=True)
            for level in level_labels} if group_b is not None else None)
        _save_selected_panel(
            'Tone_aligned', _sig, level_labels, a_by_level, b_by_level,
            fs=CAM0_FS, baseline=_mov_baseline, record=_mov_record,
            xlim=mov_xlim, ylim=mov_ylim, ylabel=f'{_sig} (z)',
            stim_duration=passive_stim_dur_sec)

    for _sig in _FAMB_SIGS:
        a_result = _materialize(famB[_sig], group_a, force_mouse=False)
        b_result = (_materialize(famB[_sig], group_b, force_mouse=False)
                    if group_b is not None else None)
        _save_selected_panel(
            'Signal_at_onset', _sig, [_sig], {_sig: a_result},
            ({_sig: b_result} if b_result is not None else None),
            fs=ws_fs, baseline=_famB_baseline, record=_mov_record,
            xlim=vm_xlim, ylim=vm_ylim, ylabel=primary_delta_label,
            stim_duration=0.0)
    if _figures_generated:
        print(f"✅ {sweep_type} movement analysis generated "
              f"{_figures_generated} figure(s) under: {savedir}")
    else:
        print(f"⛔ {sweep_type} movement generated NO Family A/B figures. "
              "Review the tracking-file and trace-count messages above.")
    return {'tracking_found': _n_found, 'recordings_analyzed': _n_ok,
            'family_a_traces': _famA_mice, 'family_b_traces': _famB_cells,
            'figures_generated': _figures_generated,
            'group_a': group_a, 'group_b': group_b,
            'save_dir': selected_dir}


def _run_passive_lfp_groups(sweep_type, extract_fn, level_labels,
                            folder_name, stim_colors, subgroups,
                            *, xlim, lfp_ylim, lfp_heatmap_vlim, min_trials,
                            ncols=None):
    """Run passive panels/heatmaps for the selected LFP region and animals."""
    epoch_baseline, epoch_record = _passive_epoch_window(xlim)
    for lfp_region in _lfp_regions:
        with _lfp_analysis_context(lfp_region):
            for subgroup, behavior_group, go_tone in subgroups:
                display_group = _group_display(subgroup)
                save_dir = os.path.join(
                    analysis_folder, folder_name, 'LFP', subgroup)
                _, means, _, n_animals = _build_passive_dataset(
                    sweep_type, extract_fn, level_labels,
                    behavior_group=behavior_group, go_tone=go_tone,
                    xlim=xlim, min_trials=min_trials)
                print(f"{sweep_type} LFP {lfp_region} / {subgroup}: "
                      f"{n_animals} animal(s)")
                if not n_animals:
                    continue
                os.makedirs(save_dir, exist_ok=True)
                layout_kw = {'ncols': ncols} if ncols is not None else {}
                plot_passive_level_panels(
                    means, level_labels, fs=ws_fs,
                    baseline_sec=epoch_baseline, record_sec=epoch_record,
                    stim_dur_sec=passive_stim_dur_sec, xlim=xlim,
                    ylim=lfp_ylim, ylabel='ΔLFP (µV)', unit='animal',
                    stim_colors=stim_colors,
                    title=(f'{sweep_type} ({lfp_region} LFP, {display_group}) '
                           '— ΔLFP by level (mean±SEM across animals)'),
                    save_dir=save_dir,
                    save_name_base=(f'{sweep_type}_LFP_{lfp_region}_'
                                    f'{subgroup}_group_n{n_animals}'),
                    preview=preview_figures, **layout_kw, **SAVE_KW)
                plot_passive_level_heatmaps(
                    means, level_labels, fs=ws_fs,
                    baseline_sec=epoch_baseline, record_sec=epoch_record,
                    xlim=xlim,
                    vmin=(lfp_heatmap_vlim[0]
                          if lfp_heatmap_vlim is not None else None),
                    vmax=(lfp_heatmap_vlim[1]
                          if lfp_heatmap_vlim is not None else None),
                    cbar_label='ΔLFP (µV)',
                    row_unit='animal',
                    sort_window=(0.0, passive_stim_dur_sec),
                    title=(f'{sweep_type} ({lfp_region} LFP, {display_group}) '
                           '— per-animal ΔLFP heatmap by level'),
                    save_dir=save_dir,
                    save_name_base=(f'{sweep_type}_LFP_{lfp_region}_'
                                    f'{subgroup}_heatmap_n{n_animals}'),
                    preview=preview_figures, **layout_kw, **SAVE_KW)


def _run_selected_passive_group(sweep_type, extract_fn, level_labels,
                                folder_name, stim_colors, group_a, group_b,
                                plot_mode, timebin_test, bin_ms, *, xlim,
                                trace_ylim, heatmap_vlim, min_trials,
                                ncols=None):
    """Run one selected passive response group or A/B comparison."""
    lfp = bool(is_lfp_recording)
    group_a, group_b = _effective_passive_specs(
        group_a, group_b, plot_mode, lfp=lfp)

    def _materialize(spec):
        selected_type = str(spec['cell_type'])
        result = _build_passive_dataset(
            sweep_type, extract_fn, level_labels,
            cell_type=(None if lfp or selected_type.casefold() == 'all'
                       else selected_type),
            behavior_group=spec['behavioral_group'],
            go_tone=(None if spec['go_tone'] == 'All' else spec['go_tone']),
            xlim=xlim, min_trials=min_trials,
            pool_all_by_mouse=(lfp or selected_type.casefold() == 'all'),
            return_ids=True)
        _trials, means, _types, count, ids = result
        unit = ('animal' if lfp else
                ('mouse' if selected_type.casefold() == 'all' else 'cell'))
        return {'means': means, 'ids': ids, 'count': count, 'unit': unit}

    selected_a = _materialize(group_a)
    selected_b = _materialize(group_b) if group_b is not None else None
    if not any(selected_a['means'][level] for level in level_labels):
        raise ValueError(
            f"{sweep_type} Group A has no minimum-trial-eligible samples")
    if (selected_b is not None
            and not any(selected_b['means'][level] for level in level_labels)):
        raise ValueError(
            f"{sweep_type} Group B has no minimum-trial-eligible samples")

    effective_test = str(timebin_test)
    if selected_b is None:
        effective_test = 'None'
    elif selected_a['unit'] != selected_b['unit']:
        print(f"  [{sweep_type}] Group A uses {selected_a['unit']}s while "
              f"Group B uses {selected_b['unit']}s; plotting without "
              "inferential statistics.")
        effective_test = 'None'

    means_a = {level: list(selected_a['means'][level]) for level in level_labels}
    ids_a = {level: list(selected_a['ids'][level]) for level in level_labels}
    means_b = ({level: list(selected_b['means'][level]) for level in level_labels}
               if selected_b is not None else None)
    ids_b = ({level: list(selected_b['ids'][level]) for level in level_labels}
             if selected_b is not None else None)
    if selected_b is not None and effective_test == 'Wilcoxon':
        shared_any = False
        for level in level_labels:
            means_a[level], ids_a[level], means_b[level], ids_b[level] = \
                _align_passive_pairs(
                    means_a[level], ids_a[level], means_b[level], ids_b[level])
            shared_any = shared_any or bool(ids_a[level])
        if not shared_any:
            raise ValueError(
                f"{sweep_type} Wilcoxon has no exact shared sample identities")

    label_a = _passive_spec_label(group_a, ignore_cell_type=lfp)
    label_b = (_passive_spec_label(group_b, ignore_cell_type=lfp)
               if group_b is not None else None)
    # Keep this directory shallow. The group identity and sample count live in
    # the compact filename, avoiding Windows/UNC path failures on the lab share.
    # ``analysis_folder`` already ends in Whole_cell or LFP/<region>.
    save_dir = os.path.join(analysis_folder, folder_name)
    os.makedirs(save_dir, exist_ok=True)
    base = passive_group_output_base(
        sweep_type, group_a, selected_a['count'], group_b,
        (selected_b['count'] if selected_b is not None else None), lfp=lfp)
    epoch_baseline, epoch_record = _passive_epoch_window(xlim)
    layout_kw = {'ncols': ncols} if ncols is not None else {}
    pvalues = plot_passive_level_panels(
        means_a, level_labels, fs=ws_fs,
        baseline_sec=epoch_baseline, record_sec=epoch_record,
        stim_dur_sec=passive_stim_dur_sec, xlim=xlim, ylim=trace_ylim,
        ylabel=primary_delta_label, unit=selected_a['unit'],
        level_traces_b=means_b, label_a=label_a,
        label_b=(label_b or 'Group B'), unit_b=(selected_b['unit']
                                                if selected_b else None),
        timebin_test=effective_test, pval_bin_ms=int(bin_ms),
        stim_colors=stim_colors,
        title='',
        save_dir=save_dir, save_name_base=base,
        preview=preview_figures, **layout_kw, **SAVE_KW)
    pvalue_base = path_safe_output_base(
        save_dir, base + '_pvals', extension='.csv')
    pvalue_path = os.path.join(save_dir, pvalue_base + '.csv')
    pvalues.to_csv(pvalue_path, index=False)

    row_records = []
    for panel, spec, chosen, means, ids in (
            [('Group A', group_a, selected_a, means_a, ids_a)]
            + ([('Group B', group_b, selected_b, means_b, ids_b)]
               if selected_b is not None else [])):
        heat_base = passive_group_output_base(
            sweep_type, spec, chosen['count'], lfp=lfp).replace(
                '_group_n', '_heatmap_n')
        ordered = plot_passive_level_heatmaps(
            means, level_labels, fs=ws_fs,
            baseline_sec=epoch_baseline, record_sec=epoch_record, xlim=xlim,
            vmin=(heatmap_vlim[0] if heatmap_vlim is not None else None),
            vmax=(heatmap_vlim[1] if heatmap_vlim is not None else None),
            cbar_label=primary_delta_label, row_unit=chosen['unit'],
            row_ids=ids, return_order=True,
            sort_window=(0.0, passive_stim_dur_sec),
            title='',
            cmap='bwr', save_dir=save_dir, save_name_base=heat_base,
            preview=preview_figures, **layout_kw, **SAVE_KW)
        for level, ordered_ids in ordered.items():
            row_records.extend({
                'Panel': panel, 'Level': level, 'Heatmap_Row': row_no,
                'Sample_ID': sample_id, 'Sample_Unit': chosen['unit'],
            } for row_no, sample_id in enumerate(ordered_ids, start=1))
    rows_base = path_safe_output_base(
        save_dir, base + '_rows', extension='.csv')
    rows_path = os.path.join(save_dir, rows_base + '.csv')
    pd.DataFrame(row_records).to_csv(rows_path, index=False)
    print(f"✅ {sweep_type} selected passive output: {save_dir}")
    return {'group_a': group_a, 'group_b': group_b,
            'effective_test': effective_test,
            'pvalue_path': pvalue_path, 'row_path': rows_path,
            'save_dir': save_dir}


def _plot_passive_lfp_representative(sweep_type, extract_fn, level_labels,
                                     preferred_mouse, stim_colors,
                                     *, xlim, lfp_ylim, ncols=None):
    """Plot one representative animal for the selected retained LFP region.

    This helper lives in shared setup so either representative GUI step can run
    independently after Steps 1-3. Representative panels intentionally show all
    available trials and do not apply a population eligibility threshold.
    """
    epoch_baseline, epoch_record = _passive_epoch_window(xlim)
    for lfp_region in _lfp_regions:
        with _lfp_analysis_context(lfp_region):
            all_rows = final_master_dataset[
                final_master_dataset['Sweep_type'] == sweep_type]
            if all_rows.empty:
                continue
            one = all_rows[
                all_rows['Mouse_ID'].astype(str) == str(preferred_mouse)]
            if one.empty:
                mouse = str(all_rows.iloc[0]['Mouse_ID'])
                one = all_rows[all_rows['Mouse_ID'].astype(str) == mouse]
                print(f"Representative {sweep_type} LFP {lfp_region}: "
                      f"{preferred_mouse} absent; using {mouse}.")
            else:
                mouse = str(preferred_mouse)
            by_level = {label: [] for label in level_labels}
            for _, row in one.iterrows():
                timeframe = continuous_trace_or_none(
                    row.get('Trimmed_time'), min_samples=2)
                signal = continuous_trace_or_none(row.get('Sweep_ws_LFP'))
                bonsai = row.get('Bonsai_StateTransitions')
                if (timeframe is None
                        or not np.isfinite(timeframe[:2]).all()
                        or signal is None or bonsai is None):
                    continue
                frame = normalize_bonsai_dataframe(bonsai[0])
                if 'Sound' not in frame.columns:
                    continue
                epochs = extract_fn(
                    ws_data={'Vm': signal, 'LFP': signal},
                    timeframe=[timeframe[0], timeframe[1]], result_dict=frame,
                    sampling_rate=ws_fs, baseline=epoch_baseline,
                    record=epoch_record)
                for label in level_labels:
                    by_level[label].extend(
                        np.asarray(epoch, dtype=float)
                        for epoch in epochs.get(label, {}).get('lfp', []))
            if not any(by_level.values()):
                continue
            trial_count = sum(len(values) for values in by_level.values())
            print(f"Representative {sweep_type} LFP {mouse} ({lfp_region}): "
                  f"{trial_count} trial(s) across {len(level_labels)} levels")
            save_dir = os.path.join(
                analysis_folder, f'{sweep_type}_representative')
            os.makedirs(save_dir, exist_ok=True)
            layout_kw = {'ncols': ncols} if ncols is not None else {}
            plot_passive_level_panels(
                by_level, level_labels, fs=ws_fs,
                baseline_sec=epoch_baseline, record_sec=epoch_record,
                stim_dur_sec=passive_stim_dur_sec, xlim=xlim,
                ylim=lfp_ylim, unit='trial', ylabel='ΔLFP (µV)',
                stim_colors=stim_colors,
                title=(f'{sweep_type} — representative {mouse} '
                       f'({lfp_region} LFP)'), save_dir=save_dir,
                save_name_base=(f'{sweep_type}_representative_{mouse}_'
                                f'LFP_{lfp_region}'),
                preview=preview_figures, **layout_kw, **SAVE_KW)


save_answer  = input("Save figures? (YES/NO): ").strip().upper()
save_figures = (save_answer == 'YES')
save_svg  = input("SVG? (YES/NO): ").strip().upper() == 'YES' if save_figures else False
save_png  = input("PNG? (YES/NO): ").strip().upper() == 'YES' if save_figures else False
preview_figures = input("Preview figures? (YES/NO): ").strip().upper() == 'YES'
png_dpi   = 300

SAVE_KW = dict(save_figures=save_figures, save_svg=save_svg,
               save_png=save_png, png_dpi=png_dpi)


# =========================================================
# PARAMETER SNAPSHOT — document the pipeline + parameters to a file
# =========================================================
# Parameters GROUPED BY the analysis section that uses them, so the saved file
# reads like a description of the pipeline in ``analysis_parameters.txt``.
# Constants defined later (Sections 2.x/3.x) are captured
# when save_analysis_parameters() runs after those sections (called at the end of
# Section 3.2); if a name isn't set yet it is written as "(not set yet)".
_PARAM_SECTIONS = [
    ('Metadata selection / signal routing', [
        'selected_brain_region', 'selected_lfp_brain_region',
        'selected_recording_type',
        'is_lfp_recording', 'primary_signal_name', 'primary_signal_units',
        'analysis_sample_unit', '_lfp_regions', 'lfp_analysis_folders',
    ]),
    ('Global / sampling', [
        'ws_fs', 'baseline', 'recording', 'baseline_sec', 'recording_sec',
        'min_trials_per_cell', 'lick_threshold', 'min_ili_sec',
        'gonogo_lfp_min_trials',
    ]),
    ('Section 1 — pooled cell dataset (GoNoGo)', [
        'baseline', 'recording', 'EXCLUDE_MICE', 'EXCLUDE_CELLS',
        'LFP_EXCLUDE_MICE',
    ]),
    ('Section 2 — manual Whole-cell / LFP comparison', [
        'comparison_signal', 'comparison_lfp_region',
        'comparison_group_a_cell_type', 'comparison_group_a_behavior',
        'comparison_group_a_outcome', 'comparison_group_b_cell_type',
        'comparison_group_b_behavior', 'comparison_group_b_outcome',
        'comparison_timebin_test', 'comparison_metric_test',
        'comparison_xlim', 'comparison_vm_ylim', 'comparison_lfp_ylim',
        'comparison_vm_heatmap_vlim', 'comparison_lfp_heatmap_vlim',
        'comparison_lick_ylim', 'comparison_ap_ylim',
        'comparison_min_trials', '_comparison_active_min_trials',
        'comparison_baseline_window',
        'comparison_delta_window', 'comparison_slope_window',
        'comparison_auc_window', 'comparison_bin_ms',
        'comparison_event_bin_ms',
        'comparison_output_paths',
    ]),
    ('Section 2.1 — selected signal @ first lick', [
        'firstlick_signal', 'firstlick_lfp_region',
        'firstlick_group_a_cell_type', 'firstlick_group_a_behavior',
        'firstlick_group_a_outcome', 'firstlick_group_b_cell_type',
        'firstlick_group_b_behavior', 'firstlick_group_b_outcome',
        'firstlick_timebin_test', 'firstlick_min_trials',
        '_firstlick_active_min_trials',
        'firstlick_bin_ms', 'firstlick_event_bin_ms',
        'FIRSTLICK_WINDOW', 'FIRSTLICK_EXCLUDE_PRE_SEC',
        'FIRSTLICK_LICK_DEBOUNCE_SEC', 'firstlick_xlim',
        'firstlick_vm_ylim', 'firstlick_lfp_ylim',
        'firstlick_vm_heatmap_vlim', 'firstlick_lfp_heatmap_vlim',
        'firstlick_output_paths',
    ]),
    ('Section 2.2 — selected signal @ spontaneous lick', [
        'spont_lick_signal', 'spont_lick_lfp_region',
        'spont_lick_group_a_cell_type', 'spont_lick_group_a_behavior',
        'spont_lick_group_b_cell_type', 'spont_lick_group_b_behavior',
        'spont_lick_timebin_test', 'spont_lick_min_trials',
        '_spont_lick_active_min_trials',
        'spont_lick_bin_ms',
        'SPONTLICK_TONE_PRE_SEC', 'SPONTLICK_TONE_POST_SEC',
        'SPONTLICK_BASELINE_WIN', 'spont_lick_xlim',
        'spont_lick_vm_ylim', 'spont_lick_lfp_ylim',
        'spont_lick_vm_heatmap_vlim', 'spont_lick_lfp_heatmap_vlim',
        'spont_lick_output_paths',
    ]),
    ('Section 3.1 — DLC movement datasets', [
        'MOVEMENT_ONSET_Z', 'SECTION3_EXCLUDE_MICE',
        'config.SOUND_PRE_EXCLUSION_SEC', 'config.SOUND_POST_EXCLUSION_SEC',
        'config.MOVEMENT_THRESHOLD_Z',
    ]),
    ('Section 3.2 — selected movement comparison', [
        'movement_family', 'movement_signal', 'movement_lfp_region',
        'movement_tone_signal', 'movement_onset_event',
        'movement_group_a_cell_type', 'movement_group_a_behavior',
        'movement_group_a_outcome', 'movement_group_b_cell_type',
        'movement_group_b_behavior', 'movement_group_b_outcome',
        'movement_timebin_test', 'movement_min_trials',
        '_movement_active_min_trials',
        'movement_bin_ms', 'movement_event_bin_ms',
        'pupil_xlim', 'vm_onset_xlim', 'movement_z_ylim',
        'movement_vm_onset_ylim', 'movement_lfp_onset_ylim',
        'movement_z_heatmap_vlim', 'vm_onset_heatmap_vlim',
        'lfp_onset_heatmap_vlim', 'movement_output_paths',
        'SECTION32_EXCLUDE_MICE',
    ]),
    ('Passive Whitenoise / Chords', [
        'passive_baseline_sec', 'passive_record_sec',
        'passive_stim_dur_sec',
        'wn_group_xlim', 'wn_group_vm_ylim', 'wn_group_lfp_ylim',
        'wn_group_vm_heatmap_vlim', 'wn_group_lfp_heatmap_vlim',
        'wn_group_vm_min_trials', 'wn_group_lfp_min_trials',
        'ch_group_xlim', 'ch_group_vm_ylim', 'ch_group_lfp_ylim',
        'ch_group_vm_heatmap_vlim', 'ch_group_lfp_heatmap_vlim',
        'ch_group_vm_min_trials', 'ch_group_lfp_min_trials',
        'wn_movement_vm_min_trials', 'wn_movement_lfp_min_trials',
        'ch_movement_vm_min_trials', 'ch_movement_lfp_min_trials',
        'wn_rep_xlim', 'wn_rep_vm_ylim', 'wn_rep_lfp_ylim',
        'ch_rep_xlim', 'ch_rep_vm_ylim', 'ch_rep_lfp_ylim',
    ]),
    ('Intrinsic / F-I', [
        'CHAR_BASELINE_SEC', 'FI_RATE_SCALE', 'FI_CURRENT_SCALE',
    ]),
    ('Output / saving', [
        'save_figures', 'save_svg', 'save_png', 'preview_figures', 'png_dpi',
    ]),
]


def save_analysis_parameters(path=None, extra=None):
    """Write the analysis pipeline + parameters to a SECTIONED text file.

    The file groups parameters under ``[Section ...]`` headers (per
    ``_PARAM_SECTIONS``) so it documents what each analysis step did, and can be
    retained as a text record. ``config.*`` names are read from the package
    config module. Names not yet defined are written as
    "(not set yet)". Pass ``extra={'Section': {name: val}}`` to add rows.
    Returns the file path.
    """
    import datetime as _dt
    if path is None:
        path = os.path.join(analysis_folder, 'analysis_parameters.txt')
    g = globals()
    try:
        import sippylab_analysis.config as _cfg
    except Exception:                             # pragma: no cover
        _cfg = None

    def _resolve(name):
        if name.startswith('config.'):
            attr = name.split('.', 1)[1]
            return getattr(_cfg, attr) if (_cfg is not None
                                           and hasattr(_cfg, attr)) \
                else "(config unavailable)"
        return g[name] if name in g else "(not set yet)"

    lines = ["# Analysis pipeline & parameters — run_analysis.py",
             f"# Written: {_dt.datetime.now().isoformat(timespec='seconds')}",
             f"# Output folder: {analysis_folder}", ""]
    for sec_name, names in _PARAM_SECTIONS:
        lines.append(f"[{sec_name}]")
        for name in names:
            lines.append(f"{name} = {_resolve(name)!r}")
        lines.append("")                          # blank line between sections
    if extra:
        for sec_name, kv in extra.items():
            lines.append(f"[{sec_name}]")
            for k, v in kv.items():
                lines.append(f"{k} = {v!r}")
            lines.append("")
    with open(path, 'w') as _f:
        _f.write("\n".join(lines) + "\n")
    print(f"✅ Saved analysis parameters: {path}")
    return path


NAIVE_COLOR  = '#2ca02c'
EXPERT_COLOR = '#1f77b4'

# Intrinsic cell-type scheme — kept as raw labels (D1, D2, CIN)
CELLTYPE_COLOR = {
    'D1':  '#d62728',
    'D2':  '#2ca02c',
    'CIN': '#1f77b4',
}
CELLTYPE_ORDER = ['D1', 'D2', 'CIN']

# F-I unit correction (F_I_Curved stores counts/(pulse*fs), not Hz)
FI_RATE_SCALE    = ws_fs   # multiply to get Hz
FI_CURRENT_SCALE = 1.0     # keys already in pA

sns.set_theme(style="ticks", context="talk")
plt.rcParams['svg.fonttype'] = 'none'

# Intrinsic characterization settings
CHAR_BASELINE_SEC = 0.5   # pre-step window used in F_I_Curved / Intrinsic_property_analyzer


# =========================================================
# MANUAL EXCLUSION FILTER
# ---------------------------------------------------------
# Drop specific mice or specific cells from EVERY analysis block by editing the
# two lists below, then re-running. Nothing else needs changing — each block
# calls apply_exclusions(df) right after it builds / loads its DataFrame.
#
#   EXCLUDE_MICE   -> drop ALL cells of these mice (match on Mouse_ID).
#   EXCLUDE_CELLS  -> drop ONE specific cell. Cell_counter is only unique WITHIN
#                     a mouse, so each entry is a (Mouse_ID, Cell_counter) pair.
#
# Examples:
#   EXCLUDE_MICE  = ['MTH084', 'MTH098']
#   EXCLUDE_CELLS = [('MTH084', 2), ('MTH101', 5)]
#
# Leave a list empty ([]) to exclude nothing of that kind.
# =========================================================
EXCLUDE_MICE = []                       # e.g. ['MTH084']
EXCLUDE_CELLS = []                      # e.g. [('MTH084', 2), ('MTH098', 5)]
LFP_EXCLUDE_MICE = []                   # independent LFP-only animal exclusions


def apply_exclusions(df, mouse_col='Mouse_ID', cell_col='Cell_counter',
                     label=None, verbose=True, recording_type=None):
    """Return a copy of *df* with manually-excluded mice / cells removed.

    Whole-cell analysis matches ``EXCLUDE_MICE`` and ``EXCLUDE_CELLS``. LFP
    analysis matches the independent ``LFP_EXCLUDE_MICE`` list and does not
    inherit Whole-cell cell exclusions. ``recording_type`` may be ``'whole'``
    or ``'lfp'``; when omitted, the active analysis context chooses it.

    Safe to call on any DataFrame: if the key columns are missing, the frame is
    returned unchanged. Pass label=... to tag the printed summary with the
    block name; verbose=False silences the print.
    """
    if df is None or len(df) == 0:
        return df
    if mouse_col not in df.columns:
        return df

    mode = (str(recording_type).strip().lower() if recording_type is not None
            else ('lfp' if globals().get('is_lfp_recording', False)
                  else 'whole'))
    lfp_mode = (mode == 'lfp')
    excluded_mice = LFP_EXCLUDE_MICE if lfp_mode else EXCLUDE_MICE
    excluded_cells = [] if lfp_mode else EXCLUDE_CELLS
    mouse_str = df[mouse_col].astype(str)
    drop_mask = mouse_str.isin({str(m) for m in excluded_mice})

    if cell_col in df.columns and excluded_cells:
        # Build a per-row (mouse, cell) key; tolerate non-integer Cell_counter.
        def _cell_key(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return v
        cell_keys = df[cell_col].map(_cell_key)
        excl_pairs = {(str(m), _cell_key(c)) for m, c in excluded_cells}
        pair_mask = [
            (ms, ck) in excl_pairs
            for ms, ck in zip(mouse_str, cell_keys)
        ]
        drop_mask = drop_mask | pd.Series(pair_mask, index=df.index)

    n_drop = int(drop_mask.sum())
    if verbose and n_drop:
        tag = f"[{label}] " if label else ""
        print(f"{tag}apply_exclusions: dropped {n_drop} row(s) "
              f"({len(df) - n_drop} remain).")
    return df.loc[~drop_mask].reset_index(drop=True)


def is_excluded(mouse=None, cell=None):
    """True if (mouse[, cell]) is on the manual exclusion list.

    For the single-cell preview blocks that target one cell directly. Pass the
    same EXCLUDE_MICE / EXCLUDE_CELLS keys: whole-mouse exclusion needs only
    `mouse`; per-cell exclusion needs both `mouse` and `cell`.
    """
    if mouse is not None and str(mouse) in {str(m) for m in EXCLUDE_MICE}:
        return True
    if mouse is not None and cell is not None:
        try:
            cell_key = int(cell)
        except (TypeError, ValueError):
            cell_key = cell
        if (str(mouse), cell_key) in {
            (str(m), int(c) if str(c).lstrip('-').isdigit() else c)
            for m, c in EXCLUDE_CELLS
        }:
            return True
    return False


def _ms_label(window):
    return f"{int(window[0]*1000)}-{int(window[1]*1000)} ms"


# =========================================================
# CONFIG: COMPARISONS
# =========================================================
COMPARISONS = [
    {
        'kind': 'unpaired', 'name': 'Hit', 'outcome': 'Hit',
        'metric_suffix': 'Hit', 'group_a': 'Naive', 'group_b': 'Expert',
        'color_a': 'black', 'color_b': 'red', 'lick_panel': True,
    },
    {
        'kind': 'unpaired', 'name': 'Miss', 'outcome': 'Miss',
        'metric_suffix': 'Miss', 'group_a': 'Naive', 'group_b': 'Expert',
        'color_a': 'black', 'color_b': 'red', 'lick_panel': False,
    },
    {
     'kind': 'paired', 'name': 'Expert_FalseAlarm_vs_CR',
     'outcome_a': 'Timeout',            # storage key — unchanged
     'outcome_b': 'CorrectRejection',
     'metric_suffix_a': 'Timeout',      # storage suffix — unchanged
     'metric_suffix_b': 'CR',
     'label_a': 'False Alarm',          # display label — changed
     'label_b': 'Correct Rejection',
     'color_a': '#d62728', 'color_b': '#1f77b4', 'lick_panel': True,
     },
]


# =========================================================
# SECTION 1 — BUILD POOLED CELL-LEVEL DATASET  (GoNoGo)
# In PASSIVE modes (ANALYSIS_TYPE = 'whitenoise' / 'chords') this cell does NOT
# pool GoNoGo trials — those sweeps aren't present / aren't the analysis. Instead
# it derives the available cell types from the passive sweeps so the same
# cell-type prompt + `cell_types_final` drive the passive group analysis. The
# GoNoGo pooling below is gated on ANALYSIS_TYPE == 'gonogo': in passive mode
# `go_data` is empty so the heavy loop is a no-op and `dataset_cells` is empty.
# =========================================================
#%% SECTION 1 — Build pooled datasets
_gonogo_mode = (ANALYSIS_TYPE == 'gonogo')
_passive_sweep_type = {'whitenoise': 'Whitenoise',
                       'chords': 'Chords'}.get(ANALYSIS_TYPE)

# ---------------------------------------------------------------------------
# STEP 3 RECORDING SELECTION
# ---------------------------------------------------------------------------
# Resolve the ordered [Whole-cell region, LFP region] metadata once. New files
# carry an explicit schema marker; old Recording_Info_JSON and legacy
# Brain_Region files are supported by the resolver with conflict checks.
recording_region_map = recording_region_map_from_master(full_master_dataset)
full_master_dataset = annotate_master_with_recording_regions(
    full_master_dataset, recording_region_map)
available_brain_regions = sorted(
    recording_region_map['Whole_Cell_Brain_Region']
    .dropna().astype(str).unique().tolist())
if not available_brain_regions:
    raise ValueError(
        "No Whole-cell brain regions were resolved from Brain_Region metadata")
print("Available Whole-cell brain regions:", available_brain_regions)

while True:
    _whole_region_answer = input(
        "Whole-cell brain region to analyze (choose one from "
        f"{available_brain_regions}): ").strip()
    if not _whole_region_answer:
        raise ValueError(
            "Whole-cell brain region selection is required; choose one of "
            f"{available_brain_regions} before running Step 3")
    selected_brain_region = canonical_brain_region(_whole_region_answer)
    if selected_brain_region in available_brain_regions:
        break
    print(f"Invalid brain region {selected_brain_region!r}; choose one of "
          f"{available_brain_regions}")

_selected_cells = recording_region_map[
    recording_region_map['Whole_Cell_Brain_Region'] == selected_brain_region
].copy()
_selection_keys = set(zip(
    _selected_cells['Mouse_ID'].astype(str),
    pd.to_numeric(_selected_cells['Cell_counter'], errors='coerce').astype(int)))
_master_keys = list(zip(
    full_master_dataset['Mouse_ID'].astype(str),
    pd.to_numeric(full_master_dataset['Cell_counter'], errors='coerce')
    .fillna(-1).astype(int)))
final_master_dataset = full_master_dataset.loc[
    [key in _selection_keys for key in _master_keys]].reset_index(drop=True)
if final_master_dataset.empty:
    raise ValueError(f"No sweep rows match Whole-cell region {selected_brain_region}")

# The established top-level pipeline remains the Whole-cell/Vm context. LFP is
# built and plotted from one explicitly selected LFP region after each
# compatible Vm analysis.
available_lfp_brain_regions = sorted(
    _selected_cells['LFP_Brain_Region'].dropna().astype(str).unique().tolist())
selected_lfp_brain_region = None
if available_lfp_brain_regions:
    print("Available LFP brain regions within the selected Whole-cell cells:",
          available_lfp_brain_regions)
    while True:
        _lfp_region_answer = input(
            "LFP brain region to analyze (choose one from "
            f"{available_lfp_brain_regions}, or NONE to skip LFP): ").strip()
        if not _lfp_region_answer or _lfp_region_answer.upper() in {
                'NONE', 'SKIP'}:
            break
        _lfp_region_candidate = canonical_brain_region(_lfp_region_answer)
        if _lfp_region_candidate in available_lfp_brain_regions:
            selected_lfp_brain_region = _lfp_region_candidate
            break
        print(f"Invalid LFP brain region {_lfp_region_candidate!r}; choose one "
              f"of {available_lfp_brain_regions} or NONE")
else:
    print("No retained LFP brain regions exist for the selected Whole-cell "
          "region; LFP analysis will be skipped.")

selected_recording_type = 'Whole cell + selected LFP'
is_lfp_recording = False
primary_signal_key = 'vm'
primary_trace_column = 'Sweep_ws_Vm'
primary_signal_name = 'Vm'
primary_signal_units = 'mV'
primary_delta_label = 'ΔVm (mV)'
analysis_sample_unit = 'cell'
_group_signal_prefix = 'Vm'

_lfp_regions = ([selected_lfp_brain_region]
                if selected_lfp_brain_region is not None else [])
analysis_folder, lfp_analysis_folders = recording_region_output_folders(
    base_savedir, _ANALYSIS_FOLDER_NAME, selected_brain_region, _lfp_regions)
os.makedirs(analysis_folder, exist_ok=True)
for _folder in lfp_analysis_folders.values():
    os.makedirs(_folder, exist_ok=True)


@contextmanager
def _lfp_analysis_context(lfp_region):
    """Temporarily expose one retained LFP region to shared passive helpers."""
    global final_master_dataset, is_lfp_recording, primary_signal_key
    global primary_trace_column, primary_signal_name, primary_signal_units
    global primary_delta_label, analysis_sample_unit, analysis_folder
    global _group_signal_prefix
    saved = {
        'final_master_dataset': final_master_dataset,
        'is_lfp_recording': is_lfp_recording,
        'primary_signal_key': primary_signal_key,
        'primary_trace_column': primary_trace_column,
        'primary_signal_name': primary_signal_name,
        'primary_signal_units': primary_signal_units,
        'primary_delta_label': primary_delta_label,
        'analysis_sample_unit': analysis_sample_unit,
        'analysis_folder': analysis_folder,
        '_group_signal_prefix': _group_signal_prefix,
    }
    final_master_dataset = saved['final_master_dataset'].loc[
        saved['final_master_dataset']['LFP_Brain_Region'] == lfp_region
    ].reset_index(drop=True)
    final_master_dataset = apply_exclusions(
        final_master_dataset, label=f'LFP {lfp_region}',
        recording_type='lfp')
    is_lfp_recording = True
    primary_signal_key = 'lfp'
    primary_trace_column = 'Sweep_ws_LFP'
    primary_signal_name = 'LFP'
    primary_signal_units = 'µV'
    primary_delta_label = 'ΔLFP (µV)'
    analysis_sample_unit = 'animal'
    _group_signal_prefix = 'LFP'
    analysis_folder = lfp_analysis_folders[lfp_region]
    try:
        yield
    finally:
        final_master_dataset = saved['final_master_dataset']
        is_lfp_recording = saved['is_lfp_recording']
        primary_signal_key = saved['primary_signal_key']
        primary_trace_column = saved['primary_trace_column']
        primary_signal_name = saved['primary_signal_name']
        primary_signal_units = saved['primary_signal_units']
        primary_delta_label = saved['primary_delta_label']
        analysis_sample_unit = saved['analysis_sample_unit']
        _group_signal_prefix = saved['_group_signal_prefix']
        analysis_folder = saved['analysis_folder']

recording_selection_report = _selected_cells.rename(columns={
    'Whole_Cell_Brain_Region': 'Whole_Cell_Region',
    'LFP_Brain_Region': 'LFP_Region',
})[['Mouse_ID', 'Cell_counter', 'Whole_Cell_Region', 'LFP_Region',
    'Metadata_Source']].copy()
recording_selection_report['Rows'] = [
    int(((final_master_dataset['Mouse_ID'].astype(str) == str(row.Mouse_ID)) &
         (pd.to_numeric(final_master_dataset['Cell_counter'], errors='coerce') ==
          int(row.Cell_counter))).sum())
    for row in recording_selection_report.itertuples(index=False)]
print("Selected cells and resolved recording regions:")
print(recording_selection_report.to_string(index=False))
_selection_csv = os.path.join(analysis_folder, 'recording_selection.csv')
recording_selection_report.to_csv(_selection_csv, index=False)
for _region, _folder in lfp_analysis_folders.items():
    recording_selection_report[
        recording_selection_report['LFP_Region'] == _region
    ].to_csv(os.path.join(_folder, 'recording_selection.csv'), index=False)
print("Analysis order: Whole-cell Vm (one sample per cell), then the selected "
      "LFP region (one sample per animal).")
print(f"Whole-cell output: {analysis_folder}")
for _region, _folder in lfp_analysis_folders.items():
    print(f"LFP output ({_region}): {_folder}")
print(f"Recording selection report: {_selection_csv}")
# Persist the selection immediately so passive modes (which do not execute the
# later GoNoGo pipeline-snapshot cell) still document region/type/sample unit.
# GoNoGo overwrites this same file later after all section parameters exist.
_initial_parameter_file = save_analysis_parameters()
print(f"Analysis parameter snapshot: {_initial_parameter_file}")

go_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'GoNoGo'
].reset_index(drop=True)
if not _gonogo_mode:
    go_data = go_data.iloc[0:0]          # passive: skip GoNoGo pooling entirely
go_data = apply_exclusions(
    go_data, label='Section 1: GoNoGo pooled', recording_type='whole')

cell_rows = []

for mouse in go_data['Mouse_ID'].dropna().unique():
    m_data = go_data.loc[go_data['Mouse_ID'] == mouse].reset_index(drop=True)
    # Whole cell -> one sample per cell. LFP -> pool every eligible recording
    # for this animal first, then emit exactly one animal-level sample.
    _sample_keys = ([None] if is_lfp_recording else
                    m_data['Cell_counter'].dropna().unique().tolist())
    for c_counter in _sample_keys:
        c_data = (m_data.reset_index(drop=True) if is_lfp_recording else
                  m_data.loc[m_data['Cell_counter'] == c_counter].reset_index(drop=True))
        if c_data.empty:
            continue

        pooled = {oc: {'vm': [], 'lfp': [], 'lick': []}
                  for oc in ['Hit', 'Miss', 'Timeout', 'CorrectRejection',
                              'CatchHit', 'CatchMiss']}
        # Per-outcome trial counts split by the TONE FREQUENCY the mouse heard.
        # Go/NoGo tone assignment is counterbalanced per mouse, so the frequency
        # is read from each sweep's actual Sound ID (via TONE_MAP), not assumed
        # from the outcome. {outcome: {frequency_str: n_trials}}.
        freq_counts = {oc: {} for oc in pooled}
        go_frequencies = []
        nogo_frequencies = []
        cell_meta = c_data.iloc[0]

        if is_lfp_recording:
            # Sweep_counter restarts for each recorded cell, so it is not unique
            # after all recordings from an animal are combined. Iterate unique
            # (cell, sweep) records to avoid silently keeping only the first cell.
            _sweep_rows = c_data.drop_duplicates(
                ['Cell_counter', 'Sweep_counter'])
        else:
            _sweep_rows = c_data.drop_duplicates(['Sweep_counter'])
        for _, row in _sweep_rows.iterrows():
            trimmedtime = continuous_trace_or_none(
                row.get('Trimmed_time'), min_samples=2)
            vm = continuous_trace_or_none(row.get('Sweep_ws_Vm'))
            lfp = continuous_trace_or_none(row.get('Sweep_ws_LFP'))
            lick = continuous_trace_or_none(row.get('Sweep_ws_licks'))
            primary_raw = lfp if is_lfp_recording else vm
            if (trimmedtime is None or not np.isfinite(trimmedtime[:2]).all()
                    or primary_raw is None or lick is None):
                continue
            # extract_trial_epochs historically requires a Vm key even when its
            # LFP return is requested. For LFP-only recordings, use the same LFP
            # trace as the boundary reference; the scientific output below uses
            # only epochs['lfp'] and never the placeholder Vm epochs.
            ws_data = {'Vm': (lfp if is_lfp_recording else vm), 'Licks': lick}
            if isinstance(lfp, (list, np.ndarray)):
                ws_data['LFP'] = lfp

            bonsai = row['Bonsai_StateTransitions'][0]
            bon_pd = normalize_bonsai_dataframe(bonsai)
            epochs = extract_trial_epochs(
                ws_data=ws_data,
                timeframe=[trimmedtime[0], trimmedtime[1]],
                result_dict=bon_pd, sampling_rate=ws_fs,
                baseline=baseline, record=recording)
            normalized_data = None if is_lfp_recording else Datanormalizer(
                data_dict=epochs, timerange=[-baseline, recording],
                ws_fs=ws_fs, cell_type=row['Cell_type'])

            for outcome in pooled.keys():
                if is_lfp_recording:
                    _normalized_primary = normalize_lfp_trials(
                        epochs[outcome].get('lfp', []),
                        timerange=[-baseline, recording], fs=ws_fs)
                else:
                    _normalized_primary = safe_array_list(
                        normalized_data[outcome]['vm'])
                # Keep the established Vm_* internal column contract so all
                # alignment/plot helpers remain usable; LFP_* is also saved as
                # the truthful public signal name below.
                pooled[outcome]['vm'].extend(_normalized_primary)
                pooled[outcome]['lick'].extend(
                    safe_array_list(epochs[outcome]['lick']))
                if is_lfp_recording:
                    pooled[outcome]['lfp'].extend(_normalized_primary)
                elif 'lfp' in normalized_data[outcome]:
                    pooled[outcome]['lfp'].extend(
                        safe_array_list(normalized_data[outcome]['lfp']))

            # --- Sound-frequency attribution (Section 2 CSV) -----------------
            # Read this sweep's Go / NoGo tone IDs, map to frequency via TONE_MAP.
            # Outcome -> stimulus tone is fixed: Hit/Miss = Go tone; Timeout(FA)/
            # CorrectRejection = NoGo tone; CatchHit/CatchMiss = 31 (no tone).
            def _first_sound(state):
                s = bon_pd.loc[bon_pd['state_id'] == state, 'Sound'] \
                    if 'Sound' in bon_pd.columns else None
                if s is None:
                    return None
                s = s.dropna()
                return int(s.iloc[0]) if len(s) else None

            _go_id, _nogo_id = _first_sound('Go'), _first_sound('NoGo')
            _go_frequency = (TONE_MAP.get(_go_id, 'Unknown')
                             if _go_id is not None else None)
            _nogo_frequency = (TONE_MAP.get(_nogo_id, 'Unknown')
                               if _nogo_id is not None else None)
            if (_go_frequency is not None
                    and _go_frequency not in go_frequencies):
                go_frequencies.append(_go_frequency)
            if (_nogo_frequency is not None
                    and _nogo_frequency not in nogo_frequencies):
                nogo_frequencies.append(_nogo_frequency)
            _outcome_tone = {
                'Hit': _go_id, 'Miss': _go_id,
                'Timeout': _nogo_id, 'CorrectRejection': _nogo_id,
                'CatchHit': 31, 'CatchMiss': 31,
            }
            for outcome in pooled.keys():
                n_tr = len(epochs[outcome][primary_signal_key])
                if n_tr == 0:
                    continue
                sid = _outcome_tone.get(outcome)
                freq = TONE_MAP.get(sid, 'Unknown') if sid is not None else 'Unknown'
                freq_counts[outcome][freq] = freq_counts[outcome].get(freq, 0) + n_tr

        cell_type = 'LFP' if is_lfp_recording else cell_meta['Cell_type']
        row_dict = {
            'Mouse_ID':          cell_meta['Mouse_ID'],
            'Mouse_sex':         cell_meta['Mouse_sex'],
            'Group':             cell_meta['Group'],
            'Behavior_Category': classify_expertise(cell_meta['Group']),
            'Brain_Region':      selected_brain_region,
            # Synthetic 0 keeps legacy cell-key consumers type-stable. Sample_ID
            # is the authoritative key for LFP and is always the mouse.
            'Cell_counter':      0 if is_lfp_recording else int(c_counter),
            'Cell_type':         cell_type,
            'Recording_Type':    selected_recording_type,
            'Sample_ID':         str(mouse) if is_lfp_recording
                                 else f'{mouse}:{int(c_counter)}',
            'Sample_Unit':       analysis_sample_unit,
            'Go_Frequency':      '; '.join(go_frequencies),
            'NoGo_Frequency':    '; '.join(nogo_frequencies),
            'Treatment':         cell_meta['Treatment'],
            'Administration':    cell_meta['Administration'],
            'Dose':              cell_meta['Dose'],
        }

        for outcome, suffix in OUTCOME_SUFFIX.items():
            row_dict[f'Vm_{outcome}_all']   = pooled[outcome]['vm']
            if is_lfp_recording:
                row_dict[f'LFP_{outcome}_all'] = pooled[outcome]['lfp']
            row_dict[f'Lick_{outcome}_all'] = pooled[outcome]['lick']
            row_dict[f'{outcome}_trial']    = len(pooled[outcome]['vm'])

        # Per-outcome tone-frequency trial counts (Section 2 CSV source).
        row_dict['freq_counts'] = freq_counts

        for outcome, suffix in OUTCOME_SUFFIX.items():
            metrics = (compute_lfp_metrics(
                pooled[outcome]['lfp'], fs=ws_fs, baseline_sec=baseline_sec)
                if is_lfp_recording else compute_cell_metrics(
                    pooled[outcome]['vm'], cell_type, fs=ws_fs))
            add_metrics_to_row(row_dict, outcome, suffix, metrics)

        n_hit  = len(pooled['Hit']['vm'])
        n_miss = len(pooled['Miss']['vm'])
        n_to   = len(pooled['Timeout']['vm'])
        n_cr   = len(pooled['CorrectRejection']['vm'])

        hit_rate = (n_hit / (n_hit + n_miss)
                    if (n_hit + n_miss) >= min_trials_per_cell else np.nan)
        fa_rate  = (n_to  / (n_to  + n_cr)
                    if (n_to  + n_cr)  >= min_trials_per_cell else np.nan)

        row_dict['Hit_rate']     = hit_rate
        row_dict['FA_rate']      = fa_rate
        row_dict['n_Go_total']   = n_hit + n_miss
        row_dict['n_NoGo_total'] = n_to  + n_cr
        row_dict['dprime']       = dprime(
            hit_rate=hit_rate, fa_rate=fa_rate,
            n_go=(n_hit + n_miss) if (n_hit + n_miss) > 0 else None,
            n_nogo=(n_to  + n_cr)  if (n_to  + n_cr)  > 0 else None,
        )
        row_dict['response_time_s'] = mean_response_time(
            pooled['Hit']['lick'], fs=ws_fs,
            threshold=lick_threshold, min_ili_sec=min_ili_sec,
            tone_baseline_sec=baseline_sec, response_window_sec=1.0,
            summary='mean',
        )
        cell_rows.append(row_dict)

dataset_cells = pd.DataFrame(cell_rows)
# Passive modes intentionally skip Go/NoGo pooling, so ``cell_rows`` is empty.
# Retain the identity schema even in that expected state: GUI cells share this
# namespace, and later setup must be able to distinguish "not applicable" from
# a malformed table without indexing a columnless RangeIndex DataFrame.
if dataset_cells.empty:
    dataset_cells = dataset_cells.reindex(columns=[
        'Mouse_ID', 'Cell_counter', 'Cell_type', 'Behavior_Category',
        'Sample_ID', 'Sample_Unit', 'Recording_Type',
    ])
dataset_cells = apply_exclusions(
    dataset_cells, label='Section 1: dataset_cells', recording_type='whole')
if _gonogo_mode:
    print(f"Built pooled {analysis_sample_unit}-level dataset: "
          f"{len(dataset_cells)} {analysis_sample_unit}(s)")
else:
    print("Passive mode: Go/NoGo pooling skipped as expected; passive samples "
          "will be built from the selected passive sweeps.")


def _build_lfp_gonogo_dataset(source_rows, lfp_region):
    """Pool retained GoNoGo LFP across selected cells to one row per animal."""
    _lfp_min_trials = _validated_min_trials(
        gonogo_lfp_min_trials, 'gonogo_lfp_min_trials')
    rows = []
    skipped_missing_trace = []
    if source_rows.empty:
        return pd.DataFrame()
    for mouse in source_rows['Mouse_ID'].dropna().unique():
        m_data = source_rows.loc[
            source_rows['Mouse_ID'] == mouse].reset_index(drop=True)
        if m_data.empty:
            continue
        pooled = {oc: {'lfp': [], 'lick': []}
                  for oc in ['Hit', 'Miss', 'Timeout', 'CorrectRejection',
                             'CatchHit', 'CatchMiss']}
        freq_counts = {oc: {} for oc in pooled}
        cell_meta = m_data.iloc[0]
        for _, row in m_data.drop_duplicates(
                ['Cell_counter', 'Sweep_counter']).iterrows():
            trimmedtime = continuous_trace_or_none(
                row.get('Trimmed_time'), min_samples=2)
            lfp = continuous_trace_or_none(row.get('Sweep_ws_LFP'))
            lick = continuous_trace_or_none(row.get('Sweep_ws_licks'))
            if (trimmedtime is None or not np.isfinite(trimmedtime[:2]).all()
                    or lfp is None or lick is None):
                skipped_missing_trace.append(
                    (str(mouse), int(row.get('Cell_counter', 0)),
                     int(row.get('Sweep_counter', 0))))
                continue
            ws_data = {'Vm': lfp, 'LFP': lfp, 'Licks': lick}
            bonsai = row.get('Bonsai_StateTransitions')
            if bonsai is None:
                continue
            bon_pd = normalize_bonsai_dataframe(bonsai[0])
            epochs = extract_trial_epochs(
                ws_data=ws_data, timeframe=[trimmedtime[0], trimmedtime[1]],
                result_dict=bon_pd, sampling_rate=ws_fs,
                baseline=baseline, record=recording)
            for outcome in pooled:
                normalized_lfp = normalize_lfp_trials(
                    epochs[outcome].get('lfp', []),
                    timerange=[-baseline, recording], fs=ws_fs)
                pooled[outcome]['lfp'].extend(normalized_lfp)
                pooled[outcome]['lick'].extend(
                    safe_array_list(epochs[outcome].get('lick', [])))

            def _first_sound(state):
                if 'Sound' not in bon_pd.columns:
                    return None
                values = bon_pd.loc[
                    bon_pd['state_id'] == state, 'Sound'].dropna()
                return int(values.iloc[0]) if len(values) else None

            go_id, nogo_id = _first_sound('Go'), _first_sound('NoGo')
            outcome_tone = {
                'Hit': go_id, 'Miss': go_id,
                'Timeout': nogo_id, 'CorrectRejection': nogo_id,
                'CatchHit': 31, 'CatchMiss': 31,
            }
            for outcome in pooled:
                n_trials = len(epochs[outcome].get('lfp', []))
                if not n_trials:
                    continue
                sound_id = outcome_tone[outcome]
                frequency = (TONE_MAP.get(sound_id, 'Unknown')
                             if sound_id is not None else 'Unknown')
                freq_counts[outcome][frequency] = (
                    freq_counts[outcome].get(frequency, 0) + n_trials)

        if not any(pooled[outcome]['lfp'] for outcome in pooled):
            continue
        row_dict = {
            'Mouse_ID': cell_meta['Mouse_ID'],
            'Mouse_sex': cell_meta.get('Mouse_sex'),
            'Group': cell_meta.get('Group'),
            'Behavior_Category': classify_expertise(cell_meta.get('Group')),
            'Brain_Region': lfp_region,
            'Whole_Cell_Brain_Region': selected_brain_region,
            'LFP_Brain_Region': lfp_region,
            'Cell_counter': 0,
            'Cell_type': 'LFP',
            'Recording_Type': 'LFP',
            'Sample_ID': str(mouse),
            'Sample_Unit': 'animal',
            'Treatment': cell_meta.get('Treatment'),
            'Administration': cell_meta.get('Administration'),
            'Dose': cell_meta.get('Dose'),
            'freq_counts': freq_counts,
        }
        for outcome in OUTCOME_SUFFIX:
            traces = pooled[outcome]['lfp']
            row_dict[f'Vm_{outcome}_all'] = traces
            row_dict[f'LFP_{outcome}_all'] = traces
            row_dict[f'Lick_{outcome}_all'] = pooled[outcome]['lick']
            row_dict[f'{outcome}_trial'] = len(traces)
            add_metrics_to_row(
                row_dict, outcome, OUTCOME_SUFFIX[outcome],
                compute_lfp_metrics(traces, fs=ws_fs,
                                    baseline_sec=baseline_sec))

        n_hit = len(pooled['Hit']['lfp'])
        n_miss = len(pooled['Miss']['lfp'])
        n_timeout = len(pooled['Timeout']['lfp'])
        n_cr = len(pooled['CorrectRejection']['lfp'])
        hit_rate = (n_hit / (n_hit + n_miss)
                    if (n_hit + n_miss) >= _lfp_min_trials else np.nan)
        fa_rate = (n_timeout / (n_timeout + n_cr)
                   if (n_timeout + n_cr) >= _lfp_min_trials else np.nan)
        row_dict.update({
            'Hit_rate': hit_rate,
            'FA_rate': fa_rate,
            'n_Go_total': n_hit + n_miss,
            'n_NoGo_total': n_timeout + n_cr,
            'dprime': dprime(
                hit_rate=hit_rate, fa_rate=fa_rate,
                n_go=n_hit + n_miss or None,
                n_nogo=n_timeout + n_cr or None),
            'response_time_s': mean_response_time(
                pooled['Hit']['lick'], fs=ws_fs,
                threshold=lick_threshold, min_ili_sec=min_ili_sec,
                tone_baseline_sec=baseline_sec, response_window_sec=1.0,
                summary='mean'),
        })
        rows.append(row_dict)
    if skipped_missing_trace:
        preview = ', '.join(
            f'{mouse} cell {cell} sweep {sweep}'
            for mouse, cell, sweep in skipped_missing_trace[:10])
        remainder = len(skipped_missing_trace) - 10
        if remainder > 0:
            preview += f', and {remainder} more'
        print(f"LFP {lfp_region}: skipped {len(skipped_missing_trace)} "
              f"GoNoGo row(s) without usable LFP/lick/time traces: {preview}")
    return apply_exclusions(
        pd.DataFrame(rows), label=f'Section 1: LFP {lfp_region}',
        recording_type='lfp')


dataset_lfp_by_region = {}
if _gonogo_mode:
    for _lfp_region in _lfp_regions:
        _lfp_go = final_master_dataset.loc[
            (final_master_dataset['Sweep_type'] == 'GoNoGo') &
            (final_master_dataset['LFP_Brain_Region'] == _lfp_region)
        ].reset_index(drop=True)
        dataset_lfp_by_region[_lfp_region] = _build_lfp_gonogo_dataset(
            _lfp_go, _lfp_region)
        print(f"Built pooled LFP dataset for {_lfp_region}: "
              f"{len(dataset_lfp_by_region[_lfp_region])} animal(s)")
dataset_lfp = (pd.concat(
    [df for df in dataset_lfp_by_region.values() if not df.empty],
    ignore_index=True) if any(not df.empty for df in dataset_lfp_by_region.values())
    else pd.DataFrame())

if _gonogo_mode:
    available_cell_types = sorted(
        dataset_cells['Cell_type'].dropna().unique().tolist())
else:
    # PASSIVE: derive cell types from the passive sweeps (dataset_cells is empty
    # in this mode). Honors the manual exclusion filter so the offered types
    # match what the passive group analysis will actually plot.
    _passive_all = final_master_dataset.loc[
        final_master_dataset['Sweep_type'] == _passive_sweep_type
    ].reset_index(drop=True)
    _passive_all = apply_exclusions(
        _passive_all, label='Section 1: passive types', recording_type='whole')
    _passive_n_cells = len(_passive_all[
        ['Mouse_ID', 'Cell_counter']
    ].dropna().drop_duplicates())
    available_cell_types = sorted(
        _passive_all['Cell_type'].dropna().astype(str).str.strip().unique().tolist())
    print(f"PASSIVE mode ({ANALYSIS_TYPE}): cell types from "
          f"{_passive_sweep_type} sweeps ({_passive_n_cells} selected "
          "Whole-cell cell(s))")
print("Available cell types:", available_cell_types)

user_celltype = input(
    "Enter cell type(s) to analyze (e.g. D1 or D1,D2,CIN or ALL): ").strip()
cell_types_final = (available_cell_types if user_celltype.upper() == 'ALL'
                    else [x.strip() for x in user_celltype.split(',')
                          if x.strip() in available_cell_types])
print(f"Analyzing cell types: {cell_types_final}")
if _lfp_regions:
    print("LFP analysis will run only for selected region: "
          + selected_lfp_brain_region)

# Shared Go/No-Go context belongs to the pooled-data setup, not to Section 2.
# Keeping it here makes every later Go/NoGo analysis cell runnable immediately
# after Steps 1-3. Passive modes have no Go/NoGo rows by design and must not
# index that empty context; their later cells read selected passive sweeps
# directly from ``final_master_dataset``.
if _gonogo_mode:
    included_keys = set(zip(
        dataset_cells['Mouse_ID'].astype(str),
        dataset_cells['Cell_counter'].astype(int)))
    dataset_cells_filtered = dataset_cells[
        dataset_cells.apply(
            lambda row: (str(row['Mouse_ID']), int(row['Cell_counter']))
            in included_keys,
            axis=1)
    ].copy()
    print(f"Included cells after shared whitelist filter: "
          f"{len(dataset_cells_filtered)}")
else:
    included_keys = set()
    dataset_cells_filtered = dataset_cells.copy()
    print("Passive mode: Go/NoGo whitelist is not applicable; continuing with "
          f"{_passive_n_cells} selected passive Whole-cell cell(s).")
_sample_word = 'cell'
_sample_word_plural = 'cells'



# =========================================================
# SECTION 2 — MANUAL WHOLE-CELL / LFP COMPARISON
# =========================================================
#%% SECTION 2 — Manual whole-cell / LFP comparison
# Exactly one configured comparison is generated per Run click. These settings
# live here so the comparison tab owns every selector, test, window, and axis.
comparison_signal = 'Whole-cell'       # 'Whole-cell' or 'LFP'
comparison_lfp_region = ''             # used only for LFP
comparison_group_a_cell_type = 'D1'    # ignored for LFP
comparison_group_a_behavior = 'Expert'
comparison_group_a_outcome = 'Hit'
comparison_group_b_cell_type = 'D2'    # ignored for LFP
comparison_group_b_behavior = 'Expert'
comparison_group_b_outcome = 'Hit'
comparison_timebin_test = 'Mann-Whitney'
comparison_metric_test = 'Mann-Whitney'

comparison_xlim = (-0.2, 1.0)
comparison_vm_ylim = (-5, 10)
comparison_lfp_ylim = None
comparison_vm_heatmap_vlim = (-15, 15)
comparison_lfp_heatmap_vlim = None
comparison_lick_ylim = (0, 0.2)
comparison_ap_ylim = None
comparison_min_trials = 5
comparison_baseline_window = (-0.2, 0.0)
comparison_delta_window = (0.02, 0.05)
comparison_slope_window = (0.02, 0.03)
comparison_auc_window = (0.05, 0.15)
comparison_bin_ms = 50          # p-value/statistics time bins
comparison_event_bin_ms = 50    # first-lick probability + AP-rate histograms

_comparison_group_a = {
    'cell_type': comparison_group_a_cell_type,
    'behavioral_group': comparison_group_a_behavior,
    'outcome': comparison_group_a_outcome,
}
_comparison_group_b = {
    'cell_type': comparison_group_b_cell_type,
    'behavioral_group': comparison_group_b_behavior,
    'outcome': comparison_group_b_outcome,
}
if comparison_signal == 'Whole-cell':
    _comparison_dataset = apply_exclusions(
        dataset_cells, label='Section 2 manual Whole-cell',
        recording_type='whole')
    _comparison_dir = os.path.join(
        analysis_folder, 'Section2_manual_comparison')
    _comparison_trace_ylim = comparison_vm_ylim
    _comparison_heatmap_vlim = comparison_vm_heatmap_vlim
else:
    if comparison_lfp_region not in dataset_lfp_by_region:
        raise ValueError(
            f"Select an available LFP region: {sorted(dataset_lfp_by_region)}")
    _comparison_dataset = apply_exclusions(
        dataset_lfp_by_region[comparison_lfp_region],
        label=f'Section 2 manual LFP {comparison_lfp_region}',
        recording_type='lfp')
    _comparison_dir = os.path.join(
        lfp_analysis_folders[comparison_lfp_region],
        'Section2_manual_comparison')
    _comparison_trace_ylim = comparison_lfp_ylim
    _comparison_heatmap_vlim = comparison_lfp_heatmap_vlim

_comparison_active_min_trials = _minimum_trials_for_signal(
    comparison_signal, comparison_min_trials)
_comparison_result = run_manual_comparison(
    _comparison_dataset,
    signal=comparison_signal, lfp_region=comparison_lfp_region,
    group_a=_comparison_group_a, group_b=_comparison_group_b,
    timebin_test=comparison_timebin_test, metric_test=comparison_metric_test,
    min_trials=_comparison_active_min_trials,
    fs=ws_fs, baseline_sec=baseline_sec,
    baseline_window=comparison_baseline_window,
    delta_window=comparison_delta_window,
    slope_window=comparison_slope_window,
    auc_window=comparison_auc_window,
    bin_ms=comparison_bin_ms, event_bin_ms=comparison_event_bin_ms,
    xlim=comparison_xlim, trace_ylim=_comparison_trace_ylim,
    heatmap_vlim=_comparison_heatmap_vlim,
    lick_ylim=comparison_lick_ylim, ap_ylim=comparison_ap_ylim,
    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
    save_dir=_comparison_dir, preview=preview_figures, **SAVE_KW,
)
comparison_output_paths = _comparison_result['output_paths']
print("✅ Section 2 manual comparison outputs:")
for _comparison_path in comparison_output_paths:
    print(f"   {_comparison_path}")
save_analysis_parameters(extra={
    'Section 2 — manual comparison run': {
        'signal': comparison_signal,
        'lfp_region': comparison_lfp_region,
        'group_a': _comparison_group_a,
        'group_b': _comparison_group_b,
        'timebin_test': comparison_timebin_test,
        'metric_test': comparison_metric_test,
        'minimum_trials_per_sample': _comparison_active_min_trials,
        'pvalue_bin_ms': comparison_bin_ms,
        'lick_ap_histogram_bin_ms': comparison_event_bin_ms,
        'baseline_window': comparison_baseline_window,
        'delta_window': comparison_delta_window,
        'slope_window': comparison_slope_window,
        'auc_window': comparison_auc_window,
        'timebin_excluded_unpaired_ids':
            _comparison_result['prepared']['time_excluded'],
        'metric_excluded_unpaired_ids':
            _comparison_result['prepared']['metric_excluded'],
        'output_paths': comparison_output_paths,
    },
})


# Legacy automatic figures remain unreachable for source compatibility. Fixed
# early/mid/late metric columns are still written to pooled summary CSVs, but
# rebuilt Section 2 figures use only the runtime metrics above.
_group_signal_prefix = 'LFP' if is_lfp_recording else 'Vm'
_group_signal_ylim = (comparison_lfp_ylim if is_lfp_recording
                      else comparison_vm_ylim)
_group_heatmap_limits = (comparison_lfp_heatmap_vlim if is_lfp_recording
                         else comparison_vm_heatmap_vlim)
_group_heatmap_vmin = (_group_heatmap_limits[0]
                       if _group_heatmap_limits is not None else None)
_group_heatmap_vmax = (_group_heatmap_limits[1]
                       if _group_heatmap_limits is not None else None)
_sample_word = 'animal' if is_lfp_recording else 'cell'
_sample_word_plural = f'{_sample_word}s'
for ctype in []:
    _category_label = (f'{selected_brain_region} LFP'
                       if is_lfp_recording else ctype)
    print(f"\n{'='*30}\nAnalyzing {_category_label}\n{'='*30}")
    celltype_savedir = os.path.join(analysis_folder, ctype)
    os.makedirs(celltype_savedir, exist_ok=True)
    df_ct = dataset_cells.loc[dataset_cells['Cell_type'] == ctype].copy()
    # ---- Four-panel per-cell Vm heatmap, separated by expertise ----
    for behav_cat in ['Naive', 'Expert']:
        df_grp = df_ct.loc[df_ct['Behavior_Category'] == behav_cat].copy()
        if df_grp.empty:
            print(f"{_category_label} | no {behav_cat} {_sample_word_plural} "
                  "— skipping heatmap")
            continue
        plot_celltype_heatmaps(
            df_grp, ctype,
            group_label=behav_cat,
            ws_fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec,
            vm_xlim=vm_xlim, cmap='bwr',
            vmin=_group_heatmap_vmin, vmax=_group_heatmap_vmax,
            min_trials=min_trials_per_cell,
            signal_prefix=_group_signal_prefix,
            signal_label=primary_delta_label,
            row_unit=_sample_word.title(),
            save_dir=celltype_savedir,
            save_name_base=(f'{ctype}_{behav_cat}_{primary_signal_name}_'
                            'heatmaps_Hit_Miss_FA_CR'),
            preview=preview_figures, **SAVE_KW,
        )

    # ---- Paired outcome figures (Expert only): same shared cells throughout ----
    # For each outcome pair -- Hit/CR, Miss/FA, Hit/Miss, Hit/FA, Miss/CR, FA/CR --
    # keep only cells with >= min_trials in BOTH outcomes, then draw:
    #   1. a two-panel per-cell heatmap (same cell on the same row, ordered by the
    #      first panel's post-tone ΔVm), and
    #   2. the ΔVm mean±SEM + per-bin Mann-Whitney p-value strip + first-lick PSTH
    #      + AP firing-rate panel (plot_vm_ap_lick_panel), on that SAME shared set,
    #      plus a per-bin p-value CSV.
    _df_expert = df_ct.loc[df_ct['Behavior_Category'] == 'Expert'].copy()
    if not _df_expert.empty:
        for _pair, _tag, _la, _lb, _ca, _cb in [
            ((('Hit', 'Hit'), ('Correct Rejection', 'CorrectRejection')),
             'Hit_vs_CR', 'Hit', 'Correct Rejection', '#1f77b4', '#2ca02c'),
            ((('Miss', 'Miss'), ('False Alarm', 'Timeout')),
             'Miss_vs_FA', 'Miss', 'False Alarm', '#d62728', '#ff7f0e'),
            ((('Hit', 'Hit'), ('Miss', 'Miss')),
             'Hit_vs_Miss', 'Hit', 'Miss', '#1f77b4', '#d62728'),
            ((('Hit', 'Hit'), ('False Alarm', 'Timeout')),
             'Hit_vs_FA', 'Hit', 'False Alarm', '#1f77b4', '#ff7f0e'),
            ((('Miss', 'Miss'), ('Correct Rejection', 'CorrectRejection')),
             'Miss_vs_CR', 'Miss', 'Correct Rejection', '#d62728', '#2ca02c'),
            ((('False Alarm', 'Timeout'), ('Correct Rejection', 'CorrectRejection')),
             'FA_vs_CR', 'False Alarm', 'Correct Rejection', '#ff7f0e', '#2ca02c'),
        ]:
            (_da, _ka), (_db, _kb) = _pair
            plot_paired_outcome_heatmaps(
                _df_expert, ctype, _pair,
                group_label='Expert',
                ws_fs=ws_fs, baseline_sec=baseline_sec,
                recording_sec=recording_sec,
                vm_xlim=vm_xlim, cmap='bwr',
                vmin=_group_heatmap_vmin, vmax=_group_heatmap_vmax,
                min_trials=min_trials_per_cell,
                signal_prefix=_group_signal_prefix,
                signal_label=primary_delta_label,
                row_unit=_sample_word.title(),
                save_dir=celltype_savedir,
                save_name_base=f'{ctype}_Expert_{_tag}_pairedHeatmap',
                preview=preview_figures, **SAVE_KW,
            )

            # Shared-cell set: >= min_trials in BOTH outcomes (Expert).
            _df_shared = _df_expert[
                (_df_expert[f'{_ka}_trial'] >= min_trials_per_cell) &
                (_df_expert[f'{_kb}_trial'] >= min_trials_per_cell)
            ].copy()
            _n_sh = len(_df_shared)
            print(f"{_category_label} | Expert {_ka}/{_kb}: {_n_sh} "
                  f"shared {_sample_word_plural}")
            if _n_sh > 0:
                _ta = count_trials(_df_shared, f'{_group_signal_prefix}_{_ka}_all')
                _tb = count_trials(_df_shared, f'{_group_signal_prefix}_{_kb}_all')
                _bc, _pv = plot_vm_ap_lick_panel(
                    df_a=_df_shared, df_b=_df_shared,
                    outcome_a=_ka, outcome_b=_kb,
                    label_a=_la, label_b=_lb, color_a=_ca, color_b=_cb,
                    title=f'{ctype}: Expert {_la} vs {_lb}',
                    lick_panel=True,
                    lick_outcomes=(_ka, _kb),
                    lick_labels=(f'{_la} first lick', f'{_lb} first lick'),
                    ws_fs=ws_fs, baseline_sec=baseline_sec,
                    recording_sec=recording_sec,
                    vm_xlim=vm_xlim, vm_ylim=_group_signal_ylim,
                    lick_ylim=lick_ylim, ap_ylim=ap_ylim,
                    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                    signal_prefix=_group_signal_prefix,
                    signal_ylabel=primary_delta_label,
                    sample_unit=_sample_word, include_ap=not is_lfp_recording,
                    save_dir=celltype_savedir,
                    save_name_base=(
                        f'{ctype}_Expert_{_tag}_withFirstLickPSTH_'
                        f'{_sample_word_plural.title()}_{_n_sh}_'
                        f'{_ka}Trials_{_ta}_{_kb}Trials_{_tb}'
                    ),
                    preview=preview_figures, **SAVE_KW,
                )
                if _pv is not None and _bc is not None:
                    pd.DataFrame({'time_s': _bc, 'p_value': _pv}).to_csv(
                        os.path.join(
                            celltype_savedir,
                            f'{ctype}_Expert_{_tag}_perbin_pvalues.csv'),
                        index=False)

    for comp in COMPARISONS:
        if comp['kind'] == 'unpaired':
            outcome = comp['outcome']
            suffix  = comp['metric_suffix']
            ga, gb  = comp['group_a'], comp['group_b']
            ca, cb  = comp['color_a'], comp['color_b']
            df_a = filter_cells(df_ct, f'{outcome}_trial',
                                min_trials_per_cell, group_cat=ga)
            df_b = filter_cells(df_ct, f'{outcome}_trial',
                                min_trials_per_cell, group_cat=gb)
            n_a, n_b = len(df_a), len(df_b)
            t_a = count_trials(df_a, f'{_group_signal_prefix}_{outcome}_all')
            t_b = count_trials(df_b, f'{_group_signal_prefix}_{outcome}_all')
            print(f"{_category_label} | {ga} {outcome}: {n_a} "
                  f"{_sample_word_plural} | {gb} {outcome}: {n_b} "
                  f"{_sample_word_plural}")

            if n_a > 0 or n_b > 0:
                lick_tag = '_withFirstLickPSTH' if comp['lick_panel'] else ''
                bin_centers_s, pvals = plot_vm_ap_lick_panel(
                    df_a=df_a, df_b=df_b,
                    outcome_a=outcome, outcome_b=outcome,
                    label_a=f'{ga} {outcome}', label_b=f'{gb} {outcome}',
                    color_a=ca, color_b=cb,
                    title=f'{ctype}: {ga} vs {gb} {outcome}',
                    lick_panel=comp['lick_panel'],
                    lick_outcomes=(outcome, outcome),
                    lick_labels=(f'{ga} first lick', f'{gb} first lick'),
                    ws_fs=ws_fs, baseline_sec=baseline_sec,
                    recording_sec=recording_sec,
                    vm_xlim=vm_xlim, vm_ylim=_group_signal_ylim,
                    lick_ylim=lick_ylim, ap_ylim=ap_ylim,
                    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                    signal_prefix=_group_signal_prefix,
                    signal_ylabel=primary_delta_label,
                    sample_unit=_sample_word, include_ap=not is_lfp_recording,
                    save_dir=celltype_savedir,
                    save_name_base=(
                        f'{ctype}_{ga}_vs_{gb}_{outcome}{lick_tag}_'
                        f'{ga[:3]}{_sample_word_plural.title()}_{n_a}_'
                        f'{gb[:3]}{_sample_word_plural.title()}_{n_b}_'
                        f'{ga[:3]}Trials_{t_a}_{gb[:3]}Trials_{t_b}'
                    ),
                    preview=preview_figures, **SAVE_KW,
                )
                if pvals is not None and bin_centers_s is not None:
                    pd.DataFrame({'time_s': bin_centers_s,
                                  'p_value': pvals}).to_csv(
                        os.path.join(
                            celltype_savedir,
                            f'{ctype}_{ga}_vs_{gb}_{outcome}_perbin_pvalues.csv'),
                        index=False)

            if n_a > 0 and n_b > 0:
                for col_suffix, file_tag, plot_title, ylabel in METRICS:
                    if is_lfp_recording and col_suffix == 'fr':
                        continue
                    col = f'{col_suffix}_{suffix}'
                    if is_lfp_recording:
                        plot_title = plot_title.replace('ΔVm', 'ΔLFP').replace(
                            'mV', 'µV')
                        ylabel = ylabel.replace('ΔVm', 'ΔLFP').replace(
                            'mV', 'µV')
                    unpaired_plot(
                        df_a, df_b, col, ga, gb,
                        f'{ctype} {plot_title} ({outcome})', ylabel=ylabel,
                        color_a=ca, color_b=cb,
                        save_dir=celltype_savedir,
                        save_name_base=(
                            f'{ctype}_{ga}_vs_{gb}_{outcome}_{file_tag}_'
                            f'{ga[:3]}{_sample_word_plural.title()}_{n_a}_'
                            f'{gb[:3]}{_sample_word_plural.title()}_{n_b}'
                        ),
                        preview=preview_figures, **SAVE_KW,
                    )

        elif comp['kind'] == 'paired':
            oc_a, oc_b = comp['outcome_a'],       comp['outcome_b']
            sx_a, sx_b = comp['metric_suffix_a'], comp['metric_suffix_b']
            la,   lb   = comp['label_a'],          comp['label_b']
            ca,   cb   = comp['color_a'],          comp['color_b']
            df_pair = df_ct[
                (df_ct['Behavior_Category'] == 'Expert') &
                (df_ct[f'{oc_a}_trial'] >= min_trials_per_cell) &
                (df_ct[f'{oc_b}_trial'] >= min_trials_per_cell)
            ].copy()
            n_pair = len(df_pair)
            print(f"{_category_label} | Expert {oc_a}/{oc_b} paired metrics: "
                  f"{n_pair} {_sample_word_plural}")

            # NOTE: the ΔVm mean±SEM + p-value strip + first-lick PSTH + AP panel
            # for FalseAlarm vs CR is now produced (together with a per-cell
            # heatmap) by the unified paired-outcome block above (the 'FA_vs_CR'
            # entry). This comparison keeps ONLY its unique per-metric paired
            # scatter plots to avoid drawing the same panel twice.
            if n_pair >= 1:
                for col_suffix, file_tag, plot_title, ylabel in METRICS:
                    if is_lfp_recording and col_suffix == 'fr':
                        continue
                    if is_lfp_recording:
                        plot_title = plot_title.replace('ΔVm', 'ΔLFP').replace(
                            'mV', 'µV')
                        ylabel = ylabel.replace('ΔVm', 'ΔLFP').replace(
                            'mV', 'µV')
                    paired_plot(
                        df_pair, f'{col_suffix}_{sx_a}', f'{col_suffix}_{sx_b}',
                        la, lb, f'{ctype} {plot_title}', ylabel=ylabel,
                        color_a=ca, color_b=cb,
                        save_dir=celltype_savedir,
                        save_name_base=(
                            f'{ctype}_Expert_FalseAlarm_vs_{sx_b}_'
                            f'{file_tag}_{_sample_word_plural.title()}_{n_pair}'
                        ),
                        preview=preview_figures, **SAVE_KW,
                    )

            if n_pair < 2:
                print(f"{_category_label}: only {n_pair} paired "
                      f"{_sample_word_plural} — "
                      f"Wilcoxon stats not valid.")


# =========================================================
# SECTION 2 SOUND-FREQUENCY COUNTS  (per-figure tone breakdown -> CSV)
# For each Section-2 grouping (Cell_type x Behavior_Category x outcome), count
# how many trials of each tone frequency (5.6 kHz / 11 kHz / no tone) contributed,
# using the per-trial Sound ID captured in Section 1 (freq_counts). Only cells
# reaching min_trials_per_cell in that outcome are counted, matching the figures.
# =========================================================
_freq_rows = []
for _, _cr in dataset_cells.iterrows():
    _fc = _cr.get('freq_counts')
    if not isinstance(_fc, dict):
        continue
    _ct = _cr.get('Cell_type')
    _grp = _cr.get('Behavior_Category')
    for _oc, _by_freq in _fc.items():
        # Only cells that qualify for the figure (>= min_trials in this outcome).
        if int(_cr.get(f'{_oc}_trial', 0)) < min_trials_per_cell:
            continue
        for _freq, _n in _by_freq.items():
            _freq_rows.append({
                'Cell_type': _ct, 'Behavior_Category': _grp,
                'outcome': _oc, 'frequency': _freq, 'n_trials': int(_n),
            })

if _freq_rows:
    _freq_df = (pd.DataFrame(_freq_rows)
                .groupby(['Cell_type', 'Behavior_Category', 'outcome',
                          'frequency'], as_index=False)
                .agg(n_trials=('n_trials', 'sum'),
                     n_cells=('n_trials', 'size')))
    if is_lfp_recording:
        _freq_df = _freq_df.rename(columns={'n_cells': 'n_animals'})
else:
    _freq_sample_col = 'n_animals' if is_lfp_recording else 'n_cells'
    _freq_df = pd.DataFrame(columns=['Cell_type', 'Behavior_Category',
                                     'outcome', 'frequency',
                                     'n_trials', _freq_sample_col])
_freq_csv = os.path.join(analysis_folder, 'Section2_sound_frequency_counts.csv')
_freq_df.to_csv(_freq_csv, index=False)
print(f"✅ Saved Section 2 sound-frequency counts: {_freq_csv} "
      f"({len(_freq_df)} rows)")

# One row per recorded Whole-cell sample, preserving the actual counterbalanced
# Go/NoGo assignment even when a cell has too few valid trials for a Section 2
# figure. This complements (rather than replaces) the grouped trial-count CSV.
_cell_tone_df = build_cell_tone_assignment_table(dataset_cells)
_cell_tone_csv = os.path.join(
    analysis_folder, 'Section2_cell_go_nogo_frequencies.csv')
_cell_tone_df.to_csv(_cell_tone_csv, index=False)
print(f"✅ Saved per-cell Go/NoGo frequencies: {_cell_tone_csv} "
      f"({len(_cell_tone_df)} rows)")


# =========================================================
# WRAP-UP: save CSV  (intrinsic section reads this)
# =========================================================
print("\n✅ Behavioral / Vm analysis complete.")
print(f"✅ dataset_cells shape: {dataset_cells.shape}")
summary_csv = os.path.join(
    analysis_folder,
    ('pooled_animal_level_summary.csv' if is_lfp_recording
     else 'pooled_cell_level_summary.csv'))
dataset_cells.to_csv(summary_csv, index=False)
print(f"✅ Saved summary CSV: {summary_csv}")


def _run_lfp_section2(lfp_df, lfp_region, output_folder):
    """Run the compatible Section-2 plots with one animal per LFP row."""
    lfp_min_trials = _validated_min_trials(
        gonogo_lfp_min_trials, 'gonogo_lfp_min_trials')
    lfp_df = apply_exclusions(
        lfp_df, label=f'Section 2 LFP {lfp_region}', recording_type='lfp')
    if lfp_df.empty:
        print(f"LFP {lfp_region}: no eligible GoNoGo trials — skip Section 2")
        return
    plot_dir = os.path.join(output_folder, 'LFP')
    os.makedirs(plot_dir, exist_ok=True)
    signal_prefix = 'LFP'
    signal_label = 'ΔLFP (µV)'
    heat_vmin = lfp_heatmap_vlim[0] if lfp_heatmap_vlim is not None else None
    heat_vmax = lfp_heatmap_vlim[1] if lfp_heatmap_vlim is not None else None
    for group in ['Naive', 'Expert']:
        group_df = lfp_df[lfp_df['Behavior_Category'] == group].copy()
        if group_df.empty:
            continue
        plot_celltype_heatmaps(
            group_df, 'LFP', group_label=group, ws_fs=ws_fs,
            baseline_sec=baseline_sec, recording_sec=recording_sec,
            vm_xlim=vm_xlim, cmap='bwr', vmin=heat_vmin, vmax=heat_vmax,
            min_trials=lfp_min_trials, signal_prefix=signal_prefix,
            signal_label=signal_label, row_unit='Animal', save_dir=plot_dir,
            save_name_base=f'LFP_{lfp_region}_{group}_heatmaps_Hit_Miss_FA_CR',
            preview=preview_figures, **SAVE_KW)

    expert = lfp_df[lfp_df['Behavior_Category'] == 'Expert'].copy()
    for ((label_a, outcome_a), (label_b, outcome_b), tag,
         color_a, color_b) in [
        (('Hit', 'Hit'), ('Correct Rejection', 'CorrectRejection'),
         'Hit_vs_CR', '#1f77b4', '#2ca02c'),
        (('Miss', 'Miss'), ('False Alarm', 'Timeout'),
         'Miss_vs_FA', '#d62728', '#ff7f0e'),
        (('Hit', 'Hit'), ('Miss', 'Miss'),
         'Hit_vs_Miss', '#1f77b4', '#d62728'),
        (('Hit', 'Hit'), ('False Alarm', 'Timeout'),
         'Hit_vs_FA', '#1f77b4', '#ff7f0e'),
        (('Miss', 'Miss'), ('Correct Rejection', 'CorrectRejection'),
         'Miss_vs_CR', '#d62728', '#2ca02c'),
        (('False Alarm', 'Timeout'), ('Correct Rejection', 'CorrectRejection'),
         'FA_vs_CR', '#ff7f0e', '#2ca02c'),
    ]:
        shared = expert[
            (expert[f'{outcome_a}_trial'] >= lfp_min_trials) &
            (expert[f'{outcome_b}_trial'] >= lfp_min_trials)].copy()
        if shared.empty:
            continue
        plot_paired_outcome_heatmaps(
            shared, 'LFP', ((label_a, outcome_a), (label_b, outcome_b)),
            group_label='Expert', ws_fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec, vm_xlim=vm_xlim, cmap='bwr',
            vmin=heat_vmin, vmax=heat_vmax, min_trials=lfp_min_trials,
            signal_prefix=signal_prefix, signal_label=signal_label,
            row_unit='Animal', save_dir=plot_dir,
            save_name_base=f'LFP_{lfp_region}_Expert_{tag}_pairedHeatmap',
            preview=preview_figures, **SAVE_KW)
        centers, pvals = plot_vm_ap_lick_panel(
            df_a=shared, df_b=shared,
            outcome_a=outcome_a, outcome_b=outcome_b,
            label_a=label_a, label_b=label_b,
            color_a=color_a, color_b=color_b,
            title=f'{lfp_region} LFP: Expert {label_a} vs {label_b}',
            lick_panel=True, lick_outcomes=(outcome_a, outcome_b),
            lick_labels=(f'{label_a} first lick', f'{label_b} first lick'),
            ws_fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec, vm_xlim=vm_xlim, vm_ylim=lfp_ylim,
            lick_ylim=lick_ylim, ap_ylim=ap_ylim,
            lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
            signal_prefix=signal_prefix, signal_ylabel=signal_label,
            sample_unit='animal', include_ap=False, save_dir=plot_dir,
            save_name_base=f'LFP_{lfp_region}_Expert_{tag}_n{len(shared)}',
            preview=preview_figures, **SAVE_KW)
        if centers is not None and pvals is not None:
            pd.DataFrame({'time_s': centers, 'p_value': pvals}).to_csv(
                os.path.join(plot_dir,
                             f'LFP_{lfp_region}_Expert_{tag}_pvalues.csv'),
                index=False)

    for comp in COMPARISONS:
        if comp['kind'] == 'unpaired':
            outcome = comp['outcome']
            left = filter_cells(lfp_df, f'{outcome}_trial',
                                lfp_min_trials,
                                group_cat=comp['group_a'])
            right = filter_cells(lfp_df, f'{outcome}_trial',
                                 lfp_min_trials,
                                 group_cat=comp['group_b'])
            if not left.empty or not right.empty:
                plot_vm_ap_lick_panel(
                    df_a=left, df_b=right,
                    outcome_a=outcome, outcome_b=outcome,
                    label_a=f"{comp['group_a']} {outcome}",
                    label_b=f"{comp['group_b']} {outcome}",
                    color_a=comp['color_a'], color_b=comp['color_b'],
                    title=f'{lfp_region} LFP: {outcome}',
                    lick_panel=comp['lick_panel'],
                    lick_outcomes=(outcome, outcome),
                    lick_labels=(f"{comp['group_a']} first lick",
                                 f"{comp['group_b']} first lick"),
                    ws_fs=ws_fs, baseline_sec=baseline_sec,
                    recording_sec=recording_sec, vm_xlim=vm_xlim,
                    vm_ylim=lfp_ylim,
                    lick_ylim=lick_ylim, ap_ylim=ap_ylim,
                    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                    signal_prefix='LFP', signal_ylabel=signal_label,
                    sample_unit='animal', include_ap=False, save_dir=plot_dir,
                    save_name_base=(f'LFP_{lfp_region}_{comp["group_a"]}_vs_'
                                    f'{comp["group_b"]}_{outcome}'),
                    preview=preview_figures, **SAVE_KW)
            if not left.empty and not right.empty:
                for col_suffix, file_tag, title, ylabel in METRICS:
                    if col_suffix == 'fr':
                        continue
                    unpaired_plot(
                        left, right, f'{col_suffix}_{comp["metric_suffix"]}',
                        comp['group_a'], comp['group_b'],
                        f'{lfp_region} LFP {title}'.replace('ΔVm', 'ΔLFP'),
                        ylabel=ylabel.replace('ΔVm', 'ΔLFP')
                        .replace('mV', 'µV'), color_a=comp['color_a'],
                        color_b=comp['color_b'], save_dir=plot_dir,
                        save_name_base=f'LFP_{lfp_region}_{outcome}_{file_tag}',
                        preview=preview_figures, **SAVE_KW)
        else:
            paired = lfp_df[
                (lfp_df['Behavior_Category'] == 'Expert') &
                (lfp_df[f'{comp["outcome_a"]}_trial'] >= lfp_min_trials) &
                (lfp_df[f'{comp["outcome_b"]}_trial'] >= lfp_min_trials)]
            for col_suffix, file_tag, title, ylabel in METRICS:
                if paired.empty or col_suffix == 'fr':
                    continue
                paired_plot(
                    paired, f'{col_suffix}_{comp["metric_suffix_a"]}',
                    f'{col_suffix}_{comp["metric_suffix_b"]}',
                    comp['label_a'], comp['label_b'],
                    f'{lfp_region} LFP {title}'.replace('ΔVm', 'ΔLFP'),
                    ylabel=ylabel.replace('ΔVm', 'ΔLFP')
                    .replace('mV', 'µV'), color_a=comp['color_a'],
                    color_b=comp['color_b'], save_dir=plot_dir,
                    save_name_base=f'LFP_{lfp_region}_paired_{file_tag}',
                    preview=preview_figures, **SAVE_KW)

    lfp_df.to_csv(os.path.join(
        output_folder, 'pooled_animal_level_summary.csv'), index=False)
    freq_rows = []
    for _, row in lfp_df.iterrows():
        for outcome, by_frequency in (row.get('freq_counts') or {}).items():
            if int(row.get(f'{outcome}_trial', 0)) < lfp_min_trials:
                continue
            for frequency, count in by_frequency.items():
                freq_rows.append({'Behavior_Category': row['Behavior_Category'],
                                  'outcome': outcome, 'frequency': frequency,
                                  'n_trials': int(count)})
    if freq_rows:
        freq_df = (pd.DataFrame(freq_rows)
                   .groupby(['Behavior_Category', 'outcome', 'frequency'],
                            as_index=False)
                   .agg(n_trials=('n_trials', 'sum'),
                        n_animals=('n_trials', 'size')))
    else:
        freq_df = pd.DataFrame(columns=[
            'Behavior_Category', 'outcome', 'frequency',
            'n_trials', 'n_animals'])
    freq_df.to_csv(os.path.join(
        output_folder, 'Section2_sound_frequency_counts.csv'), index=False)
    print(f"✅ LFP Section 2 complete: {lfp_region} -> {output_folder}")


for _lfp_region, _lfp_dataset in dataset_lfp_by_region.items():
    # Preserve the established pooled summary and tone-frequency tables. The
    # automatic LFP figure matrix is intentionally not called; the configured
    # manual comparison above is the sole Section 2 figure run.
    _lfp_output = lfp_analysis_folders[_lfp_region]
    _lfp_dataset = apply_exclusions(
        _lfp_dataset, label=f'Section 2 LFP {_lfp_region}',
        recording_type='lfp')
    _lfp_dataset.to_csv(os.path.join(
        _lfp_output, 'pooled_animal_level_summary.csv'), index=False)
    _lfp_freq_rows = []
    for _, _lfp_row in _lfp_dataset.iterrows():
        for _lfp_outcome, _lfp_by_frequency in (
                _lfp_row.get('freq_counts') or {}).items():
            if int(_lfp_row.get(f'{_lfp_outcome}_trial', 0)) < \
                    _validated_min_trials(
                        gonogo_lfp_min_trials, 'gonogo_lfp_min_trials'):
                continue
            for _lfp_frequency, _lfp_count in _lfp_by_frequency.items():
                _lfp_freq_rows.append({
                    'Behavior_Category': _lfp_row['Behavior_Category'],
                    'outcome': _lfp_outcome,
                    'frequency': _lfp_frequency,
                    'n_trials': int(_lfp_count),
                })
    if _lfp_freq_rows:
        _lfp_freq_df = (pd.DataFrame(_lfp_freq_rows)
                        .groupby(['Behavior_Category', 'outcome', 'frequency'],
                                 as_index=False)
                        .agg(n_trials=('n_trials', 'sum'),
                             n_animals=('n_trials', 'size')))
    else:
        _lfp_freq_df = pd.DataFrame(columns=[
            'Behavior_Category', 'outcome', 'frequency',
            'n_trials', 'n_animals'])
    _lfp_freq_df.to_csv(os.path.join(
        _lfp_output, 'Section2_sound_frequency_counts.csv'), index=False)

# Build whitelist directly from dataset_cells already in memory
# — shared by both the behavioral characterization and intrinsic sections
included_keys = set(
    zip(dataset_cells['Mouse_ID'].astype(str),
        dataset_cells['Cell_counter'].astype(int))
)
print(f"Included {analysis_sample_unit}s (from dataset_cells): "
      f"{len(included_keys)}")

# Filter dataset_cells to only included cells
# (identity filter here — all rows in dataset_cells ARE the included cells,
# but kept explicit so the pattern matches the intrinsic section exactly)
dataset_cells_filtered = dataset_cells[
    dataset_cells.apply(
        lambda r: (str(r['Mouse_ID']), int(r['Cell_counter'])) in included_keys,
        axis=1
    )
].copy()
print(f"{analysis_sample_unit.capitalize()}s after whitelist filter: "
      f"{len(dataset_cells_filtered)}")


# =========================================================
# SECTION 2.1 — ΔVm ALIGNED TO THE FIRST LICK  (Hit + FalseAlarm)
# Tone-EVOKED licking: for each Hit and FalseAlarm (== Timeout, a NoGo lick)
# trial, re-align the Vm to that trial's FIRST lick after the tone. Needs NO DLC
# tracking — it reuses the tone-aligned Vm/lick epochs Section 1 already built
# (Vm_<outcome>_all / Lick_<outcome>_all on dataset_cells), which are ALREADY
# AP-cleaned and baselined to the -0.2..0 s PRE-TONE window by Datanormalizer.
#
# Per trial: find the first lick after the tone; DROP the trial if that lick is
# within 0..0.2 s after the tone (too fast); otherwise re-slice the (already
# pre-tone-baselined) Vm to -0.5..+0.5 s around the first lick (t=0 = 1st lick).
# One figure per (cell type x outcome), comparing Naive vs Expert — the "Hit"
# column layout of the reference panel (dSPN = D1, iSPN = D2, plus CINs). Cell is
# the statistical unit (per-bin Mann-Whitney across cells, N = cells).
# =========================================================
#%% GONOGO — first-lick comparison
firstlick_signal = 'Whole-cell'       # 'Whole-cell' or 'LFP'
firstlick_lfp_region = ''             # used only for LFP
firstlick_group_a_cell_type = 'D1'    # ignored for LFP
firstlick_group_a_behavior = 'Naive'
firstlick_group_a_outcome = 'Hit'
firstlick_group_b_cell_type = 'D1'    # ignored for LFP
firstlick_group_b_behavior = 'Expert'
firstlick_group_b_outcome = 'Hit'
firstlick_timebin_test = 'Mann-Whitney'
firstlick_min_trials = 5
firstlick_bin_ms = 50
firstlick_event_bin_ms = 50
firstlick_xlim = (-0.5, 0.5)          # x-window for the first-lick-aligned panels
FIRSTLICK_WINDOW = (-0.5, 0.5)        # slice length around the first lick (s)
FIRSTLICK_EXCLUDE_PRE_SEC = 0.2       # drop trials with first lick in (0, 0.2] s
FIRSTLICK_LICK_DEBOUNCE_SEC = 0.1     # 100 ms debounce for the lick-count histogram
firstlick_vm_ylim = (-4, 10)
firstlick_lfp_ylim = None
firstlick_vm_heatmap_vlim = (-15, 15)
firstlick_lfp_heatmap_vlim = None
# (Vm_<outcome>_all is already -0.2..0 s pre-tone baselined by Datanormalizer.)
# Outcomes to align (label -> storage key). FalseAlarm is stored as 'Timeout'.
_FIRSTLICK_OUTCOMES = (('Hit', 'Hit'), ('FalseAlarm', 'Timeout'))
# Naive / Expert colors matching the reference figure (green = Naive, blue = Expert).
_FL_EXPERTISE_COLORS = {'Naive': '#2ca02c', 'Expert': '#1f77b4'}


def _fl_pool_and_means(rows, col):
    """Pool all first-lick-aligned epochs (band) + one nanmean-per-CELL (stats)."""
    traces, cell_means = [], []
    for ep_list in rows[col]:
        ts = safe_array_list(ep_list)
        if ts:
            traces.extend(ts)
            cell_means.append(np.nanmean(np.vstack(ts), axis=0))
    return traces, cell_means


def _fl_pool_events(rows, col):
    """Pool a per-cell list-of-event-times column into one flat list for the group.

    Handles tone-time columns (one float per trial) and lick-time columns (a list
    of times per trial) alike — both flatten to a single 1-D list of times (s).
    """
    out = []
    for cell_val in rows[col]:
        if not isinstance(cell_val, (list, np.ndarray)):
            continue
        for el in cell_val:
            if isinstance(el, (list, tuple, np.ndarray)):
                out.extend(float(x) for x in el)
            else:
                out.append(float(el))
    return out


# --- Build the first-lick-aligned dataset (one row per whitelisted cell) ------
firstlick_rows = []
_firstlick_whole_source = apply_exclusions(
    dataset_cells_filtered, label='Section 2.1 Whole-cell source',
    recording_type='whole')
for _, _cell_row in _firstlick_whole_source.iterrows():
    _row = {
        'Mouse_ID':          _cell_row['Mouse_ID'],
        'Cell_counter':      int(_cell_row['Cell_counter']),
        'Cell_type':         _cell_row['Cell_type'],
        'Behavior_Category': _cell_row['Behavior_Category'],
    }
    for _lbl, _key in _FIRSTLICK_OUTCOMES:
        _aligned_eps, _tone_t, _lick_t = firstlick_aligned_vm(
            _cell_row.get(f'{_group_signal_prefix}_{_key}_all'),
            _cell_row.get(f'Lick_{_key}_all'),
            fs=ws_fs, tone_baseline_sec=baseline_sec,
            lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
            exclude_pre_sec=FIRSTLICK_EXCLUDE_PRE_SEC, window=FIRSTLICK_WINDOW,
            return_events=True, lick_debounce_sec=FIRSTLICK_LICK_DEBOUNCE_SEC)
        _row[f'{_group_signal_prefix}_at_{_lbl}_firstlick_all'] = _aligned_eps
        _row[f'{_lbl}_firstlick_tone_t'] = _tone_t
        _row[f'{_lbl}_firstlick_lick_t'] = _lick_t
        _row[f'{_lbl}_firstlick_n'] = len(_aligned_eps)
    firstlick_rows.append(_row)

dataset_firstlick = apply_exclusions(
    pd.DataFrame(firstlick_rows),
    label='Section 2.1: Vm@first-lick', recording_type='whole')
print(f"Section 2.1: {primary_signal_name}@first-lick "
      f"{_sample_word_plural}: {len(dataset_firstlick)} "
      f"(of {len(dataset_cells_filtered)} whitelisted)")

def _build_lfp_firstlick(lfp_df, lfp_region):
    """Build first-lick-aligned animal rows without plotting a batch matrix."""
    lfp_df = apply_exclusions(
        lfp_df, label=f'Section 2.1 LFP {lfp_region}', recording_type='lfp')
    if lfp_df.empty:
        return pd.DataFrame()
    rows = []
    for _, sample in lfp_df.iterrows():
        item = {
            'Mouse_ID': str(sample['Mouse_ID']), 'Cell_counter': 0,
            'Cell_type': 'LFP',
            'Behavior_Category': sample['Behavior_Category']}
        for label, outcome in _FIRSTLICK_OUTCOMES:
            epochs, tone_t, lick_t = firstlick_aligned_vm(
                sample.get(f'LFP_{outcome}_all'),
                sample.get(f'Lick_{outcome}_all'), fs=ws_fs,
                tone_baseline_sec=baseline_sec,
                lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                exclude_pre_sec=FIRSTLICK_EXCLUDE_PRE_SEC,
                window=FIRSTLICK_WINDOW, return_events=True,
                lick_debounce_sec=FIRSTLICK_LICK_DEBOUNCE_SEC)
            item[f'LFP_at_{label}_firstlick_all'] = epochs
            item[f'{label}_firstlick_tone_t'] = tone_t
            item[f'{label}_firstlick_lick_t'] = lick_t
            item[f'{label}_firstlick_n'] = len(epochs)
        rows.append(item)
    return pd.DataFrame(rows)


_firstlick_label_to_col = {'Hit': 'Hit', 'False Alarm': 'FalseAlarm'}
for _selected_outcome in (firstlick_group_a_outcome,
                          firstlick_group_b_outcome):
    if _selected_outcome not in _firstlick_label_to_col:
        raise ValueError("First-lick outcome must be Hit or False Alarm")

if firstlick_signal == 'Whole-cell':
    _firstlick_selected = dataset_firstlick
    _firstlick_prefix = 'Vm'
    _firstlick_unit = 'cell'
    _firstlick_row_unit = 'Cell'
    _firstlick_dir = os.path.join(analysis_folder, 'Vm_at_first_lick')
    _firstlick_ylim = firstlick_vm_ylim
    _firstlick_heatmap_vlim = firstlick_vm_heatmap_vlim
    _firstlick_ylabel = 'ΔVm (mV)'
elif firstlick_signal == 'LFP':
    if firstlick_lfp_region not in dataset_lfp_by_region:
        raise ValueError(
            f"Select an available LFP region: {sorted(dataset_lfp_by_region)}")
    _firstlick_selected = _build_lfp_firstlick(
        dataset_lfp_by_region[firstlick_lfp_region], firstlick_lfp_region)
    _firstlick_prefix = 'LFP'
    _firstlick_unit = 'mouse'
    _firstlick_row_unit = 'Mouse'
    _firstlick_dir = os.path.join(
        lfp_analysis_folders[firstlick_lfp_region], 'LFP_at_first_lick')
    _firstlick_ylim = firstlick_lfp_ylim
    _firstlick_heatmap_vlim = firstlick_lfp_heatmap_vlim
    _firstlick_ylabel = 'ΔLFP (µV)'
else:
    raise ValueError("firstlick_signal must be Whole-cell or LFP")

def _firstlick_group(cell_type, behavior, outcome):
    _aligned_label = _firstlick_label_to_col[outcome]
    _filters = {'Behavior_Category': behavior}
    if firstlick_signal == 'Whole-cell':
        _filters['Cell_type'] = cell_type
    _cell_prefix = f'{cell_type} ' if firstlick_signal == 'Whole-cell' else ''
    return {
        'label': f'{_cell_prefix}{behavior} {outcome}',
        'filters': _filters,
        'trace_col': f'{_firstlick_prefix}_at_{_aligned_label}_firstlick_all',
        'unit': _firstlick_unit, 'outcome': outcome,
        'event_cols': {
            'tone': f'{_aligned_label}_firstlick_tone_t',
            'lick': f'{_aligned_label}_firstlick_lick_t'},
    }

_firstlick_group_a = _firstlick_group(
    firstlick_group_a_cell_type, firstlick_group_a_behavior,
    firstlick_group_a_outcome)
_firstlick_group_b = _firstlick_group(
    firstlick_group_b_cell_type, firstlick_group_b_behavior,
    firstlick_group_b_outcome)
_firstlick_title_prefix = ('Whole-cell' if firstlick_signal == 'Whole-cell'
                           else f'LFP {firstlick_lfp_region}')
_firstlick_active_min_trials = _minimum_trials_for_signal(
    firstlick_signal, firstlick_min_trials)
_firstlick_result = run_aligned_comparison(
    _firstlick_selected, signal=firstlick_signal,
    group_a=_firstlick_group_a, group_b=_firstlick_group_b,
    test=firstlick_timebin_test, min_trials=_firstlick_active_min_trials,
    fs=ws_fs, baseline_sec=-FIRSTLICK_WINDOW[0],
    recording_sec=FIRSTLICK_WINDOW[1], xlim=firstlick_xlim,
    ylim=_firstlick_ylim, heatmap_vlim=_firstlick_heatmap_vlim,
    ylabel=_firstlick_ylabel,
    title=(f'{_firstlick_title_prefix}: '
           f"{_firstlick_group_a['label']} vs {_firstlick_group_b['label']} "
           'at first lick'),
    analysis_name='firstlick', row_unit=_firstlick_row_unit,
    bin_ms=firstlick_bin_ms, event_bin_ms=firstlick_event_bin_ms,
    tone_hist=True, lick_hist=True, sort_window=(0.0, 0.5),
    baseline_window=(-0.5, 0.0), save_dir=_firstlick_dir,
    preview=preview_figures, **SAVE_KW)
firstlick_output_paths = _firstlick_result['output_paths']
print("✅ Section 2.1 selected first-lick comparison complete")


# =========================================================
# SECTION 2.2 — ΔVm AROUND SPONTANEOUS FIRST-LICKS  (Naive vs Expert)
# Self-initiated licking, NOT a tone response — so this analysis needs NO DLC
# tracking (only Sweep_ws_licks + Sweep_ws_Vm + the Bonsai tone events). It runs
# right after Section 2.1 over ALL whitelisted cells, independent of whether a
# cell has a DLC good-tracking file.
#
# Spontaneous licking = first lick of each bout (new bout after a 0.5 s quiet
# gap), with the tone trigger window (-0.3 .. +1.0 s around each tone) EXCLUDED.
# ΔVm is sliced around each spontaneous onset (aligned to "1st lick") and
# baselined PER EPOCH against its own pre-lick window (SPONTLICK_BASELINE_WIN,
# default -1.0 .. -0.5 s), so ΔVm≈0 there and the trace shows the lick-locked
# change. One figure per cell type (D1, D2, CIN), each comparing Naive vs Expert
# — the layout of the reference panel (dSPN = D1, iSPN = D2, plus CINs). Cell is
# the statistical unit (per-bin Mann-Whitney across cells, N = cells).
# =========================================================
#%% GONOGO — spontaneous-lick comparison + QC
from sippylab_analysis import vm_around_onsets, LickQCRunner
from sippylab_analysis.ephys_processing import remove_aps_and_interpolate as _remove_aps

_SL_SWEEP = 'GoNoGo'              # sweep whose lick/Vm/tones drive this analysis
spont_lick_signal = 'Whole-cell'       # 'Whole-cell' or 'LFP'
spont_lick_lfp_region = ''             # used only for LFP
spont_lick_group_a_cell_type = 'D1'    # ignored for LFP
spont_lick_group_a_behavior = 'Naive'
spont_lick_group_b_cell_type = 'D1'    # ignored for LFP
spont_lick_group_b_behavior = 'Expert'
spont_lick_timebin_test = 'Mann-Whitney'
spont_lick_min_trials = 5
spont_lick_bin_ms = 50
spont_lick_xlim = (-0.5, 0.5)    # x-window for the ΔVm @ spontaneous-lick panels
spont_lick_vm_ylim = (-4, 10)
spont_lick_lfp_ylim = None
spont_lick_vm_heatmap_vlim = (-15, 15)
spont_lick_lfp_heatmap_vlim = None
# Per-epoch pre-lick baseline window (s, relative to the 1st lick).
SPONTLICK_BASELINE_WIN = (-1.0, -0.5)
# Tone-exclusion window (s) around each tone: a lick onset in
# [tone - PRE, tone + POST] is rejected as tone-evoked (not spontaneous). Used
# for BOTH the detection and the QC-overlay shading so they always agree.
SPONTLICK_TONE_PRE_SEC = 0.3
SPONTLICK_TONE_POST_SEC = 2.0
# Naive / Expert colors matching the reference figure (green = Naive, blue = Expert).
_EXPERTISE_COLORS = {'Naive': '#2ca02c', 'Expert': '#1f77b4'}

# Terminal and GUI use this same literal prompt. A QC sample is one unique
# mouse/cell with GoNoGo Vm + lick traces. Analysis still runs for every eligible
# cell; this randomized selection controls only which preview windows open.
_spont_lick_qc_spec = input(
    "Spontaneous-lick QC samples to preview (number or ALL; default 5): "
).strip() or "5"
_spont_lick_qc_candidates = []
_spont_all_source = final_master_dataset[
    final_master_dataset['Sweep_type'] == _SL_SWEEP].copy()
_spont_whole_source = apply_exclusions(
    _spont_all_source, label='Section 2.2 Whole-cell source recordings',
    recording_type='whole')
if spont_lick_signal == 'LFP':
    _spont_source = apply_exclusions(
        _spont_all_source[
            _spont_all_source['LFP_Brain_Region'] == spont_lick_lfp_region],
        label=f'Section 2.2 LFP {spont_lick_lfp_region} QC source',
        recording_type='lfp')
    _spont_qc_trace_column = 'Sweep_ws_LFP'
else:
    _spont_source = _spont_whole_source
    _spont_qc_trace_column = 'Sweep_ws_Vm'
_qc_source = _spont_source.dropna(
        subset=['Mouse_ID', 'Cell_counter']).drop_duplicates(
            ['Mouse_ID', 'Cell_counter'])
for _, _qc_row in _qc_source.iterrows():
    _qc_mouse = str(_qc_row['Mouse_ID'])
    _qc_cell = int(_qc_row['Cell_counter'])
    _qc_sweeps = _spont_source[
        (_spont_source['Mouse_ID'].astype(str) == _qc_mouse) &
        (_spont_source['Cell_counter'] == _qc_cell)
    ]
    if (_qc_sweeps.empty
            or _qc_sweeps.iloc[0].get(_spont_qc_trace_column) is None
            or _qc_sweeps.iloc[0].get('Sweep_ws_licks') is None):
        continue
    _spont_lick_qc_candidates.append((_qc_mouse, _qc_cell))
_spont_lick_qc_selected_order = randomized_qc_subset(
    _spont_lick_qc_candidates, _spont_lick_qc_spec)
_spont_lick_qc_selected = set(_spont_lick_qc_selected_order)
print("[Spontaneous-lick QC] randomized preview selection: "
      + (", ".join(f"{m} cell {c}"
                   for m, c in _spont_lick_qc_selected_order)
         if _spont_lick_qc_selected_order else "none"))

# Explicit preview gate for the randomized sample. None only when the optional
# PyQt/pyqtgraph QC dependency is unavailable.
_spont_lick_qc = LickQCRunner() if LickQCRunner is not None else None


def _sl_pool_and_means(df, col):
    """Pool all epochs (mean±SEM band) + one nanmean-per-CELL (per-bin stats)."""
    traces, cell_means = [], []
    if col not in df.columns:
        return traces, cell_means
    for trials in df[col]:
        ts = safe_array_list(trials)
        if ts:
            traces.extend(ts)
            cell_means.append(np.nanmean(np.vstack(ts), axis=0))
    return traces, cell_means


# --- Build spontaneous-lick signal dataset (one row per cell OR animal) -------
spont_lick_rows = []
for _, _cell_row in dataset_cells_filtered.iterrows():
    _mouse = str(_cell_row['Mouse_ID'])
    _cell = int(_cell_row['Cell_counter'])
    _sd = _spont_whole_source[
        _spont_whole_source['Mouse_ID'].astype(str) == _mouse]
    _sd = _sd[_sd['Cell_counter'] == _cell]
    _spont_eps = []
    for _, _sweep_row in _sd.iterrows():
        _source_cell = int(_sweep_row['Cell_counter'])
        _signal_raw = _sweep_row.get('Sweep_ws_Vm')
        _lick_raw = _sweep_row.get('Sweep_ws_licks')
        if _signal_raw is None or _lick_raw is None:
            continue

        _signal_raw = np.asarray(_signal_raw, dtype=float)
        _lick_raw = np.asarray(_lick_raw, dtype=float)
        try:
            _trim = resolve_ws_trim(
                _sweep_row.get('Trimmed_time'),
                min(len(_signal_raw), len(_lick_raw)), ws_fs)
        except ValueError as _e:
            print(f"  - {_mouse} cell {_source_cell}: invalid Trimmed_time "
                  f"({_e}); spontaneous-lick sweep skipped")
            continue
        _signal_raw = _signal_raw[_trim.start_sample:_trim.stop_sample]
        _lick_local = _lick_raw[_trim.start_sample:_trim.stop_sample]

        # Tone events exclude evoked licks. Catch states remain spontaneous.
        _sound_ws_indices = []
        _bon_qc = None
        if _sweep_row['Bonsai_StateTransitions'] is not None:
            _bon_abs = normalize_bonsai_dataframe(
                _sweep_row['Bonsai_StateTransitions'][0])
            _bon = event_rows_in_trim(_bon_abs, _trim, local_ws=True)
            _tones = _bon[_bon['state_id'].isin(SOUND_PLAYED_STATES)]
            _sound_ws_indices = (_tones['Wavesurfer'].dropna()
                                 .astype(float).values.tolist())
            _bon_qc = _bon.copy()
            _bon_qc['state_id'] = _bon_qc['state_id'].replace(
                {'CatchGo': 'CatchTrial', 'CatchNoGo': 'CatchTrial'})

        # Whole-cell Vm is AP-cleaned; LFP is used directly and never enters the
        # AP detector.
        _signal_clean = _remove_aps(
            _signal_raw, sampling_rate=ws_fs,
            cell_type=str(_cell_row.get('Cell_type', '')))[0]
        _spont_lick_idx = spontaneous_lick_onsets(
            _lick_local, _sound_ws_indices, fs=ws_fs,
            threshold=lick_threshold, min_ili_sec=min_ili_sec,
            tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
            tone_post_sec=SPONTLICK_TONE_POST_SEC, bout_gap_sec=0.5)

        if _spont_lick_qc is not None and spont_lick_signal == 'Whole-cell':
            _spont_lick_qc.maybe_preview(
                _lick_local, _spont_lick_idx,
                sound_ws_indices=_sound_ws_indices, ws_fs=ws_fs,
                tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
                tone_post_sec=SPONTLICK_TONE_POST_SEC,
                threshold=lick_threshold, behavior_df=_bon_qc,
                vm_trace=_signal_clean,
                cell_id=(f"{_mouse} cell {_source_cell} "
                         f"({primary_signal_name})"),
                preview=(_mouse, _source_cell) in _spont_lick_qc_selected)

        _spont_eps.extend(vm_around_onsets(
            _signal_clean, _spont_lick_idx, baseline_sec=baseline_sec,
            record_sec=recording_sec, ws_fs=ws_fs, delta=True,
            baseline_window=SPONTLICK_BASELINE_WIN))
    if not _spont_eps:
        continue
    spont_lick_rows.append({
        'Mouse_ID':          _mouse,
        'Cell_counter':      _cell,
        'Cell_type':         _cell_row['Cell_type'],
        'Behavior_Category': _cell_row['Behavior_Category'],
        f'{_group_signal_prefix}_at_SpontLick_onset_all': _spont_eps,
        'SpontLick_onset_n': len(_spont_eps),
    })

dataset_spont_lick = apply_exclusions(
    pd.DataFrame(spont_lick_rows),
    label='Section 2.2: Vm@spontaneous-lick', recording_type='whole')
print(f"Section 2.2: {primary_signal_name}@spontaneous-lick "
      f"{_sample_word_plural}: {len(dataset_spont_lick)} "
      f"(of {len(dataset_cells_filtered)} whitelisted)")

_SL_COL = f'{_group_signal_prefix}_at_SpontLick_onset_all'
_SL_N = 'SpontLick_onset_n'


def _build_lfp_spontaneous_lick(lfp_df, lfp_region):
    """Build spontaneous-lick-aligned LFP rows pooled to one animal."""
    lfp_df = apply_exclusions(
        lfp_df, label=f'Section 2.2 LFP {lfp_region}', recording_type='lfp')
    if lfp_df.empty:
        return pd.DataFrame()
    rows = []
    region_source = apply_exclusions(
        final_master_dataset[
            (final_master_dataset['Sweep_type'] == _SL_SWEEP) &
            (final_master_dataset['LFP_Brain_Region'] == lfp_region)].copy(),
        label=f'Section 2.2 LFP {lfp_region} source',
        recording_type='lfp')
    for _, sample in lfp_df.iterrows():
        mouse = str(sample['Mouse_ID'])
        sweeps = region_source[
            region_source['Mouse_ID'].astype(str) == mouse]
        all_epochs = []
        for _, sweep in sweeps.iterrows():
            signal = sweep.get('Sweep_ws_LFP')
            lick = sweep.get('Sweep_ws_licks')
            if signal is None or lick is None:
                continue
            signal = np.asarray(signal, dtype=float)
            lick = np.asarray(lick, dtype=float)
            try:
                trim = resolve_ws_trim(
                    sweep.get('Trimmed_time'), min(len(signal), len(lick)), ws_fs)
            except ValueError as exc:
                print(f"  - {mouse} cell {int(sweep['Cell_counter'])}: invalid "
                      f"Trimmed_time ({exc}); LFP spontaneous-lick sweep skipped")
                continue
            signal = signal[trim.start_sample:trim.stop_sample]
            lick = lick[trim.start_sample:trim.stop_sample]
            sound_indices = []
            bon_qc = None
            bonsai = sweep.get('Bonsai_StateTransitions')
            if bonsai is not None:
                bon = event_rows_in_trim(
                    normalize_bonsai_dataframe(bonsai[0]), trim, local_ws=True)
                sound_indices = (bon[bon['state_id'].isin(SOUND_PLAYED_STATES)]
                                 ['Wavesurfer'].dropna().astype(float).tolist())
                bon_qc = bon.copy()
                bon_qc['state_id'] = bon_qc['state_id'].replace(
                    {'CatchGo': 'CatchTrial', 'CatchNoGo': 'CatchTrial'})
            onsets = spontaneous_lick_onsets(
                lick, sound_indices, fs=ws_fs,
                threshold=lick_threshold, min_ili_sec=min_ili_sec,
                tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
                tone_post_sec=SPONTLICK_TONE_POST_SEC, bout_gap_sec=0.5)
            source_cell = int(sweep['Cell_counter'])
            if _spont_lick_qc is not None and spont_lick_signal == 'LFP':
                _spont_lick_qc.maybe_preview(
                    lick, onsets, sound_ws_indices=sound_indices, ws_fs=ws_fs,
                    tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
                    tone_post_sec=SPONTLICK_TONE_POST_SEC,
                    threshold=lick_threshold, behavior_df=bon_qc,
                    vm_trace=signal,
                    cell_id=f"{mouse} cell {source_cell} (LFP)",
                    preview=(mouse, source_cell) in _spont_lick_qc_selected)
            all_epochs.extend(vm_around_onsets(
                signal, onsets,
                baseline_sec=baseline_sec, record_sec=recording_sec,
                ws_fs=ws_fs, delta=True,
                baseline_window=SPONTLICK_BASELINE_WIN))
        if all_epochs:
            rows.append({
                'Mouse_ID': mouse, 'Cell_counter': 0, 'Cell_type': 'LFP',
                'Behavior_Category': sample['Behavior_Category'],
                'LFP_at_SpontLick_onset_all': all_epochs,
                'SpontLick_onset_n': len(all_epochs)})
    aligned = pd.DataFrame(rows)
    return aligned


if spont_lick_signal == 'Whole-cell':
    _spont_selected = dataset_spont_lick
    _spont_prefix = 'Vm'
    _spont_unit = 'cell'
    _spont_row_unit = 'Cell'
    _spont_dir = os.path.join(analysis_folder, 'Vm_at_spontaneous_lick')
    _spont_ylim = spont_lick_vm_ylim
    _spont_heatmap_vlim = spont_lick_vm_heatmap_vlim
    _spont_ylabel = 'ΔVm (mV)'
elif spont_lick_signal == 'LFP':
    if spont_lick_lfp_region not in dataset_lfp_by_region:
        raise ValueError(
            f"Select an available LFP region: {sorted(dataset_lfp_by_region)}")
    _spont_selected = _build_lfp_spontaneous_lick(
        dataset_lfp_by_region[spont_lick_lfp_region], spont_lick_lfp_region)
    _spont_prefix = 'LFP'
    _spont_unit = 'mouse'
    _spont_row_unit = 'Mouse'
    _spont_dir = os.path.join(
        lfp_analysis_folders[spont_lick_lfp_region],
        'LFP_at_spontaneous_lick')
    _spont_ylim = spont_lick_lfp_ylim
    _spont_heatmap_vlim = spont_lick_lfp_heatmap_vlim
    _spont_ylabel = 'ΔLFP (µV)'
else:
    raise ValueError("spont_lick_signal must be Whole-cell or LFP")

def _spont_group(cell_type, behavior):
    _filters = {'Behavior_Category': behavior}
    if spont_lick_signal == 'Whole-cell':
        _filters['Cell_type'] = cell_type
    _cell_prefix = f'{cell_type} ' if spont_lick_signal == 'Whole-cell' else ''
    return {
        'label': f'{_cell_prefix}{behavior}', 'filters': _filters,
        'trace_col': f'{_spont_prefix}_at_SpontLick_onset_all',
        'unit': _spont_unit, 'outcome': 'Spontaneous lick',
        'event_cols': {},
    }

_spont_group_a = _spont_group(
    spont_lick_group_a_cell_type, spont_lick_group_a_behavior)
_spont_group_b = _spont_group(
    spont_lick_group_b_cell_type, spont_lick_group_b_behavior)
_spont_title_prefix = ('Whole-cell' if spont_lick_signal == 'Whole-cell'
                       else f'LFP {spont_lick_lfp_region}')
_spont_lick_active_min_trials = _minimum_trials_for_signal(
    spont_lick_signal, spont_lick_min_trials)
_spont_result = run_aligned_comparison(
    _spont_selected, signal=spont_lick_signal,
    group_a=_spont_group_a, group_b=_spont_group_b,
    test=spont_lick_timebin_test, min_trials=_spont_lick_active_min_trials,
    fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
    xlim=spont_lick_xlim, ylim=_spont_ylim,
    heatmap_vlim=_spont_heatmap_vlim, ylabel=_spont_ylabel,
    title=(f'{_spont_title_prefix}: '
           f"{_spont_group_a['label']} vs {_spont_group_b['label']} "
           'at spontaneous first lick'),
    analysis_name='spontlick', row_unit=_spont_row_unit,
    bin_ms=spont_lick_bin_ms, tone_hist=False, lick_hist=False,
    sort_window=(0.0, 0.5), baseline_window=SPONTLICK_BASELINE_WIN,
    save_dir=_spont_dir, preview=preview_figures, **SAVE_KW)
spont_lick_output_paths = _spont_result['output_paths']
print("✅ Section 2.2 selected spontaneous-lick comparison complete")


# =========================================================
# SECTION 3.1 — DLC QC + MOVEMENT DATASETS (PUPIL / FACE_2 / WHISKER_1)
# Per-cell preview-then-analyze using the whisker_dlc good-tracking files.
# - Asks "Preview cell N?" once per cell; saying NO silences future asks
#   for the rest of this session (runner.reset() re-enables it).
# - For each cell: locates the GoNoGo good-tracking .h5, builds sound_ws_indices
#   and a behavior overlay DataFrame from Bonsai_StateTransitions, and calls
#   DLCQCRunner.analyze (which optionally previews then runs analyze_dlc_sweep).
# - Results land in `dlc_results[(mouse, cell)]` -> the full analyze_dlc_sweep
#   dict (pupil_df, tone_aligned_pupil, *_spont_ws_indices, ...).
# =========================================================
#%% GONOGO — movement QC + datasets
import glob as _glob
from sippylab_analysis import (DLCQCRunner, pick_cam0_video,
                               signal_epochs_by_outcome, vm_around_onsets,
                               spontaneous_pupil_events, spontaneous_movement_events,
                               directional_pupil_onsets, filter_events_near_licks,
                               filter_onsets_clean_baseline,
                               first_lick_times_by_outcome,
                               estimate_cam_ws_alignment)
from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
from sippylab_analysis.io_utils import decode_data

# Movement-onset z-score threshold for the Section 3.1 Vm@onset dataset
# (tone-excluded). Matches the config default MOVEMENT_THRESHOLD_Z.
MOVEMENT_ONSET_Z = 3.0

# Per-epoch pre-onset baseline window (s, relative to the movement onset) for the
# Vm@movement-onset ΔVm. Same convention as the spontaneous-lick analysis
# (SPONTLICK_BASELINE_WIN): each epoch is zeroed to its own Vm mean over
# -1.0..-0.5 s BEFORE the onset, so the deflection is purely event-locked.
MOVEMENT_BASELINE_WIN = (-1.0, -0.5)

# Section 3.1 Family B: drop spontaneous movement onsets within this many seconds
# (before OR after) of a lick onset, so the Vm@movement-onset trace isn't
# contaminated by licking.
FAMILYB_LICK_EXCL_SEC = 0.5

# Mice to exclude from Sections 3.1 AND 3.2 ONLY (Sections 1/2/4 keep them).
# Section 3.1 iterates dataset_cells_sec3 (below); Section 3.2 honors the same
# list via SECTION32_EXCLUDE_MICE.
SECTION3_EXCLUDE_MICE = ['MTH066', 'MTH067', 'MTH095']
_dataset_cells_sec3_source = apply_exclusions(
    dataset_cells_filtered, label='Section 3.1 Whole-cell source',
    recording_type='whole')
dataset_cells_sec3 = _dataset_cells_sec3_source[
    ~_dataset_cells_sec3_source['Mouse_ID'].astype(str).isin(
        {str(m) for m in SECTION3_EXCLUDE_MICE})
].reset_index(drop=True)
print(f"Section 3.1/3.2: excluding {SECTION3_EXCLUDE_MICE} -> "
      f"{len(dataset_cells_sec3)} of {len(dataset_cells_filtered)} "
      f"{_sample_word_plural}")

# Movement/DLC QC remains recording-level. Build the union of independently
# eligible Whole-cell and selected-region LFP recordings, then tag which output
# family each recording may enter. This prevents a Whole-cell exclusion from
# silently excluding the same mouse's LFP (and vice versa).
_sec3_by_key = {}
for _, _row in dataset_cells_sec3.iterrows():
    _key = (str(_row['Mouse_ID']), int(_row['Cell_counter']))
    _item = _row.to_dict()
    _item['Include_Whole'] = True
    _item['Include_LFP'] = False
    _sec3_by_key[_key] = _item

if selected_lfp_brain_region is not None:
    _lfp_sec3_recordings = apply_exclusions(
        final_master_dataset[
            (final_master_dataset['Sweep_type'] == 'GoNoGo') &
            (final_master_dataset['LFP_Brain_Region'] ==
             selected_lfp_brain_region)].copy(),
        label=f'Section 3.1 LFP {selected_lfp_brain_region} recordings',
        recording_type='lfp').dropna(
            subset=['Mouse_ID', 'Cell_counter']).drop_duplicates(
                ['Mouse_ID', 'Cell_counter'])
    for _, _row in _lfp_sec3_recordings.iterrows():
        _key = (str(_row['Mouse_ID']), int(_row['Cell_counter']))
        if _key not in _sec3_by_key:
            _sec3_by_key[_key] = {
                'Mouse_ID': _key[0], 'Cell_counter': _key[1],
                'Cell_type': _row.get('Cell_type'),
                'Behavior_Category': classify_expertise(_row.get('Group')),
                'Include_Whole': False, 'Include_LFP': True,
            }
        else:
            _sec3_by_key[_key]['Include_LFP'] = True
dataset_recordings_sec3 = pd.DataFrame(list(_sec3_by_key.values()))
# Outcome buckets carried through the tone-aligned movement dataset (all 6).
_MOV_OUTCOMES = ('Hit', 'Miss', 'Timeout', 'CorrectRejection',
                 'CatchHit', 'CatchMiss')
# (signal column-prefix, run_analysis label) for the three movement signals.
_MOV_SIGNALS = (('Pupil', 'pupil'), ('Whisker', 'whisker'), ('Face', 'face'))

# Where the whisker_dlc good-tracking .h5 files live. The QC pipeline writes
# them under <root>/<mouse>_GoodTracking/<mouse>_cell<N>_<SweepType>_<video>.h5.
# Edit this for your machine / treatment group as needed.
# The editable default is owned by the shared settings step. Do not overwrite a
# user-selected root when this QC/data step is run independently.
DLC_GOODTRACK_ROOT = globals().get(
    'DLC_GOODTRACK_ROOT',
    (r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace"
     r"\Individual Folders\Mao-Ting\Go_NoGo\Metadata\NoTreatment"))
DLC_TARGET_SWEEP = 'GoNoGo'

# Other sweep types a good-tracking folder may hold per cell (each has its OWN
# video + tracking). _find_dlc_h5 must never return one of these when we asked
# for GoNoGo — mismatched-sweep tracking would corrupt the movement analysis.
_OTHER_SWEEP_TYPES = ('Chords', 'Whitenoise')


def _find_dlc_h5(mouse, cell, sweep_type=DLC_TARGET_SWEEP, root=DLC_GOODTRACK_ROOT):
    """Locate the whisker_dlc good-tracking .h5 for one cell + sweep type.

    Prefers the exact ``{mouse}_cell{N}_{sweep_type}_*.h5``. If that's missing,
    accepts ONLY legacy (no sweep-type token) files — never a DIFFERENT sweep's
    file (Chords / Whitenoise), so the tracking always matches the requested
    sweep. Returns None if nothing suitable is found.
    """
    folder = os.path.join(root, f"{mouse}_GoodTracking")
    cand = _glob.glob(os.path.join(folder,
                                   f"{mouse}_cell{int(cell)}_{sweep_type}_*.h5"))
    if cand:
        return cand[0]
    # Legacy files only: drop any that carry a DIFFERENT sweep-type token.
    allc = _glob.glob(os.path.join(folder, f"{mouse}_cell{int(cell)}_*.h5"))
    legacy = [c for c in allc
              if not any(f"_{s}_" in os.path.basename(c) for s in _OTHER_SWEEP_TYPES)]
    return legacy[0] if legacy else None


_gonogo_qc_spec = input(
    "GoNoGo QC samples to preview (number or ALL; default 5): ").strip() or "5"
_gonogo_qc_candidates = []
for _, _qc_row in dataset_recordings_sec3.dropna(
        subset=['Mouse_ID', 'Cell_counter']).drop_duplicates(
            ['Mouse_ID', 'Cell_counter']).iterrows():
    _qc_key = (str(_qc_row['Mouse_ID']), int(_qc_row['Cell_counter']))
    if _find_dlc_h5(*_qc_key):
        _gonogo_qc_candidates.append(_qc_key)
_gonogo_qc_selected_order = randomized_qc_subset(
    _gonogo_qc_candidates, _gonogo_qc_spec)
_gonogo_qc_selected = set(_gonogo_qc_selected_order)
print("[GoNoGo QC] randomized preview selection: "
      + (", ".join(f"{m} cell {c}" for m, c in _gonogo_qc_selected_order)
         if _gonogo_qc_selected else "none"))

dlc_results = {}                          # (mouse, cell) -> analyze_dlc_sweep dict
runner = DLCQCRunner()                    # sampling controls preview explicitly

# Section 3.1 movement datasets, built per cell alongside the QC pass:
#   tone_mov_rows  -> dataset_tone_mov  : tone-aligned movement, split by outcome
#   onset_vm_rows  -> dataset_onset_vm  : Vm/LFP sliced around spontaneous onsets
tone_mov_rows = []
tone_lfp_rows = []
onset_vm_rows = []
onset_lfp_rows = []

# --- Pre-pass: AP-remove + interpolate each cell's ENTIRE GoNoGo Vm trace ONCE,
# before the main loop, and record the whole-trace mean. The Vm@onset ΔVm in
# Section 3 then baselines against this whole-trace mean (one baseline per cell),
# not per-epoch. Cached as (mouse, cell) -> (cleaned_vm, whole_trace_mean).
cleaned_vm_by_cell = {}
for _, _cr in dataset_recordings_sec3.iterrows():
    if not bool(_cr.get('Include_Whole', True)):
        continue
    _m, _c = str(_cr['Mouse_ID']), int(_cr['Cell_counter'])
    _sd = final_master_dataset[
        (final_master_dataset['Mouse_ID'].astype(str) == _m) &
        (final_master_dataset['Cell_counter'] == _c) &
        (final_master_dataset['Sweep_type'] == DLC_TARGET_SWEEP)
    ]
    if _sd.empty:
        continue
    _signal_raw = continuous_trace_or_none(
        _sd.iloc[0].get(primary_trace_column), min_samples=2)
    if _signal_raw is None:
        print(f"  - {_m} cell {_c}: missing/invalid {primary_trace_column}; "
              "Step 7 onset slicing skipped for this recording")
        continue
    _signal_clean = (np.asarray(_signal_raw, dtype=float)
                     if is_lfp_recording else remove_aps_and_interpolate(
                         np.asarray(_signal_raw, dtype=float), sampling_rate=ws_fs,
                         cell_type=str(_cr.get('Cell_type', '')))[0])
    cleaned_vm_by_cell[(_m, _c)] = (
        _signal_clean, float(np.nanmean(_signal_clean)))
print(f"Section 3.1 pre-pass: prepared {len(cleaned_vm_by_cell)} recording "
      f"{primary_signal_name} trace(s)"
      + (" (no AP cleaning)" if is_lfp_recording else " (AP-cleaned)"))

# --- QC video diagnostic (one-time) --------------------------------------------
# The QC video panel needs a cam0 .avi per sweep, resolved from a column in
# final_master_dataset. Report which video-ish column(s) exist so it's obvious
# when the video panel can't be shown (it then falls back to the 3-panel layout).
_video_cols = [c for c in final_master_dataset.columns if 'video' in c.lower()]
print(f"[QC video] video-like columns in master dataset: {_video_cols or 'NONE'}")
if _video_cols:
    _ex = final_master_dataset[_video_cols[0]].dropna()
    if len(_ex):
        print(f"[QC video] example {_video_cols[0]!r} value: "
              f"{repr(_ex.iloc[0])[:200]}")

for _, _cell_row in dataset_recordings_sec3.iterrows():
    _mouse = str(_cell_row['Mouse_ID'])
    _cell = int(_cell_row['Cell_counter'])
    _include_whole = bool(_cell_row.get('Include_Whole', True))
    _include_lfp = bool(_cell_row.get('Include_LFP', False))
    _eligible_modes = (["Whole"] if _include_whole else []) + (
        ["LFP"] if _include_lfp else [])
    _label = f"{_mouse} cell {_cell} [{' + '.join(_eligible_modes)}]"

    _dlc_h5 = _find_dlc_h5(_mouse, _cell)
    if not _dlc_h5:
        print(f"  - {_label}: no DLC h5 found under {DLC_GOODTRACK_ROOT}, skip")
        continue

    # Find the GoNoGo sweep + Bonsai state transitions for this cell.
    _sweep_data = final_master_dataset[
        (final_master_dataset['Mouse_ID'].astype(str) == _mouse) &
        (final_master_dataset['Cell_counter'] == _cell) &
        (final_master_dataset['Sweep_type'] == DLC_TARGET_SWEEP)
    ]
    if _sweep_data.empty:
        print(f"  - {_label}: no {DLC_TARGET_SWEEP} sweep in master dataset, skip")
        continue
    _sweep_row = _sweep_data.iloc[0]

    _bon_raw = _sweep_row.get('Bonsai_StateTransitions')
    if _bon_raw is None:
        print(f"  - {_label}: no Bonsai_StateTransitions, skip")
        continue
    _bon_full = normalize_bonsai_dataframe(_bon_raw[0])
    try:
        _alignment = estimate_cam_ws_alignment(_bon_full, ws_fs=ws_fs)
    except ValueError as _e:
        print(f"  - {_label}: cannot align camera to WaveSurfer ({_e}), skip")
        continue

    _df_dlc_full = pd.read_hdf(_dlc_h5)
    _ws_lengths = []
    for _trace_col in ('Sweep_ws_Vm', 'Sweep_ws_LFP', 'Sweep_ws_licks'):
        _trace = continuous_trace_or_none(
            _sweep_row.get(_trace_col), min_samples=2)
        if _trace is not None:
            _ws_lengths.append(len(_trace))
    if not _ws_lengths:
        print(f"  - {_label}: no WaveSurfer trace available for Trimmed_time, skip")
        continue
    try:
        _ws_trim = resolve_ws_trim(
            _sweep_row.get('Trimmed_time'), max(_ws_lengths), ws_fs)
        _cam_trim = resolve_camera_trim(
            _ws_trim, _alignment, len(_df_dlc_full))
    except ValueError as _e:
        print(f"  - {_label}: invalid retained interval ({_e}), skip")
        continue

    _cam_fs = _alignment.cam_fs
    _cam_ws_offset = _cam_trim.local_offset_ws
    _df_dlc = _df_dlc_full.iloc[
        _cam_trim.start_frame:_cam_trim.stop_frame].reset_index(drop=True)
    _bon_clean = event_rows_in_trim(
        _bon_full, _ws_trim, cam_start=_cam_trim.start_frame,
        cam_stop=_cam_trim.stop_frame)

    # Only trials whose complete camera epoch is retained may enter either the
    # tone-aligned movement or first-lick summaries.
    if 'trial' in _bon_clean.columns:
        _stim_rows = _bon_clean[
            _bon_clean['state_id'].isin({'Go', 'NoGo', 'CatchGo', 'CatchNoGo'})]
        _valid_stim = _stim_rows[
            pd.to_numeric(_stim_rows['Wavesurfer'], errors='coerce').between(
                _ws_trim.start_sample + baseline_sec * ws_fs,
                _ws_trim.stop_sample - recording_sec * ws_fs,
                inclusive='left')]
        _valid_trials = set(_valid_stim['trial'].dropna().tolist())
        _bon_clean = _bon_clean[
            _bon_clean['trial'].isin(_valid_trials)
            | _bon_clean['trial'].isna()].reset_index(drop=True)

    _bon_pd = _bon_clean.copy()
    _bon_pd['state_id'] = _bon_pd['state_id'].replace(
        {'CatchGo': 'CatchTrial', 'CatchNoGo': 'CatchTrial'})
    _tones = _bon_clean[_bon_clean['state_id'].isin(SOUND_PLAYED_STATES)]
    _sound_ws_indices = (_tones['Wavesurfer'].dropna()
                         .astype(float).values.tolist())
    _drop_states = {'Lick', 'ManualReward', 'ITIProlonged',
                    'Joystick', 'Annotation'}
    _qc_cols = (['Wavesurfer', 'cam0_index', 'state_id']
                if 'cam0_index' in _bon_pd.columns
                else ['Wavesurfer', 'state_id'])
    _behavior_df = _bon_pd[_qc_cols]
    _behavior_df = _behavior_df[
        ~_behavior_df['state_id'].isin(_drop_states)].reset_index(drop=True)

    print(f"    [align] {_label}: {_cam_fs:.3f} Hz, "
          f"slope={_alignment.slope_ws_per_frame:.6f} ws/frame, "
          f"offset={_alignment.offset_ws:.0f} ws, "
          f"residual p95={_alignment.residual_p95_ws:.1f} ws")
    print(f"    [trim] ws={_ws_trim.start_sample}:{_ws_trim.stop_sample} "
          f"cam={_cam_trim.start_frame}:{_cam_trim.stop_frame}")
    # Resolve this sweep's cam0 video for the QC video panel. Match it to the DLC
    # h5's embedded video stem (e.g. Camera0_2026-02-24T11_54_53) so the video is
    # the EXACT one the GoNoGo tracking came from — each sweep (GoNoGo / Chords /
    # Whitenoise) has its own video, and a sweep-agnostic 'cam0' pick can grab the
    # wrong sweep's video and misalign the playhead. None -> 3-panel fallback.
    _dlc_stem = os.path.splitext(os.path.basename(_dlc_h5))[0]
    _vname = _sweep_row.get('Video_name')
    if _vname is None:
        for _vc in _video_cols:
            if _vc in _sweep_row and _sweep_row.get(_vc) is not None:
                _vname = _sweep_row.get(_vc); break
    _cam0_video = pick_cam0_video(_vname, prefer_stem=_dlc_stem)
    if _cam0_video and not os.path.exists(_cam0_video):
        print(f"  - {_label}: cam0 video not found on disk: {_cam0_video}")
    elif _cam0_video:
        # Confirm the resolved video matches the DLC tracking sweep.
        _vbase = os.path.splitext(os.path.basename(_cam0_video))[0]
        _match = "OK" if _vbase.lower() in _dlc_stem.lower() else "MISMATCH!"
        print(f"  - {_label}: QC video -> {os.path.basename(_cam0_video)} "
              f"[DLC {os.path.basename(_dlc_h5)} : {_match}]")
    else:
        print(f"  - {_label}: no cam0 video resolved "
              f"(Video_name={'set' if _vname is not None else 'missing'}); "
              f"QC will use 3-panel layout")

    _ratio = ws_fs / _cam_fs
    _tone_rows = _tones.dropna(subset=['Wavesurfer'])
    _sound_cam_frames = [
        (float(_r['cam0_index'])
         if 'cam0_index' in _tone_rows.columns and pd.notna(_r['cam0_index'])
         else (float(_r['Wavesurfer']) - _cam_ws_offset) / _ratio)
        for _, _r in _tone_rows.iterrows()]

    _res = runner.analyze(
        _df_dlc, _sound_ws_indices,
        behavior_df=_behavior_df, cell_id=_label,
        video_path=_cam0_video,
        tone_cam_frames=_sound_cam_frames,
        cam_fs=_cam_fs, ws_fs=ws_fs,
        offset=_cam_ws_offset,  # same mapping for exclusion, WS indices, and QC
        video_frame_offset=_cam_trim.start_frame,
        preview=(_mouse, _cell) in _gonogo_qc_selected,
    )
    dlc_results[(_mouse, _cell)] = _res
    print(f"  - {_label}: pupil_spont={len(_res['pupil_spont_ws_indices'])}  "
          f"face2_spont={len(_res['face_spont_ws_indices'])}  "
          f"whisker_spont={len(_res['whisker_spont_ws_indices'])}  "
          f"tone_epochs={len(_res['tone_aligned_pupil'])}")

    # =====================================================================
    # SECTION 3.1 data build (per cell, reusing this cell's _res/_df_dlc)
    # =====================================================================
    _meta = {
        'Mouse_ID':          _mouse,
        'Cell_counter':      _cell,
        'Cell_type':         _cell_row['Cell_type'],
        'Behavior_Category': _cell_row['Behavior_Category'],
        'LFP_Brain_Region':  _sweep_row.get('LFP_Brain_Region'),
    }

    # The QC overlay collapsed CatchGo/CatchNoGo -> CatchTrial in `_bon_pd`
    # (line ~635). Outcome grouping needs the CANONICAL stimulus states; the clean
    # copy + the cam<->ws offset are now computed ABOVE (before runner.analyze, so
    # the QC preview can place the kept onsets on the camera axis).

    # ---- (A) tone-aligned movement, split by outcome (3 signals) ----
    _pupil_df = _res['pupil_df']
    _whisk_df = _res['whisker_df']
    _face_df  = _res['face_df']
    # Pupil tone-aligned trace uses the SIGNED ΔZ (dilation > 0, constriction
    # < 0) so the evoked trace can go negative; whisker/face use their
    # (non-negative) movement-speed z-score.
    _sig_traces = {
        'Pupil':   (_pupil_df['Z-score_DiameterChange_signed'].to_numpy(dtype=float),
                    _pupil_df['eye_closed'].to_numpy(dtype=bool)),
        'Whisker': (_whisk_df['Z-score_Distance'].to_numpy(dtype=float), None),
        'Face':    (_face_df['Z-score_Distance'].to_numpy(dtype=float), None),
    }
    _tone_row = dict(_meta)
    if _bon_clean is not None:
        for _sig, (_trace, _closed) in _sig_traces.items():
            _by_oc = signal_epochs_by_outcome(
                _trace, _bon_clean, eye_closed=_closed,
                baseline_sec=baseline_sec, record_sec=recording_sec,
                ws_fs=ws_fs, cam_fs=_cam_fs, baseline_subtract=True)
            for _oc in _MOV_OUTCOMES:
                _tone_row[f'{_sig}_{_oc}_all'] = [
                    _resample_camera_epoch(_ep, _cam_fs)
                    for _ep in _by_oc[_oc]]
                _tone_row[f'{_oc}_{_sig}_trial'] = len(_by_oc[_oc])
        # First-lick times after each tone, per outcome (tone-relative, s), for the
        # Family A first-lick PSTH row. WaveSurfer-native (lick trace + tone
        # Wavesurfer col), same trial grouping as signal_epochs_by_outcome.
        _lick_raw_a = _sweep_row.get('Sweep_ws_licks')
        if _lick_raw_a is not None:
            _fl_by_oc = first_lick_times_by_outcome(
                np.asarray(_lick_raw_a, dtype=float), _bon_clean, ws_fs=ws_fs,
                threshold=lick_threshold, min_ili_sec=min_ili_sec,
                record_sec=recording_sec)
            for _oc in _MOV_OUTCOMES:
                _tone_row[f'{_oc}_firstlick_t'] = _fl_by_oc.get(_oc, [])
    if _include_whole:
        tone_mov_rows.append(_tone_row)
    if _include_lfp:
        tone_lfp_rows.append(dict(_tone_row))

    # ---- (B) Vm around spontaneous movement onsets at z = 2 ----
    # Use the AP-cleaned whole-trace + whole-trace mean from the pre-pass; ΔVm is
    # baselined against that single whole-trace mean (not per-epoch).
    _vm_clean, _vm_base = cleaned_vm_by_cell.get((_mouse, _cell), (None, None))
    _vm_array = (None if _vm_clean is None else
                 np.asarray(_vm_clean)[
                     _ws_trim.start_sample:min(_ws_trim.stop_sample,
                                               len(_vm_clean))])
    _onset_row = dict(_meta)
    if _vm_array is not None or _include_lfp:
        # Re-detect onsets at z=2 (the QC _res used the default 3.0), tone-excluded.
        # Pupil is split by DIRECTION: dilation (signed z > +2) and constriction
        # (signed z < -2) are detected and analyzed separately. Whisker/face use
        # the single magnitude-based onset set (speed has no sign).
        _pupil_dir = directional_pupil_onsets(
            _pupil_df, _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
        _, _, _whisk_spont2 = spontaneous_movement_events(
            _df_dlc, 'Whisker_1', _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
        _, _, _face_spont2 = spontaneous_movement_events(
            _df_dlc, 'face_2', _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=_cam_fs, ws_fs=ws_fs, offset=_cam_ws_offset)
        # Pupil (split by direction) keeps a single onset set. Whisker/face get
        # THREE lick variants (built below): all / nolick / withlick.
        _onset_map = {
            'PupilDilation':     _pupil_dir['dilation_ws_indices'],
            'PupilConstriction': _pupil_dir['constriction_ws_indices'],
            'Whisker':           _whisk_spont2,
            'Face':              _face_spont2,
        }
        # Drop onsets whose -1..-0.5 s baseline window contains ANOTHER onset of
        # the SAME signal (would contaminate the per-epoch pre-onset baseline).
        for _sig_k in list(_onset_map):
            _onset_map[_sig_k] = complete_event_indices(
                _onset_map[_sig_k], _ws_trim,
                pre_sec=baseline_sec, post_sec=recording_sec)
            _n0 = len(_onset_map[_sig_k])
            _onset_map[_sig_k] = filter_onsets_clean_baseline(
                _onset_map[_sig_k], baseline_window=MOVEMENT_BASELINE_WIN,
                ws_fs=ws_fs)
            _n1 = len(_onset_map[_sig_k])
            if _n1 < _n0:
                print(f"    [baseline-clean] {_label}: {_sig_k} {_n0}->{_n1} "
                      f"(dropped {_n0 - _n1} with a movement in the baseline)")

        # Lick onsets (WaveSurfer samples) for this sweep — same clock as the
        # movement onsets, so no conversion. Used to split whisker/face onsets by
        # proximity to licking (within FAMILYB_LICK_EXCL_SEC before OR after).
        _lick_raw_b = _sweep_row.get('Sweep_ws_licks')
        _lick_ws_onsets = None
        if _lick_raw_b is not None:
            _lick_ws_onsets = detect_lick_events(
                np.asarray(_lick_raw_b, dtype=float), fs=ws_fs,
                threshold=lick_threshold, min_ili_sec=min_ili_sec)

        # All lick events (WaveSurfer samples), not just bout onsets, for the lick
        # PSTH rows below the "all" and "WithLick" panels. Same clock as the
        # movement onsets, so lick-relative time = (lick - onset) / ws_fs.
        _all_lick_ws = None
        if _lick_raw_b is not None:
            _all_lick_ws = np.asarray(_lick_ws_onsets, dtype=float)

        # Build the matching LFP onset row from the same movement events. LFP is
        # never AP-cleaned; rows are pooled to one animal per LFP region below.
        _lfp_region_current = canonical_brain_region(
            _sweep_row.get('LFP_Brain_Region'))
        _lfp_raw_current = _sweep_row.get('Sweep_ws_LFP')
        _lfp_array = None
        if (_include_lfp and
                _lfp_region_current == selected_lfp_brain_region):
            _lfp_array = continuous_trace_or_none(
                _lfp_raw_current, min_samples=2)
            if _lfp_array is None:
                print(f"    [FamilyB] {_label}: missing/invalid Sweep_ws_LFP; "
                      "skip LFP onset slices (Whole-cell continues)")
            else:
                _lfp_array = np.asarray(_lfp_array)[
                    _ws_trim.start_sample:min(_ws_trim.stop_sample,
                                              len(_lfp_array))]
        _lfp_onset_row = {
            'Mouse_ID': _mouse, 'Cell_counter': _cell,
            'Cell_type': 'LFP',
            'Behavior_Category': _cell_row['Behavior_Category'],
            'LFP_Brain_Region': _lfp_region_current,
            'Recording_Type': 'LFP', 'Sample_Unit': 'recording'}

        def _lick_times_rel(onsets):
            """Lick times (s) relative to each movement onset, within the slice
            window [-baseline_sec, +recording_sec]. Flat list across all onsets;
            used as the lick-PSTH input (t=0 = movement onset)."""
            if _all_lick_ws is None or len(_all_lick_ws) == 0:
                return []
            lo, hi = -baseline_sec * ws_fs, recording_sec * ws_fs
            out = []
            for o in onsets:
                d = _all_lick_ws - float(o)
                out.extend((d[(d >= lo) & (d <= hi)] / ws_fs).tolist())
            return out

        def _slice_and_store(sig_name, onsets, collect_licks=False):
            """Slice the selected signal around ``onsets``. When
            collect_licks, also store the lick-PSTH times for this variant.

            The signal is baselined PER EPOCH to its mean over the -1.0..-0.5 s pre-
            onset window (MOVEMENT_BASELINE_WIN), matching the spontaneous-lick
            analysis (Section 2.2). baseline_sec (=1.0) makes the clip reach back
            far enough for that window."""
            _local_onsets = [int(o) - _ws_trim.start_sample for o in onsets]
            if _vm_array is not None:
                _signal_eps = vm_around_onsets(
                    _vm_array, _local_onsets, baseline_sec=baseline_sec,
                    record_sec=recording_sec, ws_fs=ws_fs, delta=True,
                    baseline_window=MOVEMENT_BASELINE_WIN)
                _onset_row[
                    f'{_group_signal_prefix}_at_{sig_name}_onset_all'] = _signal_eps
                _onset_row[f'{sig_name}_onset_n'] = len(_signal_eps)
            if _lfp_array is not None:
                _lfp_eps = vm_around_onsets(
                    _lfp_array, _local_onsets, baseline_sec=baseline_sec,
                    record_sec=recording_sec, ws_fs=ws_fs, delta=True,
                    baseline_window=MOVEMENT_BASELINE_WIN)
                _lfp_onset_row[
                    f'LFP_at_{sig_name}_onset_all'] = _lfp_eps
                _lfp_onset_row[f'{sig_name}_onset_n'] = len(_lfp_eps)
            if collect_licks:
                _onset_row[f'{sig_name}_onset_lick_t'] = _lick_times_rel(onsets)
                if _lfp_array is not None:
                    _lfp_onset_row[
                        f'{sig_name}_onset_lick_t'] = _lick_times_rel(onsets)

        # Pupil: single set (no lick split).
        _slice_and_store('PupilDilation',     _onset_map['PupilDilation'])
        _slice_and_store('PupilConstriction', _onset_map['PupilConstriction'])

        # Whisker + face: three variants each —
        #   (1) <sig>            : ALL onsets, licking NOT excluded   (+ lick PSTH)
        #   (2) <sig>NoLick      : onsets NOT within ±FAMILYB_LICK_EXCL_SEC of a lick
        #   (3) <sig>WithLick    : onsets that ARE within that window (+ lick PSTH)
        # (2)+(3) partition (1). If no lick trace, NoLick == all and WithLick empty.
        for _sig in ('Whisker', 'Face'):
            _all_onsets = _onset_map[_sig]
            if _lick_ws_onsets is not None:
                _nolick = filter_events_near_licks(
                    _all_onsets, _lick_ws_onsets, ws_fs=ws_fs,
                    window_sec=FAMILYB_LICK_EXCL_SEC, mode='exclude')
                _withlick = filter_events_near_licks(
                    _all_onsets, _lick_ws_onsets, ws_fs=ws_fs,
                    window_sec=FAMILYB_LICK_EXCL_SEC, mode='keep')
            else:
                _nolick, _withlick = list(_all_onsets), []
            print(f"    [FamilyB] {_label}: {_sig} onsets "
                  f"all={len(_all_onsets)} "
                  f"nolick={len(_nolick)} withlick={len(_withlick)} "
                  f"(±{FAMILYB_LICK_EXCL_SEC:g}s)")
            _slice_and_store(_sig,             _all_onsets, collect_licks=True)
            _slice_and_store(f'{_sig}NoLick',   _nolick)
            _slice_and_store(f'{_sig}WithLick', _withlick, collect_licks=True)
        if _include_lfp and _lfp_array is not None:
            onset_lfp_rows.append(_lfp_onset_row)
    if _include_whole:
        onset_vm_rows.append(_onset_row)

print(f"DLC analysis complete: {len(dlc_results)} recording(s)")
del _glob

# In LFP mode QC and camera alignment remain recording-level, but every
# downstream statistical row must be one animal. Pool all valid epochs from all
# recordings belonging to the same animal before trial thresholds and means are
# applied. Whole-cell mode deliberately keeps the historical per-cell rows.
def _aggregate_section31_rows(rows):
    if not is_lfp_recording:
        return rows
    aggregated = []
    mouse_order = []
    by_mouse = {}
    for row in rows:
        mouse = str(row.get('Mouse_ID', ''))
        if mouse not in by_mouse:
            mouse_order.append(mouse)
            by_mouse[mouse] = []
        by_mouse[mouse].append(row)
    for mouse in mouse_order:
        source_rows = by_mouse[mouse]
        first = source_rows[0]
        out = {
            'Mouse_ID': mouse,
            'Cell_counter': 0,
            'Cell_type': 'LFP',
            'Behavior_Category': first.get('Behavior_Category'),
            'Recording_Type': 'LFP',
            'Sample_ID': mouse,
            'Sample_Unit': 'animal',
        }
        data_keys = sorted(set().union(*(r.keys() for r in source_rows)))
        for key in data_keys:
            if key in out or key in {
                    'Mouse_ID', 'Cell_counter', 'Cell_type',
                    'Behavior_Category'}:
                continue
            values = [r.get(key) for r in source_rows if key in r]
            if key.endswith('_all'):
                pooled = []
                for value in values:
                    pooled.extend(safe_array_list(value))
                out[key] = pooled
            elif key.endswith('_t'):
                pooled = []
                for value in values:
                    if value is None:
                        continue
                    try:
                        pooled.extend(np.asarray(value, dtype=float).ravel().tolist())
                    except (TypeError, ValueError):
                        continue
                out[key] = pooled
            elif key.endswith('_trial') or key.endswith('_n'):
                out[key] = int(np.nansum([
                    float(v) for v in values
                    if v is not None and not isinstance(v, (list, tuple, np.ndarray))
                ]))
            elif values:
                out[key] = values[0]
        aggregated.append(out)
    return aggregated


tone_mov_rows = _aggregate_section31_rows(tone_mov_rows)
onset_vm_rows = _aggregate_section31_rows(onset_vm_rows)

# Build + exclude-filter the two Section 3.1 datasets (subset of dataset_cells).
dataset_tone_mov = apply_exclusions(
    pd.DataFrame(tone_mov_rows), label='Section 3.1: tone-aligned movement',
    recording_type='whole')
dataset_onset_vm = apply_exclusions(
    pd.DataFrame(onset_vm_rows),
    label=f'Section 3.1: {primary_signal_name}@onset', recording_type='whole')
print(f"Section 3.1: tone-aligned movement {analysis_sample_unit}s: "
      f"{len(dataset_tone_mov)}  |  {primary_signal_name}@onset "
      f"{analysis_sample_unit}s: {len(dataset_onset_vm)}  "
      f"(subset of {len(dataset_cells_sec3)} after Section-3 mouse exclusion)")


def _aggregate_lfp_movement_rows(rows, lfp_region):
    """Pool recording-level movement rows to one LFP sample per animal."""
    matching = [row for row in rows
                if canonical_brain_region(row.get('LFP_Brain_Region'))
                == lfp_region]
    aggregated = []
    for mouse in dict.fromkeys(str(row.get('Mouse_ID')) for row in matching):
        source = [row for row in matching
                  if str(row.get('Mouse_ID')) == mouse]
        if not source:
            continue
        out = {
            'Mouse_ID': mouse, 'Cell_counter': 0, 'Cell_type': 'LFP',
            'Behavior_Category': source[0].get('Behavior_Category'),
            'LFP_Brain_Region': lfp_region, 'Recording_Type': 'LFP',
            'Sample_ID': mouse, 'Sample_Unit': 'animal'}
        for key in sorted(set().union(*(row.keys() for row in source))):
            if key in out or key in {
                    'Mouse_ID', 'Cell_counter', 'Cell_type',
                    'Behavior_Category'}:
                continue
            values = [row.get(key) for row in source if key in row]
            if key.endswith('_all'):
                pooled = []
                for value in values:
                    pooled.extend(safe_array_list(value))
                out[key] = pooled
            elif key.endswith('_t'):
                pooled = []
                for value in values:
                    if value is None:
                        continue
                    try:
                        pooled.extend(
                            np.asarray(value, dtype=float).ravel().tolist())
                    except (TypeError, ValueError):
                        continue
                out[key] = pooled
            elif key.endswith('_trial') or key.endswith('_n'):
                out[key] = int(np.nansum([
                    float(value) for value in values
                    if value is not None and
                    not isinstance(value, (list, tuple, np.ndarray))]))
            elif values:
                out[key] = values[0]
        aggregated.append(out)
    return apply_exclusions(
        pd.DataFrame(aggregated), label=f'Section 3.1 LFP {lfp_region}',
        recording_type='lfp')


dataset_lfp_tone_mov_by_region = {
    region: _aggregate_lfp_movement_rows(tone_lfp_rows, region)
    for region in _lfp_regions}
dataset_lfp_onset_mov_by_region = {
    region: _aggregate_lfp_movement_rows(onset_lfp_rows, region)
    for region in _lfp_regions}
for _region in _lfp_regions:
    print(f"Section 3.1 LFP {_region}: tone movement "
          f"{len(dataset_lfp_tone_mov_by_region[_region])} animal(s); "
          f"LFP@onset {len(dataset_lfp_onset_mov_by_region[_region])} animal(s)")


# =========================================================
# SECTION 3.2 — MOVEMENT VISUALIZATION + STATS  (mirrors Section 2)
# Two families, each per cell type with the same COMPARISONS as Section 2
# (Naive-vs-Expert unpaired + Expert FalseAlarm/Timeout-vs-CR paired):
#   Family A — tone-aligned movement (Pupil ΔZ / Whisker_1 Z / face_2 Z) from
#              dataset_tone_mov, fs = CAM0_FS.
#   Family B — Vm sliced around spontaneous (z=2) movement onsets from
#              dataset_onset_vm, fs = ws_fs.
# Mean±SEM trace panel + per-bin Mann-Whitney p-value strip + stars + a per-bin
# p-value CSV per comparison. Honors SAVE_KW / exclusions / min_trials_per_cell.
# =========================================================
#%% GONOGO — movement comparison
movement_family = 'Tone-aligned movement'  # or 'Signal at movement onset'
movement_signal = 'Whole-cell'             # 'Whole-cell' or 'LFP'
movement_lfp_region = ''                   # used only for LFP
movement_tone_signal = 'Pupil'             # Pupil / Whisker / Face
movement_onset_event = 'PupilDilation'
movement_group_a_cell_type = 'D1'          # Family B Whole-cell only
movement_group_a_behavior = 'Expert'
movement_group_a_outcome = 'Hit'           # Family A only
movement_group_b_cell_type = 'D2'          # Family B Whole-cell only
movement_group_b_behavior = 'Expert'
movement_group_b_outcome = 'Miss'          # Family A only
movement_timebin_test = 'Mann-Whitney'
movement_min_trials = 5
movement_bin_ms = 50
movement_event_bin_ms = 50
pupil_xlim = (-0.2, 1.0)          # x-window for the tone-aligned movement panels
vm_onset_xlim = (-0.5, 0.5)       # x-window for the ΔVm @ movement-onset panels
# Default y-limits for the Section 3.2 TRACE panels: z-scored movement (Family A)
# and ΔVm @ movement onset (Family B).
movement_z_ylim = (-0.75, 2)         # Family A: tone-aligned movement z-score
movement_vm_onset_ylim = (-4, 10)
movement_lfp_onset_ylim = None
# Color scales for the Section 3.2 HEATMAPS (separate from the trace ylims).
movement_z_heatmap_vlim = (-5, 5)     # Family A heatmap (z)
vm_onset_heatmap_vlim   = (-15, 15)   # Family B heatmap (ΔVm, mV)
lfp_onset_heatmap_vlim  = None         # Family B heatmap (ΔLFP, µV)

# --- Section 3.2 manual mouse exclusion -------------------------------------
# Drop specific mice from the Section 3.2 movement / ΔVm figures. Kept in sync
# with SECTION3_EXCLUDE_MICE so 3.1 and 3.2 exclude the same mice (3.2 consumes
# the 3.1 datasets, so this is belt-and-suspenders). Extend it here to drop
# additional mice from 3.2 only.
SECTION32_EXCLUDE_MICE = list(SECTION3_EXCLUDE_MICE)


def _drop_excluded_mice(df, mouse_col='Mouse_ID'):
    """Remove SECTION32_EXCLUDE_MICE rows from a Section 3.2 dataframe."""
    df = apply_exclusions(
        df, mouse_col=mouse_col, label='Section 3.2 Whole-cell source',
        recording_type='whole')
    excluded = SECTION32_EXCLUDE_MICE
    if df is None or len(df) == 0 or not excluded:
        return df
    keep = ~df[mouse_col].astype(str).isin({str(m) for m in excluded})
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"  [Section 3.2] excluding {n_drop} row(s) for mice "
              f"{excluded}")
    return df.loc[keep].reset_index(drop=True)


def _pool_and_means(df, col):
    """Pool all epochs (for mean±SEM) + one nanmean-per-CELL (for per-bin stats).

    Used by the Vm@onset family (cell is the unit). nanmean tolerates NaN.
    """
    traces, cell_means = [], []
    if col not in df.columns:
        return traces, cell_means
    for trials in df[col]:
        ts = safe_array_list(trials)
        if ts:
            traces.extend(ts)
            cell_means.append(np.nanmean(np.vstack(ts), axis=0))
    return traces, cell_means


def _per_mouse_pool(df, col, mouse_col='Mouse_ID', min_trials=min_trials_per_cell):
    """Pool epochs by MOUSE for the movement-trace comparisons.

    A mouse contributes only if it has >= `min_trials` epochs for this outcome
    (summed across all of that mouse's cells); mice below the minimum are dropped
    so a 1-2 trial mouse can't add a noisy per-mouse mean.

    Returns (all_traces, per_mouse_means):
      all_traces      — every epoch from every kept mouse (informational).
      per_mouse_means — one nanmean trace per kept mouse (the statistical unit
                        for the per-bin Mann-Whitney AND the mean±SEM band;
                        N = mice passing the minimum).
    """
    all_traces, per_mouse_means = [], []
    if col not in df.columns:
        return all_traces, per_mouse_means
    for _, mdf in df.groupby(mouse_col):
        mouse_traces = []
        for trials in mdf[col]:
            mouse_traces.extend(safe_array_list(trials))
        if len(mouse_traces) >= min_trials:
            all_traces.extend(mouse_traces)
            per_mouse_means.append(np.nanmean(np.vstack(mouse_traces), axis=0))
    return all_traces, per_mouse_means


# Within-expertise-group outcome-PAIR comparisons for the movement signals.
# (label_a, outcome_a, label_b, outcome_b, color_a, color_b)
_OUTCOME_PAIRS = [
    ('Hit', 'Hit', 'Miss', 'Miss', '#1f77b4', '#d62728'),
    ('False Alarm', 'Timeout', 'Correct Rejection', 'CorrectRejection',
     '#d62728', '#1f77b4'),
    ('CatchHit', 'CatchHit', 'CatchMiss', 'CatchMiss', '#1f77b4', '#d62728'),
]


def _movement_outcome_pairs(df_all, sig, fs, ylabel, savedir,
                            min_trials=None):
    """Per-mouse, within-group outcome-pair movement comparisons.

    Cell types are COMBINED — all epochs from a mouse (any cell type) are pooled
    together. For each expertise group (Naive, Expert) SEPARATELY, and each
    outcome pair (Hit vs Miss, FalseAlarm vs CR, CatchHit vs CatchMiss), compare
    the two outcomes with an unpaired per-bin Mann-Whitney (N = mice). One figure
    per (group, pair).
    """
    df_all = _drop_excluded_mice(df_all)
    if df_all is None or df_all.empty:
        print(f"{sig}: no cells — skip"); return
    active_min_trials = (_minimum_trials_for_signal(
        'LFP' if is_lfp_recording else 'Whole-cell', min_trials_per_cell)
        if min_trials is None else _validated_min_trials(
            min_trials, 'movement min_trials'))

    for group in ('Naive', 'Expert'):
        df_g = df_all.loc[df_all['Behavior_Category'] == group]
        if df_g.empty:
            continue
        for la, oc_a, lb, oc_b, ca, cb in _OUTCOME_PAIRS:
            col_a, col_b = f'{sig}_{oc_a}_all', f'{sig}_{oc_b}_all'
            if col_a not in df_g.columns or col_b not in df_g.columns:
                continue
            _, mm_a = _per_mouse_pool(
                df_g, col_a, min_trials=active_min_trials)
            _, mm_b = _per_mouse_pool(
                df_g, col_b, min_trials=active_min_trials)
            n_a, n_b = len(mm_a), len(mm_b)
            print(f"{sig} {group}: {la} {n_a} mice | {lb} {n_b} mice")
            if n_a == 0 and n_b == 0:
                continue
            # First-lick PSTH row (tone-relative), pooled across this group's
            # mice for each outcome of the pair. Omitted if the column is absent.
            _fl_a_col, _fl_b_col = f'{oc_a}_firstlick_t', f'{oc_b}_firstlick_t'
            _fl_a = _fl_pool_events(df_g, _fl_a_col) \
                if _fl_a_col in df_g.columns else None
            _fl_b = _fl_pool_events(df_g, _fl_b_col) \
                if _fl_b_col in df_g.columns else None
            # Per-MOUSE heatmap before the comparison graph (same setup as the
            # Section 2 heatmaps): two panels (outcome A / outcome B), each with
            # all qualifying mice, sorted independently by post-tone change.
            plot_two_panel_heatmap(
                mm_a, mm_b, label_a=la, label_b=lb,
                fs=fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
                title=f'{group}: {la} vs {lb} ({sig}) — per-mouse heatmap',
                row_unit='Mouse', xlim=pupil_xlim,
                xlabel='Time from Tone (s)', cbar_label=f'{sig} (z)',
                cmap='bwr', vmin=movement_z_heatmap_vlim[0],
                vmax=movement_z_heatmap_vlim[1],
                sort_window=(0.0, 1.0), baseline_window=(-0.2, 0.0),
                save_dir=savedir,
                save_name_base=(f'AllCells_{group}_{oc_a}_vs_{oc_b}_{sig}_'
                                f'heatmap_mice_{n_a}_{n_b}'),
                preview=preview_figures, **SAVE_KW)
            # Mouse is the unit: the mean±SEM band AND the per-bin stats both use
            # the per-mouse mean traces, so the band is SEM ACROSS MICE (N=1 ->
            # no band) rather than across trials.
            bin_centers_s, pvals = plot_trace_compare_panel(
                mm_a, mm_b, mm_a, mm_b,
                label_a=la, label_b=lb, color_a=ca, color_b=cb,
                title=f'{group}: {la} vs {lb} ({sig})',
                fs=fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
                xlim=pupil_xlim, ylim=movement_z_ylim, ylabel=ylabel,
                lick_times_a=_fl_a, lick_times_b=_fl_b,
                lick_hist_label='First lick',
                save_dir=savedir,
                save_name_base=(f'AllCells_{group}_{oc_a}_vs_{oc_b}_{sig}_'
                                f'mice_{n_a}_{n_b}'),
                preview=preview_figures, **SAVE_KW)
            if pvals is not None and bin_centers_s is not None:
                pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                    os.path.join(savedir,
                        f'AllCells_{group}_{oc_a}_vs_{oc_b}_{sig}_perbin_pvalues.csv'),
                    index=False)


# =====================================================================
# Family A — tone-aligned movement (cell types COMBINED, per mouse).
# Runs ONCE (not per cell type); Naive and Expert in separate figures.
# =====================================================================
print(f"\n{'='*30}\nSection 3.2 — Family A: tone-aligned movement\n{'='*30}")
_familyA_savedir = os.path.join(analysis_folder, 'Movement_tone_aligned')
os.makedirs(_familyA_savedir, exist_ok=True)
for _sig, _ in ():  # configured comparison below replaces the legacy batch
    _movement_outcome_pairs(
        dataset_tone_mov, _sig,
        fs=CAM0_FS, ylabel=f'{_sig} (z)', savedir=_familyA_savedir)


# =====================================================================
# Family B — selected electrophysiology signal around spontaneous movement
# onsets. Whole cell compares D1 vs D2 within each expertise group. LFP compares
# Naive vs Expert animals (one pooled row per animal).
# =====================================================================
_family_b_comparison = ('Naive vs Expert animals' if is_lfp_recording
                        else 'D1 vs D2 cells')
print(f"\n{'='*30}\nSection 3.2 — Family B: {primary_delta_label} "
      f"@ movement onset ({_family_b_comparison})\n{'='*30}")
_familyB_savedir = os.path.join(
    analysis_folder, f'{_group_signal_prefix}_at_movement_onset')
os.makedirs(_familyB_savedir, exist_ok=True)
_onset_vm = _drop_excluded_mice(dataset_onset_vm)
# Pupil: single set. Whisker/face: three lick variants each —
#   <sig>          all onsets (licking NOT excluded)
#   <sig>NoLick    onsets NOT within ±FAMILYB_LICK_EXCL_SEC of a lick
#   <sig>WithLick  onsets that ARE within that window of a lick
_FAMB_SIGNALS = ('PupilDilation', 'PupilConstriction',
                 'Whisker', 'WhiskerNoLick', 'WhiskerWithLick',
                 'Face',    'FaceNoLick',    'FaceWithLick')
for _sig in ():  # configured comparison below replaces the legacy batch
    _vm_col = f'{_group_signal_prefix}_at_{_sig}_onset_all'
    _vm_trial = f'{_sig}_onset_n'
    if _vm_col not in _onset_vm.columns:
        continue
    if is_lfp_recording:
        _comparisons = [(
            'All',
            filter_cells(
                _onset_vm.loc[
                    _onset_vm['Behavior_Category'] == 'Naive'].copy(),
                _vm_trial, min_trials_per_cell, group_cat=None),
            filter_cells(
                _onset_vm.loc[
                    _onset_vm['Behavior_Category'] == 'Expert'].copy(),
                _vm_trial, min_trials_per_cell, group_cat=None),
            'Naive', 'Expert', '#1f77b4', '#ff7f0e',
        )]
    else:
        _comparisons = []
        for _group in ('Naive', 'Expert'):
            df_g = _onset_vm.loc[
                _onset_vm['Behavior_Category'] == _group].copy()
            if df_g.empty:
                continue
            df_a = filter_cells(
                df_g, _vm_trial, min_trials_per_cell, group_cat=None)
            df_b = filter_cells(
                df_g, _vm_trial, min_trials_per_cell, group_cat=None)
            _comparisons.append((
                _group,
                df_a.loc[df_a['Cell_type'] == 'D1'],
                df_b.loc[df_b['Cell_type'] == 'D2'],
                'D1', 'D2', '#d62728', '#2ca02c',
            ))

    for (_group, df_a, df_b, _label_a, _label_b,
         _color_a, _color_b) in _comparisons:
        n_a, n_b = len(df_a), len(df_b)
        _group_prefix = '' if _group == 'All' else f'{_group}: '
        print(f"{primary_signal_name}@{_sig}onset {_group_prefix}"
              f"{_label_a} {n_a} {analysis_sample_unit}s | "
              f"{_label_b} {n_b} {analysis_sample_unit}s")
        if n_a == 0 and n_b == 0:
            continue
        tr_a, cm_a = _pool_and_means(df_a, _vm_col)
        tr_b, cm_b = _pool_and_means(df_b, _vm_col)
        # Lick PSTH row (only for the "all" and "WithLick" whisker/face variants,
        # which stored a per-cell {sig}_onset_lick_t column). t=0 = movement onset.
        _lick_t_col = f'{_sig}_onset_lick_t'
        _lick_a = _lick_b = None
        if _lick_t_col in _onset_vm.columns:
            _lick_a = _fl_pool_events(df_a, _lick_t_col)
            _lick_b = _fl_pool_events(df_b, _lick_t_col)
        _comparison_slug = f'{_label_a}_vs_{_label_b}'
        _group_slug = '' if _group == 'All' else f'{_group}_'
        _group_title = '' if _group == 'All' else f'{_group}: '
        _active_onset_vlim = (lfp_onset_heatmap_vlim if is_lfp_recording
                              else vm_onset_heatmap_vlim)
        _heat_vmin = (_active_onset_vlim[0]
                      if _active_onset_vlim is not None else None)
        _heat_vmax = (_active_onset_vlim[1]
                      if _active_onset_vlim is not None else None)
        plot_two_panel_heatmap(
            cm_a, cm_b, label_a=_label_a, label_b=_label_b,
            fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
            title=(f'{_group_title}{primary_delta_label} at {_sig} onset '
                   f'({_label_a} vs {_label_b}) — per-{analysis_sample_unit} '
                   'heatmap'),
            row_unit=analysis_sample_unit.capitalize(), xlim=vm_onset_xlim,
            xlabel='Time from movement onset (s)',
            cbar_label=primary_delta_label,
            cmap='bwr', vmin=_heat_vmin, vmax=_heat_vmax,
            sort_window=(0.0, 0.5), baseline_window=(-0.5, 0.0),
            save_dir=_familyB_savedir,
            save_name_base=(f'{_group_slug}{_comparison_slug}_'
                            f'{_group_signal_prefix}_at_{_sig}_onset_heatmap_'
                            f'{_label_a}_{n_a}_{_label_b}_{n_b}'),
            preview=preview_figures, **SAVE_KW)
        bin_centers_s, pvals = plot_trace_compare_panel(
            tr_a, tr_b, cm_a, cm_b,
            label_a=_label_a, label_b=_label_b,
            color_a=_color_a, color_b=_color_b,
            title=(f'{_group_title}{primary_delta_label} at {_sig} onset '
                   f'({_label_a} vs {_label_b})'),
            fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
            xlim=vm_onset_xlim,
            ylim=(lfp_onset_ylim if is_lfp_recording else vm_onset_ylim),
            ylabel=primary_delta_label,
            lick_times_a=_lick_a, lick_times_b=_lick_b, lick_hist_label='Lick',
            save_dir=_familyB_savedir,
            save_name_base=(f'{_group_slug}{_comparison_slug}_'
                            f'{_group_signal_prefix}_at_{_sig}_onset_'
                            f'{_label_a}_{n_a}_{_label_b}_{n_b}'),
            preview=preview_figures, **SAVE_KW)
        if pvals is not None and bin_centers_s is not None:
            pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                os.path.join(_familyB_savedir,
                    f'{_group_slug}{_comparison_slug}_'
                    f'{_group_signal_prefix}_at_{_sig}_onset_'
                    'perbin_pvalues.csv'),
                index=False)


def _run_lfp_movement_plots(lfp_region, tone_df, onset_df, output_folder):
    """Plot cached DLC movement and matched LFP using animal-level rows."""
    lfp_min_trials = _validated_min_trials(
        gonogo_lfp_min_trials, 'gonogo_lfp_min_trials')
    tone_df = apply_exclusions(
        tone_df, label=f'Section 3.2 LFP {lfp_region} movement',
        recording_type='lfp')
    onset_df = apply_exclusions(
        onset_df, label=f'Section 3.2 LFP {lfp_region} onset',
        recording_type='lfp')
    if not tone_df.empty:
        tone_dir = os.path.join(output_folder, 'Movement_tone_aligned')
        os.makedirs(tone_dir, exist_ok=True)
        for signal, _ in _MOV_SIGNALS:
            _movement_outcome_pairs(
                tone_df, signal, fs=CAM0_FS, ylabel=f'{signal} (z)',
                savedir=tone_dir, min_trials=lfp_min_trials)
    if onset_df.empty:
        return
    onset_dir = os.path.join(output_folder, 'LFP_at_movement_onset')
    os.makedirs(onset_dir, exist_ok=True)
    for signal in _FAMB_SIGNALS:
        trace_col = f'LFP_at_{signal}_onset_all'
        count_col = f'{signal}_onset_n'
        if trace_col not in onset_df.columns:
            continue
        naive = filter_cells(
            onset_df[onset_df['Behavior_Category'] == 'Naive'],
            count_col, lfp_min_trials, group_cat=None)
        expert = filter_cells(
            onset_df[onset_df['Behavior_Category'] == 'Expert'],
            count_col, lfp_min_trials, group_cat=None)
        if naive.empty and expert.empty:
            continue
        traces_a, means_a = _pool_and_means(naive, trace_col)
        traces_b, means_b = _pool_and_means(expert, trace_col)
        lick_col = f'{signal}_onset_lick_t'
        lick_a = (_fl_pool_events(naive, lick_col)
                  if lick_col in onset_df.columns else None)
        lick_b = (_fl_pool_events(expert, lick_col)
                  if lick_col in onset_df.columns else None)
        plot_two_panel_heatmap(
            means_a, means_b, label_a='Naive', label_b='Expert',
            fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec,
            title=(f'{lfp_region} LFP: ΔLFP at {signal} onset '
                   '(Naive vs Expert) — per-animal heatmap'),
            row_unit='Animal', xlim=vm_onset_xlim,
            xlabel='Time from movement onset (s)', cbar_label='ΔLFP (µV)',
            cmap='bwr',
            vmin=(lfp_onset_heatmap_vlim[0]
                  if lfp_onset_heatmap_vlim is not None else None),
            vmax=(lfp_onset_heatmap_vlim[1]
                  if lfp_onset_heatmap_vlim is not None else None),
            sort_window=(0.0, 0.5), baseline_window=(-0.5, 0.0),
            save_dir=onset_dir,
            save_name_base=f'LFP_{lfp_region}_{signal}_Naive_vs_Expert_heatmap',
            preview=preview_figures, **SAVE_KW)
        centers, pvals = plot_trace_compare_panel(
            traces_a, traces_b, means_a, means_b,
            label_a=f'Naive (n={len(naive)})',
            label_b=f'Expert (n={len(expert)})',
            color_a='#1f77b4', color_b='#ff7f0e',
            title=f'{lfp_region} LFP: ΔLFP at {signal} onset',
            fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec, xlim=vm_onset_xlim,
            ylim=lfp_onset_ylim, ylabel='ΔLFP (µV)',
            lick_times_a=lick_a, lick_times_b=lick_b,
            lick_hist_label='Lick', save_dir=onset_dir,
            save_name_base=f'LFP_{lfp_region}_{signal}_Naive_vs_Expert',
            preview=preview_figures, **SAVE_KW)
        if centers is not None and pvals is not None:
            pd.DataFrame({'time_s': centers, 'p_value': pvals}).to_csv(
                os.path.join(
                    onset_dir, f'LFP_{lfp_region}_{signal}_pvalues.csv'),
                index=False)


for _lfp_region in ():  # configured comparison below selects one LFP region
    with _lfp_analysis_context(_lfp_region):
        _run_lfp_movement_plots(
            _lfp_region, dataset_lfp_tone_mov_by_region[_lfp_region],
            dataset_lfp_onset_mov_by_region[_lfp_region],
            lfp_analysis_folders[_lfp_region])
        save_analysis_parameters()


# Run exactly one configured movement comparison. The Section 3.1 builder above
# remains the single QC/data-preparation implementation for both direct Step 8
# runs and Step 9's GUI auto-build prerequisite.
_movement_outcome_key = {
    'Hit': 'Hit', 'Miss': 'Miss', 'False Alarm': 'Timeout',
    'Correct Rejection': 'CorrectRejection',
    'Catch Hit': 'CatchHit', 'Catch Miss': 'CatchMiss',
}
if movement_signal not in {'Whole-cell', 'LFP'}:
    raise ValueError("movement_signal must be Whole-cell or LFP")
if movement_signal == 'LFP' and movement_lfp_region not in \
        dataset_lfp_tone_mov_by_region:
    raise ValueError(
        f"Select an available LFP region: "
        f"{sorted(dataset_lfp_tone_mov_by_region)}")

_movement_active_min_trials = _minimum_trials_for_signal(
    movement_signal, movement_min_trials)

if movement_family == 'Tone-aligned movement':
    if movement_tone_signal not in {'Pupil', 'Whisker', 'Face'}:
        raise ValueError("Tone-aligned movement signal must be Pupil, Whisker, or Face")
    for _outcome in (movement_group_a_outcome, movement_group_b_outcome):
        if _outcome not in _movement_outcome_key:
            raise ValueError(f"Unknown movement outcome: {_outcome}")
    if movement_signal == 'Whole-cell':
        _movement_selected = _drop_excluded_mice(dataset_tone_mov)
        _movement_dir = os.path.join(analysis_folder, 'Movement_tone_aligned')
    else:
        _movement_selected = apply_exclusions(
            dataset_lfp_tone_mov_by_region[movement_lfp_region],
            label=f'Section 3.2 LFP {movement_lfp_region} selected movement',
            recording_type='lfp')
        _movement_dir = os.path.join(
            lfp_analysis_folders[movement_lfp_region], 'Movement_tone_aligned')

    def _tone_movement_group(behavior, outcome):
        _key = _movement_outcome_key[outcome]
        return {
            'label': f'{behavior} {outcome}',
            'filters': {'Behavior_Category': behavior},
            'trace_col': f'{movement_tone_signal}_{_key}_all',
            'unit': 'mouse', 'outcome': outcome,
            'event_cols': {'lick': f'{_key}_firstlick_t'},
        }

    _movement_group_a = _tone_movement_group(
        movement_group_a_behavior, movement_group_a_outcome)
    _movement_group_b = _tone_movement_group(
        movement_group_b_behavior, movement_group_b_outcome)
    _movement_title_prefix = ('Whole-cell cohort' if movement_signal == 'Whole-cell'
                              else f'LFP {movement_lfp_region} cohort')
    _movement_result = run_aligned_comparison(
        _movement_selected, signal=movement_signal,
        group_a=_movement_group_a, group_b=_movement_group_b,
        test=movement_timebin_test, min_trials=_movement_active_min_trials,
        fs=CAM0_FS, baseline_sec=baseline_sec,
        recording_sec=recording_sec, xlim=pupil_xlim,
        ylim=movement_z_ylim, heatmap_vlim=movement_z_heatmap_vlim,
        ylabel=f'{movement_tone_signal} (z)',
        title=(f'{_movement_title_prefix}: '
               f"{_movement_group_a['label']} vs {_movement_group_b['label']} "
               f'({movement_tone_signal})'),
        analysis_name=f'MovTone_{movement_tone_signal}', row_unit='Mouse',
        bin_ms=movement_bin_ms, event_bin_ms=movement_event_bin_ms,
        tone_hist=False, lick_hist=True, sort_window=(0.0, 1.0),
        baseline_window=(-0.2, 0.0), save_dir=_movement_dir,
        preview=preview_figures, **SAVE_KW)

elif movement_family == 'Signal at movement onset':
    if movement_onset_event not in _FAMB_SIGNALS:
        raise ValueError(
            f"Unknown onset event {movement_onset_event!r}; choose one of "
            f"{list(_FAMB_SIGNALS)}")
    if movement_signal == 'Whole-cell':
        _movement_selected = _drop_excluded_mice(dataset_onset_vm)
        _movement_prefix = 'Vm'
        _movement_unit = 'cell'
        _movement_row_unit = 'Cell'
        _movement_ylim = movement_vm_onset_ylim
        _movement_heatmap_vlim = vm_onset_heatmap_vlim
        _movement_ylabel = 'ΔVm (mV)'
        _movement_dir = os.path.join(analysis_folder, 'Vm_at_movement_onset')
    else:
        _movement_selected = apply_exclusions(
            dataset_lfp_onset_mov_by_region[movement_lfp_region],
            label=f'Section 3.2 LFP {movement_lfp_region} selected onset',
            recording_type='lfp')
        _movement_prefix = 'LFP'
        _movement_unit = 'mouse'
        _movement_row_unit = 'Mouse'
        _movement_ylim = movement_lfp_onset_ylim
        _movement_heatmap_vlim = lfp_onset_heatmap_vlim
        _movement_ylabel = 'ΔLFP (µV)'
        _movement_dir = os.path.join(
            lfp_analysis_folders[movement_lfp_region], 'LFP_at_movement_onset')

    def _onset_movement_group(cell_type, behavior):
        _filters = {'Behavior_Category': behavior}
        if movement_signal == 'Whole-cell':
            _filters['Cell_type'] = cell_type
        _cell_prefix = f'{cell_type} ' if movement_signal == 'Whole-cell' else ''
        return {
            'label': f'{_cell_prefix}{behavior}', 'filters': _filters,
            'trace_col': (f'{_movement_prefix}_at_{movement_onset_event}_'
                          'onset_all'),
            'unit': _movement_unit, 'outcome': movement_onset_event,
            'event_cols': {'lick': f'{movement_onset_event}_onset_lick_t'},
        }

    _movement_group_a = _onset_movement_group(
        movement_group_a_cell_type, movement_group_a_behavior)
    _movement_group_b = _onset_movement_group(
        movement_group_b_cell_type, movement_group_b_behavior)
    _movement_title_prefix = ('Whole-cell' if movement_signal == 'Whole-cell'
                              else f'LFP {movement_lfp_region}')
    _movement_lick_col = f'{movement_onset_event}_onset_lick_t'
    _movement_result = run_aligned_comparison(
        _movement_selected, signal=movement_signal,
        group_a=_movement_group_a, group_b=_movement_group_b,
        test=movement_timebin_test, min_trials=_movement_active_min_trials,
        fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
        xlim=vm_onset_xlim, ylim=_movement_ylim,
        heatmap_vlim=_movement_heatmap_vlim, ylabel=_movement_ylabel,
        title=(f'{_movement_title_prefix}: '
               f"{_movement_group_a['label']} vs {_movement_group_b['label']} "
               f'at {movement_onset_event} onset'),
        analysis_name=f'{movement_onset_event}_onset',
        row_unit=_movement_row_unit, bin_ms=movement_bin_ms,
        event_bin_ms=movement_event_bin_ms, tone_hist=False,
        lick_hist=(_movement_lick_col in _movement_selected.columns),
        sort_window=(0.0, 0.5), baseline_window=(-0.5, 0.0),
        save_dir=_movement_dir, preview=preview_figures, **SAVE_KW)
else:
    raise ValueError(
        "movement_family must be 'Tone-aligned movement' or "
        "'Signal at movement onset'")

movement_output_paths = _movement_result['output_paths']
print("✅ Section 3.2 selected movement comparison complete")

# All Section 1–3.2 parameters now exist -> refresh the text snapshot.
save_analysis_parameters()


# =========================================================
# STANDALONE BEHAVIORAL CHARACTERIZATION  (panels D–F)
# Runs after Go/NoGo analysis.
# Uses included_keys built from dataset_cells — same whitelist
# as the intrinsic analysis below. No CSV re-read needed.
# =========================================================

# =========================================================
# SECTION 3 — BEHAVIORAL CHARACTERIZATION  (panels D–F)
# =========================================================
#%% GONOGO — behavioral characterization
behavior_tables = {}
_behavior_whole_source = apply_exclusions(
    dataset_cells_filtered, label='Behavior Whole-cell source',
    recording_type='whole')
for ctype in cell_types_final:
    behavior_tables[ctype] = run_behavioral_characterization(
        _behavior_whole_source, analysis_folder,
        restrict_to=[ctype],
        min_trials=None,           # whitelist replaces min_trials filter
        behavior_level=('mouse' if is_lfp_recording else 'cell'),
        run_per_celltype=False,
        color_naive=NAIVE_COLOR, color_expert=EXPERT_COLOR,
        preview=preview_figures, **SAVE_KW,
    )
for _lfp_region, _lfp_dataset in dataset_lfp_by_region.items():
    _lfp_dataset = apply_exclusions(
        _lfp_dataset, label=f'Behavior LFP {_lfp_region}',
        recording_type='lfp')
    if _lfp_dataset.empty:
        continue
    behavior_tables[f'LFP:{_lfp_region}'] = run_behavioral_characterization(
        _lfp_dataset, lfp_analysis_folders[_lfp_region],
        restrict_to=['LFP'],
        min_trials=_validated_min_trials(
            gonogo_lfp_min_trials, 'gonogo_lfp_min_trials'),
        behavior_level='mouse',
        run_per_celltype=False, color_naive=NAIVE_COLOR,
        color_expert=EXPERT_COLOR, preview=preview_figures, **SAVE_KW)


# =========================================================
# SECTION 4 — INTRINSIC CHARACTERIZATION  (panels D, E, F, G, I, K)
# =========================================================
#%% GONOGO — intrinsic characterization
print("\n" + "="*60)
print("Starting Intrinsic Characterization Analysis …")
print("="*60)

# Intrinsic/AP/F-I/optopatch analyses are Whole-cell-only. Keep executing the
# notebook-style file so passive LFP sections later in the script still run, but
# suppress every intrinsic save/preview and provide an empty typed table.
_INTRINSIC_SAVE_KW = (SAVE_KW if not is_lfp_recording else
                      dict(save_figures=False, save_svg=False, save_png=False,
                           png_dpi=png_dpi))
_intrinsic_preview_figures = (preview_figures and not is_lfp_recording)
if is_lfp_recording:
    print("LFP selected: skipping intrinsic, AP, F-I, rheobase, and Optopatch "
          "cell analyses.")

intr_savedir = os.path.join(analysis_folder, "Intrinsic_Characterization")
if not is_lfp_recording:
    os.makedirs(intr_savedir, exist_ok=True)

# --- Pull Characterization rows ---
char_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'Characterization'
].reset_index(drop=True)
char_data = apply_exclusions(
    char_data, label='Section 4: Intrinsic', recording_type='whole')
char_data = deduplicate_characterization_rows(char_data)
if is_lfp_recording:
    char_data = char_data.iloc[0:0].copy()
print(f"Characterization rows in master dataset: {len(char_data)}")

# --- Build one intrinsic row per cell ---
intrinsic_rows = []
for mouse in char_data['Mouse_ID'].dropna().unique():
    m_df = char_data.loc[char_data['Mouse_ID'] == mouse]
    for cell_counter in m_df['Cell_counter'].dropna().unique():
        key = (str(mouse), int(cell_counter))
        if key not in included_keys:
            continue
        c_df = m_df.loc[m_df['Cell_counter'] == cell_counter].reset_index(drop=True)
        row  = c_df.iloc[-1]

        raw_type = row.get('Cell_type')

        resting_vm   = _scalar(row.get('Resting_Membrane_Potential_mV'))
        rheobase     = _scalar(row.get('Rheobase_pA'))
        sag          = _scalar(row.get('Voltage_Sag_mV'))
        ap_halfwidth = _scalar(row.get('AP_1_2_width_ms'))
        membrane_res  = _scalar(row.get('Membrane_Resistance_MΩ'))   # <-- NEW
        fi_curve     = row.get('F-I_curve')

        baseline_ap_hz = _compute_baseline_ap_rate(
            c_df, fs=ws_fs, baseline_sec=CHAR_BASELINE_SEC,
            cell_type=raw_type)

        intrinsic_rows.append({
            'Mouse_ID':        mouse,
            'Cell_counter':    int(cell_counter),
            'Cell_type_raw':   raw_type,
            'Cell_type':       str(raw_type).strip() if raw_type else 'Unknown',
            'Resting_Vm_mV':   resting_vm,
            'Rheobase_pA':     rheobase,
            'Voltage_Sag_mV':  sag,
            'AP_halfwidth_ms': ap_halfwidth,
            'Membrane_Res_MOhm': membrane_res,        # <-- NEW
            'Baseline_AP_Hz':  baseline_ap_hz,
            'FI_curve':        fi_curve,
        })

_intrinsic_columns = [
    'Mouse_ID', 'Cell_counter', 'Cell_type_raw', 'Cell_type',
    'Resting_Vm_mV', 'Rheobase_pA', 'Voltage_Sag_mV',
    'AP_halfwidth_ms', 'Membrane_Res_MOhm', 'Baseline_AP_Hz', 'FI_curve',
]
df_intr = pd.DataFrame(intrinsic_rows, columns=_intrinsic_columns)
print(f"Intrinsic rows after whitelist filter: {len(df_intr)}")
print(df_intr['Cell_type'].value_counts())
# Merge Behavior_Category from dataset_cells into df_intr
# using Mouse_ID + Cell_counter as the join key
behavior_map = dataset_cells[['Mouse_ID', 'Cell_counter', 'Behavior_Category']].copy()
behavior_map['Mouse_ID']     = behavior_map['Mouse_ID'].astype(str)
behavior_map['Cell_counter'] = behavior_map['Cell_counter'].astype(int)

df_intr['Mouse_ID']     = df_intr['Mouse_ID'].astype(str)
df_intr['Cell_counter'] = df_intr['Cell_counter'].astype(int)

df_intr = df_intr.merge(behavior_map,
                         on=['Mouse_ID', 'Cell_counter'],
                         how='left')

print(df_intr[['Cell_type', 'Behavior_Category']].value_counts())

# =========================================================
# INTRINSIC PROPERTIES: Naive vs Expert per cell type
# (Resting Vm, Baseline AP rate, Rheobase)
# =========================================================
#%% GONOGO — intrinsic Naive vs Expert
intrinsic_resting_vm_ylim = None
intrinsic_baseline_ap_ylim = None
intrinsic_rheobase_ylim = None
intrinsic_membrane_resistance_ylim = None
intrinsic_voltage_sag_ylim = None
intrinsic_ap_halfwidth_ylim = None
intrinsic_fi_xlim = None
intrinsic_fi_ylim = None
if 'df_intr' not in globals():
    char_data, df_intr = build_intrinsic_context(
        final_master_dataset, dataset_cells, included_keys,
        ws_fs=ws_fs, baseline_sec=CHAR_BASELINE_SEC,
        apply_exclusions=apply_exclusions, is_lfp=is_lfp_recording)
_INTRINSIC_SAVE_KW = (SAVE_KW if not is_lfp_recording else
                      dict(save_figures=False, save_svg=False, save_png=False,
                           png_dpi=png_dpi))
_intrinsic_preview_figures = preview_figures and not is_lfp_recording
intr_savedir = os.path.join(analysis_folder, "Intrinsic_Characterization")
if not is_lfp_recording:
    os.makedirs(intr_savedir, exist_ok=True)
expertise_savedir = os.path.join(intr_savedir, "Naive_vs_Expert")
if not is_lfp_recording:
    os.makedirs(expertise_savedir, exist_ok=True)

# ---- Resting Vm ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Resting_Vm_mV',
    ylabel='$V_m$ (mV)', title='Baseline $V_m$ — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    ylim=intrinsic_resting_vm_ylim,
    save_dir=expertise_savedir,
    save_name_base='RestingVm_NaiveVsExpert',
    preview=_intrinsic_preview_figures, **_INTRINSIC_SAVE_KW,
)

# ---- Baseline AP rate ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Baseline_AP_Hz',
    ylabel='AP (Hz)', title='Baseline AP rate — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    ylim=intrinsic_baseline_ap_ylim,
    save_dir=expertise_savedir,
    save_name_base='BaselineAP_NaiveVsExpert',
    preview=_intrinsic_preview_figures, **_INTRINSIC_SAVE_KW,
)

# ---- Rheobase ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Rheobase_pA',
    ylabel='Current (pA)', title='Rheobase — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    ylim=intrinsic_rheobase_ylim,
    save_dir=expertise_savedir,
    save_name_base='Rheobase_NaiveVsExpert',
    preview=_intrinsic_preview_figures, **_INTRINSIC_SAVE_KW,
)

# ---- Membrane Resistance ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Membrane_Res_MOhm',
    ylabel='Membrane Resistance (MΩ)',
    title='Membrane Resistance — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    ylim=intrinsic_membrane_resistance_ylim,
    save_dir=expertise_savedir,
    save_name_base='MembraneResistance_NaiveVsExpert',
    preview=_intrinsic_preview_figures, **_INTRINSIC_SAVE_KW,
)

# Helper: extract per-group value arrays
def group_vals(col):
    out = {}
    for lbl in CELLTYPE_ORDER:
        sub = df_intr.loc[df_intr['Cell_type'] == lbl, col]
        out[lbl] = sub.dropna().to_numpy(dtype=float)
    return out


# ---- Panel D — Baseline Vm ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Resting_Vm_mV'),
                  ylabel='$V_m$ (mV)', title='Baseline $V_m$',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_resting_vm_ylim)
save_figure_multi(fig, intr_savedir, 'BaselineVm', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel E — Baseline AP rate ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Baseline_AP_Hz'),
                  ylabel='AP (Hz)', title='Baseline AP',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_baseline_ap_ylim)
save_figure_multi(fig, intr_savedir, 'BaselineAP', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel F — Rheobase ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Rheobase_pA'),
                  ylabel='Current (pA)', title='Rheobase',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_rheobase_ylim)
save_figure_multi(fig, intr_savedir, 'Rheobase', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel G — F-I curve ----
plot_fi_curve(
    df_intr,
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    fi_rate_scale=FI_RATE_SCALE,
    fi_current_scale=FI_CURRENT_SCALE,
    xlim=intrinsic_fi_xlim, ylim=intrinsic_fi_ylim,
    save_dir=intr_savedir,
    save_name_base='FIcurve',
    preview=_intrinsic_preview_figures, **_INTRINSIC_SAVE_KW,
)

# ---- Panel I — Voltage Sag ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Voltage_Sag_mV'),
                  ylabel='mV', title='Voltage sag',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_voltage_sag_ylim)
save_figure_multi(fig, intr_savedir, 'VoltageSag', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel K — AP ½ width ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('AP_halfwidth_ms'),
                  ylabel='Time (ms)', title='AP 1/2 width',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_ap_halfwidth_ylim)
save_figure_multi(fig, intr_savedir, 'AP_halfwidth', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)
# ---- Membrane Resistance ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Membrane_Res_MOhm'),
                  ylabel='Membrane Resistance (MΩ)',
                  title='Membrane Resistance',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR,
                  ylim=intrinsic_membrane_resistance_ylim)
save_figure_multi(fig, intr_savedir, 'MembraneResistance', **_INTRINSIC_SAVE_KW)
if _intrinsic_preview_figures: plt.show(block=True)
plt.close(fig)
# ---- Save intrinsic summary table ----
intr_cols = ['Mouse_ID', 'Cell_counter', 'Cell_type_raw', 'Cell_type',
             'Resting_Vm_mV', 'Rheobase_pA', 'Voltage_Sag_mV',
             'AP_halfwidth_ms', 'Membrane_Res_MOhm', 'Baseline_AP_Hz']   # <-- added
intr_csv = os.path.join(intr_savedir, 'intrinsic_characterization_summary.csv')
if not is_lfp_recording:
    df_intr[intr_cols].to_csv(intr_csv, index=False)
    print(f"\n✅ Intrinsic characterization complete.")
    print(f"✅ Intrinsic summary: {intr_csv}")
    print(f"✅ All figures saved to: {analysis_folder}")


# =========================================================
# SECTION 4.5 — REPRESENTATIVE INTRINSIC CELL
# Pick ONE cell as the representative example and plot its intrinsic
# characterization: (1) its F-I curve and (2) its raw current-step Vm sweeps.
# Mirrors the single-cell plotting style used at the bottom of this file
# (manual target config + dynamic SVG filename + same aesthetics).
# Reads df_intr / char_data already built in Section 4 above.
# =========================================================
#%% SECTION 4.5 — Representative intrinsic cell
# ---------------------------------------------------------
# Configuration for Representative Intrinsic Cell
# ---------------------------------------------------------
rep_mouse = 'MTH084'   # <-- Mouse_ID of the representative cell
rep_cell  = 4          # <-- Cell_counter of the representative cell
rep_ctype = 'D1'       # <-- label used only in titles / filenames
rep_fi_xlim = None
rep_fi_ylim = None
rep_char_xlim = None
rep_char_vm_ylim = None
rep_char_current_ylim = None

if 'df_intr' not in globals() or 'char_data' not in globals():
    char_data, df_intr = build_intrinsic_context(
        final_master_dataset, dataset_cells, included_keys,
        ws_fs=ws_fs, baseline_sec=CHAR_BASELINE_SEC,
        apply_exclusions=apply_exclusions, is_lfp=is_lfp_recording)
_INTRINSIC_SAVE_KW = (SAVE_KW if not is_lfp_recording else
                      dict(save_figures=False, save_svg=False, save_png=False,
                           png_dpi=png_dpi))
_intrinsic_preview_figures = preview_figures and not is_lfp_recording
intr_savedir = os.path.join(analysis_folder, "Intrinsic_Characterization")
rep_savedir = os.path.join(intr_savedir, 'Representative')
if save_figures and not is_lfp_recording:
    os.makedirs(rep_savedir, exist_ok=True)

if is_lfp_recording:
    print("Representative intrinsic cell skipped: LFP recording selected.")
elif is_excluded(rep_mouse, rep_cell):
    print(f"Representative cell {rep_mouse}_{rep_cell} is on the exclusion "
          f"list — skipping.")
else:
    # 1. Grab this cell's intrinsic row (scalars + FI_curve) from df_intr
    rep_intr = df_intr[
        (df_intr['Mouse_ID'].astype(str) == str(rep_mouse)) &
        (df_intr['Cell_counter'].astype(int) == int(rep_cell))
    ]
    # 2. Grab this cell's raw Characterization sweeps from char_data
    rep_char = char_data[
        (char_data['Mouse_ID'].astype(str) == str(rep_mouse)) &
        (char_data['Cell_counter'].astype(int) == int(rep_cell))
    ].reset_index(drop=True)

    if rep_intr.empty:
        print(f"Representative cell {rep_mouse}_{rep_cell} not found in df_intr.")
    else:
        rep_row = rep_intr.iloc[0]
        sweep_records = (characterization_sweep_records(
            rep_char, default_fs=ws_fs) if not rep_char.empty else [])

        # =========================================================
        # PLOT 1 — Representative F-I curve (single cell, no averaging)
        # =========================================================
        c_arr, rate_arr = fi_curve_from_characterization_records(
            sweep_records, cell_type=rep_row.get('Cell_type_raw', rep_ctype))
        _fi_uses_raw_sweeps = c_arr is not None
        if c_arr is None:
            c_arr, rate_arr = _parse_fi(rep_row['FI_curve'])
        if c_arr is None and not rep_char.empty:
            # Fallback: recompute from the raw sweeps, same recipe as plot_fi_curve
            c_arr, rate_arr = _recompute_fi_from_sweeps(
                rep_char.iloc[-1], fs=ws_fs)
        if c_arr is None:
            print(f"No recoverable F-I data for {rep_mouse}_{rep_cell}.")
        else:
            currents_pA = (c_arr if _fi_uses_raw_sweeps else
                           c_arr * FI_CURRENT_SCALE)
            rates_hz = (rate_arr if _fi_uses_raw_sweeps else
                        rate_arr * FI_RATE_SCALE)
            rep_color   = 'black'

            fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
            ax.plot(currents_pA, rates_hz, 'o-', color=rep_color,
                    markerfacecolor=rep_color, markeredgecolor=rep_color,
                    markersize=7, linewidth=2, zorder=3)
            ax.set_xlabel('Current (pA)', fontweight='bold')
            ax.set_ylabel('AP (Hz)', fontweight='bold')
            if rep_fi_xlim is not None:
                ax.set_xlim(*rep_fi_xlim)
            elif _fi_uses_raw_sweeps:
                ax.set_xlim(-200, 200)
                ax.set_xticks(np.arange(-200, 201, 50))
            if rep_fi_ylim is not None:
                ax.set_ylim(*rep_fi_ylim)
            ax.set_title(f"{rep_mouse}_{rep_cell}_{rep_ctype} — F-I curve",
                         fontweight='bold')
            sns.despine(ax=ax)
            save_base = f"{rep_mouse}_C{rep_cell}_{rep_ctype}_FI"
            save_figure_multi(fig, rep_savedir, save_base,
                              **_INTRINSIC_SAVE_KW)
            if save_figures:
                print(f"Saved representative F-I figure: {save_base}")
            if _intrinsic_preview_figures:
                plt.show(block=True)
            plt.close(fig)
        # =========================================================
        # PLOT 2 — Representative continuous current-step recording
        # =========================================================
        if rep_char.empty:
            print(f"No raw Characterization sweeps for {rep_mouse}_{rep_cell}.")
        else:
            if len(sweep_records) == 0:
                print(f"No Vm step traces stored for {rep_mouse}_{rep_cell}.")
            else:
                _available_currents = sorted({
                    float(record[2]) for record in sweep_records
                    if np.isfinite(record[2])})
                print("Available current injections (pA): "
                      + ", ".join(f"{v:g}" for v in _available_currents))
                _range_text = input(
                    "Current injection range to plot in pA "
                    "(MIN:MAX, one value, or ALL): ").strip()
                _current_range = parse_numeric_range(_range_text)
                if _current_range is None:
                    _selected_records = sweep_records
                    _range_label = "ALL"
                else:
                    _lo, _hi = _current_range
                    _selected_records = [
                        rec for rec in sweep_records
                        if np.isfinite(rec[2]) and _lo <= rec[2] <= _hi]
                    _range_label = f"{_lo:g} to {_hi:g} pA"

                if not _selected_records:
                    print(f"No characterization sweeps fall in "
                          f"{_range_label}; figure skipped.")
                else:
                    # Preserve acquisition order and draw ONE continuous line
                    # rather than overlaying sweeps at the same time origin.
                    n_sweeps = len(_selected_records)
                    display_fs = _selected_records[0][3]
                    vm_continuous = np.concatenate(
                        [p[0] for p in _selected_records])
                    current_continuous = np.concatenate(
                        [p[1] for p in _selected_records])
                    _range_tag = (_range_label.replace(' ', '')
                                  .replace('-', 'm').replace('.', 'p'))
                    save_base = (f"{rep_mouse}_C{rep_cell}_{rep_ctype}_"
                                 f"Char_{_range_tag}_n{n_sweeps}")
                    fig = plot_vm_with_stimulus(
                        [vm_continuous], [current_continuous],
                        fs=display_fs, stimulus_ylabel='Current (pA)',
                        xlim=rep_char_xlim, vm_ylim=rep_char_vm_ylim,
                        stimulus_ylim=rep_char_current_ylim,
                        title=(f"{rep_mouse}_{rep_cell}_{rep_ctype} — "
                               f"Continuous current-step recording "
                               f"({_range_label}; n={n_sweeps} sweeps)"),
                        stimulus_color='black', save_dir=rep_savedir,
                        save_name_base=save_base,
                        preview=_intrinsic_preview_figures,
                        **_INTRINSIC_SAVE_KW)
                    if save_figures:
                        print("Saved representative Vm/current figure: "
                              f"{save_base}")
                    plt.close(fig)


# =========================================================
# SECTION 4.6 — REPRESENTATIVE OPTOGENETICS VM + LIGHT PULSES
# Uses the same representative cell selected above.
# =========================================================
#%% SECTION 4.6 — Representative Optopatch cell
rep_mouse = globals().get('rep_mouse', 'MTH084')
rep_cell = int(globals().get('rep_cell', 4))
rep_ctype = globals().get('rep_ctype', 'D1')
rep_opto_xlim = None
rep_opto_vm_ylim = None
rep_opto_light_ylim = None
_INTRINSIC_SAVE_KW = (SAVE_KW if not is_lfp_recording else
                      dict(save_figures=False, save_svg=False, save_png=False,
                           png_dpi=png_dpi))
_intrinsic_preview_figures = preview_figures and not is_lfp_recording
intr_savedir = os.path.join(analysis_folder, "Intrinsic_Characterization")
rep_savedir = os.path.join(intr_savedir, 'Representative')
if save_figures and not is_lfp_recording:
    os.makedirs(rep_savedir, exist_ok=True)
if is_lfp_recording:
    print("Representative Optopatch cell skipped: LFP recording selected.")
elif not is_excluded(rep_mouse, rep_cell):
    rep_opto = final_master_dataset.loc[
        (final_master_dataset['Sweep_type'] == 'Optopatch') &
        (final_master_dataset['Mouse_ID'].astype(str) == str(rep_mouse)) &
        (pd.to_numeric(final_master_dataset['Cell_counter'], errors='coerce')
         == int(rep_cell))
    ].reset_index(drop=True)

    opto_records = []
    opto_fs = int(ws_fs)
    for _, opto_row in rep_opto.iterrows():
        _fs = _scalar(opto_row.get('Sweep_ws_sampling_rate'))
        if np.isfinite(_fs):
            opto_fs = int(round(_fs))
        _metadata_sweep = _scalar(opto_row.get('Sweep_counter'))
        _row_pairs = paired_trace_segments(
            opto_row.get('Sweep_ws_Vm'),
            opto_row.get('Sweep_ws_Optical_stimulation'))
        for _vm, _light in _row_pairs:
            opto_records.append({
                'plot_sweep': len(opto_records) + 1,
                'metadata_sweep': (_metadata_sweep
                                   if np.isfinite(_metadata_sweep) else None),
                'vm': _vm,
                'light': _light,
            })

    if not opto_records:
        print(f"No Optopatch traces for {rep_mouse}_{rep_cell}.")
    else:
        # Treat all records as one continuous acquisition in stored order, then
        # select by elapsed time rather than by record/sweep number.
        _opto_vm_continuous = np.concatenate([r['vm'] for r in opto_records])
        _opto_light_continuous = np.concatenate(
            [r['light'] for r in opto_records])
        _opto_n = min(len(_opto_vm_continuous),
                      len(_opto_light_continuous))
        _opto_vm_continuous = _opto_vm_continuous[:_opto_n]
        _opto_light_continuous = _opto_light_continuous[:_opto_n]
        _opto_duration_s = _opto_n / float(opto_fs)
        print(f"Available continuous Optopatch time: "
              f"0:{_opto_duration_s:.6g} s "
              f"({len(opto_records)} stored record(s))")
        _time_text = input(
            "Optopatch time range to plot in seconds "
            "(START:END or ALL; default ALL): ").strip() or "ALL"
        _time_range = parse_numeric_range(_time_text)
        if _time_range is None:
            _time_start_s, _time_stop_s = 0.0, _opto_duration_s
            _time_tag = "ALL"
        else:
            _requested_start, _requested_stop = _time_range
            _time_start_s = max(0.0, float(_requested_start))
            _time_stop_s = min(_opto_duration_s, float(_requested_stop))
            _time_tag = (f"{_time_start_s:g}to{_time_stop_s:g}s"
                         .replace('-', 'm').replace('.', 'p'))

        _time_start_i = max(0, int(np.floor(_time_start_s * opto_fs)))
        _time_stop_i = min(_opto_n, int(np.ceil(_time_stop_s * opto_fs)))
        if _time_stop_i <= _time_start_i:
            print(f"Optopatch time range {_time_text!r} has no samples within "
                  f"0:{_opto_duration_s:.6g} s; figure skipped.")
        else:
            _plot_start_s = _time_start_i / float(opto_fs)
            _plot_stop_s = _time_stop_i / float(opto_fs)
            save_base = (f"{rep_mouse}_C{rep_cell}_{rep_ctype}_"
                         f"Opto_{_time_tag}")
            fig = plot_vm_with_stimulus(
                [_opto_vm_continuous[_time_start_i:_time_stop_i]],
                [_opto_light_continuous[_time_start_i:_time_stop_i]],
                fs=opto_fs, time_start_s=_plot_start_s,
                xlim=rep_opto_xlim, vm_ylim=rep_opto_vm_ylim,
                stimulus_ylim=rep_opto_light_ylim,
                stimulus_ylabel='Optical stim. (V)',
                title=(f"{rep_mouse}_{rep_cell}_{rep_ctype} — "
                       f"Optogenetic response "
                       f"({_plot_start_s:g}–{_plot_stop_s:g} s)"),
                stimulus_color='#2b6cb0', save_dir=rep_savedir,
                save_name_base=save_base,
                preview=_intrinsic_preview_figures,
                **_INTRINSIC_SAVE_KW)
            if save_figures:
                print(f"Saved representative optogenetics figure: {save_base}")
            plt.close(fig)

# =========================================================
# WHITENOISE (passive) — GROUP ΔVm by dB, per cell type
# Runs only when ANALYSIS_TYPE == 'whitenoise'. For EACH cell type: one panel per
# dB level with a bold mean and grey ± SEM ACROSS CELLS (N = cells), plus a
# per-cell ΔVm heatmap (one panel per dB).
# =========================================================
#%% WHITENOISE — group ΔVm by dB
wn_group_plot_mode = 'Compare A vs B'
wn_group_a_cell_type = 'All'
wn_group_a_behavior = 'Naive'
wn_group_a_go_tone = 'All'
wn_group_b_cell_type = 'All'
wn_group_b_behavior = 'Expert'
wn_group_b_go_tone = 'All'
wn_group_timebin_test = 'Mann-Whitney'
wn_group_bin_ms = 50
wn_group_xlim = (-0.2, 0.3)
wn_group_vm_ylim = (-10, 45)
wn_group_lfp_ylim = None
wn_group_vm_heatmap_vlim = (-15, 15)
wn_group_lfp_heatmap_vlim = None
wn_group_vm_min_trials = 5
wn_group_lfp_min_trials = 5
if ANALYSIS_TYPE == 'whitenoise':
    print(f"\n{'='*30}\nWHITENOISE group analysis\n{'='*30}")
    _WN_STIM_COLORS = {'80dB': '#e8524f', '70dB': '#f4a24e',
                       '60dB': '#f2e84f', '50dB': '#7fbf7b'}
    _wn_group_a = _passive_group_spec(
        wn_group_a_cell_type, wn_group_a_behavior, wn_group_a_go_tone)
    _wn_group_b = _passive_group_spec(
        wn_group_b_cell_type, wn_group_b_behavior, wn_group_b_go_tone)
    _wn_group_result = _run_selected_passive_group(
        'Whitenoise', extract_whitenoise_epochs, WHITENOISE_LABELS,
        'Whitenoise_dB', _WN_STIM_COLORS, _wn_group_a, _wn_group_b,
        wn_group_plot_mode, wn_group_timebin_test, wn_group_bin_ms,
        xlim=wn_group_xlim, trace_ylim=wn_group_vm_ylim,
        heatmap_vlim=wn_group_vm_heatmap_vlim,
        min_trials=wn_group_vm_min_trials)
    _wn_group_lfp_results = []
    for _lfp_region in _lfp_regions:
        with _lfp_analysis_context(_lfp_region):
            _wn_group_lfp_results.append(_run_selected_passive_group(
                'Whitenoise', extract_whitenoise_epochs, WHITENOISE_LABELS,
                'Whitenoise_dB', _WN_STIM_COLORS, _wn_group_a, _wn_group_b,
                wn_group_plot_mode, wn_group_timebin_test, wn_group_bin_ms,
                xlim=wn_group_xlim, trace_ylim=wn_group_lfp_ylim,
                heatmap_vlim=wn_group_lfp_heatmap_vlim,
                min_trials=wn_group_lfp_min_trials))
    save_analysis_parameters(extra={
        'Whitenoise selected group run': {
            'plot_mode': wn_group_plot_mode, 'group_a': _wn_group_a,
            'group_b': _wn_group_b, 'test': wn_group_timebin_test,
            'whole_cell': _wn_group_result,
            'lfp': _wn_group_lfp_results}})
else:
    print("Whitenoise group section skipped (ANALYSIS_TYPE != 'whitenoise').")


# =========================================================
# CHORDS (passive) — GROUP ΔVm by frequency band
# Runs only when ANALYSIS_TYPE == 'chords'. Same as Whitenoise but across the
# eight Sound-ID frequency bands, with selected group/comparison outputs.
# =========================================================
#%% CHORDS — group ΔVm by band
ch_group_plot_mode = 'Compare A vs B'
ch_group_a_cell_type = 'All'
ch_group_a_behavior = 'Naive'
ch_group_a_go_tone = 'All'
ch_group_b_cell_type = 'All'
ch_group_b_behavior = 'Expert'
ch_group_b_go_tone = 'All'
ch_group_timebin_test = 'Mann-Whitney'
ch_group_bin_ms = 50
ch_group_xlim = (-0.2, 0.3)
ch_group_vm_ylim = (-10, 45)
ch_group_lfp_ylim = None
ch_group_vm_heatmap_vlim = (-15, 15)
ch_group_lfp_heatmap_vlim = None
ch_group_vm_min_trials = 5
ch_group_lfp_min_trials = 5
if ANALYSIS_TYPE == 'chords':
    print(f"\n{'='*30}\nCHORDS group analysis\n{'='*30}")
    _CH_STIM_COLORS = dict(zip(CHORD_LABELS, [
        '#e8524f', '#f4a24e', '#f2e84f', '#7fbf7b',
        '#5b8ff0', '#7a5bd6', '#f07be0', '#f050c8']))
    _ch_group_a = _passive_group_spec(
        ch_group_a_cell_type, ch_group_a_behavior, ch_group_a_go_tone)
    _ch_group_b = _passive_group_spec(
        ch_group_b_cell_type, ch_group_b_behavior, ch_group_b_go_tone)
    _ch_group_result = _run_selected_passive_group(
        'Chords', extract_chord_epochs, CHORD_LABELS, 'Chords_bands',
        _CH_STIM_COLORS, _ch_group_a, _ch_group_b, ch_group_plot_mode,
        ch_group_timebin_test, ch_group_bin_ms, xlim=ch_group_xlim,
        trace_ylim=ch_group_vm_ylim,
        heatmap_vlim=ch_group_vm_heatmap_vlim,
        min_trials=ch_group_vm_min_trials, ncols=4)
    _ch_group_lfp_results = []
    for _lfp_region in _lfp_regions:
        with _lfp_analysis_context(_lfp_region):
            _ch_group_lfp_results.append(_run_selected_passive_group(
                'Chords', extract_chord_epochs, CHORD_LABELS, 'Chords_bands',
                _CH_STIM_COLORS, _ch_group_a, _ch_group_b,
                ch_group_plot_mode, ch_group_timebin_test, ch_group_bin_ms,
                xlim=ch_group_xlim, trace_ylim=ch_group_lfp_ylim,
                heatmap_vlim=ch_group_lfp_heatmap_vlim,
                min_trials=ch_group_lfp_min_trials, ncols=4))
    save_analysis_parameters(extra={
        'Chords selected group run': {
            'plot_mode': ch_group_plot_mode, 'group_a': _ch_group_a,
            'group_b': _ch_group_b, 'test': ch_group_timebin_test,
            'whole_cell': _ch_group_result,
            'lfp': _ch_group_lfp_results}})
else:
    print("Chords group section skipped (ANALYSIS_TYPE != 'chords').")


# =========================================================
# WHITENOISE (passive) — MOVEMENT onset analysis (Family A + B)
# Tone/stimulus-aligned movement by dB (Family A) + ΔVm @ spontaneous movement
# onset, D1 vs D2 (Family B). Mirrors Sections 3.1/3.2. Needs DLC good-tracking.
# =========================================================
#%% WHITENOISE — movement (Family A + B)
# --- parameters for THIS step (editable on the movement tab, like §3.2) ---
wn_movement_plot_mode = 'Compare A vs B'
wn_movement_group_a_cell_type = 'All'
wn_movement_group_a_behavior = 'Naive'
wn_movement_group_a_go_tone = 'All'
wn_movement_group_b_cell_type = 'All'
wn_movement_group_b_behavior = 'Expert'
wn_movement_group_b_go_tone = 'All'
wn_movement_timebin_test = 'Mann-Whitney'
wn_movement_bin_ms = 50
wn_movement_onset_z = 3.0        # spontaneous movement-onset z threshold
wn_movement_z_ylim = (-0.75, 2)  # Family A (movement-by-level) y-limits
wn_movement_z_xlim = (-0.2, 0.5) # Family A x-limits (s)
wn_vm_onset_ylim = (-4, 10)      # Family B (ΔVm@onset) y-limits
wn_lfp_onset_ylim = None          # Family B (ΔLFP@onset) y-limits
wn_vm_onset_xlim = (-0.2, 0.5)   # Family B x-limits (s)
wn_movement_vm_min_trials = 5
wn_movement_lfp_min_trials = 5
print(f"[WN movement] ANALYSIS_TYPE = {ANALYSIS_TYPE!r}")
if ANALYSIS_TYPE == 'whitenoise':
    _wn_qc_spec = input(
        "Whitenoise QC samples to preview (number or ALL; default 5): "
    ).strip() or "5"
    if '_passive_movement_analysis' not in dir():
        print("[WN movement] ERROR: run Steps 1-3 first "
              "(the movement helper is defined in the settings step).")
    else:
        _wn_movement_group_a = _passive_group_spec(
            wn_movement_group_a_cell_type, wn_movement_group_a_behavior,
            wn_movement_group_a_go_tone)
        _wn_movement_group_b = _passive_group_spec(
            wn_movement_group_b_cell_type, wn_movement_group_b_behavior,
            wn_movement_group_b_go_tone)
        _wn_mov_dir = os.path.join(analysis_folder, 'Whitenoise_movement')
        os.makedirs(_wn_mov_dir, exist_ok=True)
        _wn_summary = _passive_movement_analysis(
            'Whitenoise', WHITENOISE_LABELS, DB_MAP,
            _wn_mov_dir, onset_z=wn_movement_onset_z,
            mov_ylim=wn_movement_z_ylim, vm_ylim=wn_vm_onset_ylim,
            mov_xlim=wn_movement_z_xlim, vm_xlim=wn_vm_onset_xlim,
            qc_sample_spec=_wn_qc_spec,
            min_trials=wn_movement_vm_min_trials,
            group_a=_wn_movement_group_a, group_b=_wn_movement_group_b,
            plot_mode=wn_movement_plot_mode,
            timebin_test=wn_movement_timebin_test,
            bin_ms=wn_movement_bin_ms)
        save_analysis_parameters()
        for _lfp_region in _lfp_regions:
            with _lfp_analysis_context(_lfp_region):
                _lfp_mov_dir = os.path.join(
                    analysis_folder, 'Whitenoise_movement')
                os.makedirs(_lfp_mov_dir, exist_ok=True)
                _wn_lfp_summary = _passive_movement_analysis(
                    'Whitenoise', WHITENOISE_LABELS, DB_MAP, _lfp_mov_dir,
                    onset_z=wn_movement_onset_z,
                    mov_ylim=wn_movement_z_ylim, vm_ylim=wn_lfp_onset_ylim,
                    mov_xlim=wn_movement_z_xlim, vm_xlim=wn_vm_onset_xlim,
                    qc_sample_spec='0',
                    min_trials=wn_movement_lfp_min_trials,
                    group_a=_wn_movement_group_a,
                    group_b=_wn_movement_group_b,
                    plot_mode=wn_movement_plot_mode,
                    timebin_test=wn_movement_timebin_test,
                    bin_ms=wn_movement_bin_ms)
                save_analysis_parameters(extra={
                    'Whitenoise selected movement run': {
                        'plot_mode': wn_movement_plot_mode,
                        'group_a': _wn_movement_group_a,
                        'group_b': _wn_movement_group_b,
                        'test': wn_movement_timebin_test}})
else:
    print("Whitenoise movement section skipped (ANALYSIS_TYPE != 'whitenoise').")


# =========================================================
# CHORDS (passive) — MOVEMENT onset analysis (Family A + B)
# =========================================================
#%% CHORDS — movement (Family A + B)
# --- parameters for THIS step (editable on the movement tab, like §3.2) ---
ch_movement_plot_mode = 'Compare A vs B'
ch_movement_group_a_cell_type = 'All'
ch_movement_group_a_behavior = 'Naive'
ch_movement_group_a_go_tone = 'All'
ch_movement_group_b_cell_type = 'All'
ch_movement_group_b_behavior = 'Expert'
ch_movement_group_b_go_tone = 'All'
ch_movement_timebin_test = 'Mann-Whitney'
ch_movement_bin_ms = 50
ch_movement_onset_z = 3.0        # spontaneous movement-onset z threshold
ch_movement_z_ylim = (-0.75, 2)  # Family A (movement-by-level) y-limits
ch_movement_z_xlim = (-0.2, 0.5) # Family A x-limits (s)
ch_vm_onset_ylim = (-4, 10)      # Family B (ΔVm@onset) y-limits
ch_lfp_onset_ylim = None          # Family B (ΔLFP@onset) y-limits
ch_vm_onset_xlim = (-0.2, 0.5)   # Family B x-limits (s)
ch_movement_vm_min_trials = 5
ch_movement_lfp_min_trials = 5
print(f"[Chords movement] ANALYSIS_TYPE = {ANALYSIS_TYPE!r}")
if ANALYSIS_TYPE == 'chords':
    _ch_qc_spec = input(
        "Chords QC samples to preview (number or ALL; default 5): "
    ).strip() or "5"
    if '_passive_movement_analysis' not in dir():
        print("[Chords movement] ERROR: run Steps 1-3 first "
              "(the movement helper is defined in the settings step).")
    else:
        _ch_movement_group_a = _passive_group_spec(
            ch_movement_group_a_cell_type, ch_movement_group_a_behavior,
            ch_movement_group_a_go_tone)
        _ch_movement_group_b = _passive_group_spec(
            ch_movement_group_b_cell_type, ch_movement_group_b_behavior,
            ch_movement_group_b_go_tone)
        _ch_mov_dir = os.path.join(analysis_folder, 'Chords_movement')
        os.makedirs(_ch_mov_dir, exist_ok=True)
        _ch_summary = _passive_movement_analysis(
            'Chords', CHORD_LABELS, CHORD_MAP, _ch_mov_dir,
            onset_z=ch_movement_onset_z, mov_ylim=ch_movement_z_ylim,
            vm_ylim=ch_vm_onset_ylim, mov_xlim=ch_movement_z_xlim,
            vm_xlim=ch_vm_onset_xlim, split_expert_by_go_tone=True,
            qc_sample_spec=_ch_qc_spec,
            min_trials=ch_movement_vm_min_trials,
            group_a=_ch_movement_group_a, group_b=_ch_movement_group_b,
            plot_mode=ch_movement_plot_mode,
            timebin_test=ch_movement_timebin_test,
            bin_ms=ch_movement_bin_ms)
        save_analysis_parameters()
        for _lfp_region in _lfp_regions:
            with _lfp_analysis_context(_lfp_region):
                _lfp_mov_dir = os.path.join(
                    analysis_folder, 'Chords_movement')
                os.makedirs(_lfp_mov_dir, exist_ok=True)
                _ch_lfp_summary = _passive_movement_analysis(
                    'Chords', CHORD_LABELS, CHORD_MAP, _lfp_mov_dir,
                    onset_z=ch_movement_onset_z,
                    mov_ylim=ch_movement_z_ylim, vm_ylim=ch_lfp_onset_ylim,
                    mov_xlim=ch_movement_z_xlim, vm_xlim=ch_vm_onset_xlim,
                    split_expert_by_go_tone=True, qc_sample_spec='0',
                    min_trials=ch_movement_lfp_min_trials,
                    group_a=_ch_movement_group_a,
                    group_b=_ch_movement_group_b,
                    plot_mode=ch_movement_plot_mode,
                    timebin_test=ch_movement_timebin_test,
                    bin_ms=ch_movement_bin_ms)
                save_analysis_parameters(extra={
                    'Chords selected movement run': {
                        'plot_mode': ch_movement_plot_mode,
                        'group_a': _ch_movement_group_a,
                        'group_b': _ch_movement_group_b,
                        'test': ch_movement_timebin_test}})
else:
    print("Chords movement section skipped (ANALYSIS_TYPE != 'chords').")


# =========================================================
# WHITENOISE (passive) — REPRESENTATIVE cell (like Section 4.5)
# Plots ONE cell's ΔVm per dB level (its own trials in grey plus their mean;
# no SEM). PICK the cell to inspect right here with wn_rep_* (editable on THIS
# step in the GUI). Skipped if excluded; falls back to the first WN cell if the
# named cell isn't found.
# =========================================================
#%% WHITENOISE — representative cell
# --- choose the representative Whitenoise cell (editable on this step) ---
wn_rep_mouse = 'MTH084'
wn_rep_cell  = 1
wn_rep_ctype = 'D1'
wn_rep_xlim = (-0.2, 0.3)
wn_rep_vm_ylim = (-10, 45)
wn_rep_lfp_ylim = None
if ANALYSIS_TYPE == 'whitenoise':
    _wn_rep_epoch_baseline, _wn_rep_epoch_record = _passive_epoch_window(
        wn_rep_xlim)
    if not is_lfp_recording and is_excluded(wn_rep_mouse, wn_rep_cell):
        print(f"Representative WN cell {wn_rep_mouse}_{wn_rep_cell} "
              f"is excluded — skipping.")
    else:
        _rep_dir = os.path.join(analysis_folder, 'Whitenoise_representative')
        os.makedirs(_rep_dir, exist_ok=True)
        _wn_all = final_master_dataset[
            final_master_dataset['Sweep_type'] == 'Whitenoise']
        _wn_all = apply_exclusions(
            _wn_all, label='Whitenoise representative source',
            recording_type=('lfp' if is_lfp_recording else 'whole'))
        if is_lfp_recording:
            _one = _wn_all[
                _wn_all['Mouse_ID'].astype(str) == str(wn_rep_mouse)]
            _rep_label = f"{wn_rep_mouse} (LFP animal)"
        else:
            _one = _wn_all[
                (_wn_all['Mouse_ID'].astype(str) == str(wn_rep_mouse)) &
                (_wn_all['Cell_counter'] == int(wn_rep_cell))]
            _rep_label = f"{wn_rep_mouse}_{wn_rep_cell} ({wn_rep_ctype})"
        if _one.empty and not _wn_all.empty:
            # Configured cell absent -> fall back to the first Whitenoise cell so a
            # representative figure is still produced (log the substitution).
            _fr = _wn_all.iloc[0]
            if is_lfp_recording:
                _one = _wn_all[
                    _wn_all['Mouse_ID'].astype(str) == str(_fr['Mouse_ID'])]
                _rep_label = f"{_fr['Mouse_ID']} (LFP animal)"
            else:
                _one = _wn_all[
                    (_wn_all['Mouse_ID'].astype(str) == str(_fr['Mouse_ID'])) &
                    (_wn_all['Cell_counter'] == _fr['Cell_counter'])]
                _rep_label = (f"{_fr['Mouse_ID']}_{int(_fr['Cell_counter'])} "
                              f"({_fr.get('Cell_type')})")
            print(f"Representative WN cell {wn_rep_mouse}_"
                  f"{wn_rep_cell} not found — using first available "
                  f"Whitenoise cell {_rep_label} instead. "
                  f"(Set wn_rep_mouse/_cell on THIS step to pick.)")
        if _one.empty:
            print("Representative WN: no Whitenoise cells available.")
        else:
            # This cell's per-trial epochs per level (representative: unit=trial).
            _rep_level_trials = {lbl: [] for lbl in WHITENOISE_LABELS}
            for _, _r in _one.iterrows():
                _tt = continuous_trace_or_none(
                    _r.get('Trimmed_time'), min_samples=2)
                _signal = continuous_trace_or_none(
                    _r.get(primary_trace_column))
                _bon = _r.get('Bonsai_StateTransitions')
                if (_tt is None or not np.isfinite(_tt[:2]).all()
                        or _signal is None or _bon is None):
                    continue
                _bp = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bp.columns:
                    continue
                _eps = extract_whitenoise_epochs(
                    ws_data=({'Vm': _signal, 'LFP': _signal}
                             if is_lfp_recording else {'Vm': _signal}),
                    timeframe=[_tt[0], _tt[1]],
                    result_dict=_bp, sampling_rate=ws_fs,
                    baseline=_wn_rep_epoch_baseline,
                    record=_wn_rep_epoch_record)
                for _lbl in WHITENOISE_LABELS:
                    for _e in _eps.get(_lbl, {}).get(primary_signal_key, []):
                        _rep_level_trials[_lbl].append(np.asarray(_e, dtype=float))
            _rep_n = sum(len(v) for v in _rep_level_trials.values())
            print(f"Representative WN {_rep_label}: {_rep_n} trial(s) across "
                  f"{len(WHITENOISE_LABELS)} levels")
            _rep_tag = _rep_label.split(' ')[0].replace('_', 'Cell')
            plot_passive_level_panels(
                _rep_level_trials, WHITENOISE_LABELS, fs=ws_fs,
                baseline_sec=_wn_rep_epoch_baseline,
                record_sec=_wn_rep_epoch_record,
                stim_dur_sec=passive_stim_dur_sec, xlim=wn_rep_xlim,
                ylim=(wn_rep_lfp_ylim if is_lfp_recording
                      else wn_rep_vm_ylim),
                unit='trial',
                ylabel=primary_delta_label,
                stim_colors={'80dB': '#e8524f', '70dB': '#f4a24e',
                             '60dB': '#f2e84f', '50dB': '#7fbf7b'},
                title=f'White noise — representative {_rep_label}',
                save_dir=_rep_dir,
                save_name_base=f'Whitenoise_representative_{_rep_tag}',
                preview=preview_figures, **SAVE_KW)
            print(f"✅ Representative WN figure saved to: {_rep_dir}")
    _plot_passive_lfp_representative(
        'Whitenoise', extract_whitenoise_epochs, WHITENOISE_LABELS,
        wn_rep_mouse,
        {'80dB': '#e8524f', '70dB': '#f4a24e',
         '60dB': '#f2e84f', '50dB': '#7fbf7b'},
        xlim=wn_rep_xlim, lfp_ylim=wn_rep_lfp_ylim)
    save_analysis_parameters()
else:
    print("Whitenoise representative section skipped.")


# =========================================================
# CHORDS (passive) — REPRESENTATIVE cell (like Section 4.5)
# PICK the cell to inspect right here with ch_rep_* (editable on THIS step).
# =========================================================
#%% CHORDS — representative cell
# --- choose the representative Chords cell (editable on this step) ---
ch_rep_mouse = 'MTH084'
ch_rep_cell  = 1
ch_rep_ctype = 'D1'
ch_rep_xlim = (-0.2, 0.3)
ch_rep_vm_ylim = (-10, 45)
ch_rep_lfp_ylim = None
_CH_STIM_COLORS = dict(zip(CHORD_LABELS, [
    '#e8524f', '#f4a24e', '#f2e84f', '#7fbf7b',
    '#5b8ff0', '#7a5bd6', '#f07be0', '#f050c8']))
if ANALYSIS_TYPE == 'chords':
    _ch_rep_epoch_baseline, _ch_rep_epoch_record = _passive_epoch_window(
        ch_rep_xlim)
    if not is_lfp_recording and is_excluded(ch_rep_mouse, ch_rep_cell):
        print(f"Representative Chords cell {ch_rep_mouse}_"
              f"{ch_rep_cell} is excluded — skipping.")
    else:
        _rep_dir = os.path.join(analysis_folder, 'Chords_representative')
        os.makedirs(_rep_dir, exist_ok=True)
        _ch_all = final_master_dataset[
            final_master_dataset['Sweep_type'] == 'Chords']
        _ch_all = apply_exclusions(
            _ch_all, label='Chords representative source',
            recording_type=('lfp' if is_lfp_recording else 'whole'))
        if is_lfp_recording:
            _one = _ch_all[
                _ch_all['Mouse_ID'].astype(str) == str(ch_rep_mouse)]
            _rep_label = f"{ch_rep_mouse} (LFP animal)"
        else:
            _one = _ch_all[
                (_ch_all['Mouse_ID'].astype(str) == str(ch_rep_mouse)) &
                (_ch_all['Cell_counter'] == int(ch_rep_cell))]
            _rep_label = f"{ch_rep_mouse}_{ch_rep_cell} ({ch_rep_ctype})"
        if _one.empty and not _ch_all.empty:
            _fr = _ch_all.iloc[0]
            if is_lfp_recording:
                _one = _ch_all[
                    _ch_all['Mouse_ID'].astype(str) == str(_fr['Mouse_ID'])]
                _rep_label = f"{_fr['Mouse_ID']} (LFP animal)"
            else:
                _one = _ch_all[
                    (_ch_all['Mouse_ID'].astype(str) == str(_fr['Mouse_ID'])) &
                    (_ch_all['Cell_counter'] == _fr['Cell_counter'])]
                _rep_label = (f"{_fr['Mouse_ID']}_{int(_fr['Cell_counter'])} "
                              f"({_fr.get('Cell_type')})")
            print(f"Representative Chords cell {ch_rep_mouse}_"
                  f"{ch_rep_cell} not found — using first available "
                  f"Chords cell {_rep_label} instead. "
                  f"(Set ch_rep_mouse/_cell on THIS step to pick.)")
        if _one.empty:
            print("Representative Chords: no Chords cells available.")
        else:
            _rep_level_trials = {lbl: [] for lbl in CHORD_LABELS}
            for _, _r in _one.iterrows():
                _tt = continuous_trace_or_none(
                    _r.get('Trimmed_time'), min_samples=2)
                _signal = continuous_trace_or_none(
                    _r.get(primary_trace_column))
                _bon = _r.get('Bonsai_StateTransitions')
                if (_tt is None or not np.isfinite(_tt[:2]).all()
                        or _signal is None or _bon is None):
                    continue
                _bp = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bp.columns:
                    continue
                _eps = extract_chord_epochs(
                    ws_data=({'Vm': _signal, 'LFP': _signal}
                             if is_lfp_recording else {'Vm': _signal}),
                    timeframe=[_tt[0], _tt[1]],
                    result_dict=_bp, sampling_rate=ws_fs,
                    baseline=_ch_rep_epoch_baseline,
                    record=_ch_rep_epoch_record)
                for _lbl in CHORD_LABELS:
                    for _e in _eps.get(_lbl, {}).get(primary_signal_key, []):
                        _rep_level_trials[_lbl].append(np.asarray(_e, dtype=float))
            _rep_n = sum(len(v) for v in _rep_level_trials.values())
            print(f"Representative Chords {_rep_label}: {_rep_n} trial(s) across "
                  f"{len(CHORD_LABELS)} bands")
            _rep_tag = _rep_label.split(' ')[0].replace('_', 'Cell')
            plot_passive_level_panels(
                _rep_level_trials, CHORD_LABELS, fs=ws_fs,
                baseline_sec=_ch_rep_epoch_baseline,
                record_sec=_ch_rep_epoch_record,
                stim_dur_sec=passive_stim_dur_sec, xlim=ch_rep_xlim,
                ylim=(ch_rep_lfp_ylim if is_lfp_recording
                      else ch_rep_vm_ylim),
                unit='trial',
                ylabel=primary_delta_label, stim_colors=_CH_STIM_COLORS,
                ncols=4,
                title=f'Chords — representative {_rep_label}',
                save_dir=_rep_dir,
                save_name_base=f'Chords_representative_{_rep_tag}',
                preview=preview_figures, **SAVE_KW)
            print(f"✅ Representative Chords figure saved to: {_rep_dir}")
    _plot_passive_lfp_representative(
        'Chords', extract_chord_epochs, CHORD_LABELS, ch_rep_mouse,
        _CH_STIM_COLORS, xlim=ch_rep_xlim, lfp_ylim=ch_rep_lfp_ylim,
        ncols=4)
    save_analysis_parameters()
else:
    print("Chords representative section skipped.")


# =========================================================
# GO/NOGO — REPRESENTATIVE whole-cell or LFP sample
# Separate from the manual comparison and intentionally contains no statistics.
# =========================================================
#%% Go/No-Go representative outcomes
gonogo_rep_signal = 'Whole-cell'       # 'Whole-cell' or 'LFP'
gonogo_rep_lfp_region = ''             # used only for LFP
gonogo_rep_mouse = 'MTH084'
gonogo_rep_cell = 1                    # used only for Whole-cell
gonogo_rep_xlim = (-0.2, 1.0)
gonogo_rep_vm_ylim = (-5, 10)
gonogo_rep_lfp_ylim = None

if ANALYSIS_TYPE == 'gonogo':
    if gonogo_rep_signal == 'Whole-cell':
        _gonogo_rep_dataset = apply_exclusions(
            dataset_cells, label='GoNoGo representative Whole-cell',
            recording_type='whole')
        _gonogo_rep_dir = os.path.join(
            analysis_folder, 'GoNoGo_representative')
        _gonogo_rep_ylim = gonogo_rep_vm_ylim
    else:
        if gonogo_rep_lfp_region not in dataset_lfp_by_region:
            raise ValueError(
                f"Select an available LFP region: {sorted(dataset_lfp_by_region)}")
        _gonogo_rep_dataset = apply_exclusions(
            dataset_lfp_by_region[gonogo_rep_lfp_region],
            label=f'GoNoGo representative LFP {gonogo_rep_lfp_region}',
            recording_type='lfp')
        _gonogo_rep_dir = os.path.join(
            lfp_analysis_folders[gonogo_rep_lfp_region],
            'GoNoGo_representative')
        _gonogo_rep_ylim = gonogo_rep_lfp_ylim
    _gonogo_rep_result = run_representative(
        _gonogo_rep_dataset,
        signal=gonogo_rep_signal, lfp_region=gonogo_rep_lfp_region,
        mouse_id=gonogo_rep_mouse, cell_counter=gonogo_rep_cell,
        fs=ws_fs, baseline_sec=baseline_sec,
        xlim=gonogo_rep_xlim, ylim=_gonogo_rep_ylim,
        save_dir=_gonogo_rep_dir, preview=preview_figures, **SAVE_KW,
    )
    gonogo_representative_output_paths = _gonogo_rep_result['output_paths']
    print(f"✅ Go/No-Go representative trial counts: "
          f"{_gonogo_rep_result['trial_counts']}")
    save_analysis_parameters(extra={
        'GoNoGo representative sample': {
            'signal': gonogo_rep_signal,
            'lfp_region': gonogo_rep_lfp_region,
            'mouse': gonogo_rep_mouse,
            'cell': (gonogo_rep_cell if gonogo_rep_signal == 'Whole-cell'
                     else None),
            'trial_counts': _gonogo_rep_result['trial_counts'],
            'output_paths': gonogo_representative_output_paths,
        },
    })
else:
    gonogo_representative_output_paths = []
    print("Go/No-Go representative section skipped.")

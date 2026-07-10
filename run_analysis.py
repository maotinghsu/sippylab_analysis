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
    safe_array_list, save_figure_multi,
    detect_lick_events, get_first_lick_index,
    first_lick_probability_psth, firing_rate_psth,
    spontaneous_lick_onsets, firstlick_aligned_vm,
    trace_mean_sem, compute_cell_metrics,
    per_bin_mannwhitney, stars_from_p,
    filter_cells, count_trials, add_metrics_to_row,
    qualify_cells, eligibility_record, qualified_cell_count,
    write_task_eligibility_csv,
    dprime, mean_response_time,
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
    plot_analysis_pipeline,          # pipeline-documentation flowchart
    plot_passive_level_panels,       # Whitenoise/Chords ΔVm-by-level panels
    plot_passive_level_heatmaps,     # Whitenoise/Chords per-cell heatmaps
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

#%%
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

vm_xlim   = (-0.2, 1.0)
vm_ylim   = (-5,  10)
lick_ylim = (0,   0.2)
ap_ylim   = None
heatmap_vlim = (-15, 15)   # color scale for the per-cell Vm heatmaps (ΔVm, mV)

# --- Passive Whitenoise / Chords settings (used only when ANALYSIS_TYPE is
# 'whitenoise' or 'chords'). Windows are SHORTER than the GoNoGo task: a brief
# pre-stimulus baseline + a post-stimulus response window, stimulus at t=0.
passive_baseline_sec = 0.2     # pre-stimulus window (s) sliced before each sound
passive_record_sec   = 0.3     # post-stimulus window (s) sliced after each sound
passive_stim_dur_sec = 0.1     # shaded stimulus duration on the panels (s)
passive_xlim  = (-0.2, 0.3)    # x-window for the passive ΔVm panels/heatmaps (s)
passive_ylim  = (-10, 45)      # ΔVm y-range (mV) for the passive trace panels
passive_heatmap_vlim = (-15, 15)   # color scale for the passive per-cell heatmaps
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
                           cell_type=None, behavior_group=None, go_tone=None):
    """Build passive per-level Vm epochs from all sweeps of ``sweep_type``.

    Pass ``cell_type`` to restrict to one Cell_type (for the per-cell-type group
    figures); None includes every cell type.

    Pass ``behavior_group`` ('Expert' / 'Naive') to restrict to one behavioral
    group; None includes every group. The group is derived per cell from the
    ``Group`` metadata column via ``classify_expertise`` — the SAME rule GoNoGo
    Section 2 uses — so passive and GoNoGo figures split identically. Cells whose
    Group classifies as 'Other' are dropped when a specific group is requested
    (matching GoNoGo, which only ever loops over Naive/Expert).

    Pass ``go_tone`` ('5.6 kHz' / '11 kHz') to further restrict to mice trained on
    that Go tone (see ``_mouse_go_tone``). Used by Chords to sub-split the Expert
    group. Mice with no derivable Go tone are skipped and named in the log.

    Returns ``(level_trials, level_cell_means, cell_types, n_cells, audit)``:
      level_trials     — {label: [trial arrays pooled across cells]}
      level_cell_means — {label: [one MEAN trace per cell that had trials]}
                          -> this is the GROUP unit: mean±SEM ACROSS these is the
                          corrected (across-cell) SEM.
      cell_types       — sorted unique Cell_type strings seen
      n_cells          — number of cells contributing >=1 epoch to any level
      audit            — per-cell/per-level minimum-trial eligibility records
    """
    from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
    _pdata = final_master_dataset.loc[
        final_master_dataset['Sweep_type'] == sweep_type].reset_index(drop=True)
    _pdata = apply_exclusions(_pdata, label=f'Passive {sweep_type}')
    if cell_type is not None:
        _pdata = _pdata[_pdata['Cell_type'].astype(str).str.strip()
                        == str(cell_type).strip()].reset_index(drop=True)
    if behavior_group is not None:
        if 'Group' not in _pdata.columns:
            print(f"  [Passive {sweep_type}] no 'Group' column — cannot split by "
                  f"behavior group; returning 0 cells for {behavior_group}.")
            return ({lbl: [] for lbl in level_labels},
                    {lbl: [] for lbl in level_labels}, [], 0, [])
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
    cell_types = set()
    contributing = set()
    eligibility = []

    for _mouse in _pdata['Mouse_ID'].dropna().unique():
        _m_data = _pdata.loc[_pdata['Mouse_ID'] == _mouse].reset_index(drop=True)
        for _cc in _m_data['Cell_counter'].dropna().unique():
            _c_data = _m_data.loc[_m_data['Cell_counter'] == _cc].reset_index(drop=True)
            if _c_data.empty:
                continue
            _ctype = _c_data.iloc[0].get('Cell_type')
            # Accumulate this cell's epochs per level (across its sweeps).
            _cell_by_level = {lbl: [] for lbl in level_labels}
            for _sw in _c_data['Sweep_counter'].dropna().unique():
                _s_data = _c_data.loc[_c_data['Sweep_counter'] == _sw].reset_index(drop=True)
                if _s_data.empty:
                    continue
                _row = _s_data.iloc[0]
                _tt = _row.get('Trimmed_time')
                _vm = _row.get('Sweep_ws_Vm')
                _lfp = _row.get('Sweep_ws_LFP')
                if _tt is None or _vm is None:
                    continue
                # AP-clean the whole Vm trace ONCE (spikes removed + interpolated),
                # exactly like Section 2.2, so per-cell means + the SEM band are
                # spike-free (raw APs otherwise inflate both).
                _vm_clean = remove_aps_and_interpolate(
                    np.asarray(_vm, dtype=float), sampling_rate=ws_fs,
                    cell_type=str(_ctype or ''))[0]
                _ws_data = {'Vm': _vm_clean}
                if isinstance(_lfp, (list, np.ndarray)):
                    _ws_data['LFP'] = _lfp
                _bon = _row.get('Bonsai_StateTransitions')
                if _bon is None:
                    continue
                _bon_pd = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bon_pd.columns:
                    continue
                _eps = extract_fn(
                    ws_data=_ws_data, timeframe=[_tt[0], _tt[1]],
                    result_dict=_bon_pd, sampling_rate=ws_fs,
                    baseline=passive_baseline_sec, record=passive_record_sec)
                for _lbl in level_labels:
                    _vm_eps = _eps.get(_lbl, {}).get('vm', []) if _lbl in _eps else []
                    for _e in _vm_eps:
                        _cell_by_level[_lbl].append(np.asarray(_e, dtype=float))
            # Fold this cell's epochs into the pooled + per-cell-mean stores.
            # min_trials_per_cell: a cell contributes to a LEVEL's group mean only
            # if it has >= that many trials AT THAT LEVEL (same rule as GoNoGo).
            _has_any = False
            for _lbl in level_labels:
                _trials = _cell_by_level[_lbl]
                eligibility.append(eligibility_record(
                    sweep_type, 'PassiveVmByLevel', _lbl,
                    {'Mouse_ID': _mouse, 'Cell_counter': int(_cc),
                     'Cell_type': _ctype,
                     'Behavior_Category': classify_expertise(
                         _c_data.iloc[0].get('Group'))},
                    len(_trials), min_trials_per_cell,
                    cohort=(str(go_tone) if go_tone is not None
                            else str(behavior_group or ''))))
                if len(_trials) < min_trials_per_cell:
                    continue
                _has_any = True
                level_trials[_lbl].extend(_trials)
                level_cell_means[_lbl].append(np.nanmean(np.vstack(_trials), axis=0))
            if _has_any:
                contributing.add((str(_mouse), int(_cc)))
                if _ctype:
                    cell_types.add(str(_ctype).strip())

    return (level_trials, level_cell_means,
            sorted(cell_types), len(contributing), eligibility)


def _passive_movement_analysis(sweep_type, level_labels, level_id_map, savedir,
                               onset_z=None, mov_ylim=None, vm_ylim=None,
                               mov_xlim=(-0.2, 0.5), vm_xlim=(-0.2, 0.5),
                               split_expert_by_go_tone=False):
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
                 mean±SEM across CELLS, one trace per stimulus level.
      Family B — ΔVm around spontaneous movement onsets (z = MOVEMENT_ONSET_Z,
                 tone-excluded), D1 vs D2 across cells + per-cell heatmap.

    BOTH families are split by CELL TYPE x BEHAVIOR GROUP (Expert / Naive), the
    same two-way split GoNoGo uses. The group comes from each cell's ``Group``
    metadata via ``classify_expertise``; cells classifying as 'Other' are dropped.
    Figures land under ``savedir/<cell_type>/<group>/``.

    ``split_expert_by_go_tone`` (Chords): further split the EXPERT group by the
    mouse's Go tone -> subgroups 'Naive', 'Expert_5p6kHz', 'Expert_11kHz'. Naive
    stays a single group (the Go tone only matters once the mouse has learned it).
    Expert cells with no derivable Go tone are skipped and named in the log.

    ``level_id_map``: {Sound ID -> level label} for this sweep type
    (config.DB_MAP or config.CHORD_MAP). ``savedir``: output folder.
    """
    import glob as _g
    from sippylab_analysis import (DLCQCRunner, signal_epochs_by_outcome,
                                   vm_around_onsets, spontaneous_movement_events,
                                   directional_pupil_onsets, analyze_dlc_sweep,
                                   pick_cam0_video, filter_onsets_clean_baseline,
                                   estimate_cam_ws_offset)
    from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
    _video_cols = [c for c in final_master_dataset.columns if 'video' in c.lower()]

    _onset_z = float(onset_z) if onset_z is not None else float(MOVEMENT_ONSET_Z)
    _pdata = final_master_dataset.loc[
        final_master_dataset['Sweep_type'] == sweep_type].reset_index(drop=True)
    _pdata = apply_exclusions(_pdata, label=f'Passive movement {sweep_type}')
    if _pdata.empty:
        print(f"  [{sweep_type} movement] no {sweep_type} sweeps in dataset — skip")
        return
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

    _n_found = _n_ok = 0
    _eligibility = []

    # Ask-once QC gate (same as Section 3.1): asks "Preview cell N?" once per cell;
    # YES shows the 3-panel pupil/face/whisker QC (with stimulus overlays), NO
    # silences further asks for the session. Analysis runs regardless. None if
    # pyqtgraph is unavailable (headless).
    _qc = DLCQCRunner() if DLCQCRunner is not None else None

    # Per-signal, per-level tone-aligned movement pooled to one MEAN trace/cell.
    _sig_cols = {'Pupil': 'Z-score_DiameterChange_signed',
                 'Whisker': 'Z-score_Distance', 'Face': 'Z-score_Distance'}
    _sig_df = {'Pupil': 'pupil_df', 'Whisker': 'whisker_df', 'Face': 'face_df'}
    # Entries carry (mouse, cell, cell_type, behavior_group, mean_trace) so both
    # eligibility counts and cell type x group splits remain exact.
    famA = {sig: {lbl: [] for lbl in level_labels} for sig in _sig_cols}
    # Family B uses the same identity-bearing tuple layout as Family A.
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
            _sw = _pdata[(_pdata['Mouse_ID'] == _m)
                         & (_pdata['Cell_counter'] == _c)].iloc[0]
            _h5, _why = _find_h5(str(_m), int(_c))
            if not _h5:
                print(f"  [{sweep_type} movement] {_m} cell {int(_c)}: "
                      f"no tracking ({_why})")
                _missing_bg = classify_expertise(_sw.get('Group'))
                if split_expert_by_go_tone and _missing_bg == 'Expert':
                    _missing_tone = _mouse_go_tone(_m)
                    if _missing_tone is not None:
                        _missing_bg = f"Expert_{_tone_tag(_missing_tone)}"
                _missing_meta = {
                    'Mouse_ID': _m, 'Cell_counter': int(_c),
                    'Cell_type': str(_sw.get('Cell_type', '')).strip(),
                    'Behavior_Category': _missing_bg,
                }
                for _sig in _sig_cols:
                    for _lbl in level_labels:
                        _eligibility.append(eligibility_record(
                            sweep_type, 'PassiveMovementByLevel', _lbl,
                            _missing_meta, 0, min_trials_per_cell,
                            signal=_sig, cohort=_missing_bg))
                for _sig in _FAMB_SIGS:
                    _eligibility.append(eligibility_record(
                        sweep_type, 'PassiveVmAtMovementOnset', _sig,
                        _missing_meta, 0, min_trials_per_cell,
                        signal=_sig, cohort=_missing_bg))
                continue
            _n_found += 1
            print(f"  [{sweep_type} movement] {_m} cell {int(_c)}: "
                  f"{os.path.basename(_h5)}")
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
                _cam_ws_offset = estimate_cam_ws_offset(
                    _bon, cam_fs=CAM0_FS, ws_fs=ws_fs)
            except ValueError as _e:
                print(f"      skip: cannot align camera to WaveSurfer ({_e})")
                continue
            print(f"      [align] cam<->ws offset = {_cam_ws_offset:.0f} ws "
                  f"(~{_cam_ws_offset/ws_fs:.2f}s)")
            _ctype = str(_sw.get('Cell_type', '')).strip()
            # Behavior group (Expert / Naive) from the cell's Group metadata, the
            # same rule GoNoGo uses. 'Other' can't be plotted in either group, so
            # skip before the expensive DLC read.
            _bgroup = classify_expertise(_sw.get('Group'))
            if _bgroup not in ('Expert', 'Naive'):
                print(f"      skip: behavior group {_bgroup!r} "
                      f"(Group={_sw.get('Group')!r}) is neither Expert nor Naive")
                continue
            # Chords: sub-split EXPERT by the mouse's Go tone. Naive stays whole.
            if split_expert_by_go_tone and _bgroup == 'Expert':
                _gt = _mouse_go_tone(_m)
                if _gt is None:
                    print(f"      skip: Expert cell with no derivable Go tone "
                          f"(no usable GoNoGo sweep for {_m})")
                    continue
                _bgroup = f"Expert_{_tone_tag(_gt)}"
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
                _ratio = ws_fs / CAM0_FS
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
                _beh_df = _bon[_qc_cols].dropna(subset=['Wavesurfer'])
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
                _df_dlc = pd.read_hdf(_h5)
                if _qc is not None:
                    # Analyze, then ask-once QC (Preview cell N?); NO silences asks.
                    # Same call shape as Section 3.1 -> video + tracking + overlays
                    # + the DETECTED MOVEMENT ONSETS marked on each panel.
                    _res = _qc.analyze(_df_dlc, _sound_ws,
                                       behavior_df=_beh_df,
                                       cell_id=f"{_m} cell {int(_c)} ({sweep_type})",
                                       video_path=_cam0_video,
                                       tone_cam_frames=_sound_cam,
                                       offset=_cam_ws_offset)
                else:
                    _res = analyze_dlc_sweep(
                        _df_dlc, _sound_ws, tone_cam_frames=_sound_cam,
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
                          (_w - _cam_ws_offset) / (ws_fs / CAM0_FS))
                    _f0 = int(_f - _mov_baseline * CAM0_FS)
                    _f1 = int(_f + _mov_record * CAM0_FS) + 1
                    if _f0 < 0 or _f1 > len(_trace):
                        continue
                    _seg = _trace[_f0:_f1]
                    _base = np.nanmean(_seg[:int(_mov_baseline * CAM0_FS)])
                    _by_level[_lbl].append(_seg - _base)
                for _lbl in level_labels:
                    # min_trials: a cell contributes to a level only with enough
                    # stimulus repeats at that level (same rule as GoNoGo).
                    _eligibility.append(eligibility_record(
                        sweep_type, 'PassiveMovementByLevel', _lbl,
                        {'Mouse_ID': _m, 'Cell_counter': int(_c),
                         'Cell_type': _ctype, 'Behavior_Category': _bgroup},
                        len(_by_level[_lbl]), min_trials_per_cell,
                        signal=_sig, cohort=_bgroup))
                    if len(_by_level[_lbl]) >= min_trials_per_cell:
                        famA[_sig][_lbl].append(
                            (str(_m), int(_c), _ctype, _bgroup,
                             np.nanmean(np.vstack(_by_level[_lbl]), axis=0)))

            # ---- Family B: ΔVm around spontaneous movement onsets ----
            _vm_raw = _sw.get('Sweep_ws_Vm')
            if _vm_raw is None:
                continue
            _vm_clean = remove_aps_and_interpolate(
                np.asarray(_vm_raw, dtype=float), sampling_rate=ws_fs,
                cell_type=_ctype)[0]
            _vm_base = float(np.nanmean(_vm_clean))
            try:
                _pdir = directional_pupil_onsets(
                    _res['pupil_df'], _sound_ws, threshold=_onset_z,
                    cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
                _, _, _wh = spontaneous_movement_events(
                    _df_dlc, 'Whisker_1', _sound_ws, threshold=_onset_z,
                    cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
                _, _, _fa = spontaneous_movement_events(
                    _df_dlc, 'face_2', _sound_ws, threshold=_onset_z,
                    cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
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
                _onsets[_sk] = filter_onsets_clean_baseline(
                    _onsets[_sk], baseline_window=MOVEMENT_BASELINE_WIN,
                    ws_fs=ws_fs)
            for _s, _on in _onsets.items():
                # ΔVm baselined PER EPOCH to the -1.0..-0.5 s pre-onset window
                # (MOVEMENT_BASELINE_WIN), same as GoNoGo Section 3.1 + the lick
                # analysis. _famB_baseline (>=1.0 s) makes the clip reach back far
                # enough for that window.
                _eps = vm_around_onsets(_vm_clean, _on,
                                        baseline_sec=_famB_baseline,
                                        record_sec=_mov_record, ws_fs=ws_fs,
                                        delta=True,
                                        baseline_window=MOVEMENT_BASELINE_WIN)
                # min_trials: need enough onset events for this signal to count.
                _eligibility.append(eligibility_record(
                    sweep_type, 'PassiveVmAtMovementOnset', _s,
                    {'Mouse_ID': _m, 'Cell_counter': int(_c),
                     'Cell_type': _ctype, 'Behavior_Category': _bgroup},
                    len(_eps), min_trials_per_cell,
                    signal=_s, cohort=_bgroup))
                if len(_eps) >= min_trials_per_cell:
                    famB[_s].append(
                        (str(_m), int(_c), _ctype, _bgroup, np.nanmean(np.vstack(
                            [np.asarray(e, float) for e in _eps]), axis=0)))
            _n_ok += 1

    # Summary so "nothing appeared" is never a mystery.
    _famA_cells = sum(len(famA[s][l]) for s in _sig_cols for l in level_labels)
    _famB_cells = sum(len(v) for v in famB.values())
    print(f"  [{sweep_type} movement] tracking found for {_n_found} cell(s), "
          f"analyzed {_n_ok}; Family A traces={_famA_cells}, "
          f"Family B traces={_famB_cells}")
    if _n_found == 0:
        print(f"  [{sweep_type} movement] NO tracking files matched "
              f"'<mouse>_cell<N>_{sweep_type}_*.h5' under {DLC_GOODTRACK_ROOT}. "
              f"Check DLC_GOODTRACK_ROOT (settings step) and the sweep-type token "
              f"in the filenames.")

    # Cell types seen across BOTH families, in a stable order (D1/D2/CIN first).
    _seen_ct = set()
    for _sig in _sig_cols:
        for _lbl in level_labels:
            _seen_ct.update(ct for _m, _c, ct, _g, _t in famA[_sig][_lbl])
    for _s in _FAMB_SIGS:
        _seen_ct.update(ct for _m, _c, ct, _g, _t in famB[_s])
    _order = ['D1', 'D2', 'CIN']
    _ctypes = [c for c in _order if c in _seen_ct] + \
              sorted(c for c in _seen_ct if c and c not in _order)
    # Behavior subgroups, Naive first (GoNoGo Section 2 order). With
    # split_expert_by_go_tone the Expert entries are 'Expert_5p6kHz' /
    # 'Expert_11kHz', so derive them from what was actually seen.
    if split_expert_by_go_tone:
        _bgroups = ['Naive'] + [f"Expert_{_tone_tag(t)}" for t in GO_TONE_LABELS]
    else:
        _bgroups = ['Naive', 'Expert']

    # ---- Family A figures: SEPARATED BY CELL TYPE x BEHAVIOR GROUP ----
    # For each (cell type, group) -> one figure per signal (Pupil/Whisker/Face),
    # mean±SEM ACROSS that subgroup's cells, by stimulus level. Output under
    # savedir/<ctype>/<group>/.
    for _ct in _ctypes:
        for _bg in _bgroups:
            _ct_dir = os.path.join(savedir, str(_ct), _bg)
            for _sig in _sig_cols:
                _level_means = {
                    lbl: [t for _m, _c, ct, g, t in famA[_sig][lbl]
                          if ct == _ct and g == _bg]
                    for lbl in level_labels}
                if not any(_level_means[l] for l in level_labels):
                    continue
                _ids = {(m, c) for lbl in level_labels
                        for m, c, ct, g, _t in famA[_sig][lbl]
                        if ct == _ct and g == _bg}
                _n = len(_ids)
                os.makedirs(_ct_dir, exist_ok=True)
                plot_passive_level_panels(
                    _level_means, level_labels, fs=CAM0_FS,
                    baseline_sec=_mov_baseline, record_sec=_mov_record,
                    stim_dur_sec=passive_stim_dur_sec, xlim=mov_xlim,
                    ylim=mov_ylim,
                    ylabel=f'{_sig} (z)', unit='cell',
                    title=f'{sweep_type} ({_ct}, {_group_display(_bg)}) — {_sig} '
                          f'movement by level (mean±SEM across cells)',
                    save_dir=_ct_dir,
                    save_name_base=(f'{sweep_type}_{_ct}_{_bg}_{_sig}_'
                                    f'movement_by_level_QualifiedCells{_n}'),
                    preview=preview_figures, **SAVE_KW)

    # ---- Family B figures: SEPARATED BY CELL TYPE x BEHAVIOR GROUP ----
    # For each (cell type, group) -> one figure per movement signal, ΔVm @ onset
    # mean±SEM ACROSS that subgroup's cells. Output under savedir/<ctype>/<group>/.
    for _ct in _ctypes:
        for _bg in _bgroups:
            _ct_dir = os.path.join(savedir, str(_ct), _bg)
            for _s in _FAMB_SIGS:
                _traces = [t for _m, _c, ct, g, t in famB[_s]
                           if ct == _ct and g == _bg]
                if not _traces:
                    continue
                os.makedirs(_ct_dir, exist_ok=True)
                plot_passive_level_panels(
                    {_ct: _traces}, [_ct], fs=ws_fs,
                    baseline_sec=_famB_baseline, record_sec=_mov_record,
                    stim_dur_sec=0.0, xlim=vm_xlim,
                    ylim=vm_ylim,
                    ylabel='ΔVm (mV)', unit='cell',
                    title=f'{sweep_type} ({_ct}, {_group_display(_bg)}) — ΔVm @ '
                          f'{_s} onset (mean±SEM across cells)',
                    save_dir=_ct_dir,
                    save_name_base=(f'{sweep_type}_{_ct}_{_bg}_'
                                    f'Vm_at_{_s}_onset_QualifiedCells{len(_traces)}'),
                    preview=preview_figures, **SAVE_KW)
    # Cells skipped before epoch extraction (missing tracking/alignment/etc.)
    # still receive explicit zero-count rows in the task audit.
    _elig_keys = {
        (str(r['analysis']), str(r['signal']), str(r['condition']),
         str(r['Mouse_ID']), int(r['Cell_counter']))
        for r in _eligibility if pd.notna(r.get('Cell_counter'))}
    for _, _candidate in _pdata.drop_duplicates(
            ['Mouse_ID', 'Cell_counter']).iterrows():
        _candidate_bg = classify_expertise(_candidate.get('Group'))
        if split_expert_by_go_tone and _candidate_bg == 'Expert':
            _candidate_tone = _mouse_go_tone(_candidate['Mouse_ID'])
            if _candidate_tone is not None:
                _candidate_bg = f"Expert_{_tone_tag(_candidate_tone)}"
        _candidate_meta = {
            'Mouse_ID': _candidate['Mouse_ID'],
            'Cell_counter': int(_candidate['Cell_counter']),
            'Cell_type': str(_candidate.get('Cell_type', '')).strip(),
            'Behavior_Category': _candidate_bg,
        }
        for _sig in _sig_cols:
            for _lbl in level_labels:
                _key = ('PassiveMovementByLevel', _sig, _lbl,
                        str(_candidate['Mouse_ID']),
                        int(_candidate['Cell_counter']))
                if _key not in _elig_keys:
                    _eligibility.append(eligibility_record(
                        sweep_type, 'PassiveMovementByLevel', _lbl,
                        _candidate_meta, 0, min_trials_per_cell,
                        signal=_sig, cohort=_candidate_bg))
        for _sig in _FAMB_SIGS:
            _key = ('PassiveVmAtMovementOnset', _sig, _sig,
                    str(_candidate['Mouse_ID']),
                    int(_candidate['Cell_counter']))
            if _key not in _elig_keys:
                _eligibility.append(eligibility_record(
                    sweep_type, 'PassiveVmAtMovementOnset', _sig,
                    _candidate_meta, 0, min_trials_per_cell,
                    signal=_sig, cohort=_candidate_bg))
    write_task_eligibility_csv(
        _eligibility, analysis_folder, sweep_type,
        analyses=['PassiveMovementByLevel', 'PassiveVmAtMovementOnset'])
    print(f"✅ {sweep_type} movement analysis (cell type x behavior group) "
          f"saved to: {savedir}")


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
# reads like a description of the pipeline. plot_analysis_pipeline() renders this
# as a top-to-bottom flowchart (one box per section) for showing others exactly
# what each step did. Constants defined later (Sections 2.x/3.x) are captured
# when save_analysis_parameters() runs after those sections (called at the end of
# Section 3.2); if a name isn't set yet it is written as "(not set yet)".
_PARAM_SECTIONS = [
    ('Global / sampling', [
        'ws_fs', 'baseline', 'recording', 'baseline_sec', 'recording_sec',
        'min_trials_per_cell', 'lick_threshold', 'min_ili_sec',
    ]),
    ('Section 1 — pooled cell dataset (GoNoGo)', [
        'baseline', 'recording', 'EXCLUDE_MICE', 'EXCLUDE_CELLS',
    ]),
    ('Section 2 — Vm / AP by cell type', [
        'vm_xlim', 'vm_ylim', 'lick_ylim', 'ap_ylim', 'heatmap_vlim',
        'min_trials_per_cell',
    ]),
    ('Section 2.1 — Vm @ first lick (Hit / FalseAlarm)', [
        'FIRSTLICK_WINDOW', 'FIRSTLICK_EXCLUDE_PRE_SEC',
        'FIRSTLICK_LICK_DEBOUNCE_SEC', 'firstlick_xlim',
    ]),
    ('Section 2.2 — Vm @ spontaneous lick', [
        'SPONTLICK_TONE_PRE_SEC', 'SPONTLICK_TONE_POST_SEC',
        'SPONTLICK_BASELINE_WIN', 'spont_lick_xlim',
    ]),
    ('Section 3.1 — DLC movement datasets', [
        'MOVEMENT_ONSET_Z', 'SECTION3_EXCLUDE_MICE',
        'config.SOUND_PRE_EXCLUSION_SEC', 'config.SOUND_POST_EXCLUSION_SEC',
        'config.MOVEMENT_THRESHOLD_Z',
    ]),
    ('Section 3.2 — movement viz / stats', [
        'pupil_xlim', 'vm_onset_xlim', 'movement_z_ylim', 'vm_onset_ylim',
        'movement_z_heatmap_vlim', 'vm_onset_heatmap_vlim',
        'SECTION32_EXCLUDE_MICE',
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
    rendered as a flowchart by
    :func:`sippylab_analysis.plot_analysis_pipeline`. ``config.*`` names are read
    from the package config module. Names not yet defined are written as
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


def apply_exclusions(df, mouse_col='Mouse_ID', cell_col='Cell_counter',
                     label=None, verbose=True):
    """Return a copy of *df* with manually-excluded mice / cells removed.

    Matches the dropped rows against EXCLUDE_MICE (whole-mouse) and
    EXCLUDE_CELLS (per-(mouse, cell)). Comparison is string-based on Mouse_ID
    and integer-based on Cell_counter so it is robust to dtype differences.

    Safe to call on any DataFrame: if the key columns are missing, the frame is
    returned unchanged. Pass label=... to tag the printed summary with the
    block name; verbose=False silences the print.
    """
    if df is None or len(df) == 0:
        return df
    if mouse_col not in df.columns:
        return df

    mouse_str = df[mouse_col].astype(str)
    drop_mask = mouse_str.isin({str(m) for m in EXCLUDE_MICE})

    if cell_col in df.columns and EXCLUDE_CELLS:
        # Build a per-row (mouse, cell) key; tolerate non-integer Cell_counter.
        def _cell_key(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return v
        cell_keys = df[cell_col].map(_cell_key)
        excl_pairs = {(str(m), _cell_key(c)) for m, c in EXCLUDE_CELLS}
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
#%%
_gonogo_mode = (ANALYSIS_TYPE == 'gonogo')
_passive_sweep_type = {'whitenoise': 'Whitenoise',
                       'chords': 'Chords'}.get(ANALYSIS_TYPE)

go_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'GoNoGo'
].reset_index(drop=True)
if not _gonogo_mode:
    go_data = go_data.iloc[0:0]          # passive: skip GoNoGo pooling entirely
go_data = apply_exclusions(go_data, label='Section 1: GoNoGo pooled')

cell_rows = []

for mouse in go_data['Mouse_ID'].dropna().unique():
    m_data = go_data.loc[go_data['Mouse_ID'] == mouse].reset_index(drop=True)
    for c_counter in m_data['Cell_counter'].dropna().unique():
        c_data = m_data.loc[m_data['Cell_counter'] == c_counter].reset_index(drop=True)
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
        cell_meta = c_data.iloc[0]

        for sweep in c_data['Sweep_counter'].dropna().unique():
            s_data = c_data.loc[c_data['Sweep_counter'] == sweep].reset_index(drop=True)
            if s_data.empty:
                continue
            row = s_data.iloc[0]
            trimmedtime = row.get('Trimmed_time')
            vm   = row.get('Sweep_ws_Vm')
            lfp  = row.get('Sweep_ws_LFP')
            lick = row.get('Sweep_ws_licks')
            if trimmedtime is None or vm is None or lick is None:
                continue
            ws_data = {'Vm': vm, 'Licks': lick}
            if isinstance(lfp, (list, np.ndarray)):
                ws_data['LFP'] = lfp

            bonsai = row['Bonsai_StateTransitions'][0]
            bon_pd = normalize_bonsai_dataframe(bonsai)
            epochs = extract_trial_epochs(
                ws_data=ws_data,
                timeframe=[trimmedtime[0], trimmedtime[1]],
                result_dict=bon_pd, sampling_rate=ws_fs,
                baseline=baseline, record=recording)
            normalized_data = Datanormalizer(
                data_dict=epochs, timerange=[-baseline, recording],
                ws_fs=ws_fs, cell_type=row['Cell_type'])

            for outcome in pooled.keys():
                pooled[outcome]['vm'].extend(
                    safe_array_list(normalized_data[outcome]['vm']))
                pooled[outcome]['lick'].extend(
                    safe_array_list(epochs[outcome]['lick']))
                if 'lfp' in normalized_data[outcome]:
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
            _outcome_tone = {
                'Hit': _go_id, 'Miss': _go_id,
                'Timeout': _nogo_id, 'CorrectRejection': _nogo_id,
                'CatchHit': 31, 'CatchMiss': 31,
            }
            for outcome in pooled.keys():
                n_tr = len(epochs[outcome]['vm'])
                if n_tr == 0:
                    continue
                sid = _outcome_tone.get(outcome)
                freq = TONE_MAP.get(sid, 'Unknown') if sid is not None else 'Unknown'
                freq_counts[outcome][freq] = freq_counts[outcome].get(freq, 0) + n_tr

        cell_type = cell_meta['Cell_type']
        row_dict = {
            'Mouse_ID':          cell_meta['Mouse_ID'],
            'Mouse_sex':         cell_meta['Mouse_sex'],
            'Group':             cell_meta['Group'],
            'Behavior_Category': classify_expertise(cell_meta['Group']),
            'Brain_Region':      cell_meta['Brain_Region'],
            'Cell_counter':      int(c_counter),
            'Cell_type':         cell_type,
            'Treatment':         cell_meta['Treatment'],
            'Administration':    cell_meta['Administration'],
            'Dose':              cell_meta['Dose'],
        }

        for outcome, suffix in OUTCOME_SUFFIX.items():
            row_dict[f'Vm_{outcome}_all']   = pooled[outcome]['vm']
            row_dict[f'Lick_{outcome}_all'] = pooled[outcome]['lick']
            row_dict[f'{outcome}_trial']    = len(pooled[outcome]['vm'])

        # Per-outcome tone-frequency trial counts (Section 2 CSV source).
        row_dict['freq_counts'] = freq_counts

        for outcome, suffix in OUTCOME_SUFFIX.items():
            metrics = compute_cell_metrics(
                pooled[outcome]['vm'], cell_type, fs=ws_fs)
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
dataset_cells = apply_exclusions(dataset_cells, label='Section 1: dataset_cells')
print(f"Built pooled cell-level dataset: {len(dataset_cells)} cells")

if _gonogo_mode:
    _gonogo_base_eligibility = []
    for _, _er in dataset_cells.iterrows():
        for _oc in OUTCOME_SUFFIX:
            _gonogo_base_eligibility.append(eligibility_record(
                'GoNoGo', 'VmByOutcome', _oc, _er,
                _er.get(f'{_oc}_trial', 0), min_trials_per_cell))
        _behavior_counts = {
            'HitRate': _er.get('n_Go_total', 0),
            'FalseAlarmRate': _er.get('n_NoGo_total', 0),
            'DPrime': min(_er.get('n_Go_total', 0),
                          _er.get('n_NoGo_total', 0)),
            'ResponseTime': _er.get('Hit_trial', 0),
        }
        for _condition, _count in _behavior_counts.items():
            _gonogo_base_eligibility.append(eligibility_record(
                'GoNoGo', 'BehavioralMetrics', _condition, _er,
                _count, min_trials_per_cell))
        if _er.get('Behavior_Category') == 'Expert':
            for _a, _b in [
                ('Hit', 'CorrectRejection'), ('Miss', 'Timeout'),
                ('Hit', 'Miss'), ('Hit', 'Timeout'),
                ('Miss', 'CorrectRejection'),
                ('Timeout', 'CorrectRejection'),
            ]:
                _gonogo_base_eligibility.append(eligibility_record(
                    'GoNoGo', 'VmPairedOutcome', f'{_a}_vs_{_b}', _er,
                    min(_er.get(f'{_a}_trial', 0),
                        _er.get(f'{_b}_trial', 0)),
                    min_trials_per_cell, cohort='Expert'))
    write_task_eligibility_csv(
        _gonogo_base_eligibility, analysis_folder, 'GoNoGo',
        analyses=['VmByOutcome', 'VmPairedOutcome', 'BehavioralMetrics'])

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
    _passive_all = apply_exclusions(_passive_all, label='Section 1: passive types')
    available_cell_types = sorted(
        _passive_all['Cell_type'].dropna().astype(str).str.strip().unique().tolist())
    print(f"PASSIVE mode ({ANALYSIS_TYPE}): cell types from "
          f"{_passive_sweep_type} sweeps")
print("Available cell types:", available_cell_types)

user_celltype = input(
    "Enter cell type(s) to analyze (e.g. D1 or D1,D2,CIN or ALL): ").strip()
cell_types_final = (available_cell_types if user_celltype.upper() == 'ALL'
                    else [x.strip() for x in user_celltype.split(',')
                          if x.strip() in available_cell_types])
print(f"Analyzing cell types: {cell_types_final}")



# =========================================================
# SECTION 2 — Vm / AP ANALYSIS BY CELL TYPE
# =========================================================
#%%
for ctype in cell_types_final:
    print(f"\n{'='*30}\nAnalyzing Cell Type: {ctype}\n{'='*30}")
    celltype_savedir = os.path.join(analysis_folder, ctype)
    os.makedirs(celltype_savedir, exist_ok=True)
    df_ct = dataset_cells.loc[dataset_cells['Cell_type'] == ctype].copy()
    # ---- Four-panel per-cell Vm heatmap, separated by expertise ----
    for behav_cat in ['Naive', 'Expert']:
        df_grp = df_ct.loc[df_ct['Behavior_Category'] == behav_cat].copy()
        if df_grp.empty:
            print(f"{ctype} | no {behav_cat} cells — skipping heatmap")
            continue
        _heat_qualified = df_grp[[
            f'{_oc}_trial' for _oc in
            ('Hit', 'Miss', 'Timeout', 'CorrectRejection')
        ]].fillna(0).ge(min_trials_per_cell).any(axis=1)
        _heat_n = int(_heat_qualified.sum())
        if _heat_n == 0:
            print(f"{ctype} | no {behav_cat} cells reach minimum trials — "
                  "skipping heatmap")
            continue
        plot_celltype_heatmaps(
            df_grp, ctype,
            group_label=behav_cat,
            ws_fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec,
            vm_xlim=vm_xlim, cmap='bwr',
            vmin=heatmap_vlim[0], vmax=heatmap_vlim[1],
            min_trials=min_trials_per_cell,
            save_dir=celltype_savedir,
            save_name_base=(f'{ctype}_{behav_cat}_Vm_heatmaps_Hit_Miss_FA_CR_'
                            f'QualifiedCells{_heat_n}'),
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
            _pair_n = int((
                (_df_expert[f'{_ka}_trial'] >= min_trials_per_cell) &
                (_df_expert[f'{_kb}_trial'] >= min_trials_per_cell)
            ).sum())
            plot_paired_outcome_heatmaps(
                _df_expert, ctype, _pair,
                group_label='Expert',
                ws_fs=ws_fs, baseline_sec=baseline_sec,
                recording_sec=recording_sec,
                vm_xlim=vm_xlim, cmap='bwr',
                vmin=heatmap_vlim[0], vmax=heatmap_vlim[1],
                min_trials=min_trials_per_cell,
                save_dir=celltype_savedir,
                save_name_base=(f'{ctype}_Expert_{_tag}_pairedHeatmap_'
                                f'QualifiedCells{_pair_n}'),
                preview=preview_figures, **SAVE_KW,
            )

            # Shared-cell set: >= min_trials in BOTH outcomes (Expert).
            _df_shared = _df_expert[
                (_df_expert[f'{_ka}_trial'] >= min_trials_per_cell) &
                (_df_expert[f'{_kb}_trial'] >= min_trials_per_cell)
            ].copy()
            _n_sh = len(_df_shared)
            print(f"{ctype} | Expert {_ka}/{_kb} shared-cell panel: {_n_sh} cells")
            if _n_sh > 0:
                _ta = count_trials(_df_shared, f'Vm_{_ka}_all')
                _tb = count_trials(_df_shared, f'Vm_{_kb}_all')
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
                    vm_xlim=vm_xlim, vm_ylim=vm_ylim,
                    lick_ylim=lick_ylim, ap_ylim=ap_ylim,
                    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                    save_dir=celltype_savedir,
                    save_name_base=(
                        f'{ctype}_Expert_{_tag}_withFirstLickPSTH_'
                        f'QualifiedCells{_n_sh}_{_ka}Trials{_ta}_{_kb}Trials{_tb}'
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
            t_a = count_trials(df_a, f'Vm_{outcome}_all')
            t_b = count_trials(df_b, f'Vm_{outcome}_all')
            print(f"{ctype} | {ga} {outcome}: {n_a} cells  |  "
                  f"{gb} {outcome}: {n_b} cells")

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
                    vm_xlim=vm_xlim, vm_ylim=vm_ylim,
                    lick_ylim=lick_ylim, ap_ylim=ap_ylim,
                    lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
                    save_dir=celltype_savedir,
                    save_name_base=(
                        f'{ctype}_{ga}_vs_{gb}_{outcome}{lick_tag}_'
                        f'Qualified{ga[:3]}Cells{n_a}_{gb[:3]}Cells{n_b}_'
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
                    col = f'{col_suffix}_{suffix}'
                    unpaired_plot(
                        df_a, df_b, col, ga, gb,
                        f'{ctype} {plot_title} ({outcome})', ylabel=ylabel,
                        color_a=ca, color_b=cb,
                        save_dir=celltype_savedir,
                        save_name_base=(
                            f'{ctype}_{ga}_vs_{gb}_{outcome}_{file_tag}_'
                            f'Qualified{ga[:3]}Cells{n_a}_{gb[:3]}Cells{n_b}'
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
            print(f"{ctype} | Expert {oc_a}/{oc_b} paired-metric plots: {n_pair} cells")

            # NOTE: the ΔVm mean±SEM + p-value strip + first-lick PSTH + AP panel
            # for FalseAlarm vs CR is now produced (together with a per-cell
            # heatmap) by the unified paired-outcome block above (the 'FA_vs_CR'
            # entry). This comparison keeps ONLY its unique per-metric paired
            # scatter plots to avoid drawing the same panel twice.
            if n_pair >= 1:
                for col_suffix, file_tag, plot_title, ylabel in METRICS:
                    paired_plot(
                        df_pair, f'{col_suffix}_{sx_a}', f'{col_suffix}_{sx_b}',
                        la, lb, f'{ctype} {plot_title}', ylabel=ylabel,
                        color_a=ca, color_b=cb,
                        save_dir=celltype_savedir,
                        save_name_base=(
                            f'{ctype}_Expert_FalseAlarm_vs_{sx_b}_'
                            f'{file_tag}_QualifiedCells{n_pair}'
                        ),
                        preview=preview_figures, **SAVE_KW,
                    )

            if n_pair < 2:
                print(f"{ctype}: only {n_pair} paired cells — "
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
else:
    _freq_df = pd.DataFrame(columns=['Cell_type', 'Behavior_Category',
                                     'outcome', 'frequency',
                                     'n_trials', 'n_cells'])
_freq_csv = os.path.join(analysis_folder, 'Section2_sound_frequency_counts.csv')
_freq_df.to_csv(_freq_csv, index=False)
print(f"✅ Saved Section 2 sound-frequency counts: {_freq_csv} "
      f"({len(_freq_df)} rows)")


# =========================================================
# WRAP-UP: save CSV  (intrinsic section reads this)
# =========================================================
print("\n✅ Behavioral / Vm analysis complete.")
print(f"✅ dataset_cells shape: {dataset_cells.shape}")
summary_csv = os.path.join(analysis_folder, "pooled_cell_level_summary.csv")
dataset_cells.to_csv(summary_csv, index=False)
print(f"✅ Saved summary CSV: {summary_csv}")

# Build whitelist directly from dataset_cells already in memory
# — shared by both the behavioral characterization and intrinsic sections
included_keys = set(
    zip(dataset_cells['Mouse_ID'].astype(str),
        dataset_cells['Cell_counter'].astype(int))
)
print(f"Included cells (from dataset_cells): {len(included_keys)}")

# Filter dataset_cells to only included cells
# (identity filter here — all rows in dataset_cells ARE the included cells,
# but kept explicit so the pattern matches the intrinsic section exactly)
dataset_cells_filtered = dataset_cells[
    dataset_cells.apply(
        lambda r: (str(r['Mouse_ID']), int(r['Cell_counter'])) in included_keys,
        axis=1
    )
].copy()
print(f"Cells after whitelist filter: {len(dataset_cells_filtered)}")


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
#%%
firstlick_xlim = (-0.5, 0.5)          # x-window for the first-lick-aligned panels
FIRSTLICK_WINDOW = (-0.5, 0.5)        # slice length around the first lick (s)
FIRSTLICK_EXCLUDE_PRE_SEC = 0.2       # drop trials with first lick in (0, 0.2] s
FIRSTLICK_LICK_DEBOUNCE_SEC = 0.1     # 100 ms debounce for the lick-count histogram
# Shared ΔVm y-limit for the lick-aligned (§2.1 / §2.2) AND movement-onset (§3.2
# Family B) panels. Defined here (before §2.1 runs) so all three can reuse it.
vm_onset_ylim = (-4, 10)              # ΔVm panels y-range (mV)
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
for _, _cell_row in dataset_cells_filtered.iterrows():
    _row = {
        'Mouse_ID':          _cell_row['Mouse_ID'],
        'Cell_counter':      int(_cell_row['Cell_counter']),
        'Cell_type':         _cell_row['Cell_type'],
        'Behavior_Category': _cell_row['Behavior_Category'],
    }
    for _lbl, _key in _FIRSTLICK_OUTCOMES:
        _vm_eps, _tone_t, _lick_t = firstlick_aligned_vm(
            _cell_row.get(f'Vm_{_key}_all'), _cell_row.get(f'Lick_{_key}_all'),
            fs=ws_fs, tone_baseline_sec=baseline_sec,
            lick_threshold=lick_threshold, min_ili_sec=min_ili_sec,
            exclude_pre_sec=FIRSTLICK_EXCLUDE_PRE_SEC, window=FIRSTLICK_WINDOW,
            return_events=True, lick_debounce_sec=FIRSTLICK_LICK_DEBOUNCE_SEC)
        _row[f'Vm_at_{_lbl}_firstlick_all'] = _vm_eps
        _row[f'{_lbl}_firstlick_tone_t'] = _tone_t
        _row[f'{_lbl}_firstlick_lick_t'] = _lick_t
        _row[f'{_lbl}_firstlick_n'] = len(_vm_eps)
    firstlick_rows.append(_row)

dataset_firstlick = apply_exclusions(
    pd.DataFrame(firstlick_rows), label='Section 2.1: Vm@first-lick')
_firstlick_audit = []
for _, _er in dataset_firstlick.iterrows():
    for _lbl, _key in _FIRSTLICK_OUTCOMES:
        _firstlick_audit.append(eligibility_record(
            'GoNoGo', 'VmAtFirstLick', _lbl, _er,
            _er.get(f'{_lbl}_firstlick_n', 0), min_trials_per_cell))
write_task_eligibility_csv(
    _firstlick_audit, analysis_folder, 'GoNoGo',
    analyses=['VmAtFirstLick'])
print(f"Section 2.1: Vm@first-lick cells: {len(dataset_firstlick)} "
      f"(of {len(dataset_cells_filtered)} whitelisted)")

# --- Plot: one figure per (cell type x outcome), Naive vs Expert --------------
print(f"\n{'='*30}\nSection 2.1 — ΔVm @ first lick (Hit / FalseAlarm, Naive vs Expert)\n{'='*30}")
_firstlick_savedir = os.path.join(analysis_folder, 'Vm_at_first_lick')
os.makedirs(_firstlick_savedir, exist_ok=True)
if not dataset_firstlick.empty:
    for _lbl, _ in _FIRSTLICK_OUTCOMES:
        _fl_col, _fl_n = f'Vm_at_{_lbl}_firstlick_all', f'{_lbl}_firstlick_n'
        if _fl_col not in dataset_firstlick.columns:
            continue
        for _ctype in ('D1', 'D2', 'CIN'):
            df_ct = dataset_firstlick.loc[dataset_firstlick['Cell_type'] == _ctype]
            if df_ct.empty:
                continue
            df_naive = filter_cells(
                df_ct.loc[df_ct['Behavior_Category'] == 'Naive'],
                _fl_n, min_trials_per_cell, group_cat=None)
            df_expert = filter_cells(
                df_ct.loc[df_ct['Behavior_Category'] == 'Expert'],
                _fl_n, min_trials_per_cell, group_cat=None)
            n_a, n_b = len(df_naive), len(df_expert)
            print(f"FirstLick {_lbl} {_ctype}: Naive {n_a} cells | Expert {n_b} cells")
            if n_a == 0 and n_b == 0:
                continue
            tr_a, cm_a = _fl_pool_and_means(df_naive, _fl_col)
            tr_b, cm_b = _fl_pool_and_means(df_expert, _fl_col)
            _tt_col = f'{_lbl}_firstlick_tone_t'
            _lt_col = f'{_lbl}_firstlick_lick_t'
            tone_a = _fl_pool_events(df_naive, _tt_col)
            tone_b = _fl_pool_events(df_expert, _tt_col)
            lick_a = _fl_pool_events(df_naive, _lt_col)
            lick_b = _fl_pool_events(df_expert, _lt_col)
            bin_centers_s, pvals = plot_trace_compare_panel(
                tr_a, tr_b, cm_a, cm_b,
                label_a=f'Naive (n={n_a})', label_b=f'Expert (n={n_b})',
                color_a=_FL_EXPERTISE_COLORS['Naive'],
                color_b=_FL_EXPERTISE_COLORS['Expert'],
                title=f'{_ctype}: {_lbl} ΔVm at 1st lick (Naive vs Expert)',
                fs=ws_fs, baseline_sec=-FIRSTLICK_WINDOW[0],
                recording_sec=FIRSTLICK_WINDOW[1],
                xlim=firstlick_xlim, ylim=vm_onset_ylim, ylabel='ΔVm (mV)',
                tone_times_a=tone_a, tone_times_b=tone_b,
                tone_hist_label='Tone play',
                lick_times_a=lick_a, lick_times_b=lick_b,
                lick_hist_label='Lick',
                save_dir=_firstlick_savedir,
                save_name_base=(f'{_ctype}_{_lbl}_Naive_vs_Expert_Vm_at_first_lick_'
                                f'QualifiedNaiveCells{n_a}_ExpertCells{n_b}'),
                preview=preview_figures, **SAVE_KW)
            if pvals is not None and bin_centers_s is not None:
                pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                    os.path.join(_firstlick_savedir,
                        f'{_ctype}_{_lbl}_Naive_vs_Expert_Vm_at_first_lick_perbin_pvalues.csv'),
                    index=False)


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
#%%
from sippylab_analysis import vm_around_onsets, LickQCRunner
from sippylab_analysis.ephys_processing import remove_aps_and_interpolate as _remove_aps

_SL_SWEEP = 'GoNoGo'              # sweep whose lick/Vm/tones drive this analysis
spont_lick_xlim = (-0.5, 0.5)    # x-window for the ΔVm @ spontaneous-lick panels
# Per-epoch pre-lick baseline window (s, relative to the 1st lick).
SPONTLICK_BASELINE_WIN = (-1.0, -0.5)
# Tone-exclusion window (s) around each tone: a lick onset in
# [tone - PRE, tone + POST] is rejected as tone-evoked (not spontaneous). Used
# for BOTH the detection and the QC-overlay shading so they always agree.
SPONTLICK_TONE_PRE_SEC = 0.3
SPONTLICK_TONE_POST_SEC = 2.0
# Naive / Expert colors matching the reference figure (green = Naive, blue = Expert).
_EXPERTISE_COLORS = {'Naive': '#2ca02c', 'Expert': '#1f77b4'}

# Ask-once QC gate for the spontaneous-lick detection (parallel to the Section
# 3.1 DLCQCRunner). Asks "QC spontaneous licks for cell N?" — YES shows the lick
# trace with detected events + excluded tone windows; NO proceeds and silences
# further asks for the session. None if PyQt/pyqtgraph is unavailable (headless).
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


# --- Build the spontaneous-lick ΔVm dataset (one row per whitelisted cell) ----
spont_lick_rows = []
for _, _cell_row in dataset_cells_filtered.iterrows():
    _mouse = str(_cell_row['Mouse_ID'])
    _cell = int(_cell_row['Cell_counter'])
    _sd = final_master_dataset[
        (final_master_dataset['Mouse_ID'].astype(str) == _mouse) &
        (final_master_dataset['Cell_counter'] == _cell) &
        (final_master_dataset['Sweep_type'] == _SL_SWEEP)
    ]
    if _sd.empty:
        continue
    _sweep_row = _sd.iloc[0]
    _vm_raw = _sweep_row.get('Sweep_ws_Vm')
    _lick_raw = _sweep_row.get('Sweep_ws_licks')
    if _vm_raw is None or _lick_raw is None:
        continue

    # Tone events (WaveSurfer samples) from this sweep's Bonsai state transitions
    # — same derivation as Section 3.1, used only to exclude the tone window.
    # CATCH TRIALS ARE EXCLUDED FROM THIS LIST (config.SOUND_PLAYED_STATES): no
    # sound plays on a catch trial, so there is no tone-evoked response to reject
    # — licks there are genuinely spontaneous and must be KEPT.
    # _bon_qc keeps the state labels (for the QC overlay); catch states are
    # collapsed to a single 'CatchTrial' category for a clean legend.
    _sound_ws_indices = []
    _bon_qc = None
    if _sweep_row['Bonsai_StateTransitions'] is not None:
        _bon = normalize_bonsai_dataframe(_sweep_row['Bonsai_StateTransitions'][0])
        _tones = _bon[_bon['state_id'].isin(SOUND_PLAYED_STATES)]
        _sound_ws_indices = (_tones['Wavesurfer'].dropna()
                             .astype(float).values.tolist())
        _bon_qc = _bon.copy()
        _bon_qc['state_id'] = _bon_qc['state_id'].replace(
            {'CatchGo': 'CatchTrial', 'CatchNoGo': 'CatchTrial'})

    # AP-remove the whole Vm trace ONCE; detect spontaneous bout-onset licks;
    # slice ΔVm (per-epoch pre-lick-window baseline) around each.
    _vm_clean = _remove_aps(np.asarray(_vm_raw, dtype=float),
                            sampling_rate=ws_fs,
                            cell_type=str(_cell_row.get('Cell_type', '')))[0]
    _spont_lick_idx = spontaneous_lick_onsets(
        np.asarray(_lick_raw, dtype=float), _sound_ws_indices, fs=ws_fs,
        threshold=lick_threshold, min_ili_sec=min_ili_sec,
        tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
        tone_post_sec=SPONTLICK_TONE_POST_SEC, bout_gap_sec=0.5)

    # Optional per-cell QC: preview the lick trace with the detected spontaneous
    # licks marked (+ excluded tone windows). Asks once; NO proceeds to analysis
    # and silences further asks. Uses the SAME tone-exclusion window as detection.
    if _spont_lick_qc is not None:
        _spont_lick_qc.maybe_preview(
            np.asarray(_lick_raw, dtype=float), _spont_lick_idx,
            sound_ws_indices=_sound_ws_indices, ws_fs=ws_fs,
            tone_pre_sec=SPONTLICK_TONE_PRE_SEC,
            tone_post_sec=SPONTLICK_TONE_POST_SEC,
            threshold=lick_threshold, behavior_df=_bon_qc,
            vm_trace=_vm_clean,
            cell_id=f"{_mouse} cell {_cell}")

    _spont_eps = vm_around_onsets(
        _vm_clean, _spont_lick_idx, baseline_sec=baseline_sec,
        record_sec=recording_sec, ws_fs=ws_fs, delta=True,
        baseline_window=SPONTLICK_BASELINE_WIN)
    spont_lick_rows.append({
        'Mouse_ID':          _mouse,
        'Cell_counter':      _cell,
        'Cell_type':         _cell_row['Cell_type'],
        'Behavior_Category': _cell_row['Behavior_Category'],
        'Vm_at_SpontLick_onset_all': _spont_eps,
        'SpontLick_onset_n': len(_spont_eps),
    })

dataset_spont_lick = apply_exclusions(
    pd.DataFrame(spont_lick_rows), label='Section 2.2: Vm@spontaneous-lick')
_spont_counts = {
    (str(_er['Mouse_ID']), int(_er['Cell_counter'])):
        int(_er.get('SpontLick_onset_n', 0))
    for _, _er in dataset_spont_lick.iterrows()}
_spontlick_audit = [eligibility_record(
    'GoNoGo', 'VmAtSpontaneousLick', 'SpontaneousLick', _er,
    _spont_counts.get((str(_er['Mouse_ID']), int(_er['Cell_counter'])), 0),
    min_trials_per_cell)
    for _, _er in dataset_cells_filtered.iterrows()]
write_task_eligibility_csv(
    _spontlick_audit, analysis_folder, 'GoNoGo',
    analyses=['VmAtSpontaneousLick'])
print(f"Section 2.2: Vm@spontaneous-lick cells: {len(dataset_spont_lick)} "
      f"(of {len(dataset_cells_filtered)} whitelisted)")

# --- Plot: one figure per cell type, Naive vs Expert -------------------------
print(f"\n{'='*30}\nSection 2.2 — ΔVm @ spontaneous first-lick (Naive vs Expert)\n{'='*30}")
_spontlick_savedir = os.path.join(analysis_folder, 'Vm_at_spontaneous_lick')
os.makedirs(_spontlick_savedir, exist_ok=True)
_SL_COL, _SL_N = 'Vm_at_SpontLick_onset_all', 'SpontLick_onset_n'
if not dataset_spont_lick.empty and _SL_COL in dataset_spont_lick.columns:
    for _ctype in ('D1', 'D2', 'CIN'):
        df_ct = dataset_spont_lick.loc[dataset_spont_lick['Cell_type'] == _ctype]
        if df_ct.empty:
            continue
        df_naive = filter_cells(
            df_ct.loc[df_ct['Behavior_Category'] == 'Naive'],
            _SL_N, min_trials_per_cell, group_cat=None)
        df_expert = filter_cells(
            df_ct.loc[df_ct['Behavior_Category'] == 'Expert'],
            _SL_N, min_trials_per_cell, group_cat=None)
        n_a, n_b = len(df_naive), len(df_expert)
        print(f"SpontLick {_ctype}: Naive {n_a} cells | Expert {n_b} cells")
        if n_a == 0 and n_b == 0:
            continue
        tr_a, cm_a = _sl_pool_and_means(df_naive, _SL_COL)
        tr_b, cm_b = _sl_pool_and_means(df_expert, _SL_COL)
        bin_centers_s, pvals = plot_trace_compare_panel(
            tr_a, tr_b, cm_a, cm_b,
            label_a=f'Naive (n={n_a})', label_b=f'Expert (n={n_b})',
            color_a=_EXPERTISE_COLORS['Naive'], color_b=_EXPERTISE_COLORS['Expert'],
            title=f'{_ctype}: ΔVm at spontaneous 1st lick (Naive vs Expert)',
            fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
            xlim=spont_lick_xlim, ylim=vm_onset_ylim, ylabel='ΔVm (mV)',
            save_dir=_spontlick_savedir,
            save_name_base=(f'{_ctype}_Naive_vs_Expert_Vm_at_spontaneous_lick_'
                            f'QualifiedNaiveCells{n_a}_ExpertCells{n_b}'),
            preview=preview_figures, **SAVE_KW)
        if pvals is not None and bin_centers_s is not None:
            pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                os.path.join(_spontlick_savedir,
                    f'{_ctype}_Naive_vs_Expert_Vm_at_spontaneous_lick_perbin_pvalues.csv'),
                index=False)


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
#%%
import glob as _glob
from sippylab_analysis import (DLCQCRunner, pick_cam0_video,
                               signal_epochs_by_outcome, vm_around_onsets,
                               spontaneous_pupil_events, spontaneous_movement_events,
                               directional_pupil_onsets, filter_events_near_licks,
                               filter_onsets_clean_baseline,
                               first_lick_times_by_outcome,
                               estimate_cam_ws_offset)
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
dataset_cells_sec3 = dataset_cells_filtered[
    ~dataset_cells_filtered['Mouse_ID'].astype(str).isin(
        {str(m) for m in SECTION3_EXCLUDE_MICE})
].reset_index(drop=True)
print(f"Section 3.1/3.2: excluding {SECTION3_EXCLUDE_MICE} -> "
      f"{len(dataset_cells_sec3)} of {len(dataset_cells_filtered)} cells")
# Outcome buckets carried through the tone-aligned movement dataset (all 6).
_MOV_OUTCOMES = ('Hit', 'Miss', 'Timeout', 'CorrectRejection',
                 'CatchHit', 'CatchMiss')
# (signal column-prefix, run_analysis label) for the three movement signals.
_MOV_SIGNALS = (('Pupil', 'pupil'), ('Whisker', 'whisker'), ('Face', 'face'))

# Where the whisker_dlc good-tracking .h5 files live. The QC pipeline writes
# them under <root>/<mouse>_GoodTracking/<mouse>_cell<N>_<SweepType>_<video>.h5.
# Edit this for your machine / treatment group as needed.
DLC_GOODTRACK_ROOT = (
    r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace"
    r"\Individual Folders\Mao-Ting\Go_NoGo\Metadata\NoTreatment"
)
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


dlc_results = {}                          # (mouse, cell) -> analyze_dlc_sweep dict
runner = DLCQCRunner()                    # asks-once-then-quiet per session

# Section 3.1 movement datasets, built per cell alongside the QC pass:
#   tone_mov_rows  -> dataset_tone_mov  : tone-aligned movement, split by outcome
#   onset_vm_rows  -> dataset_onset_vm  : Vm sliced around spontaneous (z=2) onsets
tone_mov_rows = []
onset_vm_rows = []

# --- Pre-pass: AP-remove + interpolate each cell's ENTIRE GoNoGo Vm trace ONCE,
# before the main loop, and record the whole-trace mean. The Vm@onset ΔVm in
# Section 3 then baselines against this whole-trace mean (one baseline per cell),
# not per-epoch. Cached as (mouse, cell) -> (cleaned_vm, whole_trace_mean).
cleaned_vm_by_cell = {}
for _, _cr in dataset_cells_sec3.iterrows():
    _m, _c = str(_cr['Mouse_ID']), int(_cr['Cell_counter'])
    _sd = final_master_dataset[
        (final_master_dataset['Mouse_ID'].astype(str) == _m) &
        (final_master_dataset['Cell_counter'] == _c) &
        (final_master_dataset['Sweep_type'] == DLC_TARGET_SWEEP)
    ]
    if _sd.empty:
        continue
    _vm_raw = _sd.iloc[0].get('Sweep_ws_Vm')
    if _vm_raw is None:
        continue
    _vm_clean = remove_aps_and_interpolate(
        np.asarray(_vm_raw, dtype=float), sampling_rate=ws_fs,
        cell_type=str(_cr.get('Cell_type', '')))[0]
    cleaned_vm_by_cell[(_m, _c)] = (_vm_clean, float(np.nanmean(_vm_clean)))
print(f"Section 3.1 pre-pass: AP-cleaned {len(cleaned_vm_by_cell)} cell Vm trace(s)")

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

for _, _cell_row in dataset_cells_sec3.iterrows():
    _mouse = str(_cell_row['Mouse_ID'])
    _cell = int(_cell_row['Cell_counter'])
    _label = f"{_mouse} cell {_cell}"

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

    # Build sound_ws_indices (tone-event Wavesurfer samples) and behavior_df
    # (state_id column) from this sweep's Bonsai state transitions. Same logic
    # the existing Whisker_1 block uses; behavior_df adds Hit / FalseAlarm /
    # etc. for the QC overlay.
    _sound_ws_indices = []
    _sound_cam_frames = None
    _behavior_df = None
    if _sweep_row['Bonsai_StateTransitions'] is not None:
        _bonsai = _sweep_row['Bonsai_StateTransitions'][0]
        # Use the shared normalizer so this works for BOTH the old Bonsai format
        # (raw 'Id' column) and the new acquisition (already 'state_id'); it also
        # decodes byte-strings. Don't access the raw 'Id' key directly — newer
        # files don't have it (KeyError). The normalizer maps the raw
        # 'CatchTrial' value to 'CatchGo'; for the PREVIEW we collapse all catch
        # states (CatchGo / CatchNoGo) back to a single 'CatchTrial' label so the
        # overlay shows one catch category. (Analysis paths keep 'CatchGo'.)
        _bon_pd = normalize_bonsai_dataframe(_bonsai)
        _bon_pd['state_id'] = _bon_pd['state_id'].replace(
            {'CatchGo': 'CatchTrial', 'CatchNoGo': 'CatchTrial'})
        # CATCH TRIALS ARE EXCLUDED from the tone list (config.SOUND_PLAYED_STATES):
        # no sound plays on a catch trial, so it must NOT anchor a tone-exclusion
        # window — movements there are spontaneous and must be KEPT. The QC overlay
        # still shows catch bars (it reads `behavior_df`/state_id, not this list).
        _tones = _bon_pd[_bon_pd['state_id'].isin(SOUND_PLAYED_STATES)]
        _sound_ws_indices = _tones['Wavesurfer'].dropna().astype(float).values.tolist()
        # True per-tone CAMERA frames are finalized after the sweep offset is
        # estimated below. Direct cam0_index values are preferred; any missing
        # event frame is reconstructed by inverting that measured offset.
        # State transitions for the QC overlay. Drop the explicit `Lick` rows
        # the newer Python acquisition (maotinghsu/gonogo_task) writes at every
        # detected lick, plus the long-standing non-trial rows, so the overlay
        # shows only real trial events.
        _drop_states = {'Lick', 'ManualReward', 'ITIProlonged',
                        'Joystick', 'Annotation'}
        # Include cam0_index (true per-event camera frame) so the QC places events
        # on the SAME camera clock as the movement trace + video (the WaveSurfer
        # clock is offset from the camera by seconds).
        _qc_cols = (['Wavesurfer', 'cam0_index', 'state_id']
                    if 'cam0_index' in _bon_pd.columns
                    else ['Wavesurfer', 'state_id'])
        _behavior_df = _bon_pd[_qc_cols].dropna(subset=['Wavesurfer'])
        _behavior_df = _behavior_df[~_behavior_df['state_id'].isin(_drop_states)]

    _df_dlc = pd.read_hdf(_dlc_h5)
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

    # The QC overlay collapsed CatchGo/CatchNoGo -> CatchTrial in `_bon_pd`.
    # Outcome grouping needs the CANONICAL stimulus states, so re-normalize a
    # clean copy from the raw record.
    _bon_clean = None
    if _sweep_row['Bonsai_StateTransitions'] is not None:
        _bon_clean = normalize_bonsai_dataframe(
            _sweep_row['Bonsai_StateTransitions'][0])

    # Camera<->WaveSurfer offset for THIS sweep, from the (cam0_index, Wavesurfer)
    # paired rows: ws = (ws_fs/cam_fs)*cam0_index + offset. cam0_index is aligned to
    # the video; the WaveSurfer clock is offset by seconds. Used so movement
    # camera frames map to the CORRECT WaveSurfer sample for Vm slicing (and the
    # tone-exclusion). Missing alignment is a skip condition, not a zero fallback.
    # Computed BEFORE runner.analyze so the QC preview can map the kept onsets
    # back onto the camera-native movement panels.
    try:
        if _bon_clean is None:
            raise ValueError("no Bonsai_StateTransitions")
        _cam_ws_offset = estimate_cam_ws_offset(
            _bon_clean, cam_fs=CAM0_FS, ws_fs=ws_fs)
    except ValueError as _e:
        print(f"  - {_label}: cannot align camera to WaveSurfer ({_e}), skip")
        continue
    print(f"    [align] {_label}: cam<->ws offset = {_cam_ws_offset:.0f} ws "
          f"(~{_cam_ws_offset/ws_fs:.2f}s)")

    _ratio = ws_fs / CAM0_FS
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
        offset=_cam_ws_offset,  # same mapping for exclusion, WS indices, and QC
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
                ws_fs=ws_fs, cam_fs=CAM0_FS, baseline_subtract=True)
            for _oc in _MOV_OUTCOMES:
                _tone_row[f'{_sig}_{_oc}_all'] = _by_oc[_oc]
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
    tone_mov_rows.append(_tone_row)

    # ---- (B) Vm around spontaneous movement onsets at z = 2 ----
    # Use the AP-cleaned whole-trace + whole-trace mean from the pre-pass; ΔVm is
    # baselined against that single whole-trace mean (not per-epoch).
    _vm_clean, _vm_base = cleaned_vm_by_cell.get((_mouse, _cell), (None, None))
    _vm_array = _vm_clean
    _onset_row = dict(_meta)
    if _vm_array is not None:
        # Re-detect onsets at z=2 (the QC _res used the default 3.0), tone-excluded.
        # Pupil is split by DIRECTION: dilation (signed z > +2) and constriction
        # (signed z < -2) are detected and analyzed separately. Whisker/face use
        # the single magnitude-based onset set (speed has no sign).
        _pupil_dir = directional_pupil_onsets(
            _pupil_df, _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
        _, _, _whisk_spont2 = spontaneous_movement_events(
            _df_dlc, 'Whisker_1', _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
        _, _, _face_spont2 = spontaneous_movement_events(
            _df_dlc, 'face_2', _sound_ws_indices, threshold=MOVEMENT_ONSET_Z,
            cam_fs=CAM0_FS, ws_fs=ws_fs, offset=_cam_ws_offset)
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
            """Slice ΔVm around `onsets` -> Vm_at_{sig_name}_onset_all. When
            collect_licks, also store the lick-PSTH times for this variant.

            ΔVm is baselined PER EPOCH to the mean Vm over the -1.0..-0.5 s pre-
            onset window (MOVEMENT_BASELINE_WIN), matching the spontaneous-lick
            analysis (Section 2.2). baseline_sec (=1.0) makes the clip reach back
            far enough for that window."""
            _vm_eps = vm_around_onsets(_vm_array, onsets,
                                       baseline_sec=baseline_sec,
                                       record_sec=recording_sec, ws_fs=ws_fs,
                                       delta=True,
                                       baseline_window=MOVEMENT_BASELINE_WIN)
            _onset_row[f'Vm_at_{sig_name}_onset_all'] = _vm_eps
            _onset_row[f'{sig_name}_onset_n'] = len(_vm_eps)
            if collect_licks:
                _onset_row[f'{sig_name}_onset_lick_t'] = _lick_times_rel(onsets)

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
    onset_vm_rows.append(_onset_row)

print(f"DLC analysis complete: {len(dlc_results)} cell(s)")
del _glob

# Build + exclude-filter the two Section 3.1 datasets (subset of dataset_cells).
dataset_tone_mov = apply_exclusions(
    pd.DataFrame(tone_mov_rows), label='Section 3.1: tone-aligned movement')
dataset_onset_vm = apply_exclusions(
    pd.DataFrame(onset_vm_rows), label='Section 3.1: Vm@onset')
print(f"Section 3.1: tone-aligned movement cells: {len(dataset_tone_mov)}  |  "
      f"Vm@onset cells: {len(dataset_onset_vm)}  "
      f"(subset of {len(dataset_cells_sec3)} after Section-3 mouse exclusion)")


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
#%%
pupil_xlim = (-0.2, 1.0)          # x-window for the tone-aligned movement panels
vm_onset_xlim = (-0.5, 0.5)       # x-window for the ΔVm @ movement-onset panels
# Default y-limits for the Section 3.2 TRACE panels: z-scored movement (Family A)
# and ΔVm @ movement onset (Family B).
movement_z_ylim = (-0.75, 2)         # Family A: tone-aligned movement z-score
# vm_onset_ylim is defined once, up in the §2.1 constants block (shared by
# §2.1 / §2.2 / §3.2 Family B), so §2.1 and §2.2 can reference it too.
# Color scales for the Section 3.2 HEATMAPS (separate from the trace ylims).
movement_z_heatmap_vlim = (-5, 5)     # Family A heatmap (z)
vm_onset_heatmap_vlim   = (-15, 15)   # Family B heatmap (ΔVm, mV)

# --- Section 3.2 manual mouse exclusion -------------------------------------
# Drop specific mice from the Section 3.2 movement / ΔVm figures. Kept in sync
# with SECTION3_EXCLUDE_MICE so 3.1 and 3.2 exclude the same mice (3.2 consumes
# the 3.1 datasets, so this is belt-and-suspenders). Extend it here to drop
# additional mice from 3.2 only.
SECTION32_EXCLUDE_MICE = list(SECTION3_EXCLUDE_MICE)


def _drop_excluded_mice(df, mouse_col='Mouse_ID'):
    """Remove SECTION32_EXCLUDE_MICE rows from a Section 3.2 dataframe."""
    if df is None or len(df) == 0 or not SECTION32_EXCLUDE_MICE:
        return df
    keep = ~df[mouse_col].astype(str).isin({str(m) for m in SECTION32_EXCLUDE_MICE})
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"  [Section 3.2] excluding {n_drop} row(s) for mice "
              f"{SECTION32_EXCLUDE_MICE}")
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


def _movement_outcome_pairs(df_all, sig, fs, ylabel, savedir):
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

    for group in ('Naive', 'Expert'):
        df_g = df_all.loc[df_all['Behavior_Category'] == group]
        if df_g.empty:
            continue
        for la, oc_a, lb, oc_b, ca, cb in _OUTCOME_PAIRS:
            col_a, col_b = f'{sig}_{oc_a}_all', f'{sig}_{oc_b}_all'
            if col_a not in df_g.columns or col_b not in df_g.columns:
                continue
            q_a, audit_a = qualify_cells(
                df_g, f'{oc_a}_{sig}_trial', min_trials_per_cell,
                'GoNoGo', 'ToneAlignedMovement', oc_a,
                signal=sig, cohort=group)
            q_b, audit_b = qualify_cells(
                df_g, f'{oc_b}_{sig}_trial', min_trials_per_cell,
                'GoNoGo', 'ToneAlignedMovement', oc_b,
                signal=sig, cohort=group)
            _familyA_audit.extend(audit_a.to_dict('records'))
            _familyA_audit.extend(audit_b.to_dict('records'))
            _, mm_a = _per_mouse_pool(q_a, col_a)
            _, mm_b = _per_mouse_pool(q_b, col_b)
            n_a, n_b = len(mm_a), len(mm_b)
            qc_a, qc_b = len(q_a), len(q_b)
            print(f"{sig} {group}: {la} {qc_a} cells/{n_a} mice | "
                  f"{lb} {qc_b} cells/{n_b} mice")
            if n_a == 0 and n_b == 0:
                continue
            # First-lick PSTH row (tone-relative), pooled across this group's
            # mice for each outcome of the pair. Omitted if the column is absent.
            _fl_a_col, _fl_b_col = f'{oc_a}_firstlick_t', f'{oc_b}_firstlick_t'
            _fl_a = _fl_pool_events(q_a, _fl_a_col) \
                if _fl_a_col in q_a.columns else None
            _fl_b = _fl_pool_events(q_b, _fl_b_col) \
                if _fl_b_col in q_b.columns else None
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
                                f'heatmap_QualifiedCells{qc_a}_{qc_b}_'
                                f'Mice{n_a}_{n_b}'),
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
                                f'QualifiedCells{qc_a}_{qc_b}_Mice{n_a}_{n_b}'),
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
_familyA_audit = []
for _sig, _ in _MOV_SIGNALS:
    _movement_outcome_pairs(
        dataset_tone_mov, _sig,
        fs=CAM0_FS, ylabel=f'{_sig} (z)', savedir=_familyA_savedir)
_familyA_keys = {
    (str(r['signal']), str(r['condition']), str(r['Mouse_ID']),
     int(r['Cell_counter']))
    for r in _familyA_audit if pd.notna(r.get('Cell_counter'))}
for _, _candidate in dataset_cells_sec3.iterrows():
    for _sig, _ in _MOV_SIGNALS:
        for _oc in _MOV_OUTCOMES:
            _key = (_sig, _oc, str(_candidate['Mouse_ID']),
                    int(_candidate['Cell_counter']))
            if _key not in _familyA_keys:
                _familyA_audit.append(eligibility_record(
                    'GoNoGo', 'ToneAlignedMovement', _oc, _candidate, 0,
                    min_trials_per_cell, signal=_sig,
                    cohort=_candidate.get('Behavior_Category', '')))
write_task_eligibility_csv(
    _familyA_audit, analysis_folder, 'GoNoGo',
    analyses=['ToneAlignedMovement'])


# =====================================================================
# Family B — ΔVm around spontaneous movement onsets, D1 vs D2.
# For each expertise group (Naive, Expert) SEPARATELY, compare D1 vs D2
# cells. Window -0.5..+0.5 s. Cell is the statistical unit.
# =====================================================================
print(f"\n{'='*30}\nSection 3.2 — Family B: ΔVm @ movement onset (D1 vs D2)\n{'='*30}")
_familyB_savedir = os.path.join(analysis_folder, 'Vm_at_movement_onset')
os.makedirs(_familyB_savedir, exist_ok=True)
_onset_vm = _drop_excluded_mice(dataset_onset_vm)
_familyB_audit = []
# Pupil: single set. Whisker/face: three lick variants each —
#   <sig>          all onsets (licking NOT excluded)
#   <sig>NoLick    onsets NOT within ±FAMILYB_LICK_EXCL_SEC of a lick
#   <sig>WithLick  onsets that ARE within that window of a lick
_FAMB_SIGNALS = ('PupilDilation', 'PupilConstriction',
                 'Whisker', 'WhiskerNoLick', 'WhiskerWithLick',
                 'Face',    'FaceNoLick',    'FaceWithLick')
for _sig in _FAMB_SIGNALS:
    _vm_col = f'Vm_at_{_sig}_onset_all'
    _vm_trial = f'{_sig}_onset_n'
    if _vm_col not in _onset_vm.columns:
        continue
    for _group in ('Naive', 'Expert'):
        df_g = _onset_vm.loc[_onset_vm['Behavior_Category'] == _group].copy()
        if df_g.empty:
            continue
        _q, _audit = qualify_cells(
            df_g, _vm_trial, min_trials_per_cell,
            'GoNoGo', 'VmAtMovementOnset', _sig,
            signal=_sig, cohort=_group)
        _familyB_audit.extend(_audit.to_dict('records'))
        df_a = _q.loc[_q['Cell_type'] == 'D1']
        df_b = _q.loc[_q['Cell_type'] == 'D2']
        n_a, n_b = len(df_a), len(df_b)
        print(f"Vm@{_sig}onset {_group}: D1 {n_a} cells | D2 {n_b} cells")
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
        # Per-CELL heatmap before the comparison graph (specific cell types:
        # D1 vs D2). Two panels, each with all its cells, sorted independently by
        # post-onset ΔVm. Window -0.5..+0.5 s; cell is the unit.
        plot_two_panel_heatmap(
            cm_a, cm_b, label_a='D1', label_b='D2',
            fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
            title=f'{_group}: ΔVm at {_sig} onset (D1 vs D2) — per-cell heatmap',
            row_unit='Cell', xlim=vm_onset_xlim,
            xlabel='Time from movement onset (s)', cbar_label='ΔVm (mV)',
            cmap='bwr', vmin=vm_onset_heatmap_vlim[0],
            vmax=vm_onset_heatmap_vlim[1],
            sort_window=(0.0, 0.5), baseline_window=(-0.5, 0.0),
            save_dir=_familyB_savedir,
            save_name_base=(f'{_group}_D1_vs_D2_Vm_at_{_sig}_onset_'
                            f'heatmap_QualifiedD1Cells{n_a}_D2Cells{n_b}'),
            preview=preview_figures, **SAVE_KW)
        bin_centers_s, pvals = plot_trace_compare_panel(
            tr_a, tr_b, cm_a, cm_b,
            label_a='D1', label_b='D2', color_a='#d62728', color_b='#2ca02c',
            title=f'{_group}: ΔVm at {_sig} onset (D1 vs D2)',
            fs=ws_fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
            xlim=vm_onset_xlim, ylim=vm_onset_ylim, ylabel='ΔVm (mV)',
            lick_times_a=_lick_a, lick_times_b=_lick_b, lick_hist_label='Lick',
            save_dir=_familyB_savedir,
            save_name_base=(f'{_group}_D1_vs_D2_Vm_at_{_sig}_onset_'
                            f'QualifiedD1Cells{n_a}_D2Cells{n_b}'),
            preview=preview_figures, **SAVE_KW)
        if pvals is not None and bin_centers_s is not None:
            pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                os.path.join(_familyB_savedir,
                    f'{_group}_D1_vs_D2_Vm_at_{_sig}_onset_perbin_pvalues.csv'),
                index=False)
_familyB_keys = {
    (str(r['condition']), str(r['Mouse_ID']), int(r['Cell_counter']))
    for r in _familyB_audit if pd.notna(r.get('Cell_counter'))}
for _, _candidate in dataset_cells_sec3.iterrows():
    for _sig in _FAMB_SIGNALS:
        _key = (_sig, str(_candidate['Mouse_ID']),
                int(_candidate['Cell_counter']))
        if _key not in _familyB_keys:
            _familyB_audit.append(eligibility_record(
                'GoNoGo', 'VmAtMovementOnset', _sig, _candidate, 0,
                min_trials_per_cell, signal=_sig,
                cohort=_candidate.get('Behavior_Category', '')))
write_task_eligibility_csv(
    _familyB_audit, analysis_folder, 'GoNoGo',
    analyses=['VmAtMovementOnset'])

# All Section 1–3.2 parameters now exist -> dump the sectioned snapshot to a file
# and render it as a pipeline flowchart documenting what each step did.
_param_file = save_analysis_parameters()
plot_analysis_pipeline(_param_file, save_dir=analysis_folder,
                       save_name_base='analysis_pipeline',
                       preview=preview_figures, **SAVE_KW)


# =========================================================
# STANDALONE BEHAVIORAL CHARACTERIZATION  (panels D–F)
# Runs after Go/NoGo analysis.
# Uses included_keys built from dataset_cells — same whitelist
# as the intrinsic analysis below. No CSV re-read needed.
# =========================================================

# =========================================================
# SECTION 3 — BEHAVIORAL CHARACTERIZATION  (panels D–F)
# =========================================================
#%%
behavior_tables = {}
for ctype in cell_types_final:
    behavior_tables[ctype] = run_behavioral_characterization(
        dataset_cells_filtered, analysis_folder,
        restrict_to=[ctype],
        min_trials=min_trials_per_cell,
        behavior_level='cell',
        run_per_celltype=False,
        color_naive=NAIVE_COLOR, color_expert=EXPERT_COLOR,
        preview=preview_figures, **SAVE_KW,
    )


# =========================================================
# SECTION 4 — INTRINSIC CHARACTERIZATION  (panels D, E, F, G, I, K)
# =========================================================
#%%
print("\n" + "="*60)
print("Starting Intrinsic Characterization Analysis …")
print("="*60)

intr_savedir = os.path.join(analysis_folder, "Intrinsic_Characterization")
os.makedirs(intr_savedir, exist_ok=True)

# --- Pull Characterization rows ---
char_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'Characterization'
].reset_index(drop=True)
char_data = apply_exclusions(char_data, label='Section 4: Intrinsic')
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

df_intr = pd.DataFrame(intrinsic_rows)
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
#%%
expertise_savedir = os.path.join(intr_savedir, "Naive_vs_Expert")
os.makedirs(expertise_savedir, exist_ok=True)

# ---- Resting Vm ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Resting_Vm_mV',
    ylabel='$V_m$ (mV)', title='Baseline $V_m$ — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    save_dir=expertise_savedir,
    save_name_base='RestingVm_NaiveVsExpert',
    preview=preview_figures, **SAVE_KW,
)

# ---- Baseline AP rate ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Baseline_AP_Hz',
    ylabel='AP (Hz)', title='Baseline AP rate — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    save_dir=expertise_savedir,
    save_name_base='BaselineAP_NaiveVsExpert',
    preview=preview_figures, **SAVE_KW,
)

# ---- Rheobase ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Rheobase_pA',
    ylabel='Current (pA)', title='Rheobase — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    save_dir=expertise_savedir,
    save_name_base='Rheobase_NaiveVsExpert',
    preview=preview_figures, **SAVE_KW,
)

# ---- Membrane Resistance ----
intrinsic_by_expertise_plot(
    df_intr, metric_col='Membrane_Res_MOhm',
    ylabel='Membrane Resistance (MΩ)',
    title='Membrane Resistance — Naïve vs Expert',
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    save_dir=expertise_savedir,
    save_name_base='MembraneResistance_NaiveVsExpert',
    preview=preview_figures, **SAVE_KW,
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
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'BaselineVm', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel E — Baseline AP rate ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Baseline_AP_Hz'),
                  ylabel='AP (Hz)', title='Baseline AP',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'BaselineAP', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel F — Rheobase ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Rheobase_pA'),
                  ylabel='Current (pA)', title='Rheobase',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'Rheobase', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel G — F-I curve ----
plot_fi_curve(
    df_intr,
    celltype_order=CELLTYPE_ORDER,
    celltype_color=CELLTYPE_COLOR,
    fi_rate_scale=FI_RATE_SCALE,
    fi_current_scale=FI_CURRENT_SCALE,
    save_dir=intr_savedir,
    save_name_base='FIcurve',
    preview=preview_figures, **SAVE_KW,
)

# ---- Panel I — Voltage Sag ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Voltage_Sag_mV'),
                  ylabel='mV', title='Voltage sag',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'VoltageSag', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)

# ---- Panel K — AP ½ width ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('AP_halfwidth_ms'),
                  ylabel='Time (ms)', title='AP 1/2 width',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'AP_halfwidth', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)
# ---- Membrane Resistance ----
fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
scatter_with_mean(ax, group_vals('Membrane_Res_MOhm'),
                  ylabel='Membrane Resistance (MΩ)',
                  title='Membrane Resistance',
                  celltype_order=CELLTYPE_ORDER,
                  celltype_color=CELLTYPE_COLOR)
save_figure_multi(fig, intr_savedir, 'MembraneResistance', **SAVE_KW)
if preview_figures: plt.show(block=True)
plt.close(fig)
# ---- Save intrinsic summary table ----
intr_cols = ['Mouse_ID', 'Cell_counter', 'Cell_type_raw', 'Cell_type',
             'Resting_Vm_mV', 'Rheobase_pA', 'Voltage_Sag_mV',
             'AP_halfwidth_ms', 'Membrane_Res_MOhm', 'Baseline_AP_Hz']   # <-- added
intr_csv = os.path.join(intr_savedir, 'intrinsic_characterization_summary.csv')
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

rep_savedir = savedir if 'savedir' in dir() else base_savedir

if is_excluded(rep_mouse, rep_cell):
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

        # =========================================================
        # PLOT 1 — Representative F-I curve (single cell, no averaging)
        # =========================================================
        c_arr, rate_arr = _parse_fi(rep_row['FI_curve'])
        if c_arr is None and not rep_char.empty:
            # Fallback: recompute from the raw sweeps, same recipe as plot_fi_curve
            c_arr, rate_arr = _recompute_fi_from_sweeps(
                rep_char.iloc[-1], fs=ws_fs)
        if c_arr is None:
            print(f"No recoverable F-I data for {rep_mouse}_{rep_cell}.")
        else:
            currents_pA = c_arr * FI_CURRENT_SCALE
            rates_hz    = rate_arr * FI_RATE_SCALE
            rep_color   = CELLTYPE_COLOR.get(rep_ctype, 'black')

            fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
            ax.plot(currents_pA, rates_hz, 'o-', color=rep_color,
                    markerfacecolor=rep_color, markeredgecolor=rep_color,
                    markersize=7, linewidth=2, zorder=3)
            ax.set_xlabel('Current (pA)', fontweight='bold')
            ax.set_ylabel('AP (Hz)', fontweight='bold')
            ax.set_title(f"{rep_mouse}_{rep_cell}_{rep_ctype} — F-I curve",
                         fontweight='bold')
            sns.despine(ax=ax)
            plt.tight_layout()
            svg_filename = (f"{rep_mouse}_Cell{rep_cell}_{rep_ctype}_"
                            f"representative_FIcurve.svg")
            svg_path = os.path.join(rep_savedir, svg_filename)
            plt.savefig(svg_path, format='svg', transparent=True)
            print(f"Saved figure as: {svg_filename}")
            plt.show()

        # =========================================================
        # PLOT 2 — Representative raw current-step Vm sweeps
        # =========================================================
        if rep_char.empty:
            print(f"No raw Characterization sweeps for {rep_mouse}_{rep_cell}.")
        else:
            char_row = rep_char.iloc[-1]
            vm_raw  = char_row.get('Sweep_ws_Vm')
            cur_raw = char_row.get('Sweep_ws_Currentinjection')

            vm_list = (safe_array_list(vm_raw)
                       if not isinstance(vm_raw, list) else vm_raw) \
                if vm_raw is not None else []
            cur_list = (safe_array_list(cur_raw)
                        if not isinstance(cur_raw, list) else cur_raw) \
                if cur_raw is not None else []

            if len(vm_list) == 0:
                print(f"No Vm step traces stored for {rep_mouse}_{rep_cell}.")
            else:
                fig, ax = plt.subplots(figsize=(8, 6))
                n_sweeps = len(vm_list)
                # Colour sweeps from cool (hyperpolarizing) -> warm (depolarizing)
                cmap = plt.cm.viridis(np.linspace(0, 1, n_sweeps))

                for k, vm in enumerate(vm_list):
                    vm = np.asarray(vm, dtype=float).ravel()
                    if len(vm) == 0:
                        continue
                    time_x = np.arange(len(vm)) / ws_fs
                    # Label with the injected step current when available
                    if k < len(cur_list):
                        cur = np.asarray(cur_list[k], dtype=float).ravel()
                        inj_start = int(CHAR_BASELINE_SEC * ws_fs)
                        step_pA = (np.mean(cur[inj_start:]) * 1e12
                                   if len(cur) > inj_start else np.nan)
                        lbl = (f'{step_pA:.0f} pA'
                               if np.isfinite(step_pA) else None)
                    else:
                        lbl = None
                    ax.plot(time_x, vm, color=cmap[k], linewidth=1.0,
                            alpha=0.9, label=lbl)

                ax.set_xlabel('Time (s)', fontweight='bold')
                ax.set_ylabel('Vm (mV)', fontweight='bold')
                ax.set_title(
                    f"{rep_mouse}_{rep_cell}_{rep_ctype} — "
                    f"Current-step sweeps (n={n_sweeps})", fontweight='bold')
                if n_sweeps <= 12:
                    ax.legend(frameon=False, loc='upper right', fontsize=8)
                sns.despine()
                plt.tight_layout()
                svg_filename = (f"{rep_mouse}_Cell{rep_cell}_{rep_ctype}_"
                                f"representative_VmSteps_n{n_sweeps}.svg")
                svg_path = os.path.join(rep_savedir, svg_filename)
                plt.savefig(svg_path, format='svg', transparent=True)
                print(f"Saved figure as: {svg_filename}")
                plt.show()


# =========================================================
# WHITENOISE (passive) — GROUP ΔVm by dB, per cell type
# Runs only when ANALYSIS_TYPE == 'whitenoise'. For EACH cell type: one panel per
# dB level with grey = per-cell mean traces and bold = mean ± SEM ACROSS CELLS
# (corrected SEM, N = cells), plus a per-cell ΔVm heatmap (one panel per dB).
# =========================================================
#%% WHITENOISE — group ΔVm by dB
if ANALYSIS_TYPE == 'whitenoise':
    print(f"\n{'='*30}\nWHITENOISE group analysis\n{'='*30}")
    _WN_STIM_COLORS = {'80dB': '#e8524f', '70dB': '#f4a24e',
                       '60dB': '#f2e84f', '50dB': '#7fbf7b'}
    _wn_types = cell_types_final if cell_types_final else ['ALL']
    _wn_eligibility = []
    # Split by CELL TYPE x BEHAVIOR GROUP, exactly like GoNoGo Section 2.
    for _wn_ct in _wn_types:
        for _wn_bg in ['Naive', 'Expert']:
            _ct_filter = None if _wn_ct == 'ALL' else _wn_ct
            _wn_dir = os.path.join(analysis_folder, 'Whitenoise_dB',
                                   str(_wn_ct), _wn_bg)
            _wn_tr, _wn_cm, _wn_seen, _wn_n, _wn_audit = _build_passive_dataset(
                'Whitenoise', extract_whitenoise_epochs, WHITENOISE_LABELS,
                cell_type=_ct_filter, behavior_group=_wn_bg)
            _wn_eligibility.extend(_wn_audit)
            print(f"Whitenoise {_wn_ct} / {_wn_bg}: {_wn_n} cell(s)")
            if _wn_n == 0:
                continue
            os.makedirs(_wn_dir, exist_ok=True)
            # GROUP panels: unit = cell (band = across-cell SEM)
            plot_passive_level_panels(
                _wn_cm, WHITENOISE_LABELS, fs=ws_fs,
                baseline_sec=passive_baseline_sec, record_sec=passive_record_sec,
                stim_dur_sec=passive_stim_dur_sec, xlim=passive_xlim,
                ylim=passive_ylim, unit='cell', stim_colors=_WN_STIM_COLORS,
                title=f'White noise ({_wn_ct}, {_wn_bg}) — ΔVm by level '
                      f'(mean±SEM across cells)',
                save_dir=_wn_dir,
                save_name_base=(f'Whitenoise_{_wn_ct}_{_wn_bg}_'
                                f'dVm_by_dB_group_QualifiedCells{_wn_n}'),
                preview=preview_figures, **SAVE_KW)
            plot_passive_level_heatmaps(
                _wn_cm, WHITENOISE_LABELS, fs=ws_fs,
                baseline_sec=passive_baseline_sec, record_sec=passive_record_sec,
                xlim=passive_xlim, vmin=passive_heatmap_vlim[0],
                vmax=passive_heatmap_vlim[1],
                sort_window=(0.0, passive_stim_dur_sec),
                title=f'White noise ({_wn_ct}, {_wn_bg}) — per-cell ΔVm heatmap '
                      f'by level',
                save_dir=_wn_dir,
                save_name_base=(f'Whitenoise_{_wn_ct}_{_wn_bg}_'
                                f'heatmap_by_dB_QualifiedCells{_wn_n}'),
                preview=preview_figures, **SAVE_KW)
    write_task_eligibility_csv(
        _wn_eligibility, analysis_folder, 'Whitenoise',
        analyses=['PassiveVmByLevel'])
    print(f"✅ Whitenoise group figures (cell type x behavior group) under: "
          f"{os.path.join(analysis_folder, 'Whitenoise_dB')}")
else:
    print("Whitenoise group section skipped (ANALYSIS_TYPE != 'whitenoise').")


# =========================================================
# CHORDS (passive) — GROUP ΔVm by band, per cell type
# Runs only when ANALYSIS_TYPE == 'chords'. Same as Whitenoise but per chord band
# (7 bands + 'No Chord'): per-cell-type group panels + per-cell heatmap.
# =========================================================
#%% CHORDS — group ΔVm by band
if ANALYSIS_TYPE == 'chords':
    print(f"\n{'='*30}\nCHORDS group analysis\n{'='*30}")
    _CH_STIM_COLORS = dict(zip(CHORD_LABELS, [
        '#e8524f', '#f4a24e', '#f2e84f', '#7fbf7b',
        '#5b8ff0', '#7a5bd6', '#f07be0', '#f050c8']))
    _ch_types = cell_types_final if cell_types_final else ['ALL']
    _ch_eligibility = []
    # Split by CELL TYPE x BEHAVIOR GROUP, and — Chords only — sub-split the
    # EXPERT group by the mouse's Go tone (5.6 kHz vs 11 kHz). Naive stays whole:
    # the Go tone only carries meaning once the mouse has learned it.
    # (subgroup_label, behavior_group, go_tone)
    _CH_SUBGROUPS = ([('Naive', 'Naive', None)]
                     + [(f'Expert_{_tone_tag(_t)}', 'Expert', _t)
                        for _t in GO_TONE_LABELS])
    for _ch_ct in _ch_types:
        for _ch_bg, _ch_grp, _ch_tone in _CH_SUBGROUPS:
            # Path/filename tag stays _ch_bg ('Expert_5p6kHz'); titles read nicer.
            _ch_disp = _group_display(_ch_bg)
            _ct_filter = None if _ch_ct == 'ALL' else _ch_ct
            _ch_dir = os.path.join(analysis_folder, 'Chords_bands',
                                   str(_ch_ct), _ch_bg)
            _ch_tr, _ch_cm, _ch_seen, _ch_n, _ch_audit = _build_passive_dataset(
                'Chords', extract_chord_epochs, CHORD_LABELS,
                cell_type=_ct_filter, behavior_group=_ch_grp,
                go_tone=_ch_tone)
            _ch_eligibility.extend(_ch_audit)
            print(f"Chords {_ch_ct} / {_ch_bg}: {_ch_n} cell(s)")
            if _ch_n == 0:
                continue
            os.makedirs(_ch_dir, exist_ok=True)
            plot_passive_level_panels(
                _ch_cm, CHORD_LABELS, fs=ws_fs,
                baseline_sec=passive_baseline_sec, record_sec=passive_record_sec,
                stim_dur_sec=passive_stim_dur_sec, xlim=passive_xlim,
                ylim=passive_ylim, unit='cell', stim_colors=_CH_STIM_COLORS,
                ncols=4,
                title=f'Chords ({_ch_ct}, {_ch_disp}) — ΔVm by band '
                      f'(mean±SEM across cells)',
                save_dir=_ch_dir,
                save_name_base=(f'Chords_{_ch_ct}_{_ch_bg}_'
                                f'dVm_by_band_group_QualifiedCells{_ch_n}'),
                preview=preview_figures, **SAVE_KW)
            plot_passive_level_heatmaps(
                _ch_cm, CHORD_LABELS, fs=ws_fs,
                baseline_sec=passive_baseline_sec, record_sec=passive_record_sec,
                xlim=passive_xlim, vmin=passive_heatmap_vlim[0],
                vmax=passive_heatmap_vlim[1],
                sort_window=(0.0, passive_stim_dur_sec), ncols=4,
                title=f'Chords ({_ch_ct}, {_ch_disp}) — per-cell ΔVm heatmap '
                      f'by band',
                save_dir=_ch_dir,
                save_name_base=(f'Chords_{_ch_ct}_{_ch_bg}_'
                                f'heatmap_by_band_QualifiedCells{_ch_n}'),
                preview=preview_figures, **SAVE_KW)
    write_task_eligibility_csv(
        _ch_eligibility, analysis_folder, 'Chords',
        analyses=['PassiveVmByLevel'])
    print(f"✅ Chords group figures (cell type x behavior group; Expert split by "
          f"Go tone) under: {os.path.join(analysis_folder, 'Chords_bands')}")
else:
    print("Chords group section skipped (ANALYSIS_TYPE != 'chords').")


# =========================================================
# WHITENOISE (passive) — MOVEMENT onset analysis (Family A + B)
# Tone/stimulus-aligned movement by dB (Family A) + ΔVm @ spontaneous movement
# onset, D1 vs D2 (Family B). Mirrors Sections 3.1/3.2. Needs DLC good-tracking.
# =========================================================
#%% WHITENOISE — movement (Family A + B)
# --- parameters for THIS step (editable on the movement tab, like §3.2) ---
wn_movement_onset_z = 3.0        # spontaneous movement-onset z threshold
wn_movement_z_ylim = (-0.75, 2)  # Family A (movement-by-level) y-limits
wn_movement_z_xlim = (-0.2, 0.5) # Family A x-limits (s)
wn_vm_onset_ylim = (-4, 10)      # Family B (ΔVm@onset) y-limits
wn_vm_onset_xlim = (-0.2, 0.5)   # Family B x-limits (s)
print(f"[WN movement] ANALYSIS_TYPE = {ANALYSIS_TYPE!r}")
if ANALYSIS_TYPE == 'whitenoise':
    if '_passive_movement_analysis' not in dir():
        print("[WN movement] ERROR: run Steps 1-3 first "
              "(the movement helper is defined in the settings step).")
    else:
        _wn_mov_dir = os.path.join(analysis_folder, 'Whitenoise_movement')
        os.makedirs(_wn_mov_dir, exist_ok=True)
        _passive_movement_analysis('Whitenoise', WHITENOISE_LABELS, DB_MAP,
                                   _wn_mov_dir, onset_z=wn_movement_onset_z,
                                   mov_ylim=wn_movement_z_ylim,
                                   vm_ylim=wn_vm_onset_ylim,
                                   mov_xlim=wn_movement_z_xlim,
                                   vm_xlim=wn_vm_onset_xlim)
else:
    print("Whitenoise movement section skipped (ANALYSIS_TYPE != 'whitenoise').")


# =========================================================
# CHORDS (passive) — MOVEMENT onset analysis (Family A + B)
# =========================================================
#%% CHORDS — movement (Family A + B)
# --- parameters for THIS step (editable on the movement tab, like §3.2) ---
ch_movement_onset_z = 3.0        # spontaneous movement-onset z threshold
ch_movement_z_ylim = (-0.75, 2)  # Family A (movement-by-level) y-limits
ch_movement_z_xlim = (-0.2, 0.5) # Family A x-limits (s)
ch_vm_onset_ylim = (-4, 10)      # Family B (ΔVm@onset) y-limits
ch_vm_onset_xlim = (-0.2, 0.5)   # Family B x-limits (s)
print(f"[Chords movement] ANALYSIS_TYPE = {ANALYSIS_TYPE!r}")
if ANALYSIS_TYPE == 'chords':
    if '_passive_movement_analysis' not in dir():
        print("[Chords movement] ERROR: run Steps 1-3 first "
              "(the movement helper is defined in the settings step).")
    else:
        _ch_mov_dir = os.path.join(analysis_folder, 'Chords_movement')
        os.makedirs(_ch_mov_dir, exist_ok=True)
        _passive_movement_analysis('Chords', CHORD_LABELS, CHORD_MAP, _ch_mov_dir,
                                   onset_z=ch_movement_onset_z,
                                   mov_ylim=ch_movement_z_ylim,
                                   vm_ylim=ch_vm_onset_ylim,
                                   mov_xlim=ch_movement_z_xlim,
                                   vm_xlim=ch_vm_onset_xlim,
                                   split_expert_by_go_tone=True)
else:
    print("Chords movement section skipped (ANALYSIS_TYPE != 'chords').")


# =========================================================
# WHITENOISE (passive) — REPRESENTATIVE cell (like Section 4.5)
# Plots ONE cell's ΔVm per dB level (its own trials, grey + mean±SEM across
# trials). PICK the cell to inspect right here with wn_rep_* (editable on THIS
# step in the GUI). Skipped if excluded; falls back to the first WN cell if the
# named cell isn't found.
# =========================================================
#%% WHITENOISE — representative cell
# --- choose the representative Whitenoise cell (editable on this step) ---
wn_rep_mouse = 'MTH084'
wn_rep_cell  = 1
wn_rep_ctype = 'D1'
if ANALYSIS_TYPE == 'whitenoise':
    if is_excluded(wn_rep_mouse, wn_rep_cell):
        print(f"Representative WN cell {wn_rep_mouse}_{wn_rep_cell} "
              f"is excluded — skipping.")
    else:
        _rep_dir = os.path.join(analysis_folder, 'Whitenoise_representative')
        os.makedirs(_rep_dir, exist_ok=True)
        _wn_all = final_master_dataset[
            final_master_dataset['Sweep_type'] == 'Whitenoise']
        _one = _wn_all[
            (_wn_all['Mouse_ID'].astype(str) == str(wn_rep_mouse)) &
            (_wn_all['Cell_counter'] == int(wn_rep_cell))]
        _rep_label = f"{wn_rep_mouse}_{wn_rep_cell} ({wn_rep_ctype})"
        if _one.empty and not _wn_all.empty:
            # Configured cell absent -> fall back to the first Whitenoise cell so a
            # representative figure is still produced (log the substitution).
            _fr = _wn_all.iloc[0]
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
                _tt, _vm = _r.get('Trimmed_time'), _r.get('Sweep_ws_Vm')
                _bon = _r.get('Bonsai_StateTransitions')
                if _tt is None or _vm is None or _bon is None:
                    continue
                _bp = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bp.columns:
                    continue
                _eps = extract_whitenoise_epochs(
                    ws_data={'Vm': _vm}, timeframe=[_tt[0], _tt[1]],
                    result_dict=_bp, sampling_rate=ws_fs,
                    baseline=passive_baseline_sec, record=passive_record_sec)
                for _lbl in WHITENOISE_LABELS:
                    for _e in _eps.get(_lbl, {}).get('vm', []):
                        _rep_level_trials[_lbl].append(np.asarray(_e, dtype=float))
            _rep_n = sum(len(v) for v in _rep_level_trials.values())
            print(f"Representative WN {_rep_label}: {_rep_n} trial(s) across "
                  f"{len(WHITENOISE_LABELS)} levels")
            _rep_meta = {
                'Mouse_ID': str(_one.iloc[0]['Mouse_ID']),
                'Cell_counter': int(_one.iloc[0]['Cell_counter']),
                'Cell_type': _one.iloc[0].get('Cell_type'),
                'Behavior_Category': classify_expertise(_one.iloc[0].get('Group')),
            }
            _rep_audit = [eligibility_record(
                'Whitenoise', 'PassiveRepresentative', _lbl, _rep_meta,
                len(_rep_level_trials[_lbl]), min_trials_per_cell)
                for _lbl in WHITENOISE_LABELS]
            write_task_eligibility_csv(
                _rep_audit, analysis_folder, 'Whitenoise',
                analyses=['PassiveRepresentative'])
            _rep_level_trials = {
                _lbl: (_tr if len(_tr) >= min_trials_per_cell else [])
                for _lbl, _tr in _rep_level_trials.items()}
            _qualified_levels = [
                _lbl for _lbl, _tr in _rep_level_trials.items() if _tr]
            _excluded_levels = [
                _lbl for _lbl in WHITENOISE_LABELS
                if _lbl not in _qualified_levels]
            print(f"  qualified levels: {_qualified_levels or 'none'}; "
                  f"excluded below minimum: {_excluded_levels or 'none'}")
            if not _qualified_levels:
                print("Representative WN: no level reaches the minimum-trial "
                      "criterion — figure skipped.")
            else:
                _rep_tag = _rep_label.split(' ')[0].replace('_', 'Cell')
                plot_passive_level_panels(
                    _rep_level_trials, WHITENOISE_LABELS, fs=ws_fs,
                    baseline_sec=passive_baseline_sec,
                    record_sec=passive_record_sec,
                    stim_dur_sec=passive_stim_dur_sec, xlim=passive_xlim,
                    ylim=passive_ylim, unit='trial',
                    stim_colors={'80dB': '#e8524f', '70dB': '#f4a24e',
                                 '60dB': '#f2e84f', '50dB': '#7fbf7b'},
                    title=f'White noise — representative {_rep_label}',
                    save_dir=_rep_dir,
                    save_name_base=(f'Whitenoise_representative_{_rep_tag}_'
                                    f'QualifiedCells1'),
                    preview=preview_figures, **SAVE_KW)
                print(f"✅ Representative WN figure saved to: {_rep_dir}")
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
if ANALYSIS_TYPE == 'chords':
    if is_excluded(ch_rep_mouse, ch_rep_cell):
        print(f"Representative Chords cell {ch_rep_mouse}_"
              f"{ch_rep_cell} is excluded — skipping.")
    else:
        _rep_dir = os.path.join(analysis_folder, 'Chords_representative')
        os.makedirs(_rep_dir, exist_ok=True)
        _ch_all = final_master_dataset[
            final_master_dataset['Sweep_type'] == 'Chords']
        _one = _ch_all[
            (_ch_all['Mouse_ID'].astype(str) == str(ch_rep_mouse)) &
            (_ch_all['Cell_counter'] == int(ch_rep_cell))]
        _rep_label = f"{ch_rep_mouse}_{ch_rep_cell} ({ch_rep_ctype})"
        if _one.empty and not _ch_all.empty:
            _fr = _ch_all.iloc[0]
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
                _tt, _vm = _r.get('Trimmed_time'), _r.get('Sweep_ws_Vm')
                _bon = _r.get('Bonsai_StateTransitions')
                if _tt is None or _vm is None or _bon is None:
                    continue
                _bp = normalize_bonsai_dataframe(_bon[0])
                if 'Sound' not in _bp.columns:
                    continue
                _eps = extract_chord_epochs(
                    ws_data={'Vm': _vm}, timeframe=[_tt[0], _tt[1]],
                    result_dict=_bp, sampling_rate=ws_fs,
                    baseline=passive_baseline_sec, record=passive_record_sec)
                for _lbl in CHORD_LABELS:
                    for _e in _eps.get(_lbl, {}).get('vm', []):
                        _rep_level_trials[_lbl].append(np.asarray(_e, dtype=float))
            _rep_n = sum(len(v) for v in _rep_level_trials.values())
            print(f"Representative Chords {_rep_label}: {_rep_n} trial(s) across "
                  f"{len(CHORD_LABELS)} bands")
            _rep_meta = {
                'Mouse_ID': str(_one.iloc[0]['Mouse_ID']),
                'Cell_counter': int(_one.iloc[0]['Cell_counter']),
                'Cell_type': _one.iloc[0].get('Cell_type'),
                'Behavior_Category': classify_expertise(_one.iloc[0].get('Group')),
            }
            _rep_audit = [eligibility_record(
                'Chords', 'PassiveRepresentative', _lbl, _rep_meta,
                len(_rep_level_trials[_lbl]), min_trials_per_cell)
                for _lbl in CHORD_LABELS]
            write_task_eligibility_csv(
                _rep_audit, analysis_folder, 'Chords',
                analyses=['PassiveRepresentative'])
            _rep_level_trials = {
                _lbl: (_tr if len(_tr) >= min_trials_per_cell else [])
                for _lbl, _tr in _rep_level_trials.items()}
            _qualified_levels = [
                _lbl for _lbl, _tr in _rep_level_trials.items() if _tr]
            _excluded_levels = [
                _lbl for _lbl in CHORD_LABELS if _lbl not in _qualified_levels]
            print(f"  qualified levels: {_qualified_levels or 'none'}; "
                  f"excluded below minimum: {_excluded_levels or 'none'}")
            if not _qualified_levels:
                print("Representative Chords: no band reaches the minimum-trial "
                      "criterion — figure skipped.")
            else:
                _rep_tag = _rep_label.split(' ')[0].replace('_', 'Cell')
                _CH_STIM_COLORS = dict(zip(CHORD_LABELS, [
                    '#e8524f', '#f4a24e', '#f2e84f', '#7fbf7b',
                    '#5b8ff0', '#7a5bd6', '#f07be0', '#f050c8']))
                plot_passive_level_panels(
                    _rep_level_trials, CHORD_LABELS, fs=ws_fs,
                    baseline_sec=passive_baseline_sec,
                    record_sec=passive_record_sec,
                    stim_dur_sec=passive_stim_dur_sec, xlim=passive_xlim,
                    ylim=passive_ylim, unit='trial', stim_colors=_CH_STIM_COLORS,
                    ncols=4,
                    title=f'Chords — representative {_rep_label}',
                    save_dir=_rep_dir,
                    save_name_base=(f'Chords_representative_{_rep_tag}_'
                                    f'QualifiedCells1'),
                    preview=preview_figures, **SAVE_KW)
                print(f"✅ Representative Chords figure saved to: {_rep_dir}")
else:
    print("Chords representative section skipped.")

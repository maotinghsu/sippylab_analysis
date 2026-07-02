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

analysis_folder = os.path.join(base_savedir, "GoNoGo_ExpertNaive_Analysis")
os.makedirs(analysis_folder, exist_ok=True)

ws_fs             = 20000
baseline          = 1.0
recording         = 2.0
baseline_sec      = 1.0
recording_sec     = 2.0
lick_threshold    = 0.2
min_ili_sec       = 0.05
min_trials_per_cell = 5

vm_xlim   = (-0.2, 1.0)
vm_ylim   = (-5,  10)
lick_ylim = (0,   0.2)
ap_ylim   = None
heatmap_vlim = (-15, 15)   # color scale for the per-cell Vm heatmaps (ΔVm, mV)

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
# =========================================================
#%%
go_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'GoNoGo'
].reset_index(drop=True)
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

available_cell_types = sorted(
    dataset_cells['Cell_type'].dropna().unique().tolist())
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
        plot_celltype_heatmaps(
            df_grp, ctype,
            group_label=behav_cat,
            ws_fs=ws_fs, baseline_sec=baseline_sec,
            recording_sec=recording_sec,
            vm_xlim=vm_xlim, cmap='bwr',
            vmin=heatmap_vlim[0], vmax=heatmap_vlim[1],
            min_trials=min_trials_per_cell,
            save_dir=celltype_savedir,
            save_name_base=f'{ctype}_{behav_cat}_Vm_heatmaps_Hit_Miss_FA_CR',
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
                vmin=heatmap_vlim[0], vmax=heatmap_vlim[1],
                min_trials=min_trials_per_cell,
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
                        f'Cells_{_n_sh}_{_ka}Trials_{_ta}_{_kb}Trials_{_tb}'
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
                        f'{ga[:3]}Cells_{n_a}_{gb[:3]}Cells_{n_b}_'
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
                            f'{ga[:3]}Cells_{n_a}_{gb[:3]}Cells_{n_b}'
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
                            f'{file_tag}_Cells_{n_pair}'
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
                                f'NaiveCells_{n_a}_ExpertCells_{n_b}'),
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
    # _bon_qc keeps the state labels (for the QC overlay); catch states are
    # collapsed to a single 'CatchTrial' category for a clean legend.
    _sound_ws_indices = []
    _bon_qc = None
    if _sweep_row['Bonsai_StateTransitions'] is not None:
        _bon = normalize_bonsai_dataframe(_sweep_row['Bonsai_StateTransitions'][0])
        _tones = _bon[_bon['state_id'].isin(['Go', 'NoGo', 'CatchGo',
                                             'CatchNoGo', 'Tone'])]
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
                            f'NaiveCells_{n_a}_ExpertCells_{n_b}'),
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
                               first_lick_times_by_outcome)
from sippylab_analysis.ephys_processing import remove_aps_and_interpolate
from sippylab_analysis.io_utils import decode_data

# Movement-onset z-score threshold for the Section 3.1 Vm@onset dataset
# (tone-excluded). Matches the config default MOVEMENT_THRESHOLD_Z.
MOVEMENT_ONSET_Z = 3.0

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
        _tones = _bon_pd[_bon_pd['state_id'].isin(['Go', 'NoGo', 'CatchTrial', 'Tone'])]
        _sound_ws_indices = _tones['Wavesurfer'].dropna().astype(float).values.tolist()
        # True per-tone CAMERA frames (video-aligned) for the tone-aligned pupil
        # slice. cam0_index is on the camera clock the pupil trace uses; the
        # WaveSurfer clock is offset by seconds, so slicing at ws/ratio would be
        # ~seconds off. None -> analyzer falls back to the naive ws conversion.
        _sound_cam_frames = None
        if 'cam0_index' in _tones.columns:
            _sound_cam_frames = (_tones['cam0_index'].dropna()
                                 .astype(float).values.tolist())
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
    _res = runner.analyze(
        _df_dlc, _sound_ws_indices,
        behavior_df=_behavior_df, cell_id=_label,
        video_path=_cam0_video,
        tone_cam_frames=_sound_cam_frames,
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
    # (line ~635). Outcome grouping needs the CANONICAL stimulus states, so
    # re-normalize a clean copy from the raw record.
    _bon_clean = None
    if _sweep_row['Bonsai_StateTransitions'] is not None:
        _bon_clean = normalize_bonsai_dataframe(
            _sweep_row['Bonsai_StateTransitions'][0])

    # Camera<->WaveSurfer offset for THIS sweep, from the (cam0_index, Wavesurfer)
    # tone pairs: ws = (ws_fs/cam_fs)*cam0_index + offset. cam0_index is aligned to
    # the video; the WaveSurfer clock is offset by seconds. Used so movement
    # camera frames map to the CORRECT WaveSurfer sample for Vm slicing (and the
    # tone-exclusion). 0 if cam0_index is unavailable (old data -> naive mapping).
    _cam_ws_offset = 0.0
    if _bon_clean is not None and 'cam0_index' in _bon_clean.columns:
        _ratio = ws_fs / CAM0_FS
        _pair = _bon_clean.dropna(subset=['Wavesurfer', 'cam0_index'])
        _pw = _pair['Wavesurfer'].to_numpy(float)
        _pc = _pair['cam0_index'].to_numpy(float)
        _valid = _pc > 0
        if _valid.sum() >= 1:
            _cam_ws_offset = float(np.median(_pw[_valid] - _ratio * _pc[_valid]))
    print(f"    [align] {_label}: cam<->ws offset = {_cam_ws_offset:.0f} ws "
          f"(~{_cam_ws_offset/ws_fs:.2f}s)")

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
            collect_licks, also store the lick-PSTH times for this variant."""
            _vm_eps = vm_around_onsets(_vm_array, onsets,
                                       baseline_sec=baseline_sec,
                                       record_sec=recording_sec, ws_fs=ws_fs,
                                       delta=True, baseline_value=_vm_base)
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
            _, mm_a = _per_mouse_pool(df_g, col_a)
            _, mm_b = _per_mouse_pool(df_g, col_b)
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
for _sig, _ in _MOV_SIGNALS:
    _movement_outcome_pairs(
        dataset_tone_mov, _sig,
        fs=CAM0_FS, ylabel=f'{_sig} (z)', savedir=_familyA_savedir)


# =====================================================================
# Family B — ΔVm around spontaneous movement onsets, D1 vs D2.
# For each expertise group (Naive, Expert) SEPARATELY, compare D1 vs D2
# cells. Window -0.5..+0.5 s. Cell is the statistical unit.
# =====================================================================
print(f"\n{'='*30}\nSection 3.2 — Family B: ΔVm @ movement onset (D1 vs D2)\n{'='*30}")
_familyB_savedir = os.path.join(analysis_folder, 'Vm_at_movement_onset')
os.makedirs(_familyB_savedir, exist_ok=True)
_onset_vm = _drop_excluded_mice(dataset_onset_vm)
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
        df_a = filter_cells(df_g, _vm_trial, min_trials_per_cell, group_cat=None)
        df_a = df_a.loc[df_a['Cell_type'] == 'D1']
        df_b = filter_cells(df_g, _vm_trial, min_trials_per_cell, group_cat=None)
        df_b = df_b.loc[df_b['Cell_type'] == 'D2']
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
                            f'heatmap_D1Cells_{n_a}_D2Cells_{n_b}'),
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
                            f'D1Cells_{n_a}_D2Cells_{n_b}'),
            preview=preview_figures, **SAVE_KW)
        if pvals is not None and bin_centers_s is not None:
            pd.DataFrame({'time_s': bin_centers_s, 'p_value': pvals}).to_csv(
                os.path.join(_familyB_savedir,
                    f'{_group}_D1_vs_D2_Vm_at_{_sig}_onset_perbin_pvalues.csv'),
                index=False)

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
        min_trials=None,           # whitelist replaces min_trials filter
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
#%%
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


#%% Go/nogo aligned to tone

# --- NEW: Added 'Vm_Hit_all', 'Vm_Miss_all', 'Vm_Timeout_all', 'Vm_CorrectRejection_all' ---
aligned_list = ['Mouse_ID', 'Mouse_sex','Group','Brain_Region','Cell_counter','Cell_type','Treatment','Administration','Dose',
                'Sweep_counter','Vm_Hit','LFP_Hit', 'Vm_Miss','LFP_Miss','Vm_Timeout','LFP_Timeout','Vm_CorrectRejection','LFP_CorrectRejection',
                'Vm_CatchHit','LFP_CatchHit','Vm_CatchMiss','LFP_CatchMiss','Go_ID','NoGo_ID','Hit_rate','False_alarm_rate','Catch_hit_rate',
                'Hit_trial','Miss_trial','Timeout_trial','CorrectRejection_trial','CatchHit_trial','CatchMiss_trial',
                'Vm_Hit_all', 'Vm_Miss_all', 'Vm_Timeout_all', 'Vm_CorrectRejection_all']

dataset = {}
for keys in aligned_list:
    if keys not in dataset:
        dataset[keys] = []

path = os.path.dirname(h5filepath[0])
go_data = final_master_dataset.loc[(final_master_dataset['Sweep_type'] == 'GoNoGo')].reset_index(drop=True)
go_data = apply_exclusions(go_data, label='Tone-aligned dataset')
cam0_fs = 200
cam1_fs = 60
ws_fs = 2*10e3  
baseline = 1
recording = 2
sweep_analysis = False



for mouse in go_data['Mouse_ID'].unique():
    m_data = go_data.loc[go_data['Mouse_ID'] == mouse].reset_index(drop=True)
    for c_counter in m_data['Cell_counter'].unique():
        c_data = m_data.loc[m_data['Cell_counter'] == c_counter].reset_index(drop=True)
        for sweep in c_data['Sweep_counter']:
            s_data = c_data.loc[c_data['Sweep_counter']==sweep].reset_index(drop=True)
            row = s_data.iloc[0]
            
            # .get() safely returns None if the column was excluded during the .h5 save
            trimmedtime = row.get('Trimmed_time')
            vm = row.get('Sweep_ws_Vm')
            lfp = row.get('Sweep_ws_LFP')
            lick = row.get('Sweep_ws_licks')
            
            # Checks if LFP is actually a list or array, ignoring NaN floats!
            if isinstance(lfp, (list, np.ndarray)):
                ws_data = {'Vm': vm, 'LFP': lfp, 'Licks': lick}
            else:
                ws_data = {'Vm': vm, 'Licks': lick}
                
            bonsai = s_data.iloc[0]['Bonsai_StateTransitions'][0]
            # Automatically unpackages, decodes, and standardizes both old and new H5 saves
            bon_pd = normalize_bonsai_dataframe(bonsai)
            bon_noiti = bon_pd.loc[(bon_pd['state_id'] == 'Go') | (bon_pd['state_id'] == 'NoGo') | (bon_pd['state_id'] == 'CatchGo') ].reset_index(drop=True)
            tone_dict = {29:'5.6 kHz', 30:'11 kHz', 31:'No tone'}
            
            # Aligned to Tone
            epochs = extract_trial_epochs(ws_data=ws_data,
                timeframe = [trimmedtime[0],trimmedtime[1]],
                result_dict=bon_pd, 
                sampling_rate=ws_fs, 
                baseline=baseline, 
                record=recording
                )
            
            group = s_data.iloc[0]['Group']
            bon_go_id = int(bon_pd[bon_pd['state_id']=='Go']['Sound'].iloc[0])
            if group == 'GoNoGo_expert' or group == 'Go_expert':
                bon_nogo_id = int(bon_pd[bon_pd['state_id']=='NoGo']['Sound'].iloc[0])
            else:
                bon_nogo_id = np.nan
                
            normalized_data = Datanormalizer(data_dict=epochs,timerange=[-baseline,recording],ws_fs=ws_fs,cell_type=s_data.iloc[0]['Cell_type'])
                
            meta_files = {
                'Mouse_ID': mouse,
                'Mouse_sex': s_data.iloc[0]['Mouse_sex'],
                'Group': group,
                'Brain_Region': s_data.iloc[0]['Brain_Region'],
                'Cell_counter': int(c_counter),
                'Cell_type':s_data.iloc[0]['Cell_type'],
                'Treatment': s_data.iloc[0]['Treatment'],
                'Administration': s_data.iloc[0]['Administration'],
                'Dose': s_data.iloc[0]['Dose'],
                'Sweep_counter':sweep,
                
                # Original Mean Traces
                'Vm_Hit':np.mean(normalized_data['Hit']['vm'], axis=0) if len(normalized_data['Hit']['vm']) > 0 else [],
                'LFP_Hit':normalized_data['Hit']['lfp'],
                'Vm_Miss':np.mean(normalized_data['Miss']['vm'], axis=0) if len(normalized_data['Miss']['vm']) > 0 else [],
                'LFP_Miss':normalized_data['Miss']['lfp'],
                'Vm_Timeout':np.mean(normalized_data['Timeout']['vm'], axis=0) if len(normalized_data['Timeout']['vm']) > 0 else [],
                'LFP_Timeout':normalized_data['Timeout']['lfp'], 
                'Vm_CorrectRejection':np.mean(normalized_data['CorrectRejection']['vm'], axis=0) if len(normalized_data['CorrectRejection']['vm']) > 0 else [],
                'LFP_CorrectRejection':normalized_data['CorrectRejection']['lfp'],
                'Vm_CatchHit':np.mean(normalized_data['CatchHit']['vm'], axis=0) if len(normalized_data['CatchHit']['vm']) > 0 else [],
                'LFP_CatchHit':normalized_data['CatchHit']['lfp'],
                'Vm_CatchMiss':np.mean(normalized_data['CatchMiss']['vm'], axis=0) if len(normalized_data['CatchMiss']['vm']) > 0 else [],
                'LFP_CatchMiss':normalized_data['CatchMiss']['lfp'],
                
                'Go_ID':bon_go_id,
                'NoGo_ID':bon_nogo_id,
                'Hit_trial':len(epochs['Hit']['vm']),
                'Miss_trial':len(epochs['Miss']['vm']),
                'Timeout_trial':len(epochs['Timeout']['vm']),
                'CorrectRejection_trial':len(epochs['CorrectRejection']['vm']),
                'CatchHit_trial':len(epochs['CatchHit']['vm']),
                'CatchMiss_trial':len(epochs['CatchMiss']['vm']),
                
                # --- NEW: Storing the Full Arrays ---
                'Vm_Hit_all': normalized_data['Hit']['vm'],
                'Vm_Miss_all': normalized_data['Miss']['vm'],
                'Vm_Timeout_all': normalized_data['Timeout']['vm'],
                'Vm_CorrectRejection_all': normalized_data['CorrectRejection']['vm']
            }

            # Append to the main dataset
            for key in dataset.keys():
                if key in meta_files:
                    dataset[key].append(meta_files[key])
                else:
                    dataset[key].append(None)
            
            # Sweep control logic
            if sweep_analysis == False:
                break 
                
dataset = pd.DataFrame(dataset)
#%% Merged LFP data
# 1. Define the LFP columns we want to average
lfp_columns = [
    'LFP_Hit', 'LFP_Miss', 'LFP_Timeout', 
    'LFP_CorrectRejection', 'LFP_CatchHit', 'LFP_CatchMiss'
]

# 2. Initialize a dictionary to store the animal averages
animal_lfp_averages = {}

# 3. Group your master dataset by Mouse_ID
for mouse_id, mouse_data in dataset.groupby('Mouse_ID'):
    animal_lfp_averages[mouse_id] = {}
    
    # 4. Loop through each behavioral outcome
    for col in lfp_columns:
        all_mouse_trials = []
        
        # 5. Extract all trials from every cell/sweep for this mouse
        for cell_trials in mouse_data[col]:
            # Check if the cell actually has data (not None, not empty)
            if cell_trials is not None and len(cell_trials) > 0:
                
                # cell_trials is a list of arrays (trials). Add them to our master list.
                for trial in cell_trials:
                    if len(trial) > 0: # Safety check for empty trial arrays
                        all_mouse_trials.append(trial)
        
        # 6. Stack and average all collected trials for this animal
        if len(all_mouse_trials) > 0:
            stacked_trials = np.vstack(all_mouse_trials)
            animal_mean = np.mean(stacked_trials, axis=0)
            
            # Save the mean trace and the total number of trials used
            animal_lfp_averages[mouse_id][col] = animal_mean
            animal_lfp_averages[mouse_id][f"{col}_trial_count"] = len(all_mouse_trials)
        else:
            # If the mouse never performed this behavior, save as None
            animal_lfp_averages[mouse_id][col] = None
            animal_lfp_averages[mouse_id][f"{col}_trial_count"] = 0

print("✅ Animal-level LFP averaging complete!")

#%%
# ---------------------------------------------------------
# Configuration & Filters
# ---------------------------------------------------------

behavioral_outcome = 'Hit'  # Change to 'Miss', 'Timeout', etc.
baseline_sec = 1
recording_sec = 2

apply_trial_filter = True   
min_trials = 5             # Min trials required for a Cell (Vm) or an Animal (LFP)

baseline_period = 0.2
plot_z = False

zoom = True
zoom_range = [-0.5,1]

trial_plotting = False

# Color palettes
colors_vm = {'Expert': '#08519c', 'Naive': '#6baed6', 'Other': '#969696'}
colors_lfp = {'Expert': '#a50f15', 'Naive': '#fb6a4a', 'Other': '#969696'}
categories_to_plot = ['Expert', 'Naive']
vm_range = [-5,10]

z_range = [-2,6]
z_lfp_range = [-5,3]
# Set general plot aesthetics
plt.rcParams['svg.fonttype'] = 'none'
sns.set_theme(style="ticks", context="talk")
# Apply the function to create the missing column
dataset['Behavior_Category'] = dataset['Group'].apply(classify_expertise)

# =========================================================
# PART 1: Plotting Vm (Categorized by Cell Type, N = Cells)
# =========================================================
unique_cell_types = dataset['Cell_type'].dropna().unique()

for c_type in unique_cell_types:
    if plot_z == True:
        fig, ax = plt.subplots(1,2,figsize=(8, 6))
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
    has_vm_data = False
    
    for cat in categories_to_plot:
        # Base mask
        mask = (dataset['Cell_type'] == c_type) & (dataset['Behavior_Category'] == cat)
        
        # Apply trial filter based on the specific behavior column
        if apply_trial_filter:
            trial_col = f"{behavioral_outcome}_trial"
            if trial_col in dataset.columns:
                mask = mask & (dataset[trial_col] >= min_trials)
                
        # FIXED 1: Use .copy() to avoid Pandas SettingWithCopyWarning crashes
        subset = dataset[mask].copy()
        
        if plot_z == True:
            # Extract raw array to avoid Pandas overhead
            vm_traces = subset[f'Vm_{behavioral_outcome}'].values
            
            idx_start = int((baseline_sec-baseline_period)*ws_fs)
            idx_end = int(baseline_sec*ws_fs+1)
            
            # FIXED 2: Pad with None instead of skipping empty arrays 
            # so the list length matches the DataFrame exactly!
            z = []
            for trace in vm_traces:
                if isinstance(trace, (list, np.ndarray)) and len(trace) > 0:
                    trace_z = (trace - np.mean(trace[idx_start:idx_end])) / np.std(trace)
                    z.append(trace_z)
                else:
                    z.append(None)
                    
            subset[f'Vm_{behavioral_outcome}_zscore'] = z
            z_mean, z_sem, z_n = get_mean_sem_n(subset[f'Vm_{behavioral_outcome}_zscore'])
            
        vm_mean, vm_sem, vm_n = get_mean_sem_n(subset[f'Vm_{behavioral_outcome}'])
        
        if vm_n > 0:
            has_vm_data = True
            brain = subset['Brain_Region'].to_numpy()[0][2:5]
            time_x = np.linspace(-baseline_sec, recording_sec, len(vm_mean))
            
            if trial_plotting == True:
                if plot_z == True:
                    all_cells_trials = subset[f'Vm_{behavioral_outcome}_all'].values
                    
                    for cell_trials in all_cells_trials:
                        # FIXED 3: Safety check to prevent 'float is not iterable' crash on NaNs
                        if isinstance(cell_trials, (list, np.ndarray)):
                            for trace in cell_trials:
                                if isinstance(trace, (list, np.ndarray)) and len(trace) > 0:
                                    # FIXED 4: Increased alpha from 0.05 to 0.15 so the line is visible
                                    ax[0].plot(time_x, trace, color=colors_vm[cat], linewidth=1, alpha=0.15)
                                    
                                    trace_z = (trace - np.mean(trace[idx_start:idx_end])) / np.std(trace)
                                    ax[1].plot(time_x, trace_z, color=colors_vm[cat], linewidth=1, alpha=0.15)
                                    
                    ax[0].plot(time_x, vm_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={vm_n} cells)')
                    ax[0].set_title(f"{c_type} Vm During '{behavioral_outcome}' in {brain}", fontweight='bold')
                    
                    ax[1].plot(time_x, z_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={z_n} cells)')
                    ax[1].set_title(f"{c_type} Z-score During '{behavioral_outcome}' in {brain}", fontweight='bold')
                    
                else:
                    # --- Non-Z-score Version ---
                    all_cells_trials = subset[f'Vm_{behavioral_outcome}_all'].values
                    
                    for cell_trials in all_cells_trials:
                        if isinstance(cell_trials, (list, np.ndarray)):
                            for trace in cell_trials:
                                if isinstance(trace, (list, np.ndarray)) and len(trace) > 0:
                                    ax.plot(time_x, trace, color=colors_vm[cat], linewidth=1, alpha=0.15)
                                    
                    ax.plot(time_x, vm_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={vm_n} cells)')
                    ax.set_title(f"{c_type} Vm During '{behavioral_outcome}' in {brain}", fontweight='bold')
            else:
                if plot_z == True:
                    ax[0].plot(time_x, vm_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={vm_n} cells)')
                    ax[0].fill_between(time_x, vm_mean - vm_sem, vm_mean + vm_sem, color=colors_vm[cat], alpha=0.2, edgecolor='none')
                    ax[0].set_title(f"{c_type} Vm During '{behavioral_outcome}' in {brain}", fontweight='bold')
                    ax[1].set_title(f"{c_type} Z-score During '{behavioral_outcome}' in {brain}", fontweight='bold')
                    ax[1].plot(time_x, z_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={z_n} cells)')
                    ax[1].fill_between(time_x, z_mean - z_sem, z_mean + z_sem, color=colors_vm[cat], alpha=0.2, edgecolor='none')
                else:
                    ax.plot(time_x, vm_mean, color=colors_vm[cat], linewidth=2.5, label=f'{cat} (N={vm_n} cells)')
                    ax.fill_between(time_x, vm_mean - vm_sem, vm_mean + vm_sem, color=colors_vm[cat], alpha=0.2, edgecolor='none')
                    ax.set_title(f"{c_type} Vm During '{behavioral_outcome}' in {brain}", fontweight='bold')
                
    if not has_vm_data:
        plt.close(fig)
        continue    
    if plot_z == True:
        ax[0].set_xlabel('Time from Tone (s)', fontweight='bold')
        ax[0].set_ylabel('\u0394Vm (mV)', fontweight='bold')
        ax[0].axvline(0, color='black', linestyle='--', alpha=0.7)
        ax[0].set_ylim(vm_range[0],vm_range[1])
        if ax[0].get_legend_handles_labels()[0]: ax[0].legend(frameon=False, loc='upper right')
        ax[1].set_xlabel('Time from Tone (s)', fontweight='bold')
        ax[1].set_ylabel('Z-score', fontweight='bold')
        ax[1].axvline(0, color='black', linestyle='--', alpha=0.7)
        ax[1].set_ylim(z_range[0],z_range[1])
        if ax[1].get_legend_handles_labels()[0]: ax[1].legend(frameon=False, loc='upper right')
        if zoom == True:
            ax[0].set_xlim(zoom_range[0],zoom_range[1])
            ax[1].set_xlim(zoom_range[0],zoom_range[1])
    else:
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel('\u0394Vm (mV)', fontweight='bold')
        ax.axvline(0, color='black', linestyle='--', alpha=0.7)
        ax.set_ylim(vm_range[0],vm_range[1])
        if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False, loc='upper right')
        if zoom == True:
            ax.set_xlim(zoom_range[0],zoom_range[1])
    sns.despine()
    plt.tight_layout()
    plt.show()
#%%
# =========================================================
# Configuration for Single Cell Plotting
# =========================================================
target_cell_counter = 4  # <-- Change this to the Cell_counter you want to view
plot_target = 'NoGo'       # Options: 'Go' or 'NoGo'
mname = 'MTH084'
ctype = 'D2'

baseline_sec = 1
recording_sec = 2

# 1. Grab the specific row for this cell
cell_data = dataset[dataset['Cell_counter'] == target_cell_counter]

if is_excluded(mname, target_cell_counter):
    print(f"Cell {mname}_{target_cell_counter} is on the exclusion list — skipping.")
elif cell_data.empty:
    print(f"Cell {target_cell_counter} not found.")
else:
    cell_row = cell_data.iloc[0]
    
    # 2. Combine the appropriate trial lists based on the target
    all_trials_to_plot = []
    
    if plot_target == 'Go':
        # Hit + Miss = Go
        if isinstance(cell_row['Vm_Hit_all'], list):
            all_trials_to_plot.extend(cell_row['Vm_Hit_all'])
        if isinstance(cell_row['Vm_Miss_all'], list):
            all_trials_to_plot.extend(cell_row['Vm_Miss_all'])
            
    elif plot_target == 'NoGo':
        # Timeout + CorrectRejection = NoGo
        if isinstance(cell_row['Vm_Timeout_all'], list):
            all_trials_to_plot.extend(cell_row['Vm_Timeout_all'])
        if isinstance(cell_row['Vm_CorrectRejection_all'], list):
            all_trials_to_plot.extend(cell_row['Vm_CorrectRejection_all'])

    # 3. Plotting
    if len(all_trials_to_plot) == 0:
        print(f"No {plot_target} trials found for Cell {target_cell_counter}.")
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create X-axis time array based on the length of the first trial
        time_x = np.linspace(-baseline_sec, recording_sec, len(all_trials_to_plot[0]))
        
        # Plot every individual trial as a thin, semi-transparent line
        for trial in all_trials_to_plot:
            ax.plot(time_x, trial, color='k', alpha=0.1, linewidth=1)
            
        # Calculate and plot the grand mean over all these trials
        grand_mean = np.mean(all_trials_to_plot, axis=0)
        ax.plot(time_x, grand_mean, color='black', linewidth=2.5, label=f'Mean (n={len(all_trials_to_plot)} trials)')
        
        # Formatting
        ax.axvline(0, color='k', linestyle='--', alpha=0.7)
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel('\u0394Vm (mV)', fontweight='bold')
        ax.set_title(f"{mname}_{target_cell_counter}_{ctype} - {plot_target} Trials", fontweight='bold')
        #ax.legend(frameon=False, loc='upper right')
        ax.set_xlim(-0.2,0.3)
        ax.set_ylim(-5,10)

        # Optional: Zoom in window
        # ax.set_xlim(-0.2, 0.3)
        
        sns.despine()
        plt.tight_layout()
        # Create a dynamic filename using your variables
        svg_filename = f"{mname}_Cell{target_cell}_{ctype}_{plot_target}_n_{len(all_trials_to_plot)}.svg"
        svg_path = os.path.join(savedir,svg_filename)
        # Save the figure. transparent=True removes the white background box
        plt.savefig(svg_path, format='svg', transparent=True)
        print(f"Saved figure as: {svg_filename}")
        plt.show()
#%%

# Example: Extracting 1-4 Hz power for a single trace
delta_power, freqs, psd = compute_paper_bandpower(
    trace=animal_lfp_averages, 
    fs=ws_fs,               # Your acquisition sample rate
    target_band=(1, 4),     # The frequency band you want to integrate
    window_multiplier=10,   # 10x fs window size
    time_window_min=(10, 11) # Minutes 10 to 11
)

print(f"Delta Band Power: {delta_power}")


# Assuming 'trace' is your LFP array and 'ws_fs' is your sampling rate
freqs, power = calculate_welch_psd(trace, fs=ws_fs, window_sec=2)


# Plotting the Power Spectral Density
plt.figure(figsize=(8, 5))
plt.plot(freqs, power, color='black', linewidth=2)

# Focus the X-axis on biologically relevant frequencies (e.g., 0 to 100 Hz)
plt.xlim(0, 100) 
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power Density (uV^2/Hz)')
plt.title('LFP Power Spectral Density')
sns.despine()
plt.tight_layout()
plt.show()
#%%

# =========================================================
# PART 2: Plotting LFP (Overall Population, N = Animals)
# =========================================================
lfp_range = [-400,300]

trial_plotting = False
if plot_z==True:
    fig, ax = plt.subplots(1,2,figsize=(8, 6))
else:
    fig, ax = plt.subplots(figsize=(8, 6))
has_lfp_data = False

# --- NEW: Manual Filter Configuration ---
apply_filter = input("Do you want to bandpass filter the LFP? (YES/NO): ").strip().upper()

if apply_filter == 'YES':
    try:
        low_hz = float(input("Enter low-cut frequency (e.g., 4 for Theta): ").strip())
        high_hz = float(input("Enter high-cut frequency (e.g., 12 for Theta): ").strip())
        print(f"Applying {low_hz}-{high_hz} Hz bandpass filter...")
    except ValueError:
        print("Invalid input. Proceeding without filtering.")
        apply_filter = 'NO'


for cat in categories_to_plot:
    # 1. Find all unique mice that belong to this category
    mice_in_cat = dataset[dataset['Behavior_Category'] == cat]['Mouse_ID'].unique()
    valid_animal_traces = []
    z_traces = []
    # 2. Extract their true animal averages from the dictionary we made earlier
    for m in mice_in_cat:
        # Get the trace and the trial count from the dictionary
        trace = animal_lfp_averages[m].get(f'LFP_{behavioral_outcome}')
        trial_count = animal_lfp_averages[m].get(f'LFP_{behavioral_outcome}_trial_count', 0)
        
        # Apply trial filter so we don't include a mouse that only had 1 Hit!
        if apply_trial_filter and trial_count < min_trials:
            continue
        
        # ==========================================
        # NEW: APPLY THE FILTER HERE
        # ==========================================
        if trace is not None and len(trace) > 0:
            if apply_filter == 'YES':
                # ws_fs is your sampling rate variable from earlier
                trace = bandpass_filter_lfp(trace, low_hz, high_hz, fs=ws_fs)
        
        lfp_mean_row = np.mean(trace[int((baseline_sec-baseline_period)*ws_fs):int(baseline_sec*ws_fs+1)])
        lfp_sdv = np.std(trace)
        lfp_z = (trace -lfp_mean_row) / lfp_sdv
  
        if trace is not None and len(trace) > 0:
            valid_animal_traces.append(trace)
            z_traces.append(lfp_z)
            
    # 3. Calculate Mean, SEM, and N (Animals)
    lfp_mean, lfp_sem, lfp_n = get_mean_sem_n(valid_animal_traces)
    lfp_z_mean, lfp_z_sem, lfp_z_n = get_mean_sem_n(z_traces)
    
    if lfp_n > 0:
        has_lfp_data = True
        brain = dataset[(dataset['Behavior_Category'] == cat) & (dataset['Mouse_ID'] == m)]['Brain_Region'].to_numpy()[0][-5:-2]
        time_x = np.linspace(-baseline_sec, recording_sec, len(lfp_mean))
        if trial_plotting == True:
            if plot_z == True:
                for trials, data in enumerate(valid_animal_traces):
                    ax[0].plot(time_x, data, color=colors_lfp[cat], linewidth=2.5, alpha=0.2)
                    ax[1].plot(time_x, z_traces[trials], color=colors_lfp[cat], linewidth=2.5, alpha=0.2)
                ax[0].set_title(f"Overall LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax[0].plot(time_x, lfp_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_n} mice)')
                #ax[0].fill_between(time_x, lfp_mean - lfp_sem, lfp_mean + lfp_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')
                ax[1].set_title(f"Z-score of LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax[1].plot(time_x, lfp_z_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_z_n} mice)')
                #ax[1].fill_between(time_x, lfp_z_mean - lfp_z_sem, lfp_z_mean + lfp_z_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')
            else:
                for trials, data in enumerate(valid_animal_traces):
                    ax.plot(time_x, data, color=colors_lfp[cat], linewidth=2.5, alpha=0.2)
                ax.set_title(f"Overall LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax.plot(time_x, lfp_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_n} mice)')
                ax.fill_between(time_x, lfp_mean - lfp_sem, lfp_mean + lfp_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')
        else:
            if plot_z == True:
                ax[0].set_title(f"Overall LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax[0].plot(time_x, lfp_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_n} mice)')
                ax[0].fill_between(time_x, lfp_mean - lfp_sem, lfp_mean + lfp_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')
                ax[1].set_title(f"Z-score of LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax[1].plot(time_x, lfp_z_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_z_n} mice)')
                ax[1].fill_between(time_x, lfp_z_mean - lfp_z_sem, lfp_z_mean + lfp_z_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')
            else:
                ax.set_title(f"Overall LFP During '{behavioral_outcome} in {brain}", fontweight='bold')
                ax.plot(time_x, lfp_mean, color=colors_lfp[cat], linewidth=2.5, label=f'{cat} (N={lfp_n} mice)')
                ax.fill_between(time_x, lfp_mean - lfp_sem, lfp_mean + lfp_sem, color=colors_lfp[cat], alpha=0.2, edgecolor='none')

if has_lfp_data:
    if plot_z == True:
        ax[0].set_xlabel('Time from Tone (s)', fontweight='bold')
        ax[0].set_ylabel('\u0394LFP (µV)', fontweight='bold')
        ax[0].set_ylim(lfp_range[0],lfp_range[1])
        ax[0].axvline(0, color='black', linestyle='--', alpha=0.7)
        if ax[0].get_legend_handles_labels()[0]: ax[0].legend(frameon=False, loc='upper right')
        ax[1].set_xlabel('Time from Tone (s)', fontweight='bold')
        ax[1].set_ylabel('Z-score', fontweight='bold')
        ax[1].set_ylim(z_lfp_range[0],z_lfp_range[1])
        ax[1].axvline(0, color='black', linestyle='--', alpha=0.7)
        if ax[1].get_legend_handles_labels()[0]: ax[1].legend(frameon=False, loc='upper right')
    else:
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel('\u0394LFP (µV)', fontweight='bold')
        ax.set_ylim(lfp_range[0],lfp_range[1])
        ax.axvline(0, color='black', linestyle='--', alpha=0.7)
        if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False, loc='upper right')
        if zoom == True:
            ax.set_xlim(zoom_range[0],zoom_range[1])
    sns.despine()
    plt.tight_layout()
    plt.show()
else:
    plt.close(fig)
    print(f"No LFP data found for {behavioral_outcome} passing the {min_trials} trial minimum.")

#%% Whitenoise

# 1. Setup the dataset dictionary
wn_columns = ['Mouse_ID', 'Cell_counter', 'Sweep_counter', 
              'Vm_90dB_all', 'Vm_75dB_all', 'Vm_60dB_all', 'Vm_45dB_all',
              'n_90dB', 'n_75dB', 'n_60dB', 'n_45dB']

dataset_wn = {key: [] for key in wn_columns}

# 2. Filter for Whitenoise sweeps
wn_data = final_master_dataset.loc[(final_master_dataset['Sweep_type'] == 'Whitenoise')].reset_index(drop=True)
wn_data = apply_exclusions(wn_data, label='Whitenoise')

baseline = 1
recording = 2
ws_fs = 20000

for mouse in wn_data['Mouse_ID'].unique():
    m_data = wn_data.loc[wn_data['Mouse_ID'] == mouse].reset_index(drop=True)
    for c_counter in m_data['Cell_counter'].unique():
        c_data = m_data.loc[m_data['Cell_counter'] == c_counter].reset_index(drop=True)
        for sweep in c_data['Sweep_counter']:
            s_data = c_data.loc[c_data['Sweep_counter']==sweep].reset_index(drop=True)
            row = s_data.iloc[0]
            
            # .get() safely returns None if the column was excluded during the .h5 save
            trimmedtime = row.get('Trimmed_time')
            vm = row.get('Sweep_ws_Vm')
            lfp = row.get('Sweep_ws_LFP')

            
            if isinstance(lfp, (list, np.ndarray)):
                ws_data = {'Vm': vm, 'LFP': lfp}
            else:
                ws_data = {'Vm': vm}
                
            bonsai = s_data.iloc[0]['Bonsai_StateTransitions'][0]
            bon_pd = pd.DataFrame(bonsai)
            
            # Use our new Whitenoise extractor
            epochs = extract_whitenoise_epochs(
                ws_data=ws_data,
                timeframe=[trimmedtime[0], trimmedtime[1]],
                result_dict=bon_pd, 
                sampling_rate=ws_fs, 
                baseline=baseline, 
                record=recording
            )
            
            # Package into meta_files
            meta_files = {
                'Mouse_ID': mouse,
                'Cell_counter': int(c_counter),
                'Sweep_counter': sweep,
                'Vm_90dB_all': epochs['90dB']['vm'],
                'Vm_75dB_all': epochs['75dB']['vm'],
                'Vm_60dB_all': epochs['60dB']['vm'],
                'Vm_45dB_all': epochs['45dB']['vm'],
                'n_90dB': len(epochs['90dB']['vm']),
                'n_75dB': len(epochs['75dB']['vm']),
                'n_60dB': len(epochs['60dB']['vm']),
                'n_45dB': len(epochs['45dB']['vm'])
            }
            
            for key in dataset_wn.keys():
                dataset_wn[key].append(meta_files.get(key, None))

# Convert to DataFrame
df_wn = pd.DataFrame(dataset_wn)
print("Whitenoise Extraction Complete!")

#%%
# =========================================================
# Configuration for Whitenoise Delta Vm Plotting
# =========================================================
target_cell_counter = 1  # <-- Change this to the Cell_counter you want to view
plot_target = '75dB'     # We are targeting the 75 dB Whitenoise trials
mname = 'MTH084'
ctype = 'D1'

baseline_sec = 1
recording_sec = 2
ws_fs = 20000            # <-- CRITICAL: Needed to calculate the baseline indices!

# 1. Grab the specific row for this cell from your WHITENOISE dataframe
cell_data = df_wn[df_wn['Cell_counter'] == target_cell_counter]


if is_excluded(mname, target_cell_counter):
    print(f"Cell {mname}_{target_cell_counter} is on the exclusion list — skipping.")
elif cell_data.empty:
    print(f"Cell {target_cell_counter} not found.")
else:
    cell_row = cell_data.iloc[0]
    
    # 2. Grab the 75dB trial list
    all_trials_to_plot = []
    
    if isinstance(cell_row[f'Vm_{plot_target}_all'], list):
        all_trials_to_plot.extend(cell_row[f'Vm_{plot_target}_all'])

    # 3. Plotting
    if len(all_trials_to_plot) == 0:
        print(f"No {plot_target} trials found for Cell {target_cell_counter}.")
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create X-axis time array based on the length of the first trial
        time_x = np.linspace(-baseline_sec, recording_sec, len(all_trials_to_plot[0]))
        
        # =========================================================
        # THE DELTA Vm CALCULATION (-0.2s to 0s)
        # =========================================================
        idx_start = int((baseline_sec - 0.2) * ws_fs)
        idx_end = int(baseline_sec * ws_fs)
        
        delta_trials = []
        
        # Process every individual trial
        for raw_trial in all_trials_to_plot:
            # Calculate the local baseline for this specific sweep
            baseline_mean = np.mean(raw_trial[idx_start:idx_end])
            
            # Subtract it to get pure Delta Vm
            delta_trace = raw_trial - baseline_mean
            delta_trials.append(delta_trace)
            
            # Plot the corrected trace as a thin, semi-transparent line
            ax.plot(time_x, delta_trace, color='k', alpha=0.1, linewidth=1)
        # =========================================================
            
        # Calculate and plot the grand mean over the CORRECTED trials
        grand_mean = np.mean(delta_trials, axis=0)
        ax.plot(time_x, grand_mean, color='black', linewidth=2.5, label=f'Mean (n={len(delta_trials)} trials)')
        
        # Formatting
        ax.axvline(0, color='k', linestyle='--', alpha=0.7)
        #ax.axhline(0, color='gray', linestyle=':', alpha=0.5) # Zero-line reference
        
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel('$\Delta$Vm (mV)', fontweight='bold')
        ax.set_title(f"{mname}_{target_cell_counter}_{ctype} - {plot_target} Trials", fontweight='bold')
        #ax.legend(frameon=False, loc='upper right')
        
        # Keep your specific limits
        ax.set_xlim(-0.2, 0.3)
        ax.set_ylim(-5, 15)
        sns.despine()
        plt.tight_layout()
        # Create a dynamic filename using your variables
        svg_filename = f"{mname}_Cell{target_cell_counter}_{ctype}_whitenoise_{plot_target}_n_{len(all_trials_to_plot)}.svg"
        svg_path = os.path.join(savedir,svg_filename)
        # Save the figure. transparent=True removes the white background box
        plt.savefig(svg_path, format='svg', transparent=True)
        print(f"Saved figure as: {svg_filename}")
        plt.show()


#%% =========================================================
# Spontaneous Movement (DLC Tracking & Vm Alignment)
# =========================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import h5py
from PyQt5.QtWidgets import QApplication, QFileDialog

# 1. Target Configuration
# Change these to match the cell and sweep you have DLC data for
target_cell = 2   
target_sweep = 'Whitenoise' # ['GoNoGo', 'Whitenoise', 'Chords']
mname = 'MTH084'
ctype = 'D1'

ws_fs = 20000
cam0_fs = 200
baseline_sec = 1.0
record_sec = 2.0
# Reuse the user-selected output directory from USER SETTINGS; fall back to the
# Desktop only if this cell is run standalone before base_savedir is defined.
savedir = base_savedir if 'base_savedir' in dir() \
    else r'C:\Users\maoting\OneDrive - NYU Langone Health\Desktop'
# ---------------------------------------------------------
# Step 1: Load and Process DLC Data
# ---------------------------------------------------------
app = QApplication.instance()
if app is None: app = QApplication([])

dlc_path, _ = QFileDialog.getOpenFileNames(None, "Select DLC Tracking File", "", "H5 Files (*.h5);;All Files (*.*)")

if not dlc_path:
    print("No DLC file selected. Exiting block.")
else:
    filename = dlc_path[0]
    print(f"Loading tracking data from: {filename}")

    with h5py.File(filename, 'r') as f:
        key = list(f.keys())
        
    df_dlc = pd.read_hdf(filename, key=key[0])

    # Kinematics processing (Whisker 1)
    shuffle_name = df_dlc.columns[0][0]
    w1 = df_dlc[shuffle_name]['Whisker_1'].copy()
    
    time_diff = 1 / cam0_fs
    w1['dt'] = time_diff
    w1['dx'] = w1['x'].diff()
    w1['dy'] = w1['y'].diff()
    w1['distance (pixels)'] = np.sqrt(w1['dx']**2 + w1['dy']**2).fillna(0)
    w1['Z-score_Distance'] = ((w1['distance (pixels)'] - w1['distance (pixels)'].mean()) / w1['distance (pixels)'].std(ddof=0)).fillna(0)

    # ---------------------------------------------------------
    # Step 2: Find Movement Onsets (Camera Frames)
    # ---------------------------------------------------------
    # (Using your updated filter function)
    def Movement_onset_filter(data=[], threshold=2, datatype='Z-score_Distance', fs=200, min_ITI=0.3, baseline=0.2, base_thres=0.2):
        index = []
        i = 0
        while i < len(data):
            i = i + 1 
            if i-1 < len(data) and data[datatype].iloc[i-1] > threshold:
                if i-1-(baseline*fs) >= 0:
                    i = int(i)
                    base = data[datatype].iloc[int(i-1-baseline*fs):i].mean()
                    if base < base_thres:
                        index.append(int(i-1))
                        i = i + int(min_ITI * fs) 
        return index

    move_frames_cam = Movement_onset_filter(
        data=w1, threshold=3, datatype='Z-score_Distance', 
        fs=cam0_fs, min_ITI=1, baseline=0.2, base_thres=0.2
    )

   # ---------------------------------------------------------
    # Step 3: Extract Ephys & Auto-Detect Sweep Type
    # ---------------------------------------------------------
    sweep_data = final_master_dataset[
        (final_master_dataset['Cell_counter'] == target_cell) &
        (final_master_dataset['Sweep_type'] == target_sweep)
    ]

    if is_excluded(mname, target_cell):
        print(f"Cell {mname}_{target_cell} is on the exclusion list — skipping.")
    elif sweep_data.empty:
        print(f"Error: Could not find Cell {target_cell}, Sweep {target_sweep} in master dataset.")
    else:
        sweep_row = sweep_data.iloc[0]
        raw_vm_array = sweep_row['Sweep_ws_Vm']
        sweep_type = sweep_row['Sweep_type']  
        
        print(f"Detected Sweep Type: {sweep_type}")
        
        sound_ws_indices = [] # Default to an empty list
        
        # Only attempt to decode Bonsai if the sweep type supports it AND data exists
        if sweep_type in ['GoNoGo', 'Whitenoise', 'Chords'] and sweep_row['Bonsai_StateTransitions'] is not None:
            # Decode Bonsai Data
            bonsai = sweep_row['Bonsai_StateTransitions'][0]
            bonsai['Id'] = decode_data(bonsai['Id'])
            bon_pd = pd.DataFrame(bonsai)
            
            # Extract the exact Wavesurfer indices where sounds played based on Sweep Type
            if sweep_type in ['GoNoGo', 'Chords']:
                sound_events = bon_pd[bon_pd['Id'].isin(['Go', 'NoGo', 'CatchTrial', 'Tone'])]
                sound_ws_indices = sound_events['Wavesurfer'].dropna().astype(float).values
            elif sweep_type == 'Whitenoise':
                valid_sounds = bon_pd.dropna(subset=['Sound'])
                sound_events = valid_sounds[valid_sounds['Sound'].isin([15, 16, 17, 18])]
                sound_ws_indices = sound_events['Wavesurfer'].dropna().astype(float).values
        else:
            print(f"Note: No Bonsai states for '{sweep_type}'. All movements will be treated as spontaneous.")

        # ---------------------------------------------------------
        # Step 4: Cross-Modal Alignment & Exclusion Filter
        # ---------------------------------------------------------
        ratio = ws_fs / cam0_fs  # 20000 / 200 = 100
        
        move_thres_ws = 0.3 * ws_fs       # 300 ms before sound
        res_max_thres_ws = 1 * ws_fs   # 150 ms after sound
        
        spontaneous_ws_indices = []
        
        for cam_frame in move_frames_cam:
            # Convert Camera Frame -> Wavesurfer Index
            move_ws_idx = cam_frame * ratio
            
            is_spontaneous = True
            for sound_idx in sound_ws_indices:
                forbidden_start = sound_idx - move_thres_ws
                forbidden_end = sound_idx + res_max_thres_ws
                
                # Collision detected!
                if forbidden_start <= move_ws_idx <= forbidden_end:
                    is_spontaneous = False
                    break 
                    
            if is_spontaneous:
                spontaneous_ws_indices.append(int(move_ws_idx))

        print(f"DLC Movements Detected: {len(move_frames_cam)} | Spontaneous (Untriggered): {len(spontaneous_ws_indices)}")

        # ---------------------------------------------------------
        # Step 5: Slice and Plot Spontaneous Vm (RAW)
        # ---------------------------------------------------------
        if len(spontaneous_ws_indices) == 0:
            print("No spontaneous movements found after filtering.")
        else:
            baseline_samples = int(baseline_sec * ws_fs)
            record_samples = int(record_sec * ws_fs)
            
            spontaneous_trials = []
            
            for ws_center in spontaneous_ws_indices:
                start_idx = ws_center - baseline_samples
                end_idx = ws_center + record_samples + 1
                
                if start_idx >= 0 and end_idx < len(raw_vm_array):
                    clip = raw_vm_array[start_idx:end_idx]
                    
                    # Simply append the raw trace directly
                    spontaneous_trials.append(clip)
            
            # --- PLOTTING ---
            fig, ax = plt.subplots(figsize=(8, 6))
            time_x = np.linspace(-baseline_sec, record_sec, len(spontaneous_trials[0]))
            
            for trial in spontaneous_trials:
                ax.plot(time_x, trial, color='k', alpha=0.15, linewidth=1)
                
            grand_mean = np.mean(spontaneous_trials, axis=0)
            ax.plot(time_x, grand_mean, color='k', linewidth=2.5, label=f'Mean (n={len(spontaneous_trials)})')
            
            ax.axvline(0, color='k', linestyle='--', alpha=0.7, label='Movement Onset')
            
            ax.set_xlabel('Time from Movement (s)', fontweight='bold')
            ax.set_ylabel('Vm (mV)', fontweight='bold')  # Updated label
            ax.set_title(f"{mname}_{target_cell}_{ctype} - Spontaneous Whisker Movement", fontweight='bold')
            #ax.legend(frameon=False, loc='upper right')
            
            # Zoom to the critical window around the movement
            ax.set_xlim(-0.2, 0.3) 
            ax.set_ylim(-71, -63)  # You may want to adjust this for raw Vm ranges!
            
            sns.despine()
            plt.tight_layout()
            # Create a dynamic filename using your variables
            svg_filename = f"{mname}_Cell{target_cell}_{ctype}_movement_onset_n_{len(spontaneous_ws_indices)}.svg"
            svg_path = os.path.join(savedir,svg_filename)
        
            # Save the figure. transparent=True removes the white background box
            plt.savefig(svg_path, format='svg', transparent=True)
            print(f"Saved figure as: {svg_filename}")
            plt.show()
#%%
# =========================================================
# PyQtGraph: Interactive Full Sweep Alignment
# =========================================================

# 1. Ensure a Qt application instance exists
app = QApplication.instance()
if app is None:
    app = QApplication([])

# 2. Create the main interactive window
win = pg.GraphicsLayoutWidget(show=True, title=f"Sweep Overview: {mname} Cell {target_cell}")
win.resize(1200, 800)
win.setBackground('w') # Set background to white for a cleaner look

# 3. Create True Time Arrays (in seconds)
time_ws = np.arange(len(raw_vm_array)) / ws_fs
time_cam = np.arange(len(w1)) / cam0_fs

# ---------------------------------------------------------
# TOP PLOT: Raw Vm Trace
# ---------------------------------------------------------
p1 = win.addPlot(row=0, col=0, title="<b>Raw Vm Trace</b>")
p1.setLabel('left', 'Vm', units='V') # PyQtGraph auto-scales to mV if you pass V, so labeling is tricky. Let's stick to literal units.
p1.setLabel('left', 'Vm (mV)')
p1.showGrid(x=True, y=True, alpha=0.3)

# Enable auto-downsampling for lightning-fast panning on 20kHz data
p1.setClipToView(True)
p1.setDownsampling(mode='peak', auto=True) 

# Plot the Vm (Black line)
p1.plot(time_ws, raw_vm_array, pen=pg.mkPen('k', width=1))

# Add Legend to Top Plot
legend = p1.addLegend(offset=(10, 10))
# Create invisible dummy lines just for the legend labels
legend.addItem(pg.PlotDataItem(pen=pg.mkPen('r', width=2, style=Qt.DashLine)), 'Tone Delivered')
legend.addItem(pg.PlotDataItem(pen=pg.mkPen('g', width=2)), 'DLC Movement Onset')

# ---------------------------------------------------------
# BOTTOM PLOT: DLC Whisker Kinematics
# ---------------------------------------------------------
p2 = win.addPlot(row=1, col=0, title="<b>Whisker Kinematics</b>")
p2.setLabel('left', 'Speed', units='Z-Score')
p2.setLabel('bottom', 'Time', units='s')
p2.showGrid(x=True, y=True, alpha=0.3)

# Link the X-axis of the bottom plot to the top plot!
p2.setXLink(p1)

# Plot the DLC Data (Blue line). Must convert pandas column to numpy array!
dlc_array = w1['Z-score_Distance'].to_numpy()
p2.plot(time_cam, dlc_array, pen=pg.mkPen((0, 114, 189), width=1.5)) # MATLAB Blue

# Add the horizontal movement threshold line
thresh_line = pg.InfiniteLine(pos=4, angle=0, pen=pg.mkPen('gray', style=Qt.DashLine))
p2.addItem(thresh_line)

# ---------------------------------------------------------
# OVERLAYS: Add Vertical Lines for Tones and Movements
# ---------------------------------------------------------
# Add Tones (Red Dashed Lines)
for s_idx in sound_ws_indices:
    tone_sec = s_idx / ws_fs
    line_top = pg.InfiniteLine(pos=tone_sec, angle=90, pen=pg.mkPen('r', width=1.5, style=Qt.DashLine))
    line_bot = pg.InfiniteLine(pos=tone_sec, angle=90, pen=pg.mkPen('r', width=1.5, style=Qt.DashLine))
    p1.addItem(line_top)
    p2.addItem(line_bot)

# Add Movements (Green Solid Lines)
for m_frame in move_frames_cam:
    move_sec = m_frame / cam0_fs
    line_top = pg.InfiniteLine(pos=move_sec, angle=90, pen=pg.mkPen('g', width=1.5))
    line_bot = pg.InfiniteLine(pos=move_sec, angle=90, pen=pg.mkPen('g', width=1.5))
    p1.addItem(line_top)
    p2.addItem(line_bot)

# ---------------------------------------------------------
# Execution
# ---------------------------------------------------------
# Ensure both plots start fully zoomed out to the data limits
p1.autoRange()

# Run the PyQtGraph event loop
pg.exec()
#%% The first lick
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def align_to_first_response_lick(vm_trials, lfp_trials, lick_trials, fs, tone_baseline_sec=1.0, response_window_sec=1.0, pre_lick_sec=0.5, post_lick_sec=1.0, threshold=0.2):
    """
    Finds the first lick (> 0.2V) ONLY within the designated response window following the tone.
    Extracts a new window of data centered exactly on that specific lick.
    """
    aligned_vm = []
    aligned_lfp = []
    aligned_lick = []
    
    # Calculate slice sizes
    pre_samples = int(pre_lick_sec * fs)
    post_samples = int(post_lick_sec * fs)

    # Calculate exact array indices for the Tone and the end of the Response Window
    tone_idx = int(tone_baseline_sec * fs)
    window_end_idx = int((tone_baseline_sec + response_window_sec) * fs)

    for i in range(len(lick_trials)):
        lick_trace = lick_trials[i]
        vm_trace = vm_trials[i]
        
        has_lfp = len(lfp_trials) > 0 and len(lfp_trials[i]) > 0
        lfp_trace = lfp_trials[i] if has_lfp else []

        # ---------------------------------------------------------
        # CRITICAL FIX: Only look for licks inside the response window!
        # ---------------------------------------------------------
        valid_lick_window = lick_trace[tone_idx:window_end_idx]
        
        # Find threshold crossings within this specific window
        crossings = np.where(np.array(valid_lick_window) >= threshold)[0]

        # If a lick occurred in the valid window
        if len(crossings) > 0:
            # Map the local window index back to the true index in the full trace
            first_lick_idx = tone_idx + crossings[0]

            # Safety check: Ensure the slice won't go out of bounds
            if (first_lick_idx - pre_samples >= 0) and (first_lick_idx + post_samples < len(lick_trace)):

                aligned_vm.append(vm_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])
                aligned_lick.append(lick_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])

                if has_lfp:
                    aligned_lfp.append(lfp_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])

    return aligned_vm, aligned_lfp, aligned_lick
#%%
import numpy as np
import pyqtgraph as pg
import matplotlib.pyplot as plt
import seaborn as sns
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
import pandas as pd

# =========================================================
# Lick-Aligned Plotting: Matplotlib (Vm) + PyQtGraph (Preview)
# =========================================================
target_cell = 2        # <-- Change this to the Cell you want to view
target_outcome = 'Hit' # Options: 'Hit', 'CatchHit'
mname = 'MTH084'
ctype = 'D1'

ws_fs = 20000
pre_lick = 0.5  
post_lick = 1.0 

# --- 1. Extract the Data (Assuming final_master_dataset exists) ---
sweep_data = final_master_dataset[
    (final_master_dataset['Cell_counter'] == target_cell) &
    (final_master_dataset['Sweep_type'] == 'GoNoGo')
]

if is_excluded(mname, target_cell):
    print(f"Cell {mname}_{target_cell} is on the exclusion list — skipping.")
elif sweep_data.empty:
    print(f"Error: No GoNoGo sweeps found for Cell {target_cell}.")
else:
    sweep_row = sweep_data.iloc[0]
    trimmedtime = sweep_row['Trimmed_time']
    vm = sweep_row['Sweep_ws_Vm']
    lfp = sweep_row['Sweep_ws_LFP']
    lick = sweep_row['Sweep_ws_licks']
    
    ws_data = {'Vm': vm, 'LFP': lfp, 'Licks': lick} if isinstance(lfp, (list, np.ndarray)) else {'Vm': vm, 'Licks': lick}
        
    bonsai = sweep_row['Bonsai_StateTransitions'][0]
    bonsai['Id'] = decode_data(bonsai['Id'])
    bon_pd = pd.DataFrame(bonsai)

    print(f"Extracting Go/NoGo epochs for Cell {target_cell}...")
    epochs = extract_trial_epochs(
        ws_data=ws_data, timeframe=[trimmedtime[0], trimmedtime[1]],
        result_dict=bon_pd, sampling_rate=ws_fs, baseline=1.0, record=2.0
    )

    # --- 2. Align to the First Response Lick ---
    vm_aligned, lfp_aligned, lick_aligned = align_to_first_response_lick(
        vm_trials=epochs[target_outcome]['vm'], 
        lfp_trials=epochs[target_outcome].get('lfp', []), 
        lick_trials=epochs[target_outcome]['lick'], 
        fs=ws_fs, tone_baseline_sec=1.0, response_window_sec=1.0,     
        pre_lick_sec=pre_lick, post_lick_sec=post_lick, threshold=0.2          
    )

    if len(vm_aligned) == 0:
        print(f"No valid '{target_outcome}' licks found.")
    else:
        time_x = np.linspace(-pre_lick, post_lick, len(vm_aligned[0]))
        has_lfp = len(lfp_aligned) > 0

        # Calculate Grand Mean without baseline subtraction
        grand_mean_vm = np.mean(vm_aligned, axis=0)

        # =========================================================
        # OUTPUT 1: Matplotlib (Publication-Ready Vm Only)
        # =========================================================
        fig, ax_vm = plt.subplots(figsize=(8, 6))
        
        # Plot Individual Raw Trials
        for trial in vm_aligned:
            ax_vm.plot(time_x, trial, color='k', alpha=0.15, linewidth=1)
            
        # Plot Grand Mean
        ax_vm.plot(time_x, grand_mean_vm, color='k', linewidth=2.5, label=f'Mean (n={len(vm_aligned)})')
        
        # Formatting
        ax_vm.axvline(0, color='black', linestyle='--', alpha=0.8, label='First Lick')
        
        ax_vm.set_ylabel('Vm (mV)', fontweight='bold')
        ax_vm.set_xlabel('Time from First Lick (s)', fontweight='bold')
        ax_vm.set_title(f"{mname}_{target_cell}_{ctype} - Vm Aligned to Lick", fontweight='bold')
        #ax_vm.legend(frameon=False, loc='upper right')
        
        ax_vm.set_xlim(-0.2, 0.3) # Zoom to the action
        ax_vm.set_ylim(-72, -64) # Commented out: adjust based on your cell's actual resting potential!
        sns.despine()
        plt.tight_layout()
        # Create a dynamic filename using your variables
        svg_filename = f"{mname}_Cell{target_cell}_{ctype}_{target_outcome}_firstlick_n_{len(vm_aligned)}.svg"
        svg_path = os.path.join(savedir,svg_filename)
    
        # Save the figure. transparent=True removes the white background box
        plt.savefig(svg_path, format='svg', transparent=True)
        print(f"Saved figure as: {svg_filename}")
        # We use block=False so the script continues and launches PyQtGraph immediately
        plt.show(block=False) 

        # =========================================================
        # OUTPUT 2: PyQtGraph (Interactive Multi-Panel Preview)
        # =========================================================
        app = QApplication.instance()
        if app is None: app = QApplication([])

        win_multi = pg.GraphicsLayoutWidget(show=True, title=f"Alignment Preview - Cell {target_cell}")
        win_multi.resize(1000, 800)
        win_multi.setBackground('w')

        # --- Vm Panel ---
        p_vm = win_multi.addPlot(row=0, col=0, title=f"<b>Vm ({target_outcome} Trials)</b>")
        p_vm.setLabel('left', 'Vm (mV)')
        p_vm.showGrid(x=True, y=True, alpha=0.3)
        p_vm.setClipToView(True); p_vm.setDownsampling(mode='peak', auto=True)

        for trial in vm_aligned:
            p_vm.plot(time_x, trial, pen=pg.mkPen(color=(0, 0, 0, 40), width=1)) 
        p_vm.plot(time_x, grand_mean_vm, pen=pg.mkPen('r', width=2.5))
        p_vm.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', style=Qt.DashLine)))

        # --- LFP Panel ---
        if has_lfp:
            p_lfp = win_multi.addPlot(row=1, col=0, title="<b>LFP</b>")
            p_lfp.setLabel('left', 'LFP (µV)')
            p_lfp.setXLink(p_vm)
            p_lfp.showGrid(x=True, y=True, alpha=0.3)
            p_lfp.setClipToView(True); p_lfp.setDownsampling(mode='peak', auto=True)

            for trial in lfp_aligned:
                p_lfp.plot(time_x, trial, pen=pg.mkPen(color=(0, 0, 0, 40), width=1))
            p_lfp.plot(time_x, np.mean(lfp_aligned, axis=0), pen=pg.mkPen('k', width=2.5))
            p_lfp.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', style=Qt.DashLine)))

        # --- Lick Sensor Panel ---
        p_lick = win_multi.addPlot(row=2 if has_lfp else 1, col=0, title="<b>Lick Sensor</b>")
        p_lick.setLabel('left', 'Sensor (V)')
        p_lick.setLabel('bottom', 'Time from First Lick (s)')
        p_lick.setXLink(p_vm)
        p_lick.showGrid(x=True, y=True, alpha=0.3)

        for trial in lick_aligned:
            p_lick.plot(time_x, trial, pen=pg.mkPen(color=(230, 171, 2, 70), width=1)) 
        p_lick.plot(time_x, np.mean(lick_aligned, axis=0), pen=pg.mkPen('k', width=2.5))
        p_lick.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', style=Qt.DashLine)))
        p_lick.addItem(pg.InfiniteLine(pos=0.2, angle=0, pen=pg.mkPen('gray', style=Qt.DashLine)))

        # Execute PyQtGraph
        pg.exec()


      
#%% Intrinsic property analysis
# 1. Filter for Characterization sweeps ONCE for the whole dataset
char_data = final_master_dataset.loc[(final_master_dataset['Sweep_type'] == 'Characterization') &
                                     (final_master_dataset['AP_threshold_mV'].isna() == False)].reset_index(drop=True)
char_data = apply_exclusions(char_data, label='Intrinsic property analysis')
#c_group = char_data[''].groupby(['Cell_type', 'Group']).mean()
intrinsic_key = ['Rheobase_pA','AP_1_2_width_ms','Resting_Membrane_Potential_mV','Membrane_Resistance_MΩ','AP_peak_mV', 
                  'AP_threshold_mV','Amplitude_mV','Peak_upstroke_mV_ms','Peak_downstroke_mV_ms', 'Voltage_Sag_mV']
group = char_data['Group'].drop_duplicates().to_numpy()

cin = char_data.loc[char_data['Cell_type']=='CIN']


sns.set_theme(style="ticks", context="talk")
fig, ax = plt.subplots(figsize=(10, 6))

# Define a color palette for the behavioral groups
#palette = {'': '#2ca02c', 'NoGo': '#d62728'}

# A. Plot the Raw Data Scatter
# dodge=True separates the behavior groups side-by-side
sns.stripplot(
    data=char_data,
    x='Group',
    y='AP_1_2_width_ms',
    hue='Cell_type',
    #palette=palette,
    dodge=True,
    alpha=0.3,         # Make points transparent so the mean stands out
    jitter=0.2,        # Spread points horizontally to prevent overlap
    zorder=1,          # Push points to the background layer
    legend=False,      # Hide legend here to prevent duplicates
    ax=ax
    )

# B. Plot the Mean and SEM
# errorbar=('se', 1) automatically calculates the Standard Error of the Mean
sns.pointplot(
    data=char_data,
    x='Group',
    y='AP_1_2_width_ms',
    hue='Cell_type',
    #palette=palette,
    dodge=0.53,        # Align the means with the dodged scatter points
    errorbar=('se', 1), 
    capsize=0.1,       # Add horizontal caps to the error bars
    markers='D',       # Use a diamond marker for the mean
    linestyle='none',  # Do not connect means across different cell types
    err_kws={'linewidth': 2.5}, # Thicken the error bars
    zorder=2,          # Pull the mean/SEM to the foreground layer
    ax=ax
    )

# ---------------------------------------------------------
# 3. Formatting and Cleanup
# ---------------------------------------------------------
#ax.set_title('Firing Rates by Cell Type and Behavioral Outcome', pad=20, fontweight='bold')
ax.set_xlabel('Group', fontweight='bold')
ax.set_ylabel('AP_1_2_width_ms', fontweight='bold')

# Clean up the legend
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, title='Cell_type', frameon=False, 
          bbox_to_anchor=(1.05, 1), loc='upper left')

sns.despine() # Remove top and right borders for a cleaner look
plt.tight_layout()

plt.show()

#%%

for key in intrinsic_key:
    c_group = char_data.groupby(['Cell_type', 'Group'])[key]
    sns.set_theme(style="ticks", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Define a color palette for the behavioral groups
    palette = {'': '#2ca02c', 'NoGo': '#d62728'}
    
    # A. Plot the Raw Data Scatter
    # dodge=True separates the behavior groups side-by-side
    sns.stripplot(
        data=df,
        x='Cell_Type',
        y='Firing_Rate',
        hue='Behavioral_Group',
        palette=palette,
        dodge=True,
        alpha=0.3,         # Make points transparent so the mean stands out
        jitter=0.2,        # Spread points horizontally to prevent overlap
        zorder=1,          # Push points to the background layer
        legend=False,      # Hide legend here to prevent duplicates
        ax=ax
        )
    
    # B. Plot the Mean and SEM
    # errorbar=('se', 1) automatically calculates the Standard Error of the Mean
    sns.pointplot(
        data=df,
        x='Cell_Type',
        y='Firing_Rate',
        hue='Behavioral_Group',
        palette=palette,
        dodge=0.53,        # Align the means with the dodged scatter points
        errorbar=('se', 1), 
        capsize=0.1,       # Add horizontal caps to the error bars
        markers='D',       # Use a diamond marker for the mean
        linestyle='none',  # Do not connect means across different cell types
        err_kws={'linewidth': 2.5}, # Thicken the error bars
        zorder=2,          # Pull the mean/SEM to the foreground layer
        ax=ax
        )

    # ---------------------------------------------------------
    # 3. Formatting and Cleanup
    # ---------------------------------------------------------
    ax.set_title('Firing Rates by Cell Type and Behavioral Outcome', pad=20, fontweight='bold')
    ax.set_xlabel('Cell Type', fontweight='bold')
    ax.set_ylabel('Firing Rate (Hz)', fontweight='bold')
    
    # Clean up the legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, title='Behavioral Group', frameon=False, 
              bbox_to_anchor=(1.05, 1), loc='upper left')
    
    sns.despine() # Remove top and right borders for a cleaner look
    plt.tight_layout()
    
    plt.show()
    
# 2. Group by your two categories and grab the last row for each group
# This automatically drops any empty combinations so it never crashes!
c_group = char_data.groupby(['Cell_type', 'Group'])
for index, row in c_group:
    print(row)
    c = row['Cell_type']
    g = row['Group']
    
    # c_g_data is a Series containing your dictionaries
    c_g_data = char_data.loc[(char_data['Cell_type']==c) & (char_data['Group']==g)]
    c_g_fillna = c_g_data.loc[c_g_data['AP_threshold_mV'].isna() == False].reset_index(drop=True)
    
    meta_files = {}
    
    
    
    
    for key in dataset.keys():
        if key in meta_files:
            dataset[key].append(meta_files[key])
        else:
            dataset[key].append(None)
    
    # Loop directly through the dictionaries in that Series
    intrinsic = {}
    for keys in intrinsic_list:
        if keys not in dataset:
            dataset[keys] = []
    for my_dict in c_g_fillna['Intrinsic_property']:
        # my_dict is the actual dictionary! We just grab the key from it.
        data = my_dict['Intrinsic_property']
        for keys in intrinsic_list:
            dataset[keys] = []
        print(data)
        




#%%
ind_figure = True
for h5_filename in h5filepath:
    my_data = load_h5_to_dict(h5_filename)
    my_data_pd = h5_dict_pd(my_data)
    path = os.path.dirname(h5_filename)
    del my_data
    # Basic information
    sampling_rate = my_data_pd['Sweep_ws_sampling_rate'][0]
    m_id = my_data_pd['Mouse_ID'][0]
    group = my_data_pd['Group'][0]
    sex = my_data_pd['Mouse_sex'][0]
    treat = my_data_pd['Treatment'][0]
    admin = my_data_pd['Administration'][0]
    dose = my_data_pd['Dose'][0]
    # Create a folder for saving of individual data
    foldername = m_id + '_Analyzed_Data'
    pathtosave = os.path.join(path,foldername)
    if not os.path.exists(pathtosave):
        os.makedirs(pathtosave)
    # Go/NoGo
    chara_data = my_data_pd.loc[my_data_pd['Sweep_type']=='GoNoGo']
    chara_data = apply_exclusions(chara_data, label=f'Per-mouse figures: {m_id}')
    cell_id = chara_data['Cell_counter'].drop_duplicates()
    # Data trimmer for behaviors
    # Preview all behavior wavesurfer data
    for cell in cell_id:
        cell_datafram = chara_data.loc[chara_data['Cell_counter']==int(cell)].reset_index(drop=True)
        cell_type = cell_datafram['Cell_type'][0]
        for sweep in cell_datafram['Sweep_counter']:
            cell_data = cell_datafram.loc[cell_datafram['Sweep_counter']==sweep].reset_index(drop=True)
            if ", " in cell_data['Brain_Region'][0]:
                brain_vm = cell_data['Brain_Region'][0].split(', ')[0][2:-1]
                brain_lfp = cell_data['Brain_Region'][0].split(', ')[1][1:-2]
                lfp = cell_data['Sweep_ws_LFP'][0]
            else:
                brain_vm = cell_data['Brain_Region'][0][2:-2]
            vm = cell_data['Sweep_ws_Vm'][0]
            lick = cell_data['Sweep_ws_licks'][0]
            try:
                lfp
            except NameError:
                ws_data = {'Vm':vm,
                           'Licks':lick}
            else:
                ws_data = {'Vm':vm,
                           'LFP':lfp,
                           'Licks':lick}
            bon = cell_datafram['Bonsai_StateTransitions'][0][0]
            bon_id = decode_data(bon['Id'])
            bon['Id'] = bon_id
            bon_pd = pd.DataFrame(bon)
            bon_noiti = bon_pd.loc[(bon_pd['Id'] == 'Go') | (bon_pd['Id'] == 'NoGo') | (bon_pd['Id'] == 'CatchTrial') ].reset_index(drop=True)
            tone_dict = {29:'5.6 kHz',
                         30:'11 kHz',
                         31:'No tone'}
            cam0_fs = 200
            cam1_fs = 60
            ws_fs = 2*10e3
            timeframe = cell_data['Trimmed_time'][0]
            baseline = 1
            recording = 2
            # Aligned to Tone
            epochs = extract_trial_epochs(ws_data=ws_data,
                timeframe = [timeframe[0],timeframe[1]],
                result_dict=bon_pd, 
                sampling_rate=ws_fs, 
                baseline=baseline, 
                record=recording
                )
            time_list ={'Short':[-0.2,0.3],
                        'Long':[-0.5,1]}
            hit_rate = len(epochs['Hit']['vm'])/np.sum(len(epochs['Hit']['vm'])+len(epochs['Miss']['vm']))
            catch_hit_rate = len(epochs['CatchHit']['vm'])/np.sum(len(epochs['CatchHit']['vm'])+len(epochs['CatchMiss']['vm']))
            if group == 'GoNoGo_expert' or group == 'Go_expert':
                false_rate = len(epochs['Timeout']['vm'])/np.sum(len(epochs['Timeout']['vm'])+len(epochs['CorrectRejection']['vm']))
            else:
                false_rate = np.nan
                
            
            
            
            
            # Preview data to check if
            hit_vm = epochs['Hit']['vm']
            miss_vm = epochs['Miss']['vm']
            hit_lfp = epochs['Hit']['lfp']
            miss_lfp = epochs['Miss']['lfp']
            go = {'vm':hit_vm+miss_vm,
                  'lfp':hit_lfp+miss_lfp}
            catch_hit_vm = epochs['CatchHit']['vm']
            catch_miss_vm = epochs['CatchMiss']['vm']
            catch_hit_lfp = epochs['CatchHit']['lfp']
            catch_miss_lfp = epochs['CatchMiss']['lfp']
            catch = {'vm':catch_hit_vm+catch_miss_vm,
                     'lfp':catch_hit_lfp+catch_miss_lfp}
            if group == 'GoNoGo_expert' or group == 'Go_expert':
                timeout_vm = epochs['Timeout']['vm']
                correct_rej_vm = epochs['CorrectRejection']['vm']
                timeout_lfp = epochs['Timeout']['lfp']
                correct_rej_lfp = epochs['CorrectRejection']['lfp']
                nogo = {'vm':timeout_vm+correct_rej_vm,
                        'lfp':timeout_lfp+correct_rej_lfp}
                t_group = {'Go':go,
                           'NoGo':nogo,
                           'Catch':catch}
            else:
                t_group = {'Go':go,
                           'Catch':catch}
            if ind_figure == True:
                plt.ioff()
                dataplotting(data_dict=epochs, m_id=m_id, cell=cell, cell_type=cell_type, path=pathtosave, timerange=time_list, sweep=sweep)
                dataplotting(data_dict=t_group, m_id=m_id, cell=cell, cell_type=cell_type, path=pathtosave, timerange=time_list, sweep=sweep)
            dt_ms = 1000 / ws_fs
            # Total go, nogo, and catch trial analysis
            # Analyze Go-responsive, Go-non-responsive, NoGo-responsive, NoGo-non-responsive Neurons
            # early slope
            slope = []
            dvm_early = []
            dvm_mid = []
            dvm_late = []
            ap_hist = []
            for b_group in t_group:
                for r_group in t_group[b_group]:
                    if r_group == 'vm':
                        data = t_group[b_group][r_group]
                        time = np.arange(len(data[0]))*1000 / ws_fs - baseline*1000
                        time_base = np.where((time >= -200) & (time <=0 ))[0]
                        slope_range = np.where((time >= 20) & (time <=30 ))[0]
                        dvm_early_range = np.where((time >= 20) & (time <=50 ))[0]
                        dvm_mid_range = np.where((time >= 50) & (time <=250 ))[0]
                        dvm_late_range = np.where((time >= 250) & (time <=1000 ))[0]
                        time_spike_index = np.where((time >= -200) & (time <=1000 ))[0]
                        data_normalized = []
                        ap_rate = []
                        for data_trial in data:
                            trial_mean = np.mean(data_trial[time_base])
                            ap_index = find_ap_peaks(v_data=data_trial, sampling_rate=ws_fs, cell_type=cell_type, custom_threshold=None)
                            ap_rate_his = []
                            if ap_index.size == 0:
                                ap_rate_his = np.zeros(24)
                            else:
                                ap_times = time[ap_index]
                                ap_base_mask = (ap_times >= -200) & (ap_times < 0)
                                ap_rate_base = len(ap_times[ap_base_mask]) / 0.2
                                ap_record_mask = ap_times <= 0
                                ap_rate_record = len(ap_times[ap_record_mask]) / 1
                                period_start = -200
                                period_end = 1000
                                period_step = 50
                                
                                while period_start < period_end:
                                    count_mask = (ap_times >= period_start) & (ap_times < period_start+period_step)
                                    rate = len(ap_times[count_mask]) / (period_step/1000)
                                    ap_rate_his.append(rate)
                                    period_start += period_step
                            data_normalized.append(data_trial-trial_mean)
                            ap_rate.append(ap_rate_his)
                        ap_hist.append(np.mean(ap_rate,axis=0))
                        data_mean = np.mean(data_normalized,axis=0)
                        base_mean = np.mean(data_mean[time_base])
                        vm_early_s = data_mean[slope_range]  #
                        vm_slope = np.gradient(vm_early_s) / dt_ms
                        slope_mean = np.mean(vm_slope)
                        slope.append(slope_mean)
                        if slope_mean >= 0:
                            dvm_e = max(data_mean[dvm_early_range]) - base_mean
                        else:
                            dvm_e = min(data_mean[dvm_early_range]) - base_mean
                        dvm_m = np.mean(data_mean[dvm_mid_range]) - base_mean
                        dvm_l = np.mean(data_mean[dvm_late_range]) - base_mean
                        dvm_early.append(dvm_e)
                        dvm_mid.append(dvm_m)
                        dvm_late.append(dvm_l)
                        
                    elif r_group == 'lfp':
                        continue
                #meta.append([slope,dvm_early,dvm_mid,dvm_late,ap_hist])
plt.ion()      
#%%            
            # Go-Hit vs Miss, NoGo-correct, timeout
            
            # raw trace for demo
            
            # --- Process GO Trials (Hit + Miss) ---
            go_vm, total_go_trial, go_vm_mean = combine_and_average(hit_vm, miss_vm)
                
            # --- Process NOGO Trials (Timeout + Correct Rejection) ---
            nogo_vm, total_nogo_trial, nogo_vm_mean = combine_and_average(timeout_vm, correct_rej_vm)
                
            # --- Process CATCH Trials (CatchHit + CatchMiss) ---
            catch_vm, total_catch_trial, catch_vm_mean = combine_and_average(catch_hit_vm, catch_miss_vm)
            



            # --- Process GO Trials (Hit + Miss) ---
            go_lfp, total_go_trial, go_lfp_mean = combine_and_average(hit_lfp, miss_lfp)
                
            # --- Process NOGO Trials (Timeout + Correct Rejection) ---
            nogo_lfp, total_nogo_trial, nogo_lfp_mean = combine_and_average(timeout_lfp, correct_rej_lfp)
                
            # --- Process CATCH Trials (CatchHit + CatchMiss) ---
            catch_lfp, total_catch_trial, catch_lfp_mean = combine_and_average(catch_hit_lfp, catch_miss_lfp)
            meta_files = {'Vm_aligned_to_Gotone':go_vm_mean,
                          'LFP_aligned_to_Gotone':go_lfp_mean,
                          'Vm_aligned_to_NoGotone':nogo_vm_mean,
                          'LFP_aligned_to_NoGotone':nogo_lfp_mean,
                          'Vm_aligned_to_Catchtone':catch_vm_mean,
                          'LFP_aligned_to_Catchtone':catch_lfp_mean}
            # 1. Generate the X-axis (Time) based on your sample rate
            
            win = pg.GraphicsLayoutWidget(show=True, title='Vm_aligned_to_Gotone')
            time_x = np.arange(len(meta_files['Vm_aligned_to_Gotone'])) / ws_fs - 0.5
            
            # Create first plot
            p1 = win.addPlot(row=0, col=0)
            p1.plot(time_x, meta_files['Vm_aligned_to_Gotone'], title="Vm", pen='b')
            p1.setLabel('left', 'Vm (mV)') # Update units as needed
            p1.setLabel('bottom', 'Time', units='s')
            p1.showGrid(x=True, y=True)
            
            # Add another plot in the same row
            win.nextRow()
            p2 = win.addPlot(row=1, col=0, colspan=2)
            p2.plot(time_x, meta_files['LFP_aligned_to_Gotone'], title="LFP", pen='b')
            p2.setLabel('left', 'LFP (uV)') # Update units as needed
            p2.setLabel('bottom', 'Time', units='s')
            p2.showGrid(x=True, y=True)
            win.show()
            app.exec_()
        
        # 1. Initialize new columns dynamically if they don't exist yet
        for key in meta_files.keys():
            if key not in dataset:
                dataset[key] = [None] * len(dataset['Cell_counter'])

        # 2. --- UPDATE EXISTING ROWS (GoNoGo) ---
        for idx, c in enumerate(dataset['Cell_counter']):
            # ADDED: Check Mouse_ID so we only update this specific mouse's cell
            if c == cell and dataset['Mouse_ID'][idx] == m_id:
                for key in meta_files.keys():
                    dataset[key][idx] = meta_files[key]
# Determine if cell was responsive by whitenoise or chords
        
#del my_data, my_data_for_pandas, my_data_pd     
#del vm_merged, vm_data, current, cur_merged       
#%%     
df = pd.DataFrame(dataset)

go_vm_d1 = df.loc[df['Cell_type'] == 'D1']['Vm_aligned_to_Gotone']
go_vm_d2 = df.loc[df['Cell_type'] == 'D2']['Vm_aligned_to_Gotone']
nogo_vm_d1 = df.loc[df['Cell_type'] == 'D1']['Vm_aligned_to_NoGotone']
nogo_vm_d2 = df.loc[df['Cell_type'] == 'D2']['Vm_aligned_to_NoGotone']
catch_vm_d1 = df.loc[df['Cell_type'] == 'D1']['Vm_aligned_to_Catchtone']
catch_vm_d2 = df.loc[df['Cell_type'] == 'D2']['Vm_aligned_to_Catchtone']

go_vm_means = df.groupby('Cell_type')['Vm_aligned_to_Gotone'].mean()
nogo_vm_means = df.groupby('Cell_type')['Vm_aligned_to_NoGotone'].mean()
catch_vm_means = df.groupby('Cell_type')['Vm_aligned_to_Catchtone'].mean()


# 1. Check how many D1 and D2 cells are actually in the DataFrame
print("Cell Counts:")
print(df['Cell_type'].value_counts())

# 2. Extract the D1 arrays specifically to look at them
d1_arrays = df.loc[df['Cell_type'] == 'D1']['Vm_aligned_to_Gotone'].tolist()

print(f"\nNumber of D1 arrays collected: {len(d1_arrays)}")

# 3. If there is more than 1 array, check if they are identical
if len(d1_arrays) > 1:
    are_identical = np.array_equal(d1_arrays[0], d1_arrays[1])
    print(f"Are the first two D1 arrays exact duplicates? {are_identical}")

def safe_sem(array_series):
    # 1. Filter out the NaNs and empty arrays (keep only arrays with actual trace data)
    valid_arrays = [arr for arr in array_series if isinstance(arr, np.ndarray) and np.size(arr) > 100]
    
    # 2. If we don't have enough valid cells to calculate an error bar, return an empty trace
    if len(valid_arrays) < 2:
        return np.zeros(10001) # Returns a flat line if SEM is impossible
        
    # 3. Stack the clean arrays and calculate SEM
    stacked = np.vstack(valid_arrays)
    return stats.sem(stacked, axis=0)

# Calculate your SEMs!
go_vm_sems = df.groupby('Cell_type')['Vm_aligned_to_Gotone'].apply(safe_sem)
nogo_vm_sems = df.groupby('Cell_type')['Vm_aligned_to_NoGotone'].apply(safe_sem)
catch_vm_sems = df.groupby('Cell_type')['Vm_aligned_to_Catchtone'].apply(safe_sem)

time = np.arange(len(go_vm_means['D1'])) /sampling_rate - 0.2

plt.figure(figsize=(10, 6))

# Set up some colors so D1 and D2 look distinct
colors = {'D1': '#1f77b4', 'D2': '#ff7f0e', 'Undetermined': 'gray'}

# 2. Loop through the groups and plot the continuous traces
for cell_type in go_vm_means.index:
    mean_trace = go_vm_means[cell_type]
    sem_trace = go_vm_sems[cell_type]
    
    color = colors.get(cell_type, 'black')
    
    # Plot the solid mean line
    plt.plot(time, mean_trace, color=color, label=f'{cell_type} Mean')
    
    # Plot the shaded SEM error bar region around the line
    plt.fill_between(time, 
                     mean_trace - sem_trace, 
                     mean_trace + sem_trace, 
                     color=color, alpha=0.3) # alpha=0.3 makes it perfectly transparent

# 3. Add details
plt.title('Go')
plt.fill_between((0,0.1), -5, 10, color='gray',alpha=0.2)
plt.ylim(-5,10)
plt.xlabel('Time (s)')
plt.ylabel('Vm (mV)')
plt.legend()
plt.tight_layout()
plt.show()
#%%





# 2. Set up the figure
plt.figure(figsize=(8, 6))

# 3. Plot the raw data points from your DataFrame
sns.stripplot(
    data=df, 
    x='Cell_type', 
    y='Membrane_Resistance_MΩ',
    color='gray', 
    alpha=0.6, 
    jitter=True, 
    size=7,        # Slightly larger dots
    zorder=1
)

# 4. Plot the Mean (I set this to a wide horizontal bar for a modern look)
sns.pointplot(
    data=df, 
    x='Cell_type', 
    y='Membrane_Resistance_MΩ',
    estimator='mean', 
    errorbar=None,     # 'se' adds Standard Error bars. Use 'sd' for Standard Deviation.
    color='black', 
    markers='_',       # This creates a sleek horizontal line for the mean
    linestyle='', 
    markersize=60,     # Makes the mean line wide enough to cover the scattered dots
    zorder=2
)

plt.ylim(0,150)
# 5. Clean up the aesthetics
#plt.title('Rheobase')
plt.ylabel('Membrane_Resistance_MΩ', fontsize=12)
#plt.xlabel(x_column.replace('_', ' '), fontsize=12)
#plt.legend()
sns.despine() 

plt.tight_layout()
plt.show()


#%%
# 1. Define a pretty color palette for your cell types
# Feel free to change these hex codes to match your presentation/lab colors
my_palette = {"D1": "#2a9d8f", "D2": "#e76f51", "Undetermined": "#adb5bd"}

# 2. Set up the figure with 2 subplots (top and bottom) 
# height_ratios makes the bottom plot larger than the top one
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
fig.subplots_adjust(hspace=0.08)  # Adjusts the size of the "gap" between plots

# 3. Plot the exact same data on BOTH axes
for ax in [ax_top, ax_bottom]:
    
    # Raw data dots (now colored by Cell_type)
    sns.stripplot(
        data=df, 
        x='Cell_type', 
        y='Resting_Membrane_Potential_mV',
        hue='Cell_type',       # Adds color!
        palette='gray', 
        alpha=0.6, 
        jitter=True, 
        size=7, 
        zorder=1, 
        ax=ax, 
        legend=False           # Hides the redundant legend
    )

    # The Mean horizontal line
    sns.pointplot(
        data=df, 
        x='Cell_type', 
        y='Resting_Membrane_Potential_mV',
        estimator='mean', 
        errorbar=None, 
        color='black', 
        markers='_', 
        linestyle='', 
        markersize=50, 
        zorder=2, 
        ax=ax
    )

# ==========================================
# 4. THE BROKEN AXIS LOGIC
# ==========================================

# Set the y-limits for the top and bottom pieces. 
# *** YOU WILL NEED TO ADJUST THESE NUMBERS BASED ON YOUR DATA SPREAD ***
ax_top.set_ylim(-20, 0)      # Top axis: For your outliers near zero
ax_bottom.set_ylim(-110, -60) # Bottom axis: For the bulk of your healthy cells

# Hide the spines between the two axes to make it look continuous
ax_top.spines['bottom'].set_visible(False)
ax_bottom.spines['top'].set_visible(False)
ax_top.tick_params(labeltop=False, bottom=False) 
ax_bottom.xaxis.tick_bottom()

# Add the standard diagonal "cut" marks to the y-axis
d = .015  # Size of the diagonal lines
kwargs = dict(transform=ax_top.transAxes, color='black', clip_on=False)
ax_top.plot((-d, +d), (-d, +d), **kwargs)        # Top-left diagonal
#ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # Top-right diagonal

kwargs.update(transform=ax_bottom.transAxes)     # Switch to the bottom axes
ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # Bottom-left diagonal
#ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  # Bottom-right diagonal

# ==========================================
# 5. FINAL AESTHETICS
# ==========================================

# Clean up the labels
ax_top.set_ylabel('') # Clear top ylabel so it doesn't double up
ax_top.set_xlabel('')
ax_bottom.set_ylabel('Resting Membrane Potential (mV)', fontsize=12)
ax_bottom.set_xlabel('Cell Type', fontsize=12)

# Despine the outside borders
sns.despine(ax=ax_top, bottom=True)
sns.despine(ax=ax_bottom, top=True)

plt.show()

    

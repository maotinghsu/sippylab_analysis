# -*- coding: utf-8 -*-
"""
run_analysis.py  -  MAIN ANALYSIS entry point.

Full consolidated script:
- pooled multi-sweep cell-level analysis
- user-selectable cell type(s)
- optional save / preview mode
- automatic SVG + PNG saving
- Expert vs Naive (Hit, Miss)
- Expert only (Timeout vs CorrectRejection)
- Vm mean ± SEM
- AP PSTH using slope-based spike detection
- first-lick-only probability PSTH
- lick threshold = 0.1 V
- minimum inter-lick interval
- metrics:
    * early ΔVm (0-50 ms)
    * early slope (0-50 ms, mV/ms)
    * mid ΔVm (50-200 ms)
    * mid AUC (50-200 ms, mV·ms)
    * late ΔVm (200-500 ms)
    * late AUC (200-500 ms, mV·ms)
- output folder + cell-type subfolders
- saved filenames include cell/trial counts
- safe paired stats when n < 2
- centered scatter positions
- Naive left/black, Expert right/red
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu, wilcoxon, sem
from PyQt5.QtWidgets import QApplication, QFileDialog

from sippylab_analysis.config import *
from sippylab_analysis.io_utils import merge_h5_files, normalize_bonsai_dataframe
from sippylab_analysis.ephys_processing import find_ap_peaks
from sippylab_analysis.behavior_alignment import extract_trial_epochs, Datanormalizer
from sippylab_analysis.plotting import classify_expertise

# =========================================================
# USER SETTINGS
# =========================================================
app = QApplication.instance()
if app is None:
    app = QApplication([])

h5filepath, _ = QFileDialog.getOpenFileNames(
    None,
    "Select File",
    r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace\Individual Folders\Mao-Ting\Go_NoGo\Metadata",
    "H5 Files (*.h5);;All Files (*.*)"
)

final_master_dataset = merge_h5_files(h5filepath)
#%%
base_savedir = r"C:\Users\maoting\OneDrive - NYU Langone Health\Desktop"
analysis_folder = os.path.join(base_savedir, "GoNoGo_ExpertNaive_Analysis")
os.makedirs(analysis_folder, exist_ok=True)

ws_fs = 20000
baseline = 1.0
recording = 2.0
baseline_sec = 1.0
recording_sec = 2.0

lick_threshold = 0.1
min_ili_sec = 0.05
min_trials_per_cell = 5

vm_xlim = (-0.2, 1.0)
vm_ylim = (-5, 10)
lick_ylim = (0, 0.2)
ap_ylim = None

save_answer = input("Do you want to save figures? (YES/NO): ").strip().upper()
save_figures = (save_answer == 'YES')

if save_figures:
    svg_answer = input("Save as SVG? (YES/NO): ").strip().upper()
    png_answer = input("Save as PNG? (YES/NO): ").strip().upper()
    save_svg = (svg_answer == 'YES')
    save_png = (png_answer == 'YES')
else:
    save_svg = False
    save_png = False

preview_answer = input("Do you want to preview figures while running? (YES/NO): ").strip().upper()
preview_figures = (preview_answer == 'YES')

png_dpi = 300

sns.set_theme(style="ticks", context="talk")
plt.rcParams['svg.fonttype'] = 'none'

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def safe_array_list(x):
    if isinstance(x, list):
        return [np.asarray(i) for i in x if isinstance(i, (list, np.ndarray)) and len(i) > 0]
    elif isinstance(x, np.ndarray):
        if x.ndim == 2:
            return [np.asarray(i) for i in x if len(i) > 0]
        elif x.ndim == 1 and len(x) > 0:
            return [x]
    return []

def save_figure_multi(fig, save_dir, save_name_base,
                      save_figures=True, save_svg=True, save_png=True, png_dpi=300):
    if not save_figures:
        return
    if save_dir is None or save_name_base is None:
        return

    if save_svg:
        svg_path = os.path.join(save_dir, f"{save_name_base}.svg")
        fig.savefig(svg_path, format='svg', transparent=True)
        print(f"Saved: {os.path.basename(svg_path)}")

    if save_png:
        png_path = os.path.join(save_dir, f"{save_name_base}.png")
        fig.savefig(png_path, format='png', dpi=png_dpi, transparent=True)
        print(f"Saved: {os.path.basename(png_path)}")

def detect_lick_events(lick_trace, fs, threshold=0.1, min_ili_sec=0.05):
    lick_trace = np.asarray(lick_trace)
    if lick_trace.size == 0:
        return np.array([], dtype=int)

    above = lick_trace >= threshold
    rising = np.where(np.diff(above.astype(int)) == 1)[0] + 1

    if len(rising) == 0:
        return np.array([], dtype=int)

    min_samples = int(min_ili_sec * fs)
    keep = [rising[0]]
    for idx in rising[1:]:
        if idx - keep[-1] >= min_samples:
            keep.append(idx)

    return np.array(keep, dtype=int)

def get_first_lick_index(lick_trace, fs, threshold=0.1, min_ili_sec=0.05,
                         tone_baseline_sec=1.0, response_window_sec=1.0):
    lick_trace = np.asarray(lick_trace)
    if lick_trace.size == 0:
        return None

    tone_idx = int(tone_baseline_sec * fs)
    window_end_idx = int((tone_baseline_sec + response_window_sec) * fs)

    events = detect_lick_events(
        lick_trace,
        fs=fs,
        threshold=threshold,
        min_ili_sec=min_ili_sec
    )

    valid = events[(events >= tone_idx) & (events < window_end_idx)]
    if len(valid) == 0:
        return None

    return int(valid[0])

def first_lick_probability_psth(lick_trials, fs, threshold=0.1, min_ili_sec=0.05,
                                tone_baseline_sec=1.0, response_window_sec=1.0,
                                total_window_sec=(-1.0, 2.0), bin_ms=50):
    lick_trials = safe_array_list(lick_trials)
    if len(lick_trials) == 0:
        return None, None, 0, np.array([])

    n_trials = len(lick_trials)
    start_sec, end_sec = total_window_sec
    bin_edges = np.arange(start_sec, end_sec + bin_ms / 1000, bin_ms / 1000)
    counts = np.zeros(len(bin_edges) - 1, dtype=float)

    first_lick_times = []

    for tr in lick_trials:
        first_idx = get_first_lick_index(
            tr,
            fs=fs,
            threshold=threshold,
            min_ili_sec=min_ili_sec,
            tone_baseline_sec=tone_baseline_sec,
            response_window_sec=response_window_sec
        )
        if first_idx is not None:
            first_time = first_idx / fs - tone_baseline_sec
            first_lick_times.append(first_time)

    first_lick_times = np.array(first_lick_times, dtype=float)

    if len(first_lick_times) > 0:
        counts, _ = np.histogram(first_lick_times, bins=bin_edges)

    prob = counts / n_trials
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, prob, n_trials, first_lick_times

def firing_rate_psth(vm_trials, cell_type, fs=20000, bin_ms=50):
    vm_trials = safe_array_list(vm_trials)
    if len(vm_trials) == 0:
        return None, None, 0

    n_samples = len(vm_trials[0])
    bin_samples = int((bin_ms / 1000) * fs)
    n_bins = n_samples // bin_samples
    if n_bins == 0:
        return None, None, 0

    counts = np.zeros((len(vm_trials), n_bins), dtype=float)

    for i, tr in enumerate(vm_trials):
        if len(tr) != n_samples:
            continue
        peaks = find_ap_peaks(v_data=tr, sampling_rate=fs, cell_type=cell_type, custom_threshold=None)
        for p in peaks:
            b = p // bin_samples
            if b < n_bins:
                counts[i, b] += 1

    bin_width_sec = bin_samples / fs
    rate_hz = counts / bin_width_sec
    mean_rate = np.mean(rate_hz, axis=0)
    bin_centers = (np.arange(n_bins) * bin_samples + bin_samples / 2) / fs - baseline_sec
    return bin_centers, mean_rate, len(vm_trials)

def trace_mean_sem(list_of_trials):
    trials = safe_array_list(list_of_trials)
    if len(trials) == 0:
        return None, None, 0
    stacked = np.vstack(trials)
    return np.mean(stacked, axis=0), sem(stacked, axis=0, nan_policy='omit'), stacked.shape[0]

def compute_cell_metrics(trials, cell_type, fs=20000,
                         baseline_window=(-0.2, 0.0),
                         early_window=(0.0, 0.05),
                         mid_window=(0.05, 0.20),
                         late_window=(0.20, 0.50),
                         fr_window=(0.0, 1.0)):
    trials = safe_array_list(trials)
    if len(trials) == 0:
        return None

    stacked = np.vstack(trials)
    mean_trace = np.mean(stacked, axis=0)
    time_x = np.arange(len(mean_trace)) / fs - baseline_sec

    base_idx = np.where((time_x >= baseline_window[0]) & (time_x < baseline_window[1]))[0]
    early_idx = np.where((time_x >= early_window[0]) & (time_x < early_window[1]))[0]
    mid_idx = np.where((time_x >= mid_window[0]) & (time_x < mid_window[1]))[0]
    late_idx = np.where((time_x >= late_window[0]) & (time_x < late_window[1]))[0]

    if len(base_idx) == 0 or len(early_idx) == 0 or len(mid_idx) == 0 or len(late_idx) == 0:
        return None

    baseline_mean = np.mean(mean_trace[base_idx])

    early_dvm = np.max(mean_trace[early_idx]) - baseline_mean

    early_t = time_x[early_idx]
    early_y = mean_trace[early_idx]
    early_slope = np.polyfit(early_t * 1000, early_y, 1)[0] if len(early_t) >= 2 else np.nan

    mid_dvm = np.mean(mean_trace[mid_idx]) - baseline_mean
    mid_y = mean_trace[mid_idx] - baseline_mean
    mid_auc = np.trapz(mid_y, time_x[mid_idx] * 1000)

    late_dvm = np.mean(mean_trace[late_idx]) - baseline_mean
    late_y = mean_trace[late_idx] - baseline_mean
    late_auc = np.trapz(late_y, time_x[late_idx] * 1000)

    fr_vals = []
    fr_idx = np.where((time_x >= fr_window[0]) & (time_x < fr_window[1]))[0]
    if len(fr_idx) == 0:
        return None

    fr_t0 = fr_idx[0]
    fr_t1 = fr_idx[-1]

    for tr in trials:
        peaks = find_ap_peaks(v_data=tr, sampling_rate=fs, cell_type=cell_type, custom_threshold=None)
        spike_n = np.sum((peaks >= fr_t0) & (peaks <= fr_t1))
        fr_vals.append(spike_n / (fr_window[1] - fr_window[0]))

    return {
        "mean_trace": mean_trace,
        "early_dVm": early_dvm,
        "early_slope": early_slope,
        "mid_dVm": mid_dvm,
        "mid_auc": mid_auc,
        "late_dVm": late_dvm,
        "late_auc": late_auc,
        "firing_rate": np.mean(fr_vals),
        "n_trials": len(trials)
    }

def stars_from_p(p):
    if np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "ns"

def filter_cells(df, outcome_col, min_trials=5, group_cat=None):
    out = df.copy()
    if group_cat is not None:
        out = out.loc[out['Behavior_Category'] == group_cat].copy()
    out = out.loc[out[outcome_col] >= min_trials].copy()
    return out

def count_trials(df, col_name):
    total = 0
    for x in df[col_name]:
        if isinstance(x, list):
            total += len(x)
    return total

# =========================================================
# BUILD ONE ROW PER CELL BY POOLING ALL SWEEPS
# =========================================================
go_data = final_master_dataset.loc[
    final_master_dataset['Sweep_type'] == 'GoNoGo'
].reset_index(drop=True)

cell_rows = []

for mouse in go_data['Mouse_ID'].dropna().unique():
    m_data = go_data.loc[go_data['Mouse_ID'] == mouse].reset_index(drop=True)

    for c_counter in m_data['Cell_counter'].dropna().unique():
        c_data = m_data.loc[m_data['Cell_counter'] == c_counter].reset_index(drop=True)
        if c_data.empty:
            continue

        pooled = {
            'Hit': {'vm': [], 'lfp': [], 'lick': []},
            'Miss': {'vm': [], 'lfp': [], 'lick': []},
            'Timeout': {'vm': [], 'lfp': [], 'lick': []},
            'CorrectRejection': {'vm': [], 'lfp': [], 'lick': []},
            'CatchHit': {'vm': [], 'lfp': [], 'lick': []},
            'CatchMiss': {'vm': [], 'lfp': [], 'lick': []}
        }

        cell_meta = c_data.iloc[0]

        for sweep in c_data['Sweep_counter'].dropna().unique():
            s_data = c_data.loc[c_data['Sweep_counter'] == sweep].reset_index(drop=True)
            if s_data.empty:
                continue

            row = s_data.iloc[0]
            trimmedtime = row.get('Trimmed_time')
            vm = row.get('Sweep_ws_Vm')
            lfp = row.get('Sweep_ws_LFP')
            lick = row.get('Sweep_ws_licks')

            if trimmedtime is None or vm is None or lick is None:
                continue

            if isinstance(lfp, (list, np.ndarray)):
                ws_data = {'Vm': vm, 'LFP': lfp, 'Licks': lick}
            else:
                ws_data = {'Vm': vm, 'Licks': lick}

            bonsai = row['Bonsai_StateTransitions'][0]
            bon_pd = normalize_bonsai_dataframe(bonsai)

            epochs = extract_trial_epochs(
                ws_data=ws_data,
                timeframe=[trimmedtime[0], trimmedtime[1]],
                result_dict=bon_pd,
                sampling_rate=ws_fs,
                baseline=baseline,
                record=recording
            )

            normalized_data = Datanormalizer(
                data_dict=epochs,
                timerange=[-baseline, recording],
                ws_fs=ws_fs,
                cell_type=row['Cell_type']
            )

            for outcome in pooled.keys():
                pooled[outcome]['vm'].extend(safe_array_list(normalized_data[outcome]['vm']))
                pooled[outcome]['lick'].extend(safe_array_list(epochs[outcome]['lick']))
                if 'lfp' in normalized_data[outcome]:
                    pooled[outcome]['lfp'].extend(safe_array_list(normalized_data[outcome]['lfp']))

        group = cell_meta['Group']
        behavior_category = classify_expertise(group)
        cell_type = cell_meta['Cell_type']

        hit_metrics = compute_cell_metrics(pooled['Hit']['vm'], cell_type, fs=ws_fs)
        miss_metrics = compute_cell_metrics(pooled['Miss']['vm'], cell_type, fs=ws_fs)
        timeout_metrics = compute_cell_metrics(pooled['Timeout']['vm'], cell_type, fs=ws_fs)
        cr_metrics = compute_cell_metrics(pooled['CorrectRejection']['vm'], cell_type, fs=ws_fs)

        cell_rows.append({
            'Mouse_ID': cell_meta['Mouse_ID'],
            'Mouse_sex': cell_meta['Mouse_sex'],
            'Group': group,
            'Behavior_Category': behavior_category,
            'Brain_Region': cell_meta['Brain_Region'],
            'Cell_counter': int(c_counter),
            'Cell_type': cell_type,
            'Treatment': cell_meta['Treatment'],
            'Administration': cell_meta['Administration'],
            'Dose': cell_meta['Dose'],

            'Vm_Hit_all': pooled['Hit']['vm'],
            'Vm_Miss_all': pooled['Miss']['vm'],
            'Vm_Timeout_all': pooled['Timeout']['vm'],
            'Vm_CorrectRejection_all': pooled['CorrectRejection']['vm'],

            'Lick_Hit_all': pooled['Hit']['lick'],
            'Lick_Timeout_all': pooled['Timeout']['lick'],
            'Lick_Miss_all': pooled['Miss']['lick'],
            'Lick_CorrectRejection_all': pooled['CorrectRejection']['lick'],

            'Hit_trial': len(pooled['Hit']['vm']),
            'Miss_trial': len(pooled['Miss']['vm']),
            'Timeout_trial': len(pooled['Timeout']['vm']),
            'CorrectRejection_trial': len(pooled['CorrectRejection']['vm']),

            'early_Hit': None if hit_metrics is None else hit_metrics['early_dVm'],
            'earlySlope_Hit': None if hit_metrics is None else hit_metrics['early_slope'],
            'mid_Hit': None if hit_metrics is None else hit_metrics['mid_dVm'],
            'midAUC_Hit': None if hit_metrics is None else hit_metrics['mid_auc'],
            'late_Hit': None if hit_metrics is None else hit_metrics['late_dVm'],
            'lateAUC_Hit': None if hit_metrics is None else hit_metrics['late_auc'],
            'fr_Hit': None if hit_metrics is None else hit_metrics['firing_rate'],

            'early_Miss': None if miss_metrics is None else miss_metrics['early_dVm'],
            'earlySlope_Miss': None if miss_metrics is None else miss_metrics['early_slope'],
            'mid_Miss': None if miss_metrics is None else miss_metrics['mid_dVm'],
            'midAUC_Miss': None if miss_metrics is None else miss_metrics['mid_auc'],
            'late_Miss': None if miss_metrics is None else miss_metrics['late_dVm'],
            'lateAUC_Miss': None if miss_metrics is None else miss_metrics['late_auc'],
            'fr_Miss': None if miss_metrics is None else miss_metrics['firing_rate'],

            'early_Timeout': None if timeout_metrics is None else timeout_metrics['early_dVm'],
            'earlySlope_Timeout': None if timeout_metrics is None else timeout_metrics['early_slope'],
            'mid_Timeout': None if timeout_metrics is None else timeout_metrics['mid_dVm'],
            'midAUC_Timeout': None if timeout_metrics is None else timeout_metrics['mid_auc'],
            'late_Timeout': None if timeout_metrics is None else timeout_metrics['late_dVm'],
            'lateAUC_Timeout': None if timeout_metrics is None else timeout_metrics['late_auc'],
            'fr_Timeout': None if timeout_metrics is None else timeout_metrics['firing_rate'],

            'early_CR': None if cr_metrics is None else cr_metrics['early_dVm'],
            'earlySlope_CR': None if cr_metrics is None else cr_metrics['early_slope'],
            'mid_CR': None if cr_metrics is None else cr_metrics['mid_dVm'],
            'midAUC_CR': None if cr_metrics is None else cr_metrics['mid_auc'],
            'late_CR': None if cr_metrics is None else cr_metrics['late_dVm'],
            'lateAUC_CR': None if cr_metrics is None else cr_metrics['late_auc'],
            'fr_CR': None if cr_metrics is None else cr_metrics['firing_rate'],
        })

dataset_cells = pd.DataFrame(cell_rows)
print(f"Built pooled cell-level dataset: {len(dataset_cells)} cells")

available_cell_types = sorted(dataset_cells['Cell_type'].dropna().unique().tolist())
print("Available cell types:", available_cell_types)

user_celltype = input(
    "Enter cell type(s) to analyze (e.g. D1 or D1,D2,CIN or ALL): "
).strip()

if user_celltype.upper() == 'ALL':
    cell_types_final = available_cell_types
else:
    cell_types_final = [x.strip() for x in user_celltype.split(',')]
    cell_types_final = [x for x in cell_types_final if x in available_cell_types]

print(f"Analyzing cell types: {cell_types_final}")

# =========================================================
# PLOTTING FUNCTIONS
# =========================================================
def plot_vm_ap_lick_panel(df_a, df_b, outcome_a='Hit', outcome_b='Hit',
                          label_a='Naive', label_b='Expert',
                          color_a='black', color_b='red',
                          title='',
                          lick_panel=False,
                          lick_outcomes=('Hit', 'Hit'),
                          lick_labels=('Naive first lick', 'Expert first lick'),
                          save_dir=None,
                          save_name_base=None,
                          preview=True):

    fig_rows = 3 if lick_panel else 2
    fig, axes = plt.subplots(fig_rows, 1, figsize=(8, 10), sharex=False)

    if fig_rows == 2:
        ax_vm, ax_ap = axes
        ax_lick = None
    else:
        ax_vm, ax_lick, ax_ap = axes

    traces_a = []
    for x in df_a[f'Vm_{outcome_a}_all']:
        traces_a.extend(safe_array_list(x))

    traces_b = []
    for x in df_b[f'Vm_{outcome_b}_all']:
        traces_b.extend(safe_array_list(x))

    vm_mean_a, vm_sem_a, _ = trace_mean_sem(traces_a)
    vm_mean_b, vm_sem_b, _ = trace_mean_sem(traces_b)

    if vm_mean_a is not None:
        time_x = np.linspace(-baseline_sec, recording_sec, len(vm_mean_a))
        ax_vm.plot(time_x, vm_mean_a, color=color_a, linewidth=2.5, label=label_a)
        ax_vm.fill_between(time_x, vm_mean_a - vm_sem_a, vm_mean_a + vm_sem_a, color=color_a, alpha=0.2)

    if vm_mean_b is not None:
        time_x = np.linspace(-baseline_sec, recording_sec, len(vm_mean_b))
        ax_vm.plot(time_x, vm_mean_b, color=color_b, linewidth=2.5, label=label_b)
        ax_vm.fill_between(time_x, vm_mean_b - vm_sem_b, vm_mean_b + vm_sem_b, color=color_b, alpha=0.2)

    ax_vm.axvline(0, color='orange', linewidth=2)
    ax_vm.set_ylabel('ΔVm (mV)', fontweight='bold')
    ax_vm.set_title(title, fontweight='bold')
    ax_vm.set_xlim(*vm_xlim)
    ax_vm.set_ylim(*vm_ylim)
    ax_vm.legend(frameon=False, loc='upper right')

    if lick_panel:
        lick_a_trials = []
        for x in df_a[f'Lick_{lick_outcomes[0]}_all']:
            lick_a_trials.extend(safe_array_list(x))

        lick_b_trials = []
        for x in df_b[f'Lick_{lick_outcomes[1]}_all']:
            lick_b_trials.extend(safe_array_list(x))

        lick_ta, lick_pa, _, _ = first_lick_probability_psth(
            lick_a_trials, fs=ws_fs, threshold=lick_threshold, min_ili_sec=min_ili_sec,
            tone_baseline_sec=baseline_sec, response_window_sec=1.0,
            total_window_sec=(-baseline_sec, recording_sec), bin_ms=50
        )

        lick_tb, lick_pb, _, _ = first_lick_probability_psth(
            lick_b_trials, fs=ws_fs, threshold=lick_threshold, min_ili_sec=min_ili_sec,
            tone_baseline_sec=baseline_sec, response_window_sec=1.0,
            total_window_sec=(-baseline_sec, recording_sec), bin_ms=50
        )

        if lick_ta is not None:
            width = np.mean(np.diff(lick_ta)) if len(lick_ta) > 1 else 0.05
            ax_lick.bar(lick_ta, lick_pa, width=width, color=color_a, alpha=0.6, label=f'{lick_labels[0]}')

        if lick_tb is not None:
            width = np.mean(np.diff(lick_tb)) if len(lick_tb) > 1 else 0.05
            ax_lick.bar(lick_tb, lick_pb, width=width, color=color_b, alpha=0.6, label=f'{lick_labels[1]}')

        ax_lick.axvline(0, color='orange', linewidth=2)
        ax_lick.set_ylabel('P(first lick/bin)', fontweight='bold')
        ax_lick.set_xlim(*vm_xlim)
        ax_lick.set_ylim(*lick_ylim)
        ax_lick.legend(frameon=False, loc='upper right')

    vm_trials_a = []
    for _, row in df_a.iterrows():
        vm_trials_a.extend(safe_array_list(row[f'Vm_{outcome_a}_all']))

    vm_trials_b = []
    for _, row in df_b.iterrows():
        vm_trials_b.extend(safe_array_list(row[f'Vm_{outcome_b}_all']))

    ct_a = df_a['Cell_type'].dropna().iloc[0] if len(df_a) > 0 else 'MSN'
    ct_b = df_b['Cell_type'].dropna().iloc[0] if len(df_b) > 0 else 'MSN'

    ap_ta, ap_ra, _ = firing_rate_psth(vm_trials_a, ct_a, fs=ws_fs, bin_ms=50)
    ap_tb, ap_rb, _ = firing_rate_psth(vm_trials_b, ct_b, fs=ws_fs, bin_ms=50)

    if ap_ta is not None:
        width = np.mean(np.diff(ap_ta)) if len(ap_ta) > 1 else 0.05
        ax_ap.bar(ap_ta, ap_ra, width=width, color=color_a, alpha=0.9, label=label_a)

    if ap_tb is not None:
        width = np.mean(np.diff(ap_tb)) if len(ap_tb) > 1 else 0.05
        ax_ap.bar(ap_tb, ap_rb, width=width, color=color_b, alpha=0.9, label=label_b)

    ax_ap.axvline(0, color='orange', linewidth=2)
    ax_ap.set_ylabel('AP (Hz)', fontweight='bold')
    ax_ap.set_xlabel('Time from Tone (s)', fontweight='bold')
    ax_ap.set_xlim(*vm_xlim)
    if ap_ylim is not None:
        ax_ap.set_ylim(*ap_ylim)
    ax_ap.legend(frameon=False, loc='upper right')

    sns.despine()
    plt.tight_layout()

    save_figure_multi(
        fig, save_dir=save_dir, save_name_base=save_name_base,
        save_figures=save_figures, save_svg=save_svg, save_png=save_png, png_dpi=png_dpi
    )

    if preview:
        plt.show(block=True)
        plt.close(fig)
    else:
        plt.close(fig)

def paired_plot(df, col_a, col_b, label_a, label_b, title,
                ylabel='Value',
                color_a='black', color_b='red',
                save_dir=None, save_name_base=None,
                preview=True):
    sub = df[[col_a, col_b]].dropna().copy()
    if sub.empty:
        print(f"No paired data for {title}")
        return

    fig, ax = plt.subplots(figsize=(4, 6))

    x1 = 0.35
    x2 = 0.65

    mean_a = sub[col_a].mean()
    mean_b = sub[col_b].mean()
    sem_a = sub[col_a].sem() if len(sub) > 1 else 0
    sem_b = sub[col_b].sem() if len(sub) > 1 else 0

    # Individual data points ONLY (no connecting lines)
    jitter_a = np.random.normal(loc=0, scale=0.012, size=len(sub))
    jitter_b = np.random.normal(loc=0, scale=0.012, size=len(sub))

    ax.scatter(np.full(len(sub), x1) + jitter_a, sub[col_a], color='0.7', alpha=0.8, zorder=2)
    ax.scatter(np.full(len(sub), x2) + jitter_b, sub[col_b], color='0.7', alpha=0.8, zorder=2)

    # Mean ± SEM
    ax.errorbar(x1, mean_a, yerr=sem_a, fmt='o', color=color_a, capsize=4, markersize=8, linewidth=2, zorder=3)
    ax.errorbar(x2, mean_b, yerr=sem_b, fmt='o', color=color_b, capsize=4, markersize=8, linewidth=2, zorder=3)

    # Stats
    if len(sub) < 2:
        p = np.nan
        stat_text = "n < 2, no stats"
        star = "n/a"
    else:
        try:
            stat, p = wilcoxon(sub[col_a], sub[col_b])
            star = stars_from_p(p)
            stat_text = f"Wilcoxon p = {p:.3g}"
        except ValueError:
            p = np.nan
            stat_text = "stats failed"
            star = "n/a"

    ymax = np.nanmax(sub[[col_a, col_b]].to_numpy())
    ymin = np.nanmin(sub[[col_a, col_b]].to_numpy())
    yr = ymax - ymin
    if yr == 0:
        yr = 1
    yb = ymax + 0.1 * yr

    ax.plot([x1, x1, x2, x2], [yb, yb + 0.03*yr, yb + 0.03*yr, yb], color='k', linewidth=1.5)
    ax.text((x1 + x2) / 2, yb + 0.05*yr, star, ha='center', va='bottom', fontsize=16)

    ax.set_xticks([x1, x2])
    ax.set_xticklabels([label_a, label_b], rotation=20)
    ax.set_xlim(0.2, 0.8)
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(f"{title}\n{stat_text}", fontweight='bold')

    sns.despine()
    plt.tight_layout()

    save_figure_multi(
        fig, save_dir=save_dir, save_name_base=save_name_base,
        save_figures=save_figures, save_svg=save_svg, save_png=save_png, png_dpi=png_dpi
    )

    if preview:
        plt.show(block=True)
        plt.close(fig)
    else:
        plt.close(fig)

def unpaired_plot(df_a, df_b, col, label_a, label_b, title,
                  ylabel='Value',
                  color_a='black', color_b='red',
                  save_dir=None, save_name_base=None,
                  preview=True):
    a = df_a[col].dropna().to_numpy()
    b = df_b[col].dropna().to_numpy()

    if len(a) == 0 or len(b) == 0:
        print(f"No unpaired data for {title}")
        return

    fig, ax = plt.subplots(figsize=(4, 6))

    x1 = 0.35
    x2 = 0.65

    jitter_a = np.random.normal(loc=0, scale=0.015, size=len(a))
    jitter_b = np.random.normal(loc=0, scale=0.015, size=len(b))

    # ALWAYS draw the individual points
    ax.scatter(np.full(len(a), x1) + jitter_a, a, color='0.7', alpha=0.8, zorder=2)
    ax.scatter(np.full(len(b), x2) + jitter_b, b, color='0.7', alpha=0.8, zorder=2)

    ax.errorbar(x1, np.mean(a), yerr=sem(a), fmt='o', color=color_a, capsize=4, markersize=8, linewidth=2, zorder=3)
    ax.errorbar(x2, np.mean(b), yerr=sem(b), fmt='o', color=color_b, capsize=4, markersize=8, linewidth=2, zorder=3)

    stat, p = mannwhitneyu(a, b, alternative='two-sided')
    star = stars_from_p(p)

    ymax = np.nanmax(np.concatenate([a, b]))
    ymin = np.nanmin(np.concatenate([a, b]))
    yr = ymax - ymin
    if yr == 0:
        yr = 1
    yb = ymax + 0.1 * yr
    ax.plot([x1, x1, x2, x2], [yb, yb + 0.03*yr, yb + 0.03*yr, yb], color='k', linewidth=1.5)
    ax.text((x1 + x2) / 2, yb + 0.05*yr, star, ha='center', va='bottom', fontsize=16)

    ax.set_xticks([x1, x2])
    ax.set_xticklabels([label_a, label_b], rotation=20)
    ax.set_xlim(0.2, 0.8)
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(f"{title}\nMann-Whitney p = {p:.3g}", fontweight='bold')

    sns.despine()
    plt.tight_layout()

    save_figure_multi(
        fig, save_dir=save_dir, save_name_base=save_name_base,
        save_figures=save_figures, save_svg=save_svg, save_png=save_png, png_dpi=png_dpi
    )

    if preview:
        plt.show(block=True)
        plt.close(fig)
    else:
        plt.close(fig)

# =========================================================
# RUN ANALYSIS BY SELECTED CELL TYPES
# =========================================================
for ctype in cell_types_final:
    print("\n==============================")
    print(f"Analyzing Cell Type: {ctype}")
    print("==============================")

    celltype_savedir = os.path.join(analysis_folder, ctype)
    os.makedirs(celltype_savedir, exist_ok=True)

    df_ct = dataset_cells.loc[dataset_cells['Cell_type'] == ctype].copy()

    expert_hit = filter_cells(df_ct, 'Hit_trial', min_trials=min_trials_per_cell, group_cat='Expert')
    naive_hit = filter_cells(df_ct, 'Hit_trial', min_trials=min_trials_per_cell, group_cat='Naive')

    expert_miss = filter_cells(df_ct, 'Miss_trial', min_trials=min_trials_per_cell, group_cat='Expert')
    naive_miss = filter_cells(df_ct, 'Miss_trial', min_trials=min_trials_per_cell, group_cat='Naive')

    expert_tc = df_ct[
        (df_ct['Behavior_Category'] == 'Expert') &
        (df_ct['Timeout_trial'] >= min_trials_per_cell) &
        (df_ct['CorrectRejection_trial'] >= min_trials_per_cell)
    ].copy()

    print(f"{ctype} | Expert Hit cells: {len(expert_hit)}")
    print(f"{ctype} | Naive Hit cells: {len(naive_hit)}")
    print(f"{ctype} | Expert Miss cells: {len(expert_miss)}")
    print(f"{ctype} | Naive Miss cells: {len(naive_miss)}")
    print(f"{ctype} | Expert Timeout/CR paired cells: {len(expert_tc)}")

    exp_hit_trials = count_trials(expert_hit, 'Vm_Hit_all')
    nai_hit_trials = count_trials(naive_hit, 'Vm_Hit_all')

    exp_miss_trials = count_trials(expert_miss, 'Vm_Miss_all')
    nai_miss_trials = count_trials(naive_miss, 'Vm_Miss_all')

    timeout_trials = count_trials(expert_tc, 'Vm_Timeout_all')
    cr_trials = count_trials(expert_tc, 'Vm_CorrectRejection_all')

    if len(naive_hit) > 0 or len(expert_hit) > 0:
        plot_vm_ap_lick_panel(
            df_a=naive_hit, df_b=expert_hit,
            outcome_a='Hit', outcome_b='Hit',
            label_a='Naive Hit', label_b='Expert Hit',
            color_a='black', color_b='red',
            title=f'{ctype}: Naive vs Expert Hit',
            lick_panel=True,
            lick_outcomes=('Hit', 'Hit'),
            lick_labels=('Naive first lick', 'Expert first lick'),
            save_dir=celltype_savedir,
            save_name_base=(
                f'{ctype}_Naive_vs_Expert_Hit_withFirstLickPSTH_'
                f'NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}_'
                f'NaiTrials_{nai_hit_trials}_ExpTrials_{exp_hit_trials}'
            ),
            preview=preview_figures
        )

    if len(naive_hit) > 0 and len(expert_hit) > 0:
        unpaired_plot(naive_hit, expert_hit, 'early_Hit', 'Naive', 'Expert',
                      f'{ctype} Early ΔVm (Hit)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_EarlyDVm_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'earlySlope_Hit', 'Naive', 'Expert',
                      f'{ctype} Early slope (Hit, mV/ms)', ylabel='Slope (mV/ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_EarlySlope_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'mid_Hit', 'Naive', 'Expert',
                      f'{ctype} Mid ΔVm (Hit)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_MidDVm_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'midAUC_Hit', 'Naive', 'Expert',
                      f'{ctype} Mid AUC (Hit, mV·ms)', ylabel='AUC (mV·ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_MidAUC_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'late_Hit', 'Naive', 'Expert',
                      f'{ctype} Late ΔVm (Hit)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_LateDVm_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'lateAUC_Hit', 'Naive', 'Expert',
                      f'{ctype} Late AUC (Hit, mV·ms)', ylabel='AUC (mV·ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_LateAUC_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

        unpaired_plot(naive_hit, expert_hit, 'fr_Hit', 'Naive', 'Expert',
                      f'{ctype} Firing Rate (Hit)', ylabel='AP (Hz)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Hit_FR_NaiCells_{len(naive_hit)}_ExpCells_{len(expert_hit)}',
                      preview=preview_figures)

    if len(naive_miss) > 0 or len(expert_miss) > 0:
        plot_vm_ap_lick_panel(
            df_a=naive_miss, df_b=expert_miss,
            outcome_a='Miss', outcome_b='Miss',
            label_a='Naive Miss', label_b='Expert Miss',
            color_a='black', color_b='red',
            title=f'{ctype}: Naive vs Expert Miss',
            lick_panel=False,
            save_dir=celltype_savedir,
            save_name_base=(
                f'{ctype}_Naive_vs_Expert_Miss_'
                f'NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}_'
                f'NaiTrials_{nai_miss_trials}_ExpTrials_{exp_miss_trials}'
            ),
            preview=preview_figures
        )

    if len(naive_miss) > 0 and len(expert_miss) > 0:
        unpaired_plot(naive_miss, expert_miss, 'early_Miss', 'Naive', 'Expert',
                      f'{ctype} Early ΔVm (Miss)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_EarlyDVm_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'earlySlope_Miss', 'Naive', 'Expert',
                      f'{ctype} Early slope (Miss, mV/ms)', ylabel='Slope (mV/ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_EarlySlope_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'mid_Miss', 'Naive', 'Expert',
                      f'{ctype} Mid ΔVm (Miss)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_MidDVm_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'midAUC_Miss', 'Naive', 'Expert',
                      f'{ctype} Mid AUC (Miss, mV·ms)', ylabel='AUC (mV·ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_MidAUC_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'late_Miss', 'Naive', 'Expert',
                      f'{ctype} Late ΔVm (Miss)', ylabel='ΔVm (mV)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_LateDVm_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'lateAUC_Miss', 'Naive', 'Expert',
                      f'{ctype} Late AUC (Miss, mV·ms)', ylabel='AUC (mV·ms)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_LateAUC_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

        unpaired_plot(naive_miss, expert_miss, 'fr_Miss', 'Naive', 'Expert',
                      f'{ctype} Firing Rate (Miss)', ylabel='AP (Hz)',
                      color_a='black', color_b='red',
                      save_dir=celltype_savedir,
                      save_name_base=f'{ctype}_Naive_vs_Expert_Miss_FR_NaiCells_{len(naive_miss)}_ExpCells_{len(expert_miss)}',
                      preview=preview_figures)

    if len(expert_tc) > 0:
        plot_vm_ap_lick_panel(
            df_a=expert_tc, df_b=expert_tc,
            outcome_a='Timeout', outcome_b='CorrectRejection',
            label_a='Timeout', label_b='CorrectRejection',
            color_a='#d62728', color_b='#1f77b4',
            title=f'{ctype}: Expert Timeout vs CorrectRejection',
            lick_panel=False,
            save_dir=celltype_savedir,
            save_name_base=(
                f'{ctype}_Expert_Timeout_vs_CR_'
                f'Cells_{len(expert_tc)}_TimeoutTrials_{timeout_trials}_CRTrials_{cr_trials}'
            ),
            preview=preview_figures
        )

    if len(expert_tc) >= 1:
        paired_plot(expert_tc, 'early_Timeout', 'early_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Early ΔVm', ylabel='ΔVm (mV)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_EarlyDVm_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'earlySlope_Timeout', 'earlySlope_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Early slope (mV/ms)', ylabel='Slope (mV/ms)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_EarlySlope_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'mid_Timeout', 'mid_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Mid ΔVm', ylabel='ΔVm (mV)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_MidDVm_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'midAUC_Timeout', 'midAUC_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Mid AUC (mV·ms)', ylabel='AUC (mV·ms)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_MidAUC_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'late_Timeout', 'late_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Late ΔVm', ylabel='ΔVm (mV)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_LateDVm_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'lateAUC_Timeout', 'lateAUC_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Late AUC (mV·ms)', ylabel='AUC (mV·ms)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_LateAUC_Cells_{len(expert_tc)}',
                    preview=preview_figures)

        paired_plot(expert_tc, 'fr_Timeout', 'fr_CR',
                    'Timeout', 'CorrectRejection',
                    f'{ctype} Firing Rate', ylabel='AP (Hz)',
                    color_a='#d62728', color_b='#1f77b4',
                    save_dir=celltype_savedir,
                    save_name_base=f'{ctype}_Expert_Timeout_vs_CR_FR_Cells_{len(expert_tc)}',
                    preview=preview_figures)

    if len(expert_tc) < 2:
        print(f"{ctype}: only {len(expert_tc)} paired Timeout/CR cell(s) found, paired statistics are shown without valid Wilcoxon stats.")

print("✅ Clean analysis complete.")
print(f"✅ dataset_cells shape: {dataset_cells.shape}")

summary_csv = os.path.join(analysis_folder, "pooled_cell_level_summary.csv")
dataset_cells.to_csv(summary_csv, index=False)
print(f"✅ Saved summary table: {summary_csv}")


#%% 
# Load the entire file into memory as a dictionary
app = QApplication([])

h5filepath, _ = QFileDialog.getOpenFileNames(None, "Select File", r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace\Individual Folders\Mao-Ting\Go_NoGo\Metadata", "H5 Files (*.h5);;All Files (*.*)")

final_master_dataset = merge_h5_files(h5filepath)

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

if cell_data.empty:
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


if cell_data.empty:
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
savedir = r'C:\Users\maoting\OneDrive - NYU Langone Health\Desktop'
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
    
    if sweep_data.empty:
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

if sweep_data.empty:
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

    

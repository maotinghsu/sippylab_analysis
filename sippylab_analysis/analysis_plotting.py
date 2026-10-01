# -*- coding: utf-8 -*-
"""
analysis_plotting.py

Figure-making functions for the Go/NoGo cell-level pipeline.
All figures use constrained_layout=True so inset colorbars and shared axes
align correctly without the "Axes not compatible with tight_layout" warning.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, wilcoxon, sem

from sippylab_analysis.analysis_helpers import (
    safe_array_list,
    save_figure_multi,
    first_lick_probability_psth,
    firing_rate_psth,
    trace_mean_sem,
    per_bin_mannwhitney,
    stars_from_p,
    read_parameter_file,
)


def plot_vm_with_stimulus(vm_traces, stimulus_traces, fs, stimulus_ylabel,
                          title, stimulus_color='#2b6cb0', time_start_s=0.0,
                          xlim=None, vm_ylim=None, stimulus_ylim=None,
                          save_dir=None, save_name_base=None, preview=False,
                          **save_kwargs):
    """Plot synchronized black Vm traces above current or optical stimulus.

    ``time_start_s`` preserves the absolute time axis when a continuous trace is
    cropped to a requested interval. Overlay-style callers retain the default 0.
    """
    pairs = []
    for vm, stimulus in zip(vm_traces, stimulus_traces):
        vm = np.asarray(vm, dtype=float).ravel()
        stimulus = np.asarray(stimulus, dtype=float).ravel()
        n = min(len(vm), len(stimulus))
        if n:
            pairs.append((vm[:n], stimulus[:n]))
    if not pairs:
        return None

    fig, (ax_vm, ax_stim) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True,
        gridspec_kw={'height_ratios': [4, 1]}, constrained_layout=True)
    alpha = 0.85 if len(pairs) == 1 else 0.45
    for vm, stimulus in pairs:
        time_s = (float(time_start_s)
                  + np.arange(len(vm), dtype=float) / float(fs))
        ax_vm.plot(time_s, vm, color='black', linewidth=1.0, alpha=alpha)
        ax_stim.plot(time_s, stimulus, color=stimulus_color,
                     linewidth=1.0, alpha=alpha)

    ax_vm.set_ylabel('Vm (mV)', fontweight='bold')
    ax_vm.set_title(title, fontweight='bold')
    ax_stim.set_xlabel('Time (s)', fontweight='bold')
    ax_stim.set_ylabel(stimulus_ylabel, fontweight='bold')
    if xlim is not None:
        ax_stim.set_xlim(*xlim)
    if vm_ylim is not None:
        ax_vm.set_ylim(*vm_ylim)
    if stimulus_ylim is not None:
        ax_stim.set_ylim(*stimulus_ylim)
    sns.despine(ax=ax_vm)
    sns.despine(ax=ax_stim)
    save_figure_multi(fig, save_dir, save_name_base, **save_kwargs)
    if preview:
        plt.show(block=True)
    return fig


def _integer_cell_ticks(n_cells, max_ticks=12):
    """Integer y-tick positions (1..n_cells) for the per-cell heatmaps.

    Cell # is a count, so ticks must be whole numbers — matplotlib's autoticker
    otherwise puts fractional ticks (0.6, 0.8, 1.0, ...) on a small range (e.g. a
    single-cell heatmap). Thins to <= max_ticks integers for tall heatmaps.
    """
    n = int(max(1, n_cells))
    if n <= max_ticks:
        return np.arange(1, n + 1)
    step = int(np.ceil(n / max_ticks))
    ticks = list(np.arange(1, n + 1, step))
    if ticks[-1] != n:
        ticks.append(n)             # always label the last cell
    return np.array(ticks)


def plot_trace_compare_panel(traces_a, traces_b, cell_means_a, cell_means_b,
                             label_a, label_b, color_a, color_b, title, fs,
                             baseline_sec=1.0, recording_sec=2.0,
                             xlim=(-0.2, 1.0), ylim=None,
                             ylabel='Signal',
                             timebin_test='Mann-Whitney',
                             pval_bin_ms=10, pval_clip=(0.001, 1.0),
                             tone_times_a=None, tone_times_b=None,
                             tone_hist_bin_ms=20, tone_hist_label='Tone',
                             lick_times_a=None, lick_times_b=None,
                             lick_hist_bin_ms=20, lick_hist_label='Lick',
                             save_dir=None, save_name_base=None,
                             save_figures=True, save_svg=True, save_png=True,
                             png_dpi=300, preview=True):
    """Two-group mean±SEM trace + selectable per-bin p-value strip.

    This is :func:`plot_vm_ap_lick_panel` reduced to its signal-agnostic core —
    NO AP firing-rate panel and NO lick PSTH (so it works for pupil / whisker /
    face movement and for movement-triggered Vm alike). Inputs are already
    pooled, so the function does not depend on any ``*_all`` column name:

    Parameters
    ----------
    traces_a, traces_b : list of 1-D arrays
        ALL single trials/epochs for each group. Kept for backwards
        compatibility; NO LONGER used for the band (which would give SEM across
        trials, the wrong unit). Pass whatever you like — the band and stats both
        use cell_means_*.
    cell_means_a, cell_means_b : list of 1-D arrays
        One mean trace per statistical unit (cell or mouse) per group. Drives BOTH
        the mean±SEM band AND the per-bin Mann-Whitney, so the SEM reflects
        unit-to-unit spread and a single unit (N=1) shows no band.
    fs : float
        Samples/sec of the traces (CAM0_FS for movement, ws_fs for Vm@onset).
    ylabel : str
        Y label (e.g. 'Pupil ΔZ', 'Whisker_1 Z', 'Vm (mV)').
    tone_times_a, tone_times_b : list of float or None
        Per-group event times (s, relative to t=0) to histogram in a row BELOW the
        p-value strip. Used by the first-lick-aligned panels to show the TONE-play
        distribution (tone time = -reaction time). When both are None the tone row
        is omitted (back-compatible).
    lick_times_a, lick_times_b : list or None
        Per-group ALL-lick times (s, relative to t=0; 100 ms-debounced) to
        histogram in a row BELOW the tone histogram. Each element may be a flat
        list or a list-of-lists (per trial) — both are flattened. When both are
        None the lick row is omitted.

    Returns
    -------
    (bin_centers_s, pvals) — per-bin time centers (s) and p-values, or (None, None).
    """
    _has_tone = (tone_times_a is not None) or (tone_times_b is not None)
    _has_lick = (lick_times_a is not None) or (lick_times_b is not None)
    _extra = _has_tone + _has_lick
    fig = plt.figure(figsize=(8, 5 + 0.7 * _extra), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.04,
                                     wspace=0.02, hspace=0.03)
    heights = [4, 0.4] + [1.2] * _extra
    gs = fig.add_gridspec(nrows=2 + _extra, ncols=1, height_ratios=heights)
    ax_sig = fig.add_subplot(gs[0])
    ax_pval = fig.add_subplot(gs[1], sharex=ax_sig)
    _r = 2
    ax_tone = fig.add_subplot(gs[_r], sharex=ax_sig) if _has_tone else None
    if _has_tone:
        _r += 1
    ax_lick = fig.add_subplot(gs[_r], sharex=ax_sig) if _has_lick else None

    # Top: mean ± SEM ACROSS THE STATISTICAL UNIT (cells or mice), NOT across the
    # pooled trials/epochs. The band uses cell_means_* — the same per-unit traces
    # the per-bin Mann-Whitney below uses — so the band and the stats always agree,
    # and a single unit (N=1) correctly shows NO band. (traces_a/traces_b are kept
    # in the signature for backwards compatibility but no longer drive the band.)
    for unit_means, color, label in [(cell_means_a, color_a, label_a),
                                     (cell_means_b, color_b, label_b)]:
        m, s, _ = trace_mean_sem(unit_means)
        if m is not None:
            time_x = np.linspace(-baseline_sec, recording_sec, len(m))
            ax_sig.plot(time_x, m, color=color, linewidth=2.5, label=label)
            if s is not None and len(unit_means) > 1:
                ax_sig.fill_between(time_x, m - s, m + s, color=color, alpha=0.2)
    ax_sig.axvline(0, color='orange', linewidth=2)
    ax_sig.set_ylabel(ylabel, fontweight='bold')
    ax_sig.set_title(title, fontweight='bold')
    ax_sig.set_xlim(*xlim)
    if ylim is not None:
        ax_sig.set_ylim(*ylim)
    ax_sig.legend(frameon=False, loc='upper right')
    ax_sig.tick_params(labelbottom=False)

    # Per-bin p-value heatmap strip. Wilcoxon callers must pass cell/mouse means
    # in exact paired identity order; the selected-comparison preparation layer
    # enforces that invariant before plotting.
    if timebin_test == 'Mann-Whitney':
        bin_centers_s, pvals = per_bin_mannwhitney(
            cell_means_a, cell_means_b, fs=fs,
            bin_ms=pval_bin_ms, baseline_sec=baseline_sec)
    elif timebin_test == 'Wilcoxon':
        a = safe_array_list(cell_means_a)
        b = safe_array_list(cell_means_b)
        if not a or not b or len(a) != len(b):
            bin_centers_s, pvals = None, None
        else:
            arr_a, arr_b = np.vstack(a), np.vstack(b)
            n_samples = min(arr_a.shape[1], arr_b.shape[1])
            bin_size = max(1, int((pval_bin_ms / 1000.0) * fs))
            n_bins = n_samples // bin_size
            pvals = np.full(n_bins, np.nan)
            for i in range(n_bins):
                start, stop = i * bin_size, (i + 1) * bin_size
                va = np.nanmean(arr_a[:, start:stop], axis=1)
                vb = np.nanmean(arr_b[:, start:stop], axis=1)
                keep = np.isfinite(va) & np.isfinite(vb)
                va, vb = va[keep], vb[keep]
                if len(va) >= 2:
                    try:
                        pvals[i] = (1.0 if np.allclose(va, vb) else
                                    wilcoxon(va, vb, alternative='two-sided').pvalue)
                    except ValueError:
                        pvals[i] = np.nan
            bin_centers_s = (
                np.arange(n_bins) * bin_size + bin_size / 2.0
            ) / fs - baseline_sec
    elif timebin_test == 'None':
        bin_centers_s, pvals = None, None
    else:
        raise ValueError(
            "timebin_test must be 'Mann-Whitney', 'Wilcoxon', or 'None'")
    if pvals is not None and len(pvals) > 0:
        from matplotlib.colors import LogNorm
        from matplotlib.ticker import FixedLocator, FixedFormatter
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        cmap = plt.cm.get_cmap('jet_r')
        norm = LogNorm(vmin=pval_clip[0], vmax=pval_clip[1])
        pvals_plot = np.where(np.isnan(pvals), pval_clip[1], pvals)
        pvals_plot = np.clip(pvals_plot, pval_clip[0], pval_clip[1])
        edges_s = np.concatenate(([bin_centers_s[0]
                                   - (bin_centers_s[1] - bin_centers_s[0]) / 2],
                                   bin_centers_s
                                   + (bin_centers_s[1] - bin_centers_s[0]) / 2))
        ax_pval.pcolormesh(edges_s, [0, 1], pvals_plot[np.newaxis, :],
                           cmap=cmap, norm=norm, shading='flat')
        ax_pval.set_yticks([])

        cax = inset_axes(ax_sig, width="3%", height="35%",
                         loc='upper left', borderpad=1.5)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        boundaries = np.logspace(np.log10(pval_clip[0]),
                                  np.log10(pval_clip[1]), 256)
        cb = plt.colorbar(sm, cax=cax, orientation='vertical',
                          boundaries=boundaries, extend='neither')
        cax.set_title('p value', fontsize=10, pad=4, fontweight='bold')
        cb.ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.05]))
        cb.ax.yaxis.set_major_formatter(FixedFormatter(['0.001', '0.01', '0.05']))
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=7)
        # (significance is conveyed by the p-value colour strip below; no stars.)
    ax_pval.axvline(0, color='orange', linewidth=2)

    def _flatten(seq):
        """Flatten a per-group event list (flat or list-of-lists) -> 1-D array."""
        flat = []
        for el in (seq or []):
            if isinstance(el, (list, tuple, np.ndarray)):
                flat.extend(float(x) for x in el)
            else:
                flat.append(float(el))
        return np.asarray(flat, dtype=float)

    def _draw_hist(ax, data_a, data_b, bin_ms, ylab, prob=False):
        """Histogram row. When ``prob``, each group's bars are the FRACTION of
        that group's events per bin (weights = 1/N), so the row reads as a
        probability distribution (bars sum to <=1 over the full range) and the
        two groups are comparable regardless of event count."""
        bin_w = max(1e-3, bin_ms / 1000.0)
        edges = np.arange(xlim[0], xlim[1] + bin_w, bin_w)
        drawn = False
        for data, color, label in [(data_a, color_a, label_a),
                                   (data_b, color_b, label_b)]:
            arr = _flatten(data)
            if arr.size == 0:
                continue
            _w = (np.full(arr.size, 1.0 / arr.size) if prob else None)
            ax.hist(arr, bins=edges, weights=_w, color=color,
                    alpha=0.45, label=label)
            drawn = True
        ax.axvline(0, color='orange', linewidth=2)
        ax.set_ylabel('P' if prob else ylab, fontweight='bold')
        ax.set_xlim(*xlim)
        if drawn:
            ax.legend(frameon=False, loc='upper left', fontsize=7)

    # Optional histogram rows below the p-value strip (tone first, then licks).
    _bottom_ax = ax_pval                     # row that carries the x-axis label
    if ax_tone is not None:
        _draw_hist(ax_tone, tone_times_a, tone_times_b,
                   tone_hist_bin_ms, tone_hist_label)
        ax_pval.tick_params(labelbottom=False)
        _bottom_ax = ax_tone
    if ax_lick is not None:
        if ax_tone is not None:
            ax_tone.tick_params(labelbottom=False)
        _draw_hist(ax_lick, lick_times_a, lick_times_b,
                   lick_hist_bin_ms, lick_hist_label, prob=True)
        _bottom_ax = ax_lick
    _bottom_ax.set_xlabel('Time from event (s)', fontweight='bold')

    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return bin_centers_s, pvals


def plot_vm_ap_lick_panel(df_a, df_b,
                          outcome_a='Hit', outcome_b='Hit',
                          label_a='Naive', label_b='Expert',
                          color_a='black', color_b='red',
                          title='', lick_panel=False,
                          lick_outcomes=('Hit', 'Hit'),
                          lick_labels=('Naive first lick',
                                       'Expert first lick'),
                          # axes / windows
                          ws_fs=20000, baseline_sec=1.0, recording_sec=2.0,
                          vm_xlim=(-0.2, 1.0), vm_ylim=(-5, 10),
                          lick_ylim=(0, 0.2), ap_ylim=None,
                          lick_threshold=0.1, min_ili_sec=0.1,
                          signal_prefix='Vm', signal_ylabel='ΔVm (mV)',
                          sample_unit='cell', include_ap=True,
                          # stats / colorbar
                          pval_bin_ms=10, pval_clip=(0.001, 1.0),
                          # save / preview
                          save_dir=None, save_name_base=None,
                          save_figures=True, save_svg=True, save_png=True,
                          png_dpi=300, preview=True):
    """Signal mean/SEM + per-bin stats, optional lick and AP panels.

    Whole-cell defaults preserve the historical Vm/AP layout. LFP callers pass
    ``signal_prefix='LFP'`` and ``include_ap=False`` so animal-level LFP never
    enters the spike detector.
    """
    bin_centers_s, pvals = None, None

    # Per-cell mean traces
    cell_means_a = []
    for trials in df_a[f'{signal_prefix}_{outcome_a}_all']:
        ts = safe_array_list(trials)
        if ts:
            cell_means_a.append(np.mean(np.vstack(ts), axis=0))
    cell_means_b = []
    for trials in df_b[f'{signal_prefix}_{outcome_b}_all']:
        ts = safe_array_list(trials)
        if ts:
            cell_means_b.append(np.mean(np.vstack(ts), axis=0))

    n_lick = 1 if lick_panel else 0
    height_ratios = ([4, 0.4] + ([1.5] if lick_panel else [])
                     + ([1.5] if include_ap else []))
    fig = plt.figure(figsize=(8, 9 if lick_panel else 7),
                     constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.04,
                                     wspace=0.02, hspace=0.03)

    gs = fig.add_gridspec(nrows=2 + n_lick + int(include_ap), ncols=1,
                          height_ratios=height_ratios)
    ax_vm = fig.add_subplot(gs[0])
    ax_pval = fig.add_subplot(gs[1], sharex=ax_vm)
    if lick_panel:
        ax_lick = fig.add_subplot(gs[2], sharex=ax_vm)
        ax_ap = fig.add_subplot(gs[3], sharex=ax_vm) if include_ap else None
    else:
        ax_lick = None
        ax_ap = fig.add_subplot(gs[2], sharex=ax_vm) if include_ap else None

    # Top: mean +/- SEM ACROSS CELLS (the cell is the statistical unit, matching
    # the per-bin Mann-Whitney below). Use the per-cell mean traces, NOT the raw
    # trial pool, so SEM reflects cell-to-cell spread — and a single cell (N=1)
    # correctly shows NO band.
    for cell_means, color, label in [(cell_means_a, color_a, label_a),
                                     (cell_means_b, color_b, label_b)]:
        vm_mean, vm_sem, _ = trace_mean_sem(cell_means)
        if vm_mean is not None:
            time_x = np.linspace(-baseline_sec, recording_sec, len(vm_mean))
            ax_vm.plot(time_x, vm_mean, color=color, linewidth=2.5, label=label)
            if vm_sem is not None and len(cell_means) > 1:
                ax_vm.fill_between(time_x, vm_mean - vm_sem, vm_mean + vm_sem,
                                   color=color, alpha=0.2)
    ax_vm.axvline(0, color='orange', linewidth=2)
    ax_vm.set_ylabel(signal_ylabel, fontweight='bold')
    ax_vm.set_title(title, fontweight='bold')
    ax_vm.set_xlim(*vm_xlim)
    if vm_ylim is not None:
        ax_vm.set_ylim(*vm_ylim)
    ax_vm.legend(frameon=False, loc='upper right')
    ax_vm.tick_params(labelbottom=False)

    # p-value heatmap
    bin_centers_s, pvals = per_bin_mannwhitney(
        cell_means_a, cell_means_b, fs=ws_fs,
        bin_ms=pval_bin_ms, baseline_sec=baseline_sec)
    if pvals is not None and len(pvals) > 0:
        from matplotlib.colors import LogNorm
        from matplotlib.ticker import FixedLocator, FixedFormatter
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        cmap = plt.cm.get_cmap('jet_r')
        norm = LogNorm(vmin=pval_clip[0], vmax=pval_clip[1])
        pvals_plot = np.where(np.isnan(pvals), pval_clip[1], pvals)
        pvals_plot = np.clip(pvals_plot, pval_clip[0], pval_clip[1])
        edges_s = np.concatenate(([bin_centers_s[0]
                                   - (bin_centers_s[1] - bin_centers_s[0]) / 2],
                                   bin_centers_s
                                   + (bin_centers_s[1] - bin_centers_s[0]) / 2))
        ax_pval.pcolormesh(edges_s, [0, 1], pvals_plot[np.newaxis, :],
                           cmap=cmap, norm=norm, shading='flat')
        ax_pval.set_yticks([])
        ax_pval.tick_params(labelbottom=(not lick_panel and ax_ap is None))

        cax = inset_axes(ax_vm, width="3%", height="35%",
                         loc='upper left', borderpad=1.5)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        boundaries = np.logspace(np.log10(pval_clip[0]),
                                  np.log10(pval_clip[1]), 256)
        cb = plt.colorbar(sm, cax=cax, orientation='vertical',
                          boundaries=boundaries, extend='neither')
        cax.set_title('p value', fontsize=10, pad=4, fontweight='bold')
        cb.ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.05]))
        cb.ax.yaxis.set_major_formatter(FixedFormatter(['0.001', '0.01', '0.05']))
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=7)
    ax_pval.axvline(0, color='orange', linewidth=2)

    # Optional first-lick PSTH
    if lick_panel and ax_lick is not None:
        for df, oc, color, llabel in [(df_a, lick_outcomes[0], color_a, lick_labels[0]),
                                       (df_b, lick_outcomes[1], color_b, lick_labels[1])]:
            trials = []
            for x in df[f'Lick_{oc}_all']:
                trials.extend(safe_array_list(x))
            lt, lp, _, _ = first_lick_probability_psth(
                trials, fs=ws_fs, threshold=lick_threshold,
                min_ili_sec=min_ili_sec,
                tone_baseline_sec=baseline_sec, response_window_sec=1.0,
                total_window_sec=(-baseline_sec, recording_sec), bin_ms=50)
            if lt is not None:
                width = np.mean(np.diff(lt)) if len(lt) > 1 else 0.05
                ax_lick.bar(lt, lp, width=width, color=color, alpha=0.6, label=llabel)
        ax_lick.axvline(0, color='orange', linewidth=2)
        ax_lick.set_ylabel('P(first lick/bin)', fontweight='bold')
        ax_lick.set_ylim(*lick_ylim)
        ax_lick.legend(frameon=False, loc='upper right')
        ax_lick.tick_params(labelbottom=False)

    # AP PSTH (whole-cell only).
    if include_ap and ax_ap is not None:
        for df, oc, color, label in [(df_a, outcome_a, color_a, label_a),
                                      (df_b, outcome_b, color_b, label_b)]:
            vm_trials = []
            for _, r in df.iterrows():
                vm_trials.extend(safe_array_list(r[f'{signal_prefix}_{oc}_all']))
            ct = df['Cell_type'].dropna().iloc[0] if len(df) else 'MSN'
            ap_t, ap_r, _ = firing_rate_psth(vm_trials, ct, fs=ws_fs,
                                              bin_ms=50, baseline_sec=baseline_sec)
            if ap_t is not None:
                width = np.mean(np.diff(ap_t)) if len(ap_t) > 1 else 0.05
                ax_ap.bar(ap_t, ap_r, width=width, color=color, alpha=0.9,
                          label=label)
        ax_ap.axvline(0, color='orange', linewidth=2)
        ax_ap.set_ylabel('AP (Hz)', fontweight='bold')
        if ap_ylim is not None:
            ax_ap.set_ylim(*ap_ylim)
        ax_ap.legend(frameon=False, loc='upper right')

    bottom_ax = ax_ap if ax_ap is not None else \
        (ax_lick if ax_lick is not None else ax_pval)
    bottom_ax.set_xlabel('Time from Tone (s)', fontweight='bold')
    bottom_ax.tick_params(labelbottom=True)

    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return bin_centers_s, pvals


def paired_plot(df, col_a, col_b, label_a, label_b, title, ylabel='Value',
                color_a='black', color_b='red',
                save_dir=None, save_name_base=None,
                save_figures=True, save_svg=True, save_png=True, png_dpi=300,
                preview=True):
    sub = df[[col_a, col_b]].dropna().copy()
    if sub.empty:
        print(f"No paired data for {title}")
        return
    fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.05)
    x1, x2 = 0.35, 0.65
    mean_a, mean_b = sub[col_a].mean(), sub[col_b].mean()
    sem_a = sub[col_a].sem() if len(sub) > 1 else 0
    sem_b = sub[col_b].sem() if len(sub) > 1 else 0
    jitter_a = np.random.normal(0, 0.012, size=len(sub))
    jitter_b = np.random.normal(0, 0.012, size=len(sub))
    ax.scatter(np.full(len(sub), x1) + jitter_a, sub[col_a], color='0.7', alpha=0.8, zorder=2)
    ax.scatter(np.full(len(sub), x2) + jitter_b, sub[col_b], color='0.7', alpha=0.8, zorder=2)
    ax.errorbar(x1, mean_a, yerr=sem_a, fmt='o', color=color_a, capsize=4,
                markersize=8, linewidth=2, zorder=3)
    ax.errorbar(x2, mean_b, yerr=sem_b, fmt='o', color=color_b, capsize=4,
                markersize=8, linewidth=2, zorder=3)

    if len(sub) < 2:
        p, stat_text, star = np.nan, "n < 2, no stats", "n/a"
    else:
        try:
            _, p = wilcoxon(sub[col_a], sub[col_b])
            star = stars_from_p(p)
            stat_text = f"Wilcoxon p = {p:.3g}"
        except ValueError:
            p, stat_text, star = np.nan, "stats failed", "n/a"

    ymax = np.nanmax(sub[[col_a, col_b]].to_numpy())
    ymin = np.nanmin(sub[[col_a, col_b]].to_numpy())
    yr = max(ymax - ymin, 1)
    yb = ymax + 0.1 * yr
    ax.plot([x1, x1, x2, x2], [yb, yb + 0.03*yr, yb + 0.03*yr, yb],
            color='k', linewidth=1.5)
    ax.text((x1 + x2) / 2, yb + 0.05*yr, star, ha='center', va='bottom', fontsize=16)
    ax.set_xticks([x1, x2]); ax.set_xticklabels([label_a, label_b], rotation=20)
    ax.set_xlim(0.2, 0.8); ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(f"{title}\n{stat_text}", fontweight='bold')
    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def unpaired_plot(df_a, df_b, col, label_a, label_b, title, ylabel='Value',
                  color_a='black', color_b='red',
                  save_dir=None, save_name_base=None,
                  save_figures=True, save_svg=True, save_png=True, png_dpi=300,
                  preview=True):
    a = df_a[col].dropna().to_numpy()
    b = df_b[col].dropna().to_numpy()
    if len(a) == 0 or len(b) == 0:
        print(f"No unpaired data for {title}")
        return
    fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.05)
    x1, x2 = 0.35, 0.65
    jitter_a = np.random.normal(0, 0.015, size=len(a))
    jitter_b = np.random.normal(0, 0.015, size=len(b))
    ax.scatter(np.full(len(a), x1) + jitter_a, a, color='0.7', alpha=0.8, zorder=2)
    ax.scatter(np.full(len(b), x2) + jitter_b, b, color='0.7', alpha=0.8, zorder=2)
    ax.errorbar(x1, np.mean(a), yerr=sem(a), fmt='o', color=color_a, capsize=4,
                markersize=8, linewidth=2, zorder=3)
    ax.errorbar(x2, np.mean(b), yerr=sem(b), fmt='o', color=color_b, capsize=4,
                markersize=8, linewidth=2, zorder=3)
    _, p = mannwhitneyu(a, b, alternative='two-sided')
    star = stars_from_p(p)
    ymax = np.nanmax(np.concatenate([a, b]))
    ymin = np.nanmin(np.concatenate([a, b]))
    yr = max(ymax - ymin, 1)
    yb = ymax + 0.1 * yr
    ax.plot([x1, x1, x2, x2], [yb, yb + 0.03*yr, yb + 0.03*yr, yb],
            color='k', linewidth=1.5)
    ax.text((x1 + x2) / 2, yb + 0.05*yr, star, ha='center', va='bottom', fontsize=16)
    ax.set_xticks([x1, x2]); ax.set_xticklabels([label_a, label_b], rotation=20)
    ax.set_xlim(0.2, 0.8); ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(f"{title}\nMann-Whitney p = {p:.3g}", fontweight='bold')
    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def behavior_summary_plot(df, hit_col='Hit_rate', fa_col='FA_rate',
                          title='Behavioral performance',
                          save_dir=None, save_name_base=None,
                          save_figures=True, save_svg=True, save_png=True,
                          png_dpi=300, preview=True):
    """Side-by-side Hit rate vs FA rate for one group (typically Expert)."""
    hit_vals = df[hit_col].dropna().to_numpy()
    fa_vals  = df[fa_col].dropna().to_numpy()
    if len(hit_vals) == 0 and len(fa_vals) == 0:
        print(f"No data for {title}")
        return
    fig, ax = plt.subplots(figsize=(5, 6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.05)
    x_hit, x_fa = 0.35, 0.65

    if len(hit_vals) > 0:
        jitter = np.random.normal(0, 0.012, size=len(hit_vals))
        ax.scatter(np.full(len(hit_vals), x_hit) + jitter, hit_vals,
                   color='0.7', alpha=0.8, zorder=2)
        ax.errorbar(x_hit, np.mean(hit_vals),
                    yerr=sem(hit_vals) if len(hit_vals) > 1 else 0,
                    fmt='o', color='#2ca02c', capsize=4, markersize=10,
                    linewidth=2, zorder=3)
    if len(fa_vals) > 0:
        jitter = np.random.normal(0, 0.012, size=len(fa_vals))
        ax.scatter(np.full(len(fa_vals), x_fa) + jitter, fa_vals,
                   color='0.7', alpha=0.8, zorder=2)
        ax.errorbar(x_fa, np.mean(fa_vals),
                    yerr=sem(fa_vals) if len(fa_vals) > 1 else 0,
                    fmt='o', color='#d62728', capsize=4, markersize=10,
                    linewidth=2, zorder=3)

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.7, label='chance (0.5)')
    ax.axhline(1.0, color='lightgray', linestyle='--', alpha=0.5)
    ax.axhline(0.0, color='lightgray', linestyle='--', alpha=0.5)

    sub = df[[hit_col, fa_col]].dropna()
    if len(sub) >= 2:
        try:
            _, p = wilcoxon(sub[hit_col], sub[fa_col])
            star = stars_from_p(p)
            ymax = 1.0
            ax.plot([x_hit, x_hit, x_fa, x_fa],
                    [ymax + 0.02, ymax + 0.05, ymax + 0.05, ymax + 0.02],
                    color='k', linewidth=1.5)
            ax.text((x_hit + x_fa) / 2, ymax + 0.07, star,
                    ha='center', va='bottom', fontsize=16)
            stat_text = f"Wilcoxon p = {p:.3g}"
        except ValueError:
            stat_text = "stats failed"
    else:
        stat_text = f"n_Hit={len(hit_vals)}, n_FA={len(fa_vals)}"

    ax.set_xticks([x_hit, x_fa])
    ax.set_xticklabels([f'Hit rate\n(n={len(hit_vals)})',
                        f'FA rate\n(n={len(fa_vals)})'], rotation=0)
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(-0.05, 1.20)
    ax.set_ylabel('Probability', fontweight='bold')
    ax.set_title(f"{title}\n{stat_text}", fontweight='bold')
    ax.legend(frameon=False, loc='lower left', fontsize=10)
    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    
    
def behavior_metric_plot(df_naive, df_expert, col,
                         title='', ylabel='Probability',
                         color_naive='#2ca02c', color_expert='#1f77b4',
                         ylim=None, hline=None,
                         save_dir=None, save_name_base=None,
                         save_figures=True, save_svg=True, save_png=True,
                         png_dpi=300, preview=True):
    """Open circles for individual cells, closed circle + SEM for the mean.
    Mann-Whitney p-value annotated above. Matches Berhanu-Tessema et al.
    panel D/E/F style: Naive (green, left) vs Expert (blue, right)."""
    a = df_naive[col].dropna().to_numpy()
    b = df_expert[col].dropna().to_numpy()
    if len(a) == 0 and len(b) == 0:
        print(f"No data for {title}")
        return

    fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.05)
    x_n, x_e = 0.35, 0.65

    # Open-circle scatter (facecolors='none' to keep it open like the paper)
    if len(a) > 0:
        jitter = np.random.normal(0, 0.015, size=len(a))
        ax.scatter(np.full(len(a), x_n) + jitter, a,
                   facecolors='none', edgecolors=color_naive,
                   linewidth=1.5, s=60, alpha=0.9, zorder=2)
        ax.errorbar(x_n + 0.06, np.mean(a),
                    yerr=sem(a) if len(a) > 1 else 0,
                    fmt='o', color=color_naive,
                    markerfacecolor=color_naive, markeredgecolor=color_naive,
                    capsize=4, markersize=10, linewidth=2, zorder=3)
    if len(b) > 0:
        jitter = np.random.normal(0, 0.015, size=len(b))
        ax.scatter(np.full(len(b), x_e) + jitter, b,
                   facecolors='none', edgecolors=color_expert,
                   linewidth=1.5, s=60, alpha=0.9, zorder=2)
        ax.errorbar(x_e + 0.06, np.mean(b),
                    yerr=sem(b) if len(b) > 1 else 0,
                    fmt='o', color=color_expert,
                    markerfacecolor=color_expert, markeredgecolor=color_expert,
                    capsize=4, markersize=10, linewidth=2, zorder=3)

    # Optional reference line (e.g. d'=0 or chance=0.5)
    if hline is not None:
        ax.axhline(hline, color='gray', linestyle=':', alpha=0.7)

    # Stats
    if len(a) > 0 and len(b) > 0:
        try:
            _, p = mannwhitneyu(a, b, alternative='two-sided')
            star = stars_from_p(p)
            stat_text = f"p = {p:.2g}"
        except ValueError:
            p, star, stat_text = np.nan, "n/a", "stats failed"
        if ylim is not None:
            yb = ylim[1] - 0.08 * (ylim[1] - ylim[0])
            yr = ylim[1] - ylim[0]
        else:
            ymax = np.nanmax(np.concatenate([a, b]))
            ymin = np.nanmin(np.concatenate([a, b]))
            yr = max(ymax - ymin, 1)
            yb = ymax + 0.08 * yr
        ax.plot([x_n, x_n, x_e, x_e],
                [yb, yb + 0.03*yr, yb + 0.03*yr, yb],
                color='k', linewidth=1.5)
        ax.text((x_n + x_e) / 2, yb + 0.05*yr, f"{star}  {stat_text}",
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_xticks([x_n, x_e])
    ax.set_xticklabels([f'Naïve\n(n={len(a)})',
                        f'Expert\n(n={len(b)})'])
    ax.set_xlim(0.15, 0.85)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontweight='bold')
    sns.despine()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)

def run_behavioral_characterization(
        dataset_cells, analysis_folder,
        restrict_to=None, min_trials=None,
        behavior_level='cell', run_per_celltype=False,
        color_naive='#2ca02c', color_expert='#1f77b4',
        preview=True,
        save_figures=True, save_svg=True, save_png=True, png_dpi=300):
    """Standalone behavioral characterization session (panels D-F).

    Naive (green) vs Expert (blue): Hit rate, FA rate, d', response time.
    Runs once across *all* cell types by default (restrict_to=None); pass a
    list of cell types to restrict. Re-uses ``dataset_cells`` (the columns
    Hit_rate, FA_rate, dprime and response_time_s must already be present per
    cell), so there is no heavy recomputation here.

    Parameters
    ----------
    dataset_cells : pandas.DataFrame
        One row per cell, with the behavioral metric columns already filled in.
    analysis_folder : str
        Root output folder; figures/CSV go in a "Behavioral_Characterization"
        subfolder beneath it.
    restrict_to : list[str] | None
        None -> use every cell type. A list -> keep only those cell types.
    min_trials : int | None
        If given, keep only cells that reached at least this many trials in at
        least one trial type (n_Go_total for Hit rate, n_NoGo_total for FA
        rate). This makes the reported n / filename tag reflect cells that
        actually qualified for behavioral characterization. None disables the
        extra filter and relies on the per-column NaN handling baked in during
        dataset building.
    behavior_level : {'cell', 'mouse'}
        'cell'  -> one open circle per recorded cell (matches this pipeline).
        'mouse' -> collapse to one row per mouse via groupby('Mouse_ID').mean()
        (matches the paper's mouse-level n).
    run_per_celltype : bool
        If True, also emit a per-cell-type breakdown into subfolders.
    color_naive, color_expert : str
        Marker colors for the two groups.
    preview : bool
        Show each figure interactively.
    save_figures, save_svg, save_png, png_dpi
        Forwarded to behavior_metric_plot / save_figure_multi.

    Returns
    -------
    df_behavior : pandas.DataFrame
        The (possibly mouse-collapsed) dataframe used for the plots.
    """
    save_kw = dict(save_figures=save_figures, save_svg=save_svg,
                   save_png=save_png, png_dpi=png_dpi)

    behavior_savedir = os.path.join(analysis_folder, "Behavioral_Characterization")
    os.makedirs(behavior_savedir, exist_ok=True)

    df_behavior = dataset_cells.copy()
    if restrict_to is not None:
        df_behavior = df_behavior[
            df_behavior['Cell_type'].isin(restrict_to)].copy()

    # Keep only cells that reached `min_trials` in at least one trial type
    # (Go for Hit rate, NoGo for FA rate). Done before any mouse collapse so it
    # acts on per-cell trial counts.
    if (min_trials is not None
            and {'n_Go_total', 'n_NoGo_total'} <= set(df_behavior.columns)):
        keep = ((df_behavior['n_Go_total'].fillna(0)  >= min_trials) |
                (df_behavior['n_NoGo_total'].fillna(0) >= min_trials))
        df_behavior = df_behavior[keep].copy()

    if behavior_level == 'mouse':
        agg_cols = ['Hit_rate', 'FA_rate', 'dprime', 'response_time_s',
                    'n_Go_total', 'n_NoGo_total']
        keep_first = ['Behavior_Category', 'Cell_type']
        df_behavior = (
            df_behavior
            .groupby('Mouse_ID', as_index=False)
            .agg({**{c: 'mean'  for c in agg_cols if c in df_behavior.columns},
                  **{c: 'first' for c in keep_first if c in df_behavior.columns}})
        )

    naive_df  = df_behavior.loc[df_behavior['Behavior_Category'] == 'Naive'].copy()
    expert_df = df_behavior.loc[df_behavior['Behavior_Category'] == 'Expert'].copy()
    n_naive   = len(naive_df)
    n_expert  = len(expert_df)

    scope = "AllCellTypes" if restrict_to is None else "_".join(restrict_to)
    trials_sfx = "" if min_trials is None else f"_min{min_trials}"
    level_sfx = "" if behavior_level == 'cell' else f"_{behavior_level}level"
    behavior_tag = f"{scope}_Nai{n_naive}_Exp{n_expert}{trials_sfx}{level_sfx}"

    print(f"\n{'='*60}\nBehavioral characterization ({behavior_tag})")
    print(f"Naive cells: {n_naive}  |  Expert cells: {n_expert}\n{'='*60}")

    # (column, title, ylabel, ylim, hline, filename-base)
    panels = [
        ('Hit_rate',        'Hit rate',                   'P(Lick)',            (-0.02, 1.05), None, 'Hit'),
        ('FA_rate',         'False alarm rate',           'P(Lick)',            (-0.02, 1.05), None, 'FA'),
        ('dprime',          "d' (discriminability)",      "d'",                 None,          0,    'dprime'),
        ('response_time_s', 'Response time (Hit trials)', 'Time from tone (s)', None,          None, 'RT'),
    ]
    for col, ttl, ylab, ylim_, hline_, fbase in panels:
        behavior_metric_plot(
            df_naive=naive_df, df_expert=expert_df, col=col,
            title=ttl, ylabel=ylab,
            color_naive=color_naive, color_expert=color_expert,
            ylim=ylim_, hline=hline_,
            save_dir=behavior_savedir,
            save_name_base=f'{fbase}_{behavior_tag}',
            preview=preview, **save_kw,
        )

    # ---- Save behavioral summary table ----
    behavior_cols = [c for c in ['Mouse_ID', 'Cell_counter', 'Cell_type',
                                 'Behavior_Category', 'n_Go_total', 'n_NoGo_total',
                                 'Hit_rate', 'FA_rate', 'dprime', 'response_time_s']
                     if c in df_behavior.columns]
    behavior_csv = os.path.join(behavior_savedir,
                                f'behavioral_metrics_{behavior_tag}.csv')
    df_behavior[behavior_cols].to_csv(behavior_csv, index=False)
    print(f"\u2705 Saved behavioral table: {behavior_csv}")

    # ---- Optional per-cell-type breakdown ----
    if run_per_celltype:
        for ctype in df_behavior['Cell_type'].dropna().unique():
            ctype_dir = os.path.join(behavior_savedir, ctype)
            os.makedirs(ctype_dir, exist_ok=True)
            nai = naive_df[naive_df['Cell_type'] == ctype]
            exp = expert_df[expert_df['Cell_type'] == ctype]
            if len(nai) == 0 and len(exp) == 0:
                continue
            for col, ttl, ylab, ylim_, hline_, _ in panels:
                behavior_metric_plot(
                    df_naive=nai, df_expert=exp, col=col,
                    title=f'{ctype}: {ttl}', ylabel=ylab,
                    color_naive=color_naive, color_expert=color_expert,
                    ylim=ylim_, hline=hline_,
                    save_dir=ctype_dir,
                    save_name_base=f'{ctype}_{ttl.replace(" ", "_")}_'
                                   f'Nai_{len(nai)}_Exp_{len(exp)}',
                    preview=preview, **save_kw,
                )

    return df_behavior
# =========================================================
# INTRINSIC CHARACTERIZATION PLOTS
# =========================================================
from sippylab_analysis.analysis_helpers import (
    pairwise_stats, _parse_fi, _recompute_fi_from_sweeps,
    _compute_baseline_ap_rate, _scalar,
)


def _draw_brackets(ax, stats, groups_dict, x_positions):
    """Draw pairwise significance brackets above a scatter cloud."""
    all_vals = np.concatenate([
        v[~np.isnan(v)] for v in groups_dict.values() if len(v) > 0
    ])
    if len(all_vals) == 0:
        return
    ymax = np.nanmax(all_vals)
    ymin = np.nanmin(all_vals)
    yr   = max(abs(ymax - ymin), 1)
    step = 0.12 * yr

    stats_sorted = sorted(
        stats, key=lambda x: x[2] if not np.isnan(x[2]) else 1
    )
    current_top = ymax + 0.08 * yr
    for la, lb, p, star in stats_sorted:
        xa = x_positions.get(la)
        xb = x_positions.get(lb)
        if xa is None or xb is None:
            continue
        y = current_top + step
        ax.plot([xa, xa, xb, xb],
                [y - 0.02*yr, y, y, y - 0.02*yr],
                color='k', linewidth=1.2)
        p_str = f"p = {p:.2g}" if not np.isnan(p) else "n/a"
        ax.text((xa + xb) / 2, y + 0.01*yr,
                f"{star}  {p_str}",
                ha='center', va='bottom', fontsize=10)
        current_top = y + 0.04 * yr


def scatter_with_mean(ax, groups_dict, ylabel, title,
                      celltype_order, celltype_color,
                      x_positions=None, show_stats=True, ylim=None):
    """
    Open-circle individual cells + closed mean ± SEM per group.
    Pairwise Mann-Whitney brackets above.
    Matches panel D / E / F / I / K style.

    Parameters
    ----------
    ax : matplotlib Axes
    groups_dict : dict {label: np.ndarray of values}
    ylabel, title : str
    celltype_order : list[str]
    celltype_color : dict {label: hex color}
    x_positions : dict {label: float} | None  (auto if None)
    show_stats : bool
    """
    labels = [l for l in celltype_order if l in groups_dict]
    if x_positions is None:
        x_positions = {l: i for i, l in enumerate(labels)}

    for label in labels:
        vals = groups_dict[label]
        vals = vals[~np.isnan(vals)]
        x = x_positions[label]
        color = celltype_color.get(label, 'gray')
        if len(vals) == 0:
            continue
        jitter = np.random.normal(0, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), x) + jitter, vals,
                   facecolors='none', edgecolors=color,
                   s=60, linewidths=1.5, alpha=0.9, zorder=2)
        ax.errorbar(x, np.mean(vals),
                    yerr=sem(vals) if len(vals) > 1 else 0,
                    fmt='o', color=color,
                    markerfacecolor=color, markeredgecolor=color,
                    capsize=4, markersize=10, linewidth=2.5, zorder=3)

    ax.axhline(0, color='k', linewidth=1.2, alpha=0.6)
    ax.set_xticks([x_positions[l] for l in labels])
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontweight='bold')

    if show_stats:
        from sippylab_analysis.analysis_helpers import kruskal_dunn_stats
        kw_stat, kw_p, dunn_results = kruskal_dunn_stats(groups_dict, p_adjust='bonferroni')
        if not np.isnan(kw_p):
            ax.set_title(f"{title}\nKruskal-Wallis p = {kw_p:.3g}", fontweight='bold')
        _draw_brackets(ax, dunn_results, groups_dict, x_positions)

    if ylim is not None:
        ax.set_ylim(*ylim)

    sns.despine(ax=ax)
    return ax


def plot_fi_curve(df_intr, celltype_order, celltype_color,
                  fi_rate_scale=1.0, fi_current_scale=1.0,
                  xlim=None, ylim=None,
                  save_dir=None, save_name_base='PanelG_FIcurve',
                  save_figures=True, save_svg=True, save_png=True,
                  png_dpi=300, preview=True):
    """
    Panel G: F-I curve — mean ± SEM per cell type.
    No individual cell spots.

    Parameters
    ----------
    df_intr : DataFrame  (one row per cell, column 'FI_curve')
    fi_rate_scale : float
        Multiply stored rates by this to get Hz.
        F_I_Curved() stores counts/(pulse*fs), so fi_rate_scale = ws_fs.
    fi_current_scale : float
        Multiply stored currents by this to get pA. Typically 1.0 because
        F_I_Curved() already uses i_list in pA.
    """
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    fi_legend_handles = []

    for lbl in celltype_order:
        color = celltype_color.get(lbl, 'gray')
        sub_df = df_intr.loc[df_intr['Cell_type'] == lbl]
        if sub_df.empty:
            continue

        cell_fi_list = []
        for _, r in sub_df.iterrows():
            c_arr, rate_arr = _parse_fi(r['FI_curve'])
            if c_arr is None:
                c_arr, rate_arr = _recompute_fi_from_sweeps(r, fs=20000)
            if c_arr is not None:
                cell_fi_list.append((c_arr * fi_current_scale,
                                     rate_arr * fi_rate_scale))

        if len(cell_fi_list) == 0:
            print(f"  ⚠️  No valid F-I data for {lbl}")
            continue

        ref_currents = cell_fi_list[0][0]
        rates_matrix = []
        for c_arr, rate_arr in cell_fi_list:
            if (len(c_arr) == len(ref_currents)
                    and np.allclose(c_arr, ref_currents)):
                rates_matrix.append(rate_arr)
            else:
                rates_matrix.append(
                    np.interp(ref_currents, c_arr, rate_arr))

        rates_matrix = np.vstack(rates_matrix)
        mean_r = np.mean(rates_matrix, axis=0)
        sem_r  = sem(rates_matrix,  axis=0)

        h = ax.errorbar(ref_currents, mean_r, yerr=sem_r,
                        fmt='o-', color=color,
                        markerfacecolor=color,
                        markeredgecolor=color,
                        markersize=7, linewidth=2, capsize=3,
                        zorder=3, label=lbl)[0]
        fi_legend_handles.append(h)

    # Manual legend so labels are never _nolegend_
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=celltype_color.get(lbl, 'gray'),
               marker='o', markerfacecolor=celltype_color.get(lbl, 'gray'),
               linewidth=2, markersize=7, label=lbl)
        for lbl in celltype_order
        if lbl in df_intr['Cell_type'].values
    ]
    ax.legend(handles=legend_elements, frameon=False, loc='upper left')
    ax.set_xlabel('Current (pA)', fontweight='bold')
    ax.set_ylabel('AP (Hz)', fontweight='bold')
    ax.set_title('F-I curve', fontweight='bold')
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    sns.despine(ax=ax)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    
def intrinsic_by_expertise_plot(df_intr, metric_col, ylabel, title,
                                 celltype_order, celltype_color,
                                 ylim=None,
                                 save_dir=None, save_name_base=None,
                                 save_figures=True, save_svg=True,
                                 save_png=True, png_dpi=300,
                                 preview=True):
    """
    For each cell type: open circles per cell, closed mean ± SEM,
    Naive (left, lighter) vs Expert (right, darker), Mann-Whitney U.

    Layout: one subplot per cell type, side by side.
    """
    present_types = [ct for ct in celltype_order
                     if ct in df_intr['Cell_type'].values]
    if len(present_types) == 0:
        print(f"No data for {title}")
        return

    n_types = len(present_types)
    fig, axes = plt.subplots(1, n_types,
                              figsize=(3.5 * n_types, 6),
                              constrained_layout=True)
    if n_types == 1:
        axes = [axes]

    for ax, ctype in zip(axes, present_types):
        color = celltype_color.get(ctype, 'gray')

        # Lighter shade for Naive, full color for Expert
        naive_color  = color + '99'   # ~60 % opacity via hex alpha
        expert_color = color

        sub = df_intr.loc[df_intr['Cell_type'] == ctype].copy()
        naive_vals  = sub.loc[sub['Behavior_Category'] == 'Naive',
                               metric_col].dropna().to_numpy(dtype=float)
        expert_vals = sub.loc[sub['Behavior_Category'] == 'Expert',
                               metric_col].dropna().to_numpy(dtype=float)

        x_n, x_e = 0.35, 0.65

        # --- Naive ---
        if len(naive_vals) > 0:
            jitter = np.random.normal(0, 0.03, size=len(naive_vals))
            ax.scatter(np.full(len(naive_vals), x_n) + jitter, naive_vals,
                       facecolors='none', edgecolors=color,
                       linewidths=1.5, s=55, alpha=0.7, zorder=2)
            ax.errorbar(x_n, np.mean(naive_vals),
                        yerr=sem(naive_vals) if len(naive_vals) > 1 else 0,
                        fmt='o', color=color,
                        markerfacecolor='none',
                        markeredgecolor=color,
                        markeredgewidth=2,
                        capsize=4, markersize=10,
                        linewidth=2, zorder=3)

        # --- Expert ---
        if len(expert_vals) > 0:
            jitter = np.random.normal(0, 0.03, size=len(expert_vals))
            ax.scatter(np.full(len(expert_vals), x_e) + jitter, expert_vals,
                       facecolors='none', edgecolors=color,
                       linewidths=1.5, s=55, alpha=0.7, zorder=2)
            ax.errorbar(x_e, np.mean(expert_vals),
                        yerr=sem(expert_vals) if len(expert_vals) > 1 else 0,
                        fmt='o', color=color,
                        markerfacecolor=color,
                        markeredgecolor=color,
                        capsize=4, markersize=10,
                        linewidth=2, zorder=3)

        # --- Stats ---
        if len(naive_vals) >= 2 and len(expert_vals) >= 2:
            try:
                _, p = mannwhitneyu(naive_vals, expert_vals,
                                    alternative='two-sided')
                star = stars_from_p(p)
                stat_text = f"p = {p:.2g}"
            except ValueError:
                p, star, stat_text = np.nan, "n/a", "stats failed"

            all_vals = np.concatenate([naive_vals, expert_vals])
            ymax = np.nanmax(all_vals)
            ymin = np.nanmin(all_vals)
            yr   = max(abs(ymax - ymin), 1)
            yb   = ymax + 0.08 * yr

            ax.plot([x_n, x_n, x_e, x_e],
                    [yb, yb + 0.03*yr, yb + 0.03*yr, yb],
                    color='k', linewidth=1.2)
            ax.text((x_n + x_e) / 2, yb + 0.05*yr,
                    f"{star}  {stat_text}",
                    ha='center', va='bottom',
                    fontsize=10, fontweight='bold')
        else:
            stat_text = (f"n_Naive={len(naive_vals)}, "
                         f"n_Expert={len(expert_vals)}")

        ax.set_xticks([x_n, x_e])
        ax.set_xticklabels([f'Naïve\n(n={len(naive_vals)})',
                            f'Expert\n(n={len(expert_vals)})'],
                           fontsize=10)
        ax.set_xlim(0.15, 0.85)
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_title(f'{ctype}', fontweight='bold', color=color)
        ax.axhline(0, color='k', linewidth=0.8, alpha=0.4)
        if ylim is not None:
            ax.set_ylim(*ylim)
        sns.despine(ax=ax)

    fig.suptitle(title, fontweight='bold', fontsize=13)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    
    
def plot_celltype_heatmaps(df, ctype,
                           group_label='',            # <-- NEW: 'Naive' / 'Expert' / ''
                           ws_fs=20000, baseline_sec=1.0, recording_sec=2.0,
                           vm_xlim=(-0.2, 1.0),
                           cmap='jet', vmin=-10, vmax=15,
                           min_trials=5,
                           signal_prefix='Vm', signal_label='ΔVm (mV)',
                           row_unit='Cell',
                           save_dir=None, save_name_base=None,
                           save_figures=True, save_svg=True, save_png=True,
                           png_dpi=300, preview=True):
    """
    Four-panel heatmap of per-cell mean Vm traces during the Go/NoGo task.
    Panels: Hit, Miss, False Alarm, Correct Rejection.
    Cell IDs start at 1; sorted top->bottom by overall post-tone change.
    """
    outcomes = [
        ('Hit',               'Hit'),
        ('Miss',              'Miss'),
        ('False Alarm',       'Timeout'),
        ('Correct Rejection', 'CorrectRejection'),
    ]

    fig, axes = plt.subplots(
        1, 4, figsize=(16, 6), constrained_layout=True, sharey=False)

    any_data = False
    last_mesh = None
    for ax, (disp_label, oc_key) in zip(axes, outcomes):
        col = f'{signal_prefix}_{oc_key}_all'
        trial_col = f'{oc_key}_trial'

        cell_means = []
        for _, r in df.iterrows():
            if trial_col in df.columns and r.get(trial_col, 0) < min_trials:
                continue
            ts = safe_array_list(r[col])
            if ts:
                cell_means.append(np.mean(np.vstack(ts), axis=0))

        if len(cell_means) == 0:
            ax.set_title(f'{disp_label}\n(no cells)', fontweight='bold')
            ax.set_xlabel('Time from Tone (s)', fontweight='bold')
            ax.set_yticks([])
            continue

        any_data = True
        mat = np.vstack(cell_means)
        time_x = np.linspace(-baseline_sec, recording_sec, mat.shape[1])

        # (3) Sort by OVERALL post-tone change (mean Vm 0->1 s minus
        #     baseline -0.2->0 s), descending so most up-regulated is on top.
        base_mask = (time_x >= -0.2) & (time_x < 0)
        post_mask = (time_x >= 0) & (time_x <= 1.0)
        baseline_val = np.mean(mat[:, base_mask], axis=1)
        post_val     = np.mean(mat[:, post_mask], axis=1)
        overall_change = post_val - baseline_val
        order = np.argsort(overall_change)[::-1]   # descending
        mat = mat[order]

        n_cells = mat.shape[0]
        # (2) Cell IDs start at 1: explicit cell edges (0.5 .. n+0.5) + shading=
        # 'flat' so a SINGLE-cell panel still renders. pcolormesh(shading=
        # 'nearest') draws nothing when there is only one row.
        y_edges = np.arange(0.5, n_cells + 1.5)
        _dt = (time_x[1] - time_x[0]) if len(time_x) > 1 else 1.0
        x_edges = np.concatenate([time_x - _dt / 2.0, [time_x[-1] + _dt / 2.0]])

        # (4) Fixed colorbar range via vmin/vmax
        last_mesh = ax.pcolormesh(
            x_edges, y_edges, mat,
            cmap=cmap, vmin=vmin, vmax=vmax,
            shading='flat',
            rasterized=True,          # <-- rasterize just the mesh
        )

        ax.axvline(0, color='k', linewidth=1.5)
        ax.set_xlim(*vm_xlim)
        ax.set_ylim(n_cells + 0.5, 0.5)     # invert: cell 1 at top
        # Cell # is a count -> integer ticks only.
        _yt = _integer_cell_ticks(n_cells)
        ax.set_yticks(_yt)
        ax.set_yticklabels([str(int(v)) for v in _yt])
        ax.set_title(f'{disp_label}\n(n={n_cells} {row_unit.lower()}s)',
                     fontweight='bold')
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel(f'{row_unit} #' if ax is axes[0] else '', fontweight='bold')

    if not any_data:
        print(f"No heatmap data for {ctype}")
        plt.close(fig)
        return

    if last_mesh is not None:
        cb = fig.colorbar(last_mesh, ax=axes, location='right',
                          fraction=0.025, pad=0.02)
        cb.set_label(signal_label, fontweight='bold')

    # Only the suptitle changes to include the group label:
    suptitle = (f'{ctype} ({group_label}): per-{row_unit.lower()} '
                f'{signal_prefix} heatmaps' if group_label else
                f'{ctype}: per-{row_unit.lower()} {signal_prefix} heatmaps')
    fig.suptitle(suptitle, fontweight='bold', fontsize=14)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def plot_paired_outcome_heatmaps(df, ctype, pair,
                                 group_label='',
                                 ws_fs=20000, baseline_sec=1.0, recording_sec=2.0,
                                 vm_xlim=(-0.2, 1.0),
                                 cmap='bwr', vmin=-15, vmax=15,
                                 min_trials=5,
                                 signal_prefix='Vm', signal_label='ΔVm (mV)',
                                 row_unit='Cell',
                                 save_dir=None, save_name_base=None,
                                 save_figures=True, save_svg=True, save_png=True,
                                 png_dpi=300, preview=True):
    """Two-panel per-cell Vm heatmap for ONE outcome pair, shared cells + order.

    Unlike :func:`plot_celltype_heatmaps` (which filters and sorts each panel
    independently), this includes only cells that reach ``min_trials`` in BOTH
    outcomes of ``pair``, and draws the SAME cell on the SAME row of both panels.
    Rows are sorted by the FIRST panel's post-tone change (mean Vm 0..1 s minus
    baseline -0.2..0 s), descending, and that order is applied to both panels.

    Parameters
    ----------
    pair : ((disp_a, key_a), (disp_b, key_b))
        Display label + storage-key for each outcome. Storage keys index the
        ``Vm_<key>_all`` / ``<key>_trial`` columns (FalseAlarm == 'Timeout').
        Panel A is the LEFT panel and drives the row order.

    Returns
    -------
    list of (Mouse_ID, Cell_counter) in row order (top->bottom), or [] if no
    cell qualifies in both outcomes.
    """
    (disp_a, key_a), (disp_b, key_b) = pair
    col_a, col_b = (f'{signal_prefix}_{key_a}_all',
                    f'{signal_prefix}_{key_b}_all')
    tcol_a, tcol_b = f'{key_a}_trial', f'{key_b}_trial'

    # Shared cell set: >= min_trials in BOTH outcomes AND non-empty traces in both.
    means_a, means_b, cell_ids = [], [], []
    for _, r in df.iterrows():
        if r.get(tcol_a, 0) < min_trials or r.get(tcol_b, 0) < min_trials:
            continue
        ts_a = safe_array_list(r[col_a]) if col_a in df.columns else []
        ts_b = safe_array_list(r[col_b]) if col_b in df.columns else []
        if not ts_a or not ts_b:
            continue
        means_a.append(np.mean(np.vstack(ts_a), axis=0))
        means_b.append(np.mean(np.vstack(ts_b), axis=0))
        cell_ids.append((r.get('Mouse_ID'), r.get('Cell_counter')))

    if len(cell_ids) == 0:
        print(f"No paired-heatmap cells for {ctype} "
              f"({disp_a} & {disp_b}) — skip")
        return []

    mat_a = np.vstack(means_a)
    mat_b = np.vstack(means_b)
    time_x = np.linspace(-baseline_sec, recording_sec, mat_a.shape[1])

    # Order by panel A's post-tone change (descending), applied to BOTH panels.
    base_mask = (time_x >= -0.2) & (time_x < 0)
    post_mask = (time_x >= 0) & (time_x <= 1.0)
    change_a = np.mean(mat_a[:, post_mask], axis=1) - np.mean(mat_a[:, base_mask], axis=1)
    order = np.argsort(change_a)[::-1]
    mat_a, mat_b = mat_a[order], mat_b[order]
    ordered_ids = [cell_ids[i] for i in order]

    n_cells = mat_a.shape[0]
    # Explicit cell edges for BOTH axes + shading='flat'. pcolormesh(shading=
    # 'nearest') fails to render when there is only ONE row (it can't infer the
    # single cell's y-extent), which left the n=1 paired heatmaps blank. Explicit
    # edges are unambiguous for any n >= 1 and look identical for n > 1.
    y_edges = np.arange(0.5, n_cells + 1.5)                 # 0.5 .. n+0.5
    dt = (time_x[1] - time_x[0]) if len(time_x) > 1 else 1.0
    x_edges = np.concatenate([time_x - dt / 2.0, [time_x[-1] + dt / 2.0]])

    fig, axes = plt.subplots(1, 2, figsize=(9, 6),
                             constrained_layout=True, sharey=True)
    last_mesh = None
    for ax, mat, disp in [(axes[0], mat_a, disp_a), (axes[1], mat_b, disp_b)]:
        last_mesh = ax.pcolormesh(
            x_edges, y_edges, mat,
            cmap=cmap, vmin=vmin, vmax=vmax,
            shading='flat', rasterized=True)
        ax.axvline(0, color='k', linewidth=1.5)
        ax.set_xlim(*vm_xlim)
        ax.set_ylim(n_cells + 0.5, 0.5)     # invert: cell 1 (row 1) at top
        # Cell # is a count -> integer ticks only (matplotlib otherwise picks
        # fractional ticks like 0.6/0.8/1.0 on a small 1-cell range).
        _yt = _integer_cell_ticks(n_cells)
        ax.set_yticks(_yt)
        ax.set_yticklabels([str(int(v)) for v in _yt])
        ax.set_title(f'{disp}\n(n={n_cells} {row_unit.lower()}s)',
                     fontweight='bold')
        ax.set_xlabel('Time from Tone (s)', fontweight='bold')
        ax.set_ylabel(f'{row_unit} #' if ax is axes[0] else '', fontweight='bold')

    if last_mesh is not None:
        cb = fig.colorbar(last_mesh, ax=axes, location='right',
                          fraction=0.025, pad=0.02)
        cb.set_label(signal_label, fontweight='bold')

    suptitle = (f'{ctype} ({group_label}): {disp_a} vs {disp_b} '
                f'(same {row_unit.lower()} per row)' if group_label
                else f'{ctype}: {disp_a} vs {disp_b} '
                     f'(same {row_unit.lower()} per row)')
    fig.suptitle(suptitle, fontweight='bold', fontsize=14)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return ordered_ids


def plot_two_panel_heatmap(means_a, means_b, label_a, label_b,
                           fs, baseline_sec, recording_sec,
                           title='', row_unit='Cell',
                           xlim=(-0.2, 1.0), xlabel='Time from event (s)',
                           cbar_label='Signal',
                           cmap='bwr', vmin=-2, vmax=2,
                           sort_window=(0.0, 1.0), baseline_window=(-0.2, 0.0),
                           row_ids_a=None, row_ids_b=None,
                           paired_rows=False, return_order=False,
                           save_dir=None, save_name_base=None,
                           save_figures=True, save_svg=True, save_png=True,
                           png_dpi=300, preview=True):
    """Two side-by-side per-unit heatmaps with optional paired row ordering.

    Generic companion to :func:`plot_paired_outcome_heatmaps` for pre-pooled
    inputs (Section 3.2): the caller passes a list of per-unit MEAN traces for
    each panel (``means_a`` / ``means_b`` — one 1-D array per mouse or per cell),
    already filtered. By default each panel is sorted by its OWN post-event change (mean over
    ``sort_window`` minus mean over ``baseline_window``), so the two panels can
    have different row counts and there is no row correspondence between them
    (used when the two panels are different units — e.g. D1 vs D2 cells, or
    all-mice-per-outcome). ``row_unit`` labels the y-axis ("Cell" / "Mouse").

    With ``paired_rows=True``, exact shared ``row_ids_*`` are required and the
    Group-A response order is applied to both panels. Returns ``(n_a, n_b)`` by
    default; ``return_order=True`` returns the ordered IDs, matrices, and time.
    """
    def _mat(means):
        arrs = safe_array_list(means)
        return np.vstack(arrs) if arrs else None

    mat_a, mat_b = _mat(means_a), _mat(means_b)
    if mat_a is None and mat_b is None:
        print(f"{title}: no rows for either panel — skip")
        return 0, 0

    ncol = (mat_a if mat_a is not None else mat_b).shape[1]
    time_x = np.linspace(-baseline_sec, recording_sec, ncol)
    base_mask = (time_x >= baseline_window[0]) & (time_x < baseline_window[1])
    post_mask = (time_x >= sort_window[0]) & (time_x <= sort_window[1])

    ids_a = ([str(value) for value in row_ids_a]
             if row_ids_a is not None else None)
    ids_b = ([str(value) for value in row_ids_b]
             if row_ids_b is not None else None)
    if ids_a is not None and mat_a is not None and len(ids_a) != len(mat_a):
        raise ValueError('row_ids_a must match the number of Group A rows')
    if ids_b is not None and mat_b is not None and len(ids_b) != len(mat_b):
        raise ValueError('row_ids_b must match the number of Group B rows')

    def _sort_order(mat):
        if mat is None:
            return np.array([], dtype=int)
        change = np.nanmean(mat[:, post_mask], axis=1) - \
            np.nanmean(mat[:, base_mask], axis=1)
        return np.argsort(change)[::-1]

    order_a = _sort_order(mat_a)
    if paired_rows:
        if mat_a is None or mat_b is None or ids_a is None or ids_b is None:
            raise ValueError('paired heatmaps require both matrices and row IDs')
        if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
            raise ValueError('paired heatmap row IDs must be unique')
        if set(ids_a) != set(ids_b):
            raise ValueError('paired heatmaps require the same row identities')
        b_by_id = {sample_id: i for i, sample_id in enumerate(ids_b)}
        ordered_ids = [ids_a[i] for i in order_a]
        order_b = np.asarray([b_by_id[sample_id] for sample_id in ordered_ids],
                             dtype=int)
    else:
        order_b = _sort_order(mat_b)
    if mat_a is not None:
        mat_a = mat_a[order_a]
        if ids_a is not None:
            ids_a = [ids_a[i] for i in order_a]
    if mat_b is not None:
        mat_b = mat_b[order_b]
        if ids_b is not None:
            ids_b = [ids_b[i] for i in order_b]

    dt = (time_x[1] - time_x[0]) if len(time_x) > 1 else 1.0
    x_edges = np.concatenate([time_x - dt / 2.0, [time_x[-1] + dt / 2.0]])

    fig, axes = plt.subplots(1, 2, figsize=(9, 6), constrained_layout=True)
    last_mesh = None
    for ax, mat, disp in [(axes[0], mat_a, label_a), (axes[1], mat_b, label_b)]:
        if mat is None or mat.shape[0] == 0:
            ax.set_title(f'{disp}\n(n=0)', fontweight='bold')
            ax.set_xlabel(xlabel, fontweight='bold')
            ax.set_yticks([])
            ax.set_xlim(*xlim)
            continue
        n_rows = mat.shape[0]
        y_edges = np.arange(0.5, n_rows + 1.5)
        last_mesh = ax.pcolormesh(x_edges, y_edges, mat, cmap=cmap,
                                  vmin=vmin, vmax=vmax,
                                  shading='flat', rasterized=True)
        ax.axvline(0, color='k', linewidth=1.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(n_rows + 0.5, 0.5)
        _yt = _integer_cell_ticks(n_rows)
        ax.set_yticks(_yt)
        ax.set_yticklabels([str(int(v)) for v in _yt])
        ax.set_title(f'{disp}\n(n={n_rows} {row_unit.lower()}s)',
                     fontweight='bold')
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(f'{row_unit} #' if ax is axes[0] else '',
                      fontweight='bold')

    if last_mesh is not None:
        cb = fig.colorbar(last_mesh, ax=axes, location='right',
                          fraction=0.025, pad=0.02)
        cb.set_label(cbar_label, fontweight='bold')

    if title:
        fig.suptitle(title, fontweight='bold', fontsize=14)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    n_a = 0 if mat_a is None else mat_a.shape[0]
    n_b = 0 if mat_b is None else mat_b.shape[0]
    if return_order:
        return {
            'n_a': n_a, 'n_b': n_b,
            'row_ids_a': ids_a, 'row_ids_b': ids_b,
            'matrix_a': mat_a, 'matrix_b': mat_b,
            'time_s': time_x,
        }
    return n_a, n_b


def plot_analysis_pipeline(path, title='Analysis pipeline & parameters',
                           box_color='#eef3fb', edge_color='#1f77b4',
                           save_dir=None, save_name_base='analysis_pipeline',
                           save_figures=True, save_svg=True, save_png=True,
                           png_dpi=300, preview=True):
    """Draw a vertical flowchart documenting the analysis pipeline + parameters.

    Reads a SECTIONED ``analysis_parameters.txt`` (see
    :func:`~sippylab_analysis.analysis_helpers.read_parameter_file`) and renders
    ONE rounded box per section — the section name as a header and its parameters
    listed inside — stacked top-to-bottom with arrows showing the data flow
    (Section 1 -> 2 -> 2.1 -> ...). This is a documentation figure: it lets you
    show, at a glance, exactly what each analysis step did and with which
    parameters.

    ``path`` may be the ``analysis_parameters.txt`` file or the folder holding it.

    Returns the ordered section->params mapping that was drawn.
    """
    import os as _os
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    if _os.path.isdir(str(path)):
        path = _os.path.join(str(path), 'analysis_parameters.txt')
    sections = read_parameter_file(path)
    if not sections:
        print(f"plot_analysis_pipeline: no readable parameter file at {path}")
        return {}

    names = list(sections.keys())
    n = len(names)
    # Each box's height scales with how many parameters it lists.
    line_h = 0.30                       # vertical units per parameter line
    header_h = 0.55
    gap = 0.55                          # gap between boxes (arrow lives here)
    heights, texts = [], []
    for sec in names:
        params = sections[sec]
        rows = [f"{k} = {_fmt_param(v)}" for k, v in params.items()]
        texts.append(rows)
        heights.append(header_h + max(1, len(rows)) * line_h + 0.2)

    total_h = sum(heights) + gap * (n - 1) + 0.6
    fig_w = 8.5
    fig, ax = plt.subplots(figsize=(fig_w, max(4.0, total_h)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total_h)
    ax.axis('off')

    # Lay boxes top-to-bottom.
    y = total_h - 0.3
    box_w = 8.6
    x0 = (10 - box_w) / 2.0
    centers = []
    for sec, rows, h in zip(names, texts, heights):
        y_top = y
        y_bot = y - h
        box = FancyBboxPatch(
            (x0, y_bot), box_w, h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.8, edgecolor=edge_color, facecolor=box_color)
        ax.add_patch(box)
        # Header
        ax.text(x0 + 0.25, y_top - 0.32, sec, fontsize=12, fontweight='bold',
                va='top', ha='left', color=edge_color)
        # Parameter lines
        ty = y_top - header_h
        for row in rows:
            ax.text(x0 + 0.45, ty, row, fontsize=9, va='top', ha='left',
                    family='monospace')
            ty -= line_h
        centers.append((10 / 2.0, y_top, y_bot))
        y = y_bot - gap

    # Arrows between consecutive boxes.
    for i in range(n - 1):
        _, _, y_bot_upper = centers[i]
        _, y_top_lower, _ = centers[i + 1]
        arr = FancyArrowPatch(
            (10 / 2.0, y_bot_upper), (10 / 2.0, y_top_lower),
            arrowstyle='-|>', mutation_scale=18,
            linewidth=1.8, color=edge_color)
        ax.add_patch(arr)

    if title:
        ax.set_title(title, fontweight='bold', fontsize=14, pad=10)
    fig.tight_layout()
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return sections


def _fmt_param(v):
    """Compact display for a parameter value in the pipeline diagram."""
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_fmt_param(x) for x in v) + ")" \
            if isinstance(v, tuple) else \
            "[" + ", ".join(_fmt_param(x) for x in v) + "]"
    return str(v)
    return labels, values


# =========================================================
# PASSIVE SWEEPS (Whitenoise / Chords) — per-level ΔVm panels + heatmaps
# ---------------------------------------------------------
# Passive sweeps have NO behavioral outcome, no licking, no expertise split —
# just a Vm response per stimulus LEVEL (dB for Whitenoise, frequency band for
# Chords). These two helpers draw the reference-figure layout: one subplot per
# level (grey individual trials + dark mean±SEM), and a companion per-cell Vm
# heatmap (one panel per level). Baseline subtraction (pre-stimulus mean) turns
# each trace into ΔVm so panels are comparable.
# =========================================================
def _baseline_subtract_trials(trials, time_x, baseline_window=(-0.2, 0.0)):
    """Return a list of ΔVm trials: each trial minus its own pre-stimulus mean.

    ``time_x`` is the shared time axis (s, stimulus at 0). Trials shorter/longer
    than ``time_x`` are skipped. NaN-safe.
    """
    lo, hi = baseline_window
    base_mask = (time_x >= lo) & (time_x < hi)
    out = []
    for tr in safe_array_list(trials):
        tr = np.asarray(tr, dtype=float)
        if tr.shape[0] != time_x.shape[0]:
            continue
        b = np.nanmean(tr[base_mask]) if base_mask.any() else 0.0
        out.append(tr - b)
    return out


def _passive_level_display(label):
    """Show only the frequency range for canonical Chords panel labels."""
    text = str(label)
    if text.casefold().startswith('chord ') and '(' in text and text.endswith(')'):
        return text[text.find('(') + 1:-1]
    return text


def plot_passive_level_panels(level_traces, level_labels,
                              fs=20000, baseline_sec=0.2, record_sec=0.3,
                              stim_dur_sec=0.1, xlim=None, ylim=None,
                              title='', ylabel='ΔVm (mV)',
                              stim_colors=None, ncols=4, unit='cell',
                              level_traces_b=None, label_a='Group A',
                              label_b='Group B', color_a='#1f77b4',
                              color_b='#d62728', unit_b=None,
                              timebin_test='None', pval_bin_ms=50,
                              baseline_window=(-0.2, 0.0),
                              save_dir=None, save_name_base=None,
                              save_figures=True, save_svg=True, save_png=True,
                              png_dpi=300, preview=True):
    """One subplot per stimulus level: ΔVm mean, with a SEM band OR raw traces.

    Matches the reference passive figures (Whitenoise dB / Chords): a shaded
    stimulus window [0, ``stim_dur_sec``], time on the x-axis (stimulus at 0), a
    group means styled like Go/NoGo (blue for A, red for B). Traces are
    baseline-subtracted (pre-stimulus mean) so ΔVm≈0 before the stimulus.

    What is drawn AROUND the mean depends on the statistical unit:
      * GROUP analysis -> one MEAN trace per ``cell``, ``animal``, or ``mouse``:
        a matching translucent band showing the corrected SEM when N > 1.
        Individual sample traces are NOT drawn. With N = 1, only the mean is
        drawn because SEM is undefined.
      * REPRESENTATIVE analysis -> one trace PER TRIAL for a single cell
        (``unit='trial'``): that cell's raw trials in grey and their mean. NO SEM
        band — one cell's trial spread is not a population estimate.

    Parameters
    ----------
    level_traces : dict[label -> list-of-arrays]
        Per-unit traces for each stimulus level (per-cell means for group; per-
        trial for representative).
    level_labels : list[str]
        Panel order (missing keys drawn empty).
    unit : str
        Annotation noun for the per-panel count ('cell' -> "n=… cells").
    stim_colors : dict[label -> color], optional
        Shade color for each level's stimulus window (defaults to a light grey).
    """
    labels = list(level_labels)
    n = len(labels)
    ncols = min(ncols, n) if n else 1
    nrows = int(np.ceil(n / ncols)) if n else 1
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.2 * ncols, 3.0 * nrows),
                             constrained_layout=True, squeeze=False)
    axes_flat = axes.ravel()

    time_x = np.linspace(-baseline_sec, record_sec,
                         int((baseline_sec + record_sec) * fs) + 1)
    any_data = False
    comparison = level_traces_b is not None
    unit_b = unit if unit_b is None else unit_b
    pvalue_rows = []
    for ax, label in zip(axes_flat, labels):
        display_label = _passive_level_display(label)
        traces = _baseline_subtract_trials(level_traces.get(label, []), time_x,
                                           baseline_window)
        traces_b = (_baseline_subtract_trials(
            level_traces_b.get(label, []), time_x, baseline_window)
            if comparison else [])
        # Shaded stimulus window.
        shade = (stim_colors or {}).get(label, '#cccccc')
        ax.axvspan(0.0, stim_dur_sec, color=shade, alpha=0.45, lw=0, zorder=0)
        ax.axvline(0, color='orange', lw=1.2, alpha=0.9, zorder=1)
        if traces or traces_b:
            any_data = True
            if comparison:
                for selected, color, group_label in (
                        (traces, color_a, label_a),
                        (traces_b, color_b, label_b)):
                    if not selected:
                        continue
                    mat = np.vstack(selected)
                    mean = np.nanmean(mat, axis=0)
                    if mat.shape[0] > 1:
                        se = sem(mat, axis=0, nan_policy='omit')
                        ax.fill_between(time_x, mean - se, mean + se,
                                        facecolor=color, edgecolor='none',
                                        alpha=0.18, lw=0, zorder=5)
                    ax.plot(time_x, mean, color=color, lw=1.8,
                            label=group_label, zorder=6)
                ax.set_title(
                    f'{display_label}\n(n={len(traces)} vs n={len(traces_b)})',
                    fontweight='bold')
                ax.legend(frameon=False, fontsize=8, loc='upper right')

                centers = pvalues = None
                if timebin_test == 'Mann-Whitney':
                    centers, pvalues = per_bin_mannwhitney(
                        traces, traces_b, fs=fs, bin_ms=pval_bin_ms,
                        baseline_sec=baseline_sec)
                elif timebin_test == 'Wilcoxon':
                    if traces and len(traces) == len(traces_b):
                        arr_a, arr_b = np.vstack(traces), np.vstack(traces_b)
                        n_samples = min(arr_a.shape[1], arr_b.shape[1])
                        bin_size = max(1, int((pval_bin_ms / 1000.0) * fs))
                        n_bins = n_samples // bin_size
                        pvalues = np.full(n_bins, np.nan)
                        for i in range(n_bins):
                            start, stop = i * bin_size, (i + 1) * bin_size
                            va = np.nanmean(arr_a[:, start:stop], axis=1)
                            vb = np.nanmean(arr_b[:, start:stop], axis=1)
                            keep = np.isfinite(va) & np.isfinite(vb)
                            va, vb = va[keep], vb[keep]
                            if len(va) >= 2:
                                try:
                                    pvalues[i] = (
                                        1.0 if np.allclose(va, vb) else
                                        wilcoxon(va, vb,
                                                 alternative='two-sided').pvalue)
                                except ValueError:
                                    pvalues[i] = np.nan
                        centers = ((np.arange(n_bins) * bin_size
                                    + bin_size / 2.0) / fs - baseline_sec)
                elif timebin_test != 'None':
                    raise ValueError(
                        "timebin_test must be 'Mann-Whitney', 'Wilcoxon', or 'None'")
                if centers is not None and pvalues is not None:
                    for center, pvalue in zip(centers, pvalues):
                        pvalue_rows.append({
                            'level': label, 'time_s': float(center),
                            'p_value': float(pvalue), 'test': timebin_test,
                        })
                    significant = np.asarray(pvalues) < 0.05
                    if np.any(significant):
                        ax.scatter(np.asarray(centers)[significant],
                                   np.full(np.count_nonzero(significant), 0.02),
                                   marker='s', s=9, color='black', clip_on=False,
                                   transform=ax.get_xaxis_transform(), zorder=10)
            elif traces:
                mat = np.vstack(traces)
                mean = np.nanmean(mat, axis=0)
            # GROUP figure: mean ± SEM across statistical samples ONLY — the
            # individual cell/animal/mouse traces are NOT drawn. With one
            # sample, draw only its mean because SEM is undefined.
            # REPRESENTATIVE figure (unit='trial'): one cell's raw trials + their
            # mean, with NO SEM band (a single cell's trial-to-trial spread is not
            # a population estimate, so a SEM band there is misleading).
                if unit in ('cell', 'animal', 'mouse'):
                    if mat.shape[0] > 1:
                        se = sem(mat, axis=0, nan_policy='omit')
                        ax.fill_between(time_x, mean - se, mean + se,
                                        facecolor='0.7', edgecolor='none',
                                        alpha=0.9, lw=0, zorder=5)
                else:
                    for tr in traces:               # representative: show trials
                        ax.plot(time_x, tr, color='0.75', lw=0.6,
                                alpha=0.55, zorder=2)
                ax.plot(time_x, mean, color='k', lw=1.6, zorder=6)
                ax.set_title(f'{display_label}\n(n={mat.shape[0]})',
                             fontweight='bold')
        else:
            ax.set_title(f'{display_label}\n(n=0)', fontweight='bold')
        if xlim:
            ax.set_xlim(*xlim)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel('Time (s)', fontweight='bold')
        if ax in (axes[r][0] for r in range(nrows)):
            ax.set_ylabel(ylabel, fontweight='bold')
        sns.despine(ax=ax)

    for ax in axes_flat[n:]:                         # hide unused panels
        ax.axis('off')

    if not any_data:
        print(f"No passive-panel data for {title!r} — skip")
        plt.close(fig)
        return
    if title:
        fig.suptitle(title, fontweight='bold', fontsize=14)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return pd.DataFrame(pvalue_rows,
                        columns=['level', 'time_s', 'p_value', 'test'])


def plot_passive_level_heatmaps(level_cell_means, level_labels,
                                fs=20000, baseline_sec=0.2, record_sec=0.3,
                                xlim=None, cmap='bwr', vmin=-15, vmax=15,
                                title='', cbar_label='ΔVm (mV)',
                                row_unit='cell',
                                row_ids=None, return_order=False,
                                sort_window=(0.0, 0.1),
                                baseline_window=(-0.2, 0.0),
                                ncols=4, save_dir=None, save_name_base=None,
                                save_figures=True, save_svg=True, save_png=True,
                                png_dpi=300, preview=True):
    """Per-sample signal heatmap, one panel per stimulus level.

    Companion to :func:`plot_passive_level_panels`. Each panel is a per-cell mean
    ΔVm heatmap for one level: one row per cell, sorted (within the panel) by
    post-stimulus change (mean over ``sort_window`` minus ``baseline_window``),
    descending. Mirrors :func:`plot_celltype_heatmaps` (explicit cell edges +
    shading='flat' so a single-cell panel still renders).

    Parameters
    ----------
    level_cell_means : dict[label -> list-of-per-cell-mean-arrays]
        One 1-D mean ΔVm trace per cell for each level (already the cell's mean
        across its trials). Baseline subtraction is applied here too.
    """
    labels = list(level_labels)
    n = len(labels)
    ncols = min(ncols, n) if n else 1
    nrows = int(np.ceil(n / ncols)) if n else 1
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.4 * ncols, 3.4 * nrows),
                             constrained_layout=True, squeeze=False)
    axes_flat = axes.ravel()

    time_x = np.linspace(-baseline_sec, record_sec,
                         int((baseline_sec + record_sec) * fs) + 1)
    lo_s, hi_s = sort_window
    sort_mask = (time_x >= lo_s) & (time_x <= hi_s)
    lo_b, hi_b = baseline_window
    base_mask = (time_x >= lo_b) & (time_x < hi_b)

    any_data = False
    last_mesh = None
    ordered_rows = {}
    for ax, label in zip(axes_flat, labels):
        display_label = _passive_level_display(label)
        means = _baseline_subtract_trials(level_cell_means.get(label, []),
                                          time_x, baseline_window)
        if not means:
            ax.set_title(f'{display_label}\n(n=0)', fontweight='bold')
            ax.set_yticks([])
            ax.set_xlabel('Time (s)', fontweight='bold')
            continue
        any_data = True
        mat = np.vstack(means)
        ids = list((row_ids or {}).get(label, []))
        if ids and len(ids) != len(mat):
            raise ValueError(
                f'row_ids[{label!r}] must match the number of heatmap rows')
        change = (np.nanmean(mat[:, sort_mask], axis=1)
                  - np.nanmean(mat[:, base_mask], axis=1))
        order = np.argsort(change)[::-1]
        mat = mat[order]
        ordered_rows[label] = ([str(ids[i]) for i in order]
                               if ids else [str(i + 1) for i in order])
        n_cells = mat.shape[0]
        y_edges = np.arange(0.5, n_cells + 1.5)
        _dt = (time_x[1] - time_x[0]) if len(time_x) > 1 else 1.0
        x_edges = np.concatenate([time_x - _dt / 2.0, [time_x[-1] + _dt / 2.0]])
        last_mesh = ax.pcolormesh(x_edges, y_edges, mat, cmap=cmap,
                                  vmin=vmin, vmax=vmax, shading='flat',
                                  rasterized=True)
        ax.axvline(0, color='orange', linewidth=1.5)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_ylim(n_cells + 0.5, 0.5)
        _yt = _integer_cell_ticks(n_cells)
        ax.set_yticks(_yt)
        ax.set_yticklabels([str(int(v)) for v in _yt])
        ax.set_title(f'{display_label}\n(n={n_cells})', fontweight='bold',
                     )
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.set_ylabel(f'{row_unit.capitalize()} #'
                      if ax in (axes[r][0] for r in range(nrows)) else '',
                      fontweight='bold')

    for ax in axes_flat[n:]:
        ax.axis('off')

    if not any_data:
        print(f"No passive-heatmap data for {title!r} — skip")
        plt.close(fig)
        return {} if return_order else None
    if last_mesh is not None:
        cb = fig.colorbar(last_mesh, ax=axes.ravel().tolist(), location='right',
                          fraction=0.02, pad=0.02)
        cb.set_label(cbar_label, fontweight='bold')
    if title:
        fig.suptitle(title, fontweight='bold', fontsize=14)
    save_figure_multi(fig, save_dir, save_name_base,
                      save_figures, save_svg, save_png, png_dpi)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    return ordered_rows if return_order else None

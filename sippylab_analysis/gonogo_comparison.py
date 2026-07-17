"""Manual Go/No-Go comparison and representative-sample workflows.

The functions in this module operate on the pooled ``dataset_cells`` table made
by :mod:`run_analysis`.  A statistical sample is a cell for whole-cell data and
a mouse for LFP data.  Trial arrays are reduced to one mean trace per sample
before any between-sample statistic is calculated.
"""

from __future__ import annotations

import os
import re
import hashlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, sem, wilcoxon

from .analysis_helpers import (
    firing_rate_psth,
    first_lick_probability_psth,
    safe_array_list,
    save_figure_multi,
)


OUTCOME_KEYS = {
    "Hit": "Hit",
    "Miss": "Miss",
    "False Alarm": "Timeout",
    "Correct Rejection": "CorrectRejection",
    "Catch Hit": "CatchHit",
    "Catch Miss": "CatchMiss",
}
LICK_OUTCOMES = {"Hit", "Timeout", "CatchHit"}
TESTS = {"Mann-Whitney", "Wilcoxon", "None"}


@dataclass
class ComparisonSample:
    sample_id: str
    mouse_id: str
    cell_counter: object
    cell_type: str
    behavioral_group: str
    outcome: str
    outcome_key: str
    signal: str
    brain_region: str
    go_tone_frequency: str
    nogo_tone_frequency: str
    trials: list
    lick_trials: list
    mean_trace: np.ndarray


def _clean_trials(value):
    """Return finite-shape 1-D trials, retaining NaNs inside valid traces."""
    trials = [np.asarray(x, dtype=float).ravel() for x in safe_array_list(value)]
    trials = [x for x in trials if x.size]
    if not trials:
        return []
    lengths = pd.Series([len(x) for x in trials]).value_counts()
    keep_len = int(lengths.index[0])
    return [x for x in trials if len(x) == keep_len]


def trace_time(n_samples, fs=20000, baseline_sec=1.0):
    return np.arange(int(n_samples), dtype=float) / float(fs) - float(baseline_sec)


def validate_window(window, time_s, name, min_points=1):
    try:
        start, end = (float(window[0]), float(window[1]))
    except Exception as exc:
        raise ValueError(f"{name} must contain exactly two numeric bounds") from exc
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError(f"{name} must be an ordered, nonempty interval")
    time_s = np.asarray(time_s, dtype=float)
    if time_s.size == 0 or start < time_s[0] or end > time_s[-1] + 1e-12:
        lo = time_s[0] if time_s.size else np.nan
        hi = time_s[-1] if time_s.size else np.nan
        raise ValueError(f"{name} {start:g}..{end:g} s is outside the stored "
                         f"trace duration {lo:g}..{hi:g} s")
    mask = (time_s >= start) & (time_s < end)
    if int(mask.sum()) < int(min_points):
        raise ValueError(f"{name} contains fewer than {min_points} stored points")
    return (start, end), mask


def validate_metric_windows(time_s, baseline_window, delta_window,
                            slope_window, auc_window):
    windows = {}
    masks = {}
    for name, value, n in [
        ("baseline window", baseline_window, 1),
        ("maximum depolarization window", delta_window, 1),
        ("slope window", slope_window, 2),
        ("AUC window", auc_window, 2),
    ]:
        windows[name], masks[name] = validate_window(value, time_s, name, n)
    return windows, masks


def _baseline_subtract(trace, baseline_mask):
    trace = np.asarray(trace, dtype=float)
    return trace - np.nanmean(trace[baseline_mask])


def compute_runtime_metrics(trace, time_s, baseline_window=(-0.2, 0.0),
                            delta_window=(0.02, 0.05),
                            slope_window=(0.02, 0.03),
                            auc_window=(0.05, 0.15)):
    """Maximum depolarization, regression slope, and baseline-subtracted AUC."""
    _, masks = validate_metric_windows(
        time_s, baseline_window, delta_window, slope_window, auc_window)
    y = _baseline_subtract(trace, masks["baseline window"])
    dm = masks["maximum depolarization window"]
    sm = masks["slope window"]
    am = masks["AUC window"]
    finite_slope = sm & np.isfinite(y) & np.isfinite(time_s)
    slope = (np.polyfit(np.asarray(time_s)[finite_slope], y[finite_slope], 1)[0]
             if finite_slope.sum() >= 2 else np.nan)
    finite_auc = am & np.isfinite(y) & np.isfinite(time_s)
    if finite_auc.sum() >= 2:
        trapz = getattr(np, "trapezoid", np.trapz)
        auc = trapz(y[finite_auc], np.asarray(time_s)[finite_auc])
    else:
        auc = np.nan
    delta_values = y[dm]
    maximum_depolarization = (float(np.nanmax(delta_values))
                              if np.isfinite(delta_values).any() else np.nan)
    return {
        "Maximum depolarization": maximum_depolarization,
        "Linear-regression slope": float(slope),
        "Baseline-subtracted AUC": float(auc),
    }


def _matching_rows(df, signal, lfp_region, cell_type, behavioral_group):
    rows = df.loc[df["Behavior_Category"].astype(str) == str(behavioral_group)].copy()
    if signal == "Whole-cell":
        rows = rows.loc[rows["Cell_type"].astype(str) == str(cell_type)]
    else:
        rows = rows.loc[rows["Brain_Region"].astype(str) == str(lfp_region)]
    return rows


def _tone_frequencies(rows, direct_column, outcomes):
    """Collect unique tone labels from pooled rows, including LFP fallbacks."""
    frequencies = []

    def add(value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return
        for item in str(value).split(";"):
            item = item.strip()
            if item and item not in frequencies:
                frequencies.append(item)

    for _, row in rows.iterrows():
        add(row.get(direct_column))
        counts = row.get("freq_counts")
        if not isinstance(counts, dict):
            continue
        for outcome in outcomes:
            by_frequency = counts.get(outcome, {})
            if not isinstance(by_frequency, dict):
                continue
            for frequency, count in by_frequency.items():
                if count:
                    add(frequency)
    return "; ".join(frequencies)


def build_group_samples(df, *, signal, lfp_region, cell_type,
                        behavioral_group, outcome, min_trials,
                        fs=20000, baseline_sec=1.0,
                        baseline_window=(-0.2, 0.0)):
    """Build independently minimum-trial-eligible samples for one group."""
    if signal not in ("Whole-cell", "LFP"):
        raise ValueError("signal must be 'Whole-cell' or 'LFP'")
    if outcome not in OUTCOME_KEYS:
        raise ValueError(f"unknown outcome {outcome!r}")
    if signal == "LFP" and not str(lfp_region).strip():
        raise ValueError("an LFP brain region must be selected")
    outcome_key = OUTCOME_KEYS[outcome]
    trace_col = f"{'Vm' if signal == 'Whole-cell' else 'LFP'}_{outcome_key}_all"
    lick_col = f"Lick_{outcome_key}_all"
    rows = _matching_rows(df, signal, lfp_region, cell_type, behavioral_group)
    samples = []

    if signal == "Whole-cell":
        groups = [((str(r.get("Mouse_ID")), r.get("Cell_counter")), r.to_frame().T)
                  for _, r in rows.iterrows()]
    else:
        groups = list(rows.groupby(rows["Mouse_ID"].astype(str), sort=True))

    for identity, part in groups:
        trials, licks = [], []
        for _, row in part.iterrows():
            if trace_col in part.columns:
                trials.extend(_clean_trials(row.get(trace_col)))
            if lick_col in part.columns:
                licks.extend(_clean_trials(row.get(lick_col)))
        trials = _clean_trials(trials)
        if len(trials) < int(min_trials):
            continue
        raw_mean = np.nanmean(np.vstack(trials), axis=0)
        time_s = trace_time(len(raw_mean), fs=fs, baseline_sec=baseline_sec)
        _, baseline_mask = validate_window(
            baseline_window, time_s, "baseline window")
        mean_trace = _baseline_subtract(raw_mean, baseline_mask)
        first = part.iloc[0]
        mouse = str(first.get("Mouse_ID"))
        cell = first.get("Cell_counter") if signal == "Whole-cell" else pd.NA
        sample_id = (f"{mouse}:{int(cell)}" if signal == "Whole-cell"
                     else mouse)
        go_frequency = _tone_frequencies(
            part, "Go_Frequency", ("Hit", "Miss"))
        nogo_frequency = _tone_frequencies(
            part, "NoGo_Frequency", ("Timeout", "CorrectRejection"))
        samples.append(ComparisonSample(
            sample_id=sample_id,
            mouse_id=mouse,
            cell_counter=cell,
            cell_type=str(first.get("Cell_type", "")) if signal == "Whole-cell" else "",
            behavioral_group=str(behavioral_group),
            outcome=str(outcome),
            outcome_key=outcome_key,
            signal=signal,
            brain_region=(str(first.get("Brain_Region", ""))
                          if signal == "Whole-cell" else str(lfp_region)),
            go_tone_frequency=go_frequency,
            nogo_tone_frequency=nogo_frequency,
            trials=trials,
            lick_trials=_clean_trials(licks),
            mean_trace=mean_trace,
        ))
    return sorted(samples, key=lambda x: x.sample_id)


def _cohort_for_test(samples_a, samples_b, test):
    if test not in TESTS:
        raise ValueError(f"test must be one of {sorted(TESTS)}")
    if test != "Wilcoxon":
        return list(samples_a), list(samples_b), []
    by_a = {s.sample_id: s for s in samples_a}
    by_b = {s.sample_id: s for s in samples_b}
    shared = sorted(set(by_a) & set(by_b))
    paired_a = [by_a[k] for k in shared]
    paired_b = [by_b[k] for k in shared]
    excluded = sorted((set(by_a) | set(by_b)) - set(shared))
    return paired_a, paired_b, excluded


def _group_signature(signal, lfp_region, cfg):
    return (signal, str(lfp_region) if signal == "LFP" else str(cfg["cell_type"]),
            str(cfg["behavioral_group"]), str(cfg["outcome"]))


def prepare_comparison(df, *, signal, lfp_region, group_a, group_b,
                       timebin_test, metric_test, min_trials,
                       fs=20000, baseline_sec=1.0,
                       baseline_window=(-0.2, 0.0),
                       delta_window=(0.02, 0.05),
                       slope_window=(0.02, 0.03),
                       auc_window=(0.05, 0.15)):
    """Validate a selection and prepare the independent test-specific cohorts."""
    if _group_signature(signal, lfp_region, group_a) == \
            _group_signature(signal, lfp_region, group_b):
        raise ValueError("Group A and Group B selections are identical")
    if timebin_test not in TESTS or metric_test not in TESTS:
        raise ValueError("tests must be Mann-Whitney, Wilcoxon, or None")
    kwargs = dict(signal=signal, lfp_region=lfp_region,
                  min_trials=min_trials, fs=fs, baseline_sec=baseline_sec,
                  baseline_window=baseline_window)
    samples_a = build_group_samples(df, **group_a, **kwargs)
    samples_b = build_group_samples(df, **group_b, **kwargs)
    if not samples_a or not samples_b:
        raise ValueError("both groups need at least one minimum-trial-eligible sample")
    lengths = {len(s.mean_trace) for s in samples_a + samples_b}
    if len(lengths) != 1:
        raise ValueError("selected samples do not share one stored trace duration")
    time_s = trace_time(lengths.pop(), fs=fs, baseline_sec=baseline_sec)
    validate_metric_windows(time_s, baseline_window, delta_window,
                            slope_window, auc_window)
    time_a, time_b, time_excluded = _cohort_for_test(
        samples_a, samples_b, timebin_test)
    metric_a, metric_b, metric_excluded = _cohort_for_test(
        samples_a, samples_b, metric_test)
    if timebin_test == "Wilcoxon" and not time_a:
        raise ValueError("Wilcoxon time-bin test has no exact shared identities")
    if metric_test == "Wilcoxon" and not metric_a:
        raise ValueError("Wilcoxon metric test has no exact shared identities")
    return {
        "all_a": samples_a, "all_b": samples_b,
        "time_a": time_a, "time_b": time_b,
        "metric_a": metric_a, "metric_b": metric_b,
        "time_excluded": time_excluded,
        "metric_excluded": metric_excluded,
        "time_s": time_s,
        "windows": {
            "baseline": tuple(baseline_window), "delta": tuple(delta_window),
            "slope": tuple(slope_window), "auc": tuple(auc_window),
        },
    }


def _sort_samples(samples, time_s, delta_window):
    _, mask = validate_window(
        delta_window, time_s, "maximum depolarization window")

    def peak(sample):
        values = np.asarray(sample.mean_trace[mask], dtype=float)
        return float(np.nanmax(values)) if np.isfinite(values).any() else -np.inf

    return sorted(samples, key=peak, reverse=True)


def heatmap_matrices(prepared, timebin_test):
    """Return the exact ordered samples/matrices used by the heatmap."""
    a, b = prepared["time_a"], prepared["time_b"]
    if timebin_test == "Wilcoxon":
        # prepare_comparison already emits identical ID order; order by Group A.
        order_a = _sort_samples(a, prepared["time_s"], prepared["windows"]["delta"])
        rank = {s.sample_id: i for i, s in enumerate(order_a)}
        order_b = sorted(b, key=lambda s: rank[s.sample_id])
    else:
        order_a = _sort_samples(a, prepared["time_s"], prepared["windows"]["delta"])
        order_b = _sort_samples(b, prepared["time_s"], prepared["windows"]["delta"])
    mat_a = np.vstack([s.mean_trace for s in order_a])
    mat_b = np.vstack([s.mean_trace for s in order_b])
    return order_a, order_b, mat_a, mat_b


def heatmap_long_dataframe(samples_a, samples_b, mat_a, mat_b, time_s):
    records = []
    for panel, samples, matrix in [("Group A", samples_a, mat_a),
                                    ("Group B", samples_b, mat_b)]:
        for row_no, (sample, values) in enumerate(zip(samples, matrix), start=1):
            base = {
                "Panel": panel, "Heatmap_Row": row_no,
                "Sample_ID": sample.sample_id, "Mouse_ID": sample.mouse_id,
                "Cell_counter": sample.cell_counter,
                "Cell_type": sample.cell_type,
                "Behavioral_Group": sample.behavioral_group,
                "Outcome": sample.outcome, "Signal": sample.signal,
                "Brain_Region": sample.brain_region,
            }
            records.extend({**base, "Time_s": float(t), "Signal_Value": float(v)}
                           for t, v in zip(time_s, values))
    columns = ["Panel", "Heatmap_Row", "Sample_ID", "Mouse_ID", "Cell_counter",
               "Cell_type", "Behavioral_Group", "Outcome", "Signal",
               "Brain_Region", "Time_s", "Signal_Value"]
    return pd.DataFrame.from_records(records, columns=columns)


def heatmap_row_dataframe(samples_a, samples_b):
    """One identity/provenance row per plotted heatmap row (no trace values)."""
    records = []
    for panel, samples in [("Group A", samples_a), ("Group B", samples_b)]:
        for row_no, sample in enumerate(samples, start=1):
            records.append({
                "Panel": panel,
                "Heatmap_Row": row_no,
                "Mouse_ID": sample.mouse_id,
                "Cell_counter": sample.cell_counter,
                "Cell_type": sample.cell_type,
                "Behavioral_Group": sample.behavioral_group,
                "Outcome": sample.outcome,
                "Signal": sample.signal,
                "Brain_Region": sample.brain_region,
                "Go_Tone_Frequency": sample.go_tone_frequency,
                "NoGo_Tone_Frequency": sample.nogo_tone_frequency,
            })
    columns = ["Panel", "Heatmap_Row", "Mouse_ID", "Cell_counter",
               "Cell_type", "Behavioral_Group", "Outcome", "Signal",
               "Brain_Region", "Go_Tone_Frequency", "NoGo_Tone_Frequency"]
    return pd.DataFrame.from_records(records, columns=columns)


def per_bin_test(samples_a, samples_b, time_s, test, bin_ms=50):
    if test == "None":
        return pd.DataFrame(columns=["Time_s", "p_value", "Test"])
    fs = 1.0 / np.nanmedian(np.diff(time_s))
    bin_n = max(1, int(round(float(bin_ms) * fs / 1000.0)))
    n = min(len(s.mean_trace) for s in samples_a + samples_b)
    rows = []
    for start in range(0, n, bin_n):
        stop = min(n, start + bin_n)
        a = np.asarray([np.nanmean(s.mean_trace[start:stop]) for s in samples_a])
        b = np.asarray([np.nanmean(s.mean_trace[start:stop]) for s in samples_b])
        finite = np.isfinite(a) & np.isfinite(b) if test == "Wilcoxon" else None
        try:
            if test == "Wilcoxon":
                aa, bb = a[finite], b[finite]
                p = 1.0 if len(aa) and np.allclose(aa, bb) else \
                    wilcoxon(aa, bb, alternative="two-sided").pvalue
            else:
                aa, bb = a[np.isfinite(a)], b[np.isfinite(b)]
                p = mannwhitneyu(aa, bb, alternative="two-sided").pvalue
        except (ValueError, FloatingPointError):
            p = np.nan
        rows.append({"Time_s": float(np.nanmean(time_s[start:stop])),
                     "p_value": float(p), "Test": test})
    return pd.DataFrame(rows)


def _draw_mean_sem(ax, samples, time_s, color, label):
    mat = np.vstack([s.mean_trace for s in samples])
    mean = np.nanmean(mat, axis=0)
    err = sem(mat, axis=0, nan_policy="omit") if len(mat) > 1 else None
    ax.plot(time_s, mean, color=color, linewidth=2.2,
            label=f"{label} (n={len(samples)})")
    if err is not None:
        ax.fill_between(time_s, mean - err, mean + err, color=color, alpha=0.2)


def _draw_pvalue_strip(fig, signal_ax, strip_ax, pvalues):
    """Draw the per-bin p-value strip and its legacy logarithmic color bar."""
    vals = pvalues["p_value"].to_numpy(dtype=float)
    centers = pvalues["Time_s"].to_numpy(dtype=float)
    if not len(vals):
        return None

    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedFormatter, FixedLocator
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    pval_clip = (0.001, 1.0)
    cmap = plt.get_cmap("jet_r")
    norm = LogNorm(vmin=pval_clip[0], vmax=pval_clip[1])
    clipped = np.clip(
        np.where(np.isfinite(vals), vals, pval_clip[1]),
        pval_clip[0], pval_clip[1])
    width = np.nanmedian(np.diff(centers)) if len(centers) > 1 else 0.05
    edges = np.r_[centers - width / 2.0, centers[-1] + width / 2.0]
    strip_ax.pcolormesh(edges, [0, 1], clipped[None, :], cmap=cmap,
                        norm=norm, shading="flat")

    cax = inset_axes(signal_ax, width="3%", height="35%",
                     loc="upper left", borderpad=1.5)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    boundaries = np.logspace(np.log10(pval_clip[0]),
                             np.log10(pval_clip[1]), 256)
    colorbar = fig.colorbar(sm, cax=cax, orientation="vertical",
                            boundaries=boundaries, extend="neither")
    cax.set_title("p value", fontsize=10, pad=4, fontweight="bold")
    colorbar.ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.05]))
    colorbar.ax.yaxis.set_major_formatter(
        FixedFormatter(["0.001", "0.01", "0.05"]))
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=7)
    return colorbar


def _bold_axis_text(ax):
    """Apply the Section 2 bold-text style to one Matplotlib axis."""
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick.set_fontweight("bold")
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontweight("bold")


def _plot_heatmap(samples_a, samples_b, mat_a, mat_b, time_s, labels, title,
                  xlim, vlim, ylabel, save_dir, stem, preview, save_kw):
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), constrained_layout=True)
    mesh = None
    row_label = "Cell #" if samples_a[0].signal == "Whole-cell" else "Mouse #"
    for ax, samples, mat, label in zip(axes, [samples_a, samples_b],
                                       [mat_a, mat_b], labels):
        dt = np.nanmedian(np.diff(time_s))
        xedge = np.r_[time_s - dt / 2.0, time_s[-1] + dt / 2.0]
        yedge = np.arange(0.5, len(samples) + 1.5)
        mesh = ax.pcolormesh(xedge, yedge, mat, cmap="bwr", vmin=vlim[0],
                             vmax=vlim[1], shading="flat", rasterized=True)
        ax.axvline(0, color="orange", linewidth=1.5)
        ax.set_xlim(*xlim); ax.set_ylim(len(samples) + 0.5, 0.5)
        ax.set_yticks(np.arange(1, len(samples) + 1))
        ax.set_title(f"{label}\n(n={len(samples)})", fontweight="bold")
        ax.set_xlabel("Time from tone (s)", fontweight="bold")
        ax.set_ylabel(row_label, fontweight="bold")
        _bold_axis_text(ax)
    colorbar = fig.colorbar(mesh, ax=axes, fraction=0.03, pad=0.02)
    colorbar.set_label(ylabel, fontweight="bold")
    for tick in colorbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    fig.suptitle(title, fontweight="bold")
    save_figure_multi(fig, save_dir, stem, **save_kw)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def _plot_trace_panel(prepared, labels, colors, title, signal, timebin_test,
                      pvalues, xlim, ylim, lick_ylim, ap_ylim, fs,
                      baseline_sec, lick_threshold, min_ili_sec, event_bin_ms,
                      save_dir, stem, preview, save_kw):
    lick_flags = [prepared["time_a"][0].outcome_key in LICK_OUTCOMES,
                  prepared["time_b"][0].outcome_key in LICK_OUTCOMES]
    has_lick = any(lick_flags)
    has_ap = signal == "Whole-cell"
    has_p = timebin_test != "None"
    rows = 1 + int(has_p) + int(has_lick) + int(has_ap)
    heights = [4] + ([0.45] if has_p else []) + ([1.4] if has_lick else []) + \
        ([1.4] if has_ap else [])
    fig = plt.figure(figsize=(9, 5 + 1.5 * (rows - 1)), constrained_layout=True)
    gs = fig.add_gridspec(rows, 1, height_ratios=heights)
    axes = []
    ax = fig.add_subplot(gs[0]); axes.append(ax)
    _draw_mean_sem(ax, prepared["time_a"], prepared["time_s"], colors[0], labels[0])
    _draw_mean_sem(ax, prepared["time_b"], prepared["time_s"], colors[1], labels[1])
    ax.axvline(0, color="orange", linewidth=1.5); ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel("ΔVm (mV)" if signal == "Whole-cell" else "ΔLFP (µV)",
                  fontweight="bold")
    ax.set_title(title, fontweight="bold"); ax.legend(frameon=False)
    row = 1
    if has_p:
        pax = fig.add_subplot(gs[row], sharex=ax); row += 1; axes.append(pax)
        _draw_pvalue_strip(fig, ax, pax, pvalues)
        pax.set_yticks([]); pax.set_ylabel("p", rotation=0, labelpad=10)
    if has_lick:
        lax = fig.add_subplot(gs[row], sharex=ax); row += 1; axes.append(lax)
        for samples, flag, color, label in zip(
                [prepared["time_a"], prepared["time_b"]], lick_flags, colors, labels):
            if not flag:
                continue
            lick_trials = []
            for sample in samples:
                lick_trials.extend(sample.lick_trials)
            centers, probability, _, _ = first_lick_probability_psth(
                lick_trials, fs=fs, threshold=lick_threshold,
                min_ili_sec=min_ili_sec, tone_baseline_sec=baseline_sec,
                response_window_sec=1.0,
                total_window_sec=(-baseline_sec, prepared["time_s"][-1]),
                bin_ms=event_bin_ms)
            if centers is not None:
                width = float(event_bin_ms) / 1000.0
                lax.bar(centers, probability, width=width * 0.92,
                        color=color, alpha=0.55, label=label)
        lax.set_ylabel("P(first lick/bin)", fontweight="bold")
        if lick_ylim is not None:
            lax.set_ylim(*lick_ylim)
        if lax.containers:
            lax.legend(frameon=False, fontsize=8)
    if has_ap:
        aax = fig.add_subplot(gs[row], sharex=ax); axes.append(aax)
        for samples, color, label in zip(
                [prepared["time_a"], prepared["time_b"]], colors, labels):
            curves, centers = [], None
            for sample in samples:
                x, y, _ = firing_rate_psth(sample.trials, sample.cell_type,
                                            fs=fs, bin_ms=event_bin_ms,
                                            baseline_sec=baseline_sec)
                if x is not None:
                    centers, y = x, np.asarray(y, dtype=float)
                    curves.append(y)
            if curves:
                width = float(event_bin_ms) / 1000.0
                aax.bar(centers, np.nanmean(np.vstack(curves), axis=0),
                        width=width * 0.92, color=color, alpha=0.55,
                        label=label)
        aax.set_ylabel("AP rate (Hz)", fontweight="bold")
        if ap_ylim is not None:
            aax.set_ylim(*ap_ylim)
        if aax.containers:
            aax.legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.axvline(0, color="orange", linewidth=1.2)
        axis.set_xlim(*xlim)
    for axis in axes[:-1]:
        axis.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time from tone (s)", fontweight="bold")
    for axis in axes:
        _bold_axis_text(axis)
    save_figure_multi(fig, save_dir, stem, **save_kw)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def _metric_table(prepared, labels, metric_test):
    rows = []
    for panel, label, samples in [("Group A", labels[0], prepared["metric_a"]),
                                   ("Group B", labels[1], prepared["metric_b"])]:
        for sample in samples:
            vals = compute_runtime_metrics(
                sample.mean_trace, prepared["time_s"],
                baseline_window=prepared["windows"]["baseline"],
                delta_window=prepared["windows"]["delta"],
                slope_window=prepared["windows"]["slope"],
                auc_window=prepared["windows"]["auc"])
            if sample.signal == "Whole-cell":
                # compute_runtime_metrics receives Vm in mV and time in seconds;
                # convert mV/s to the paper's V/s convention.
                vals["Linear-regression slope"] /= 1000.0
                units = {
                    "Maximum depolarization": "mV",
                    "Linear-regression slope": "V/s",
                    "Baseline-subtracted AUC": "mV·s",
                }
            else:
                units = {
                    "Maximum depolarization": "µV",
                    "Linear-regression slope": "µV/s",
                    "Baseline-subtracted AUC": "µV·s",
                }
            for metric, value in vals.items():
                rows.append({"Panel": panel, "Group": label,
                             "Sample_ID": sample.sample_id,
                             "Mouse_ID": sample.mouse_id,
                             "Cell_counter": sample.cell_counter,
                             "Metric": metric, "Value": value,
                             "Units": units[metric],
                             "Test": metric_test})
    return pd.DataFrame(rows)


def _metric_pvalue(table, metric, test):
    if test == "None":
        return np.nan
    a = table.loc[(table.Panel == "Group A") & (table.Metric == metric), "Value"].to_numpy()
    b = table.loc[(table.Panel == "Group B") & (table.Metric == metric), "Value"].to_numpy()
    try:
        if test == "Wilcoxon":
            keep = np.isfinite(a) & np.isfinite(b); a, b = a[keep], b[keep]
            return 1.0 if len(a) and np.allclose(a, b) else wilcoxon(a, b).pvalue
        return mannwhitneyu(a[np.isfinite(a)], b[np.isfinite(b)]).pvalue
    except ValueError:
        return np.nan


def _metric_specs(signal):
    if signal == "Whole-cell":
        panel_titles = ["Maximum ΔVm", "Linear-regression Vm slope",
                        "Baseline-subtracted Vm AUC"]
        ylabels = ["ΔVm (mV)", "Vm slope (V/s)", "Vm AUC (mV·s)"]
        delta_slug = "deltavm"
    else:
        panel_titles = ["Maximum ΔLFP", "Linear-regression LFP slope",
                        "Baseline-subtracted LFP AUC"]
        ylabels = ["ΔLFP (µV)", "LFP slope (µV/s)", "LFP AUC (µV·s)"]
        delta_slug = "dLFP"
    metrics = ["Maximum depolarization", "Linear-regression slope",
               "Baseline-subtracted AUC"]
    slugs = [delta_slug, "slope", "AUC"]
    window_keys = ["delta", "slope", "auc"]
    return list(zip(metrics, panel_titles, ylabels, slugs, window_keys))


def _plot_metric(table, labels, colors, metric_test, title, metric,
                 panel_title, ylabel, metric_window, baseline_window,
                 save_dir, stem, preview, save_kw):
    """Plot one scalar metric in its own standalone figure."""
    fig, ax = plt.subplots(figsize=(5, 7), constrained_layout=True)
    a = table.loc[table.Panel == "Group A", "Value"].to_numpy()
    b = table.loc[table.Panel == "Group B", "Value"].to_numpy()
    if metric_test == "Wilcoxon":
        for va, vb in zip(a, b):
            ax.plot([0, 1], [va, vb], color="0.75", linewidth=0.8, zorder=1)
    for x, vals, color in [(0, a, colors[0]), (1, b, colors[1])]:
        jitter = (np.linspace(-0.06, 0.06, len(vals))
                  if len(vals) > 1 else np.zeros(len(vals)))
        ax.scatter(x + jitter, vals, facecolors="none", edgecolors=color,
                   zorder=2)
        finite = vals[np.isfinite(vals)]
        if len(finite):
            err = sem(finite) if len(finite) > 1 else 0
            ax.errorbar(x, np.mean(finite), yerr=err, fmt="o", color=color,
                        capsize=3, zorder=3)
    p = _metric_pvalue(table, metric, metric_test)
    window_ms = tuple(float(value) * 1000.0 for value in metric_window)
    baseline_ms = tuple(float(value) * 1000.0 for value in baseline_window)
    parameter_line = (f"window {window_ms[0]:g}–{window_ms[1]:g} ms; "
                      f"baseline {baseline_ms[0]:g}–{baseline_ms[1]:g} ms")
    test_line = ("" if metric_test == "None"
                 else f"\n{metric_test} p={p:.3g}")
    ax.set_title(f"{panel_title}\n{parameter_line}{test_line}",
                 fontsize=10, fontweight="bold")
    ax.set_xticks([0, 1], labels, rotation=15)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(ylabel, fontweight="bold")
    _bold_axis_text(ax)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    save_figure_multi(fig, save_dir, stem, **save_kw)
    if preview:
        plt.show(block=True)
    plt.close(fig)


def _window_filename_tag(window):
    """Return a compact, filename-safe millisecond interval (for example 20_50)."""
    def token(value):
        value = float(value) * 1000.0
        if abs(value) < 1e-12:
            value = 0.0
        return f"{value:g}".replace("-", "m").replace(".", "p")
    return f"{token(window[0])}_{token(window[1])}"


def _tag(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def _behavior_tag(value):
    return {"Expert": "exp", "Naive": "nai"}.get(
        str(value), _tag(value).lower())


def _outcome_tag(value):
    """Return the requested compact behavioral-outcome filename label."""
    return {
        "Hit": "Hit",
        "Miss": "Miss",
        "False Alarm": "FA",
        "Correct Rejection": "CR",
        "Catch Hit": "CatchHit",
        "Catch Miss": "CatchMiss",
    }.get(str(value), _tag(value))


def comparison_output_base(signal, lfp_region, group_a, group_b, n_a, n_b):
    """Short output base with each group's outcome and plotted sample count."""
    prefix = "Vm" if signal == "Whole-cell" else "LFP"
    if signal == "Whole-cell":
        left = (f"{_tag(group_a['cell_type'])}_"
                f"{_behavior_tag(group_a['behavioral_group'])}_"
                f"{_outcome_tag(group_a['outcome'])}_{int(n_a)}")
        right = (f"{_tag(group_b['cell_type'])}_"
                 f"{_behavior_tag(group_b['behavioral_group'])}_"
                 f"{_outcome_tag(group_b['outcome'])}_{int(n_b)}")
    else:
        left = (f"{_behavior_tag(group_a['behavioral_group'])}_"
                f"{_outcome_tag(group_a['outcome'])}_{int(n_a)}")
        right = (f"{_behavior_tag(group_b['behavioral_group'])}_"
                 f"{_outcome_tag(group_b['outcome'])}_{int(n_b)}")
    return _tag(f"{prefix}_{left}_{right}")


def _path_safe_output_base(save_dir, base, extension=".csv",
                           max_path_chars=259):
    """Return a stable shortened basename for overlong Windows/UNC paths."""
    base = str(base)
    if os.name != "nt":
        return base
    directory = os.path.normpath(str(save_dir))
    if len(os.path.join(directory, base + extension)) <= int(max_path_chars):
        return base
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:10]
    available = int(max_path_chars) - len(directory) - 1 - len(extension)
    if available < len(digest):
        raise OSError(
            f"Output directory is too long for Windows ({len(directory)} "
            f"characters): {directory}")
    prefix_length = available - len(digest) - 1
    prefix = base[:max(prefix_length, 0)].rstrip(" ._-")
    shortened = f"{prefix}_{digest}" if prefix else digest
    print(f"[save] shortened overlong output filename: {base} -> {shortened}")
    return shortened


def _validate_axis_limit(value, name, allow_none=False):
    if value is None and allow_none:
        return None
    try:
        lo, hi = float(value[0]), float(value[1])
    except Exception as exc:
        raise ValueError(f"{name} must contain exactly two numeric bounds") from exc
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError(f"{name} must be an ordered, nonempty interval")
    return lo, hi


def run_manual_comparison(df, *, signal, lfp_region, group_a, group_b,
                          timebin_test, metric_test, min_trials,
                          fs=20000, baseline_sec=1.0,
                          baseline_window=(-0.2, 0.0),
                          delta_window=(0.02, 0.05),
                          slope_window=(0.02, 0.03),
                          auc_window=(0.05, 0.15), bin_ms=50,
                          event_bin_ms=50,
                          xlim=(-0.2, 1.0), trace_ylim=(-5, 10),
                          heatmap_vlim=(-15, 15), lick_ylim=(0, 0.2),
                          ap_ylim=None, lick_threshold=0.2, min_ili_sec=0.1,
                          save_dir=None, preview=False, **save_kw):
    """Generate exactly one configured comparison and its traceable tables."""
    prepared = prepare_comparison(
        df, signal=signal, lfp_region=lfp_region, group_a=group_a,
        group_b=group_b, timebin_test=timebin_test, metric_test=metric_test,
        min_trials=min_trials, fs=fs, baseline_sec=baseline_sec,
        baseline_window=baseline_window, delta_window=delta_window,
        slope_window=slope_window, auc_window=auc_window)
    if int(event_bin_ms) <= 0:
        raise ValueError("lick/AP histogram bin width must be positive")
    validate_window(xlim, prepared["time_s"], "trace/heatmap x-limit")
    trace_ylim = _validate_axis_limit(trace_ylim, "trace y-limit", allow_none=True)
    heatmap_vlim = _validate_axis_limit(
        heatmap_vlim, "heatmap color limits", allow_none=True)
    lick_ylim = _validate_axis_limit(lick_ylim, "lick y-limit", allow_none=True)
    ap_ylim = _validate_axis_limit(ap_ylim, "AP y-limit", allow_none=True)
    labels = [f"{group_a['cell_type'] + ' ' if signal == 'Whole-cell' else ''}"
              f"{group_a['behavioral_group']} {group_a['outcome']}",
              f"{group_b['cell_type'] + ' ' if signal == 'Whole-cell' else ''}"
              f"{group_b['behavioral_group']} {group_b['outcome']}"]
    title = f"{signal if signal == 'Whole-cell' else 'LFP ' + str(lfp_region)}: " \
            f"{labels[0]} vs {labels[1]}"
    time_stem = comparison_output_base(
        signal, lfp_region, group_a, group_b,
        len(prepared["time_a"]), len(prepared["time_b"]))
    metric_stem = comparison_output_base(
        signal, lfp_region, group_a, group_b,
        len(prepared["metric_a"]), len(prepared["metric_b"]))
    save_dir = save_dir or os.getcwd()
    os.makedirs(save_dir, exist_ok=True)
    save_kw = dict(save_figures=save_kw.get("save_figures", True),
                   save_svg=save_kw.get("save_svg", True),
                   save_png=save_kw.get("save_png", True),
                   png_dpi=save_kw.get("png_dpi", 300))
    sa, sb, ma, mb = heatmap_matrices(prepared, timebin_test)
    if heatmap_vlim is None:
        finite = np.abs(np.concatenate([ma.ravel(), mb.ravel()]))
        finite = finite[np.isfinite(finite)]
        limit = float(np.nanpercentile(finite, 99)) if finite.size else 1.0
        limit = limit if limit > 0 else 1.0
        heatmap_vlim = (-limit, limit)
    heat_csv_base = _path_safe_output_base(save_dir, time_stem, ".csv")
    heat_csv = os.path.join(save_dir, heat_csv_base + ".csv")
    heatmap_row_dataframe(sa, sb).to_csv(heat_csv, index=False)
    heat_figure_base = _path_safe_output_base(
        save_dir, time_stem + "_heatmap", ".png")
    _plot_heatmap(sa, sb, ma, mb, prepared["time_s"], labels, title,
                  xlim, heatmap_vlim,
                  "ΔVm (mV)" if signal == "Whole-cell" else "ΔLFP (µV)",
                  save_dir, heat_figure_base, preview, save_kw)
    pvalues = per_bin_test(prepared["time_a"], prepared["time_b"],
                           prepared["time_s"], timebin_test, bin_ms=bin_ms)
    p_csv_base = _path_safe_output_base(
        save_dir, time_stem + "_pvalues", ".csv")
    p_csv = os.path.join(save_dir, p_csv_base + ".csv")
    pvalues.to_csv(p_csv, index=False)
    trace_figure_base = _path_safe_output_base(
        save_dir, time_stem + "_traces", ".png")
    _plot_trace_panel(prepared, labels, ["#1f77b4", "#d62728"], title,
                      signal, timebin_test, pvalues, xlim, trace_ylim,
                      lick_ylim, ap_ylim, fs, baseline_sec, lick_threshold,
                      min_ili_sec, int(event_bin_ms), save_dir,
                      trace_figure_base, preview, save_kw)
    metric_table = _metric_table(prepared, labels, metric_test)
    for metric in metric_table["Metric"].unique():
        metric_table.loc[metric_table.Metric == metric, "p_value"] = \
            _metric_pvalue(metric_table, metric, metric_test)
    metric_csvs = []
    metric_figure_bases = []
    for metric, panel_title, ylabel, slug, window_key in _metric_specs(signal):
        metric_window = prepared["windows"][window_key]
        parameter_stem = f"{metric_stem}_{slug}_{_window_filename_tag(metric_window)}"
        metric_csv_base = _path_safe_output_base(
            save_dir, parameter_stem, ".csv")
        metric_csv = os.path.join(save_dir, metric_csv_base + ".csv")
        metric_rows = metric_table.loc[metric_table.Metric == metric].copy()
        metric_rows.to_csv(metric_csv, index=False)
        metric_csvs.append(metric_csv)
        metric_figure_base = _path_safe_output_base(
            save_dir, parameter_stem, ".png")
        _plot_metric(
            metric_rows, labels, ["#1f77b4", "#d62728"], metric_test,
            title, metric, panel_title, ylabel, metric_window,
            prepared["windows"]["baseline"], save_dir, metric_figure_base,
            preview, save_kw)
        metric_figure_bases.append(metric_figure_base)
    figure_paths = []
    if save_kw["save_figures"]:
        for figure_base in [heat_figure_base, trace_figure_base,
                            *metric_figure_bases]:
            if save_kw["save_svg"]:
                figure_paths.append(os.path.join(save_dir, figure_base + ".svg"))
            if save_kw["save_png"]:
                figure_paths.append(os.path.join(save_dir, figure_base + ".png"))
    return {
        "prepared": prepared,
        "heatmap_csv": heat_csv, "pvalue_csv": p_csv,
        "metric_csvs": metric_csvs, "figure_paths": figure_paths,
        "output_paths": [heat_csv, p_csv, *metric_csvs] + figure_paths,
    }


def representative_trials(df, *, signal, lfp_region, mouse_id, cell_counter=None):
    """Return four-outcome trial lists for one whole-cell sample or LFP mouse."""
    rows = df.loc[df["Mouse_ID"].astype(str) == str(mouse_id)].copy()
    prefix = "Vm"
    if signal == "Whole-cell":
        rows = rows.loc[pd.to_numeric(rows["Cell_counter"], errors="coerce") ==
                        float(cell_counter)]
    elif signal == "LFP":
        prefix = "LFP"
        rows = rows.loc[rows["Brain_Region"].astype(str) == str(lfp_region)]
    else:
        raise ValueError("signal must be 'Whole-cell' or 'LFP'")
    if rows.empty:
        raise ValueError("the selected representative sample was not found")
    out = {}
    for label in ["Hit", "Miss", "False Alarm", "Correct Rejection"]:
        key = OUTCOME_KEYS[label]
        trials = []
        for value in rows.get(f"{prefix}_{key}_all", pd.Series(dtype=object)):
            trials.extend(_clean_trials(value))
        out[label] = _clean_trials(trials)
    return out


def run_representative(df, *, signal, lfp_region, mouse_id, cell_counter=None,
                       fs=20000, baseline_sec=1.0, xlim=(-0.2, 1.0), ylim=None,
                       save_dir=None, preview=False, **save_kw):
    trials = representative_trials(df, signal=signal, lfp_region=lfp_region,
                                    mouse_id=mouse_id, cell_counter=cell_counter)
    available = {k: v for k, v in trials.items() if len(v) >= 1}
    if not available:
        raise ValueError("the selected sample has no trials in the four outcomes")
    first_trace = next(iter(available.values()))[0]
    validate_window(xlim, trace_time(len(first_trace), fs=fs,
                                    baseline_sec=baseline_sec),
                    "representative x-limit")
    ylim = _validate_axis_limit(ylim, "representative y-limit", allow_none=True)
    colors = {"Hit": "#1f77b4", "Miss": "#d62728",
              "False Alarm": "#ff7f0e", "Correct Rejection": "#2ca02c"}
    title_id = (f"{mouse_id}:{int(cell_counter)}" if signal == "Whole-cell"
                else f"{mouse_id} ({lfp_region})")
    ylabel = "ΔVm (mV)" if signal == "Whole-cell" else "ΔLFP"
    save_dir = save_dir or os.getcwd(); os.makedirs(save_dir, exist_ok=True)
    save_kw = dict(save_figures=save_kw.get("save_figures", True),
                   save_svg=save_kw.get("save_svg", True),
                   save_png=save_kw.get("save_png", True),
                   png_dpi=save_kw.get("png_dpi", 300))
    stem = _tag(f"GoNoGo_representative_{signal}_{title_id}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True,
                             sharex=True, sharey=True)
    for ax, label in zip(axes.flat,
                         ["Hit", "Miss", "False Alarm", "Correct Rejection"]):
        vals = available.get(label, [])
        if vals:
            time_s = trace_time(len(vals[0]), fs=fs, baseline_sec=baseline_sec)
            for tr in vals:
                ax.plot(time_s, tr, color=colors[label], alpha=0.18, linewidth=0.7)
            ax.plot(time_s, np.nanmean(np.vstack(vals), axis=0),
                    color=colors[label], linewidth=2.5)
        ax.axvline(0, color="orange", linewidth=1.3); ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(f"{label} (n={len(vals)} trials)", fontweight="bold")
        ax.set_xlabel("Time from tone (s)"); ax.set_ylabel(ylabel)
    fig.suptitle(f"Representative {title_id}: individual trials + mean",
                 fontweight="bold")
    save_figure_multi(fig, save_dir, stem + "_four_outcomes", **save_kw)
    if preview:
        plt.show(block=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for label, vals in available.items():
        time_s = trace_time(len(vals[0]), fs=fs, baseline_sec=baseline_sec)
        ax.plot(time_s, np.nanmean(np.vstack(vals), axis=0),
                color=colors[label], linewidth=2.2,
                label=f"{label} (n={len(vals)})")
    ax.axvline(0, color="orange", linewidth=1.3); ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time from tone (s)"); ax.set_ylabel(ylabel)
    ax.set_title(f"Representative {title_id}: outcome means", fontweight="bold")
    ax.legend(frameon=False)
    save_figure_multi(fig, save_dir, stem + "_outcome_mean_overlay", **save_kw)
    if preview:
        plt.show(block=True)
    plt.close(fig)
    paths = []
    if save_kw["save_figures"]:
        for suffix in ["_four_outcomes", "_outcome_mean_overlay"]:
            if save_kw["save_svg"]:
                paths.append(os.path.join(save_dir, stem + suffix + ".svg"))
            if save_kw["save_png"]:
                paths.append(os.path.join(save_dir, stem + suffix + ".png"))
    return {"trial_counts": {k: len(v) for k, v in trials.items()},
            "output_paths": paths}

"""Identity-aware comparisons for already event-aligned Go/No-Go datasets.

Unlike :mod:`gonogo_comparison`, this module does not calculate scalar Vm/LFP
metrics.  It preserves the established first-lick, spontaneous-lick, and
movement figure layouts while giving those analyses the same explicit Group A /
Group B and Mann-Whitney / Wilcoxon controls as the manual Section 2 workflow.
"""

from __future__ import annotations

import os
import ntpath
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analysis_helpers import safe_array_list
from .analysis_plotting import plot_trace_compare_panel, plot_two_panel_heatmap
from .io_utils import make_windows_safe_path


VALID_TESTS = {"Mann-Whitney", "Wilcoxon", "None"}


def _io_path(path, *, windows=None):
    """Return an I/O-only path that supports long Windows and UNC paths."""
    windows = os.name == "nt" if windows is None else bool(windows)
    path_module = ntpath if windows else os.path
    normalized = path_module.normpath(os.fspath(path))
    if not windows or normalized.startswith("\\\\?\\"):
        return normalized
    if not path_module.isabs(normalized):
        normalized = path_module.abspath(normalized)
    # Windows starts imposing directory limits below MAX_PATH; using the
    # extended-length form here preserves the requested human-readable name.
    if len(normalized) >= 248:
        return make_windows_safe_path(normalized)
    return normalized


def _write_csv(frame, path):
    """Write a CSV safely while retaining the ordinary path for reporting."""
    frame.to_csv(_io_path(path), index=False)
    return path


@dataclass
class AlignedSample:
    sample_id: str
    mouse_id: str
    cell_counter: object
    cell_type: str
    behavioral_group: str
    outcome: str
    trials: list
    mean_trace: np.ndarray
    events: dict[str, list] = field(default_factory=dict)


def _clean_traces(value):
    traces = []
    for trace in safe_array_list(value):
        try:
            arr = np.asarray(trace, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if arr.size:
            traces.append(arr)
    if not traces:
        return []
    lengths = pd.Series([len(trace) for trace in traces]).value_counts()
    keep = int(lengths.index[0])
    return [trace for trace in traces if len(trace) == keep]


def flatten_events(value):
    """Flatten stored scalar/list/list-of-list event times into finite floats."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        items = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    out = []
    for item in items:
        if isinstance(item, (list, tuple, np.ndarray)):
            out.extend(flatten_events(item))
            continue
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            out.append(number)
    return out


def _filtered_rows(df, filters):
    rows = df.copy()
    for column, expected in (filters or {}).items():
        if expected is None or str(expected) == "":
            continue
        if column not in rows.columns:
            return rows.iloc[0:0].copy()
        rows = rows.loc[rows[column].astype(str) == str(expected)]
    return rows.copy()


def _identity_parts(row, unit):
    mouse = str(row.get("Mouse_ID"))
    if unit == "mouse":
        return mouse, mouse, pd.NA
    cell = int(row.get("Cell_counter"))
    return f"{mouse}:{cell}", mouse, cell


def build_aligned_samples(df, *, trace_col, filters=None, unit="cell",
                          min_trials=5, event_cols=None, outcome=""):
    """Pool trials and emit one mean trace per cell or mouse."""
    if unit not in {"cell", "mouse"}:
        raise ValueError("unit must be 'cell' or 'mouse'")
    rows = _filtered_rows(df, filters)
    if trace_col not in rows.columns:
        return []
    group_cols = ["Mouse_ID"] if unit == "mouse" else ["Mouse_ID", "Cell_counter"]
    samples = []
    for _, part in rows.groupby(group_cols, sort=True, dropna=False):
        trials = []
        for value in part[trace_col]:
            trials.extend(_clean_traces(value))
        trials = _clean_traces(trials)
        if len(trials) < int(min_trials):
            continue
        first = part.iloc[0]
        sample_id, mouse, cell = _identity_parts(first, unit)
        events = {}
        for event_name, event_col in (event_cols or {}).items():
            pooled = []
            if event_col in part.columns:
                for value in part[event_col]:
                    pooled.extend(flatten_events(value))
            events[event_name] = pooled
        samples.append(AlignedSample(
            sample_id=sample_id,
            mouse_id=mouse,
            cell_counter=cell,
            cell_type=("" if unit == "mouse"
                       else str(first.get("Cell_type", ""))),
            behavioral_group=str(first.get("Behavior_Category", "")),
            outcome=str(outcome),
            trials=trials,
            mean_trace=np.nanmean(np.vstack(trials), axis=0),
            events=events,
        ))
    return sorted(samples, key=lambda sample: sample.sample_id)


def _signature(spec):
    return (
        str(spec.get("trace_col")), str(spec.get("unit", "cell")),
        tuple(sorted((str(k), str(v)) for k, v in
                     (spec.get("filters") or {}).items())),
        str(spec.get("outcome", "")),
    )


def prepare_aligned_comparison(df, group_a, group_b, *, test, min_trials):
    if test not in VALID_TESTS:
        raise ValueError(f"test must be one of {sorted(VALID_TESTS)}")
    if _signature(group_a) == _signature(group_b):
        raise ValueError("Group A and Group B selections are identical")
    a = build_aligned_samples(
        df, trace_col=group_a["trace_col"], filters=group_a.get("filters"),
        unit=group_a.get("unit", "cell"), min_trials=min_trials,
        event_cols=group_a.get("event_cols"), outcome=group_a.get("outcome", ""))
    b = build_aligned_samples(
        df, trace_col=group_b["trace_col"], filters=group_b.get("filters"),
        unit=group_b.get("unit", "cell"), min_trials=min_trials,
        event_cols=group_b.get("event_cols"), outcome=group_b.get("outcome", ""))
    if not a or not b:
        raise ValueError(
            "Both selected groups need at least one minimum-trial-eligible sample")
    excluded = []
    if test == "Wilcoxon":
        by_a = {sample.sample_id: sample for sample in a}
        by_b = {sample.sample_id: sample for sample in b}
        shared = sorted(set(by_a) & set(by_b))
        excluded = sorted((set(by_a) | set(by_b)) - set(shared))
        if not shared:
            raise ValueError("Wilcoxon has no exact shared cell/mouse identities")
        a = [by_a[sample_id] for sample_id in shared]
        b = [by_b[sample_id] for sample_id in shared]
    lengths = {len(sample.mean_trace) for sample in a + b}
    if len(lengths) != 1:
        raise ValueError("Selected samples do not share one aligned trace length")
    return {"a": a, "b": b, "excluded_unpaired_ids": excluded}


def _safe_tag(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def aligned_output_base(signal, group_a, group_b, n_a, n_b, analysis_name):
    """Compact filename with signal, both selected groups, N, and analysis."""
    def one(spec, n):
        parts = []
        filters = spec.get("filters") or {}
        cell_type = filters.get("Cell_type")
        if signal == "Whole-cell" and cell_type:
            parts.append(cell_type)
        behavior = filters.get("Behavior_Category")
        if behavior:
            parts.append({"Expert": "exp", "Naive": "nai"}.get(
                str(behavior), str(behavior)))
        if spec.get("outcome"):
            parts.append({"False Alarm": "FA", "Correct Rejection": "CR"}.get(
                str(spec["outcome"]), str(spec["outcome"])))
        parts.append(str(int(n)))
        return "_".join(_safe_tag(part) for part in parts)
    prefix = "Vm" if signal == "Whole-cell" else "LFP"
    return _safe_tag(
        f"{prefix}_{one(group_a, n_a)}_{one(group_b, n_b)}_{analysis_name}")


def _event_values(samples, event_name):
    values = []
    for sample in samples:
        values.extend(sample.events.get(event_name, []))
    return values


def _row_table(samples_a, samples_b, ordered_ids_a, ordered_ids_b):
    lookup_a = {sample.sample_id: sample for sample in samples_a}
    lookup_b = {sample.sample_id: sample for sample in samples_b}
    rows = []
    for panel, ids, lookup in [("Group A", ordered_ids_a, lookup_a),
                               ("Group B", ordered_ids_b, lookup_b)]:
        for row_no, sample_id in enumerate(ids or [], start=1):
            sample = lookup[sample_id]
            rows.append({
                "Panel": panel, "Heatmap_Row": row_no,
                "Sample_ID": sample.sample_id, "Mouse_ID": sample.mouse_id,
                "Cell_counter": sample.cell_counter,
                "Cell_type": sample.cell_type,
                "Behavioral_Group": sample.behavioral_group,
                "Outcome": sample.outcome,
            })
    return pd.DataFrame(rows)


def _long_heatmap(rows, ordered):
    records = []
    for panel, ids_key, matrix_key in [
            ("Group A", "row_ids_a", "matrix_a"),
            ("Group B", "row_ids_b", "matrix_b")]:
        ids = ordered.get(ids_key) or []
        matrix = ordered.get(matrix_key)
        if matrix is None:
            continue
        for row_no, (sample_id, values) in enumerate(zip(ids, matrix), start=1):
            records.extend({
                "Panel": panel, "Heatmap_Row": row_no,
                "Sample_ID": sample_id, "Time_s": float(time_s),
                "Signal_Value": float(value),
            } for time_s, value in zip(ordered["time_s"], values))
    return pd.DataFrame(records)


def run_aligned_comparison(df, *, signal, group_a, group_b, test,
                           min_trials, fs, baseline_sec, recording_sec,
                           xlim, ylim, heatmap_vlim, ylabel, title,
                           analysis_name, row_unit, color_a="#1f77b4",
                           color_b="#d62728", bin_ms=50, event_bin_ms=50,
                           tone_hist=False, lick_hist=False,
                           sort_window=(0.0, 0.5),
                           baseline_window=(-0.2, 0.0), save_dir=None,
                           preview=False, **save_kw):
    """Plot/export one configured comparison without scalar metric figures."""
    prepared = prepare_aligned_comparison(
        df, group_a, group_b, test=test, min_trials=min_trials)
    samples_a, samples_b = prepared["a"], prepared["b"]
    means_a = [sample.mean_trace for sample in samples_a]
    means_b = [sample.mean_trace for sample in samples_b]
    ids_a = [sample.sample_id for sample in samples_a]
    ids_b = [sample.sample_id for sample in samples_b]
    if heatmap_vlim is None:
        finite = np.abs(np.concatenate(
            [np.vstack(means_a).ravel(), np.vstack(means_b).ravel()]))
        finite = finite[np.isfinite(finite)]
        limit = float(np.nanpercentile(finite, 99)) if finite.size else 1.0
        heatmap_vlim = (-max(limit, 1e-12), max(limit, 1e-12))
    save_dir = save_dir or os.getcwd()
    os.makedirs(_io_path(save_dir), exist_ok=True)
    stem = aligned_output_base(
        signal, group_a, group_b, len(samples_a), len(samples_b), analysis_name)
    labels = (str(group_a["label"]), str(group_b["label"]))
    ordered = plot_two_panel_heatmap(
        means_a, means_b, label_a=labels[0], label_b=labels[1],
        fs=fs, baseline_sec=baseline_sec, recording_sec=recording_sec,
        title=title + " — heatmap", row_unit=row_unit, xlim=xlim,
        xlabel="Time from event (s)", cbar_label=ylabel, cmap="bwr",
        vmin=heatmap_vlim[0], vmax=heatmap_vlim[1],
        sort_window=sort_window, baseline_window=baseline_window,
        row_ids_a=ids_a, row_ids_b=ids_b,
        paired_rows=(test == "Wilcoxon"), return_order=True,
        save_dir=save_dir, save_name_base=stem + "_heatmap",
        preview=preview, **save_kw)
    row_csv = os.path.join(save_dir, stem + "_heatmap_rows.csv")
    value_csv = os.path.join(save_dir, stem + "_heatmap_values.csv")
    _write_csv(
        _row_table(samples_a, samples_b, ordered["row_ids_a"],
                   ordered["row_ids_b"]),
        row_csv)
    _write_csv(_long_heatmap(None, ordered), value_csv)

    tone_a = _event_values(samples_a, "tone") if tone_hist else None
    tone_b = _event_values(samples_b, "tone") if tone_hist else None
    lick_a = _event_values(samples_a, "lick") if lick_hist else None
    lick_b = _event_values(samples_b, "lick") if lick_hist else None
    centers, pvalues = plot_trace_compare_panel(
        [trace for sample in samples_a for trace in sample.trials],
        [trace for sample in samples_b for trace in sample.trials],
        means_a, means_b,
        label_a=f"{labels[0]} (n={len(samples_a)})",
        label_b=f"{labels[1]} (n={len(samples_b)})",
        color_a=color_a, color_b=color_b, title=title, fs=fs,
        baseline_sec=baseline_sec, recording_sec=recording_sec,
        xlim=xlim, ylim=ylim, ylabel=ylabel, timebin_test=test,
        pval_bin_ms=int(bin_ms),
        tone_times_a=tone_a, tone_times_b=tone_b,
        tone_hist_bin_ms=int(event_bin_ms), tone_hist_label="Tone play",
        lick_times_a=lick_a, lick_times_b=lick_b,
        lick_hist_bin_ms=int(event_bin_ms),
        lick_hist_label=("First lick"
                         if str(analysis_name).casefold().startswith(
                             ("movement_tone", "movtone_"))
                         else "Lick"),
        save_dir=save_dir, save_name_base=stem + "_traces",
        preview=preview, **save_kw)
    pvalue_csv = os.path.join(save_dir, stem + "_pvalues.csv")
    if centers is None or pvalues is None:
        pvalue_table = pd.DataFrame(columns=["time_s", "p_value", "test"])
    else:
        pvalue_table = pd.DataFrame({
            "time_s": centers, "p_value": pvalues, "test": test})
    _write_csv(pvalue_table, pvalue_csv)
    paths = [row_csv, value_csv, pvalue_csv]
    if save_kw.get("save_figures", True):
        for suffix in ("_heatmap", "_traces"):
            if save_kw.get("save_svg", True):
                paths.append(os.path.join(save_dir, stem + suffix + ".svg"))
            if save_kw.get("save_png", True):
                paths.append(os.path.join(save_dir, stem + suffix + ".png"))
    return {
        "samples_a": samples_a, "samples_b": samples_b,
        "excluded_unpaired_ids": prepared["excluded_unpaired_ids"],
        "output_paths": paths, "heatmap_order": ordered,
    }

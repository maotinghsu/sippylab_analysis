"""Reusable intrinsic-table preparation for independently runnable GUI steps."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .analysis_helpers import (
    _compute_baseline_ap_rate,
    _scalar,
    current_step_pA,
    paired_trace_segments,
)
from .ephys_processing import find_ap_peaks


INTRINSIC_COLUMNS = [
    "Mouse_ID", "Cell_counter", "Cell_type_raw", "Cell_type",
    "Resting_Vm_mV", "Rheobase_pA", "Voltage_Sag_mV",
    "AP_halfwidth_ms", "Membrane_Res_MOhm", "Baseline_AP_Hz", "FI_curve",
]


def _numeric_trace_fingerprint(value):
    """Return an exact, type-normalized fingerprint for a stored trace."""
    try:
        trace = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if trace.ndim == 0 or trace.size == 0:
        return None
    trace = np.ascontiguousarray(trace)
    if np.isnan(trace).any():
        # Give all NaNs the same bit representation before hashing.
        trace = trace.copy()
        trace[np.isnan(trace)] = np.nan
    digest = hashlib.sha1(trace.tobytes()).digest()
    return trace.shape, digest


def deduplicate_characterization_rows(char_data, *, report=True):
    """Remove exact duplicate characterization recordings, keeping the last.

    Some intermediate H5 files contain the same characterization row twice
    with the same ``Sweep_counter``.  Scalar-only ``drop_duplicates`` is unsafe
    because the counter legitimately restarts for other cells/sessions.  A row
    is removed here only when mouse, cell, sampling rate, Vm, and injected-
    current traces all match exactly.  Keeping the last copy preserves summary
    metrics that ingestion stores on the final characterization row.
    """
    if char_data is None or len(char_data) < 2:
        return char_data.reset_index(drop=True) if char_data is not None else char_data

    latest_position = {}
    for position, (_, row) in enumerate(char_data.iterrows()):
        vm_fingerprint = _numeric_trace_fingerprint(row.get("Sweep_ws_Vm"))
        current_fingerprint = _numeric_trace_fingerprint(
            row.get("Sweep_ws_Currentinjection"))
        if vm_fingerprint is None or current_fingerprint is None:
            signature = ("unfingerprintable", position)
        else:
            cell = _scalar(row.get("Cell_counter"))
            sampling_rate = _scalar(row.get("Sweep_ws_sampling_rate"))
            signature = (
                str(row.get("Mouse_ID")),
                int(cell) if np.isfinite(cell) else str(row.get("Cell_counter")),
                float(sampling_rate) if np.isfinite(sampling_rate) else None,
                vm_fingerprint,
                current_fingerprint,
            )
        latest_position[signature] = position

    keep_positions = sorted(latest_position.values())
    deduplicated = char_data.iloc[keep_positions].reset_index(drop=True)
    removed = len(char_data) - len(deduplicated)
    if report and removed:
        print(f"Removed {removed} exact duplicate Characterization row(s); "
              "each stored recording will be analyzed once.")
    return deduplicated


def characterization_sweep_records(char_data, *, default_fs,
                                   sweep_duration_s=2.0):
    """Return full current-step sweeps once, in acquisition order.

    One WaveSurfer characterization file is stored as one flat row containing
    many protocol sweeps.  Exact duplicate rows are removed first, then only
    complete fixed-duration sweeps are emitted; an aborted trailing fragment is
    not treated as another current step.
    """
    rows = deduplicate_characterization_rows(char_data)
    records = []
    for _, row in rows.iterrows():
        sampling_rate = _scalar(row.get("Sweep_ws_sampling_rate"))
        sampling_rate = (int(round(sampling_rate))
                         if np.isfinite(sampling_rate) else int(default_fs))
        segment_samples = int(round(float(sweep_duration_s) * sampling_rate))
        for vm, current in paired_trace_segments(
                row.get("Sweep_ws_Vm"),
                row.get("Sweep_ws_Currentinjection"),
                segment_samples=segment_samples):
            records.append((vm, current, current_step_pA(current),
                            sampling_rate))
    return records


def fi_curve_from_characterization_records(records, *, cell_type,
                                           baseline_sec=0.5,
                                           pulse_sec=0.5):
    """Calculate one firing rate per recorded current step, in pA and Hz.

    Unlike the legacy stored ``F-I_curve``, which contains only positive steps,
    this uses every complete raw characterization sweep. Repeated current levels
    are averaged, while unrecorded current levels are never fabricated.
    """
    rates_by_current = {}
    for vm, _current, step_pA, sampling_rate in records:
        if not np.isfinite(step_pA):
            continue
        start = int(round(float(baseline_sec) * sampling_rate))
        stop = min(len(vm), start + int(round(float(pulse_sec)
                                              * sampling_rate)))
        if stop <= start:
            continue
        pulse_vm = np.asarray(vm[start:stop], dtype=float)
        duration_s = len(pulse_vm) / float(sampling_rate)
        peaks = find_ap_peaks(
            pulse_vm, sampling_rate=sampling_rate,
            cell_type=str(cell_type) if cell_type else "MSN",
            custom_threshold=None)
        rates_by_current.setdefault(float(step_pA), []).append(
            len(peaks) / duration_s)

    if not rates_by_current:
        return None, None
    currents = np.array(sorted(rates_by_current), dtype=float)
    rates = np.array([
        np.mean(rates_by_current[current]) for current in currents
    ], dtype=float)
    return currents, rates


def build_intrinsic_context(final_master_dataset, dataset_cells, included_keys,
                            *, ws_fs, baseline_sec, apply_exclusions=None,
                            is_lfp=False):
    """Return ``(characterization_rows, one_intrinsic_row_per_cell)``."""
    char_data = final_master_dataset.loc[
        final_master_dataset["Sweep_type"] == "Characterization"
    ].reset_index(drop=True)
    if apply_exclusions is not None:
        char_data = apply_exclusions(
            char_data, label="Section 4: Intrinsic")
    char_data = deduplicate_characterization_rows(char_data)
    if is_lfp:
        char_data = char_data.iloc[0:0].copy()

    rows = []
    for mouse in char_data["Mouse_ID"].dropna().unique():
        mouse_rows = char_data.loc[char_data["Mouse_ID"] == mouse]
        for cell_counter in mouse_rows["Cell_counter"].dropna().unique():
            key = (str(mouse), int(cell_counter))
            if key not in included_keys:
                continue
            cell_rows = mouse_rows.loc[
                mouse_rows["Cell_counter"] == cell_counter
            ].reset_index(drop=True)
            row = cell_rows.iloc[-1]
            raw_type = row.get("Cell_type")
            rows.append({
                "Mouse_ID": str(mouse),
                "Cell_counter": int(cell_counter),
                "Cell_type_raw": raw_type,
                "Cell_type": str(raw_type).strip() if raw_type else "Unknown",
                "Resting_Vm_mV": _scalar(
                    row.get("Resting_Membrane_Potential_mV")),
                "Rheobase_pA": _scalar(row.get("Rheobase_pA")),
                "Voltage_Sag_mV": _scalar(row.get("Voltage_Sag_mV")),
                "AP_halfwidth_ms": _scalar(row.get("AP_1_2_width_ms")),
                "Membrane_Res_MOhm": _scalar(
                    row.get("Membrane_Resistance_MΩ")),
                "Baseline_AP_Hz": _compute_baseline_ap_rate(
                    cell_rows, fs=ws_fs, baseline_sec=baseline_sec,
                    cell_type=raw_type),
                "FI_curve": row.get("F-I_curve"),
            })
    intrinsic = pd.DataFrame(rows, columns=INTRINSIC_COLUMNS)
    behavior = dataset_cells[
        ["Mouse_ID", "Cell_counter", "Behavior_Category"]].copy()
    behavior["Mouse_ID"] = behavior["Mouse_ID"].astype(str)
    behavior["Cell_counter"] = behavior["Cell_counter"].astype(int)
    intrinsic["Mouse_ID"] = intrinsic["Mouse_ID"].astype(str)
    intrinsic["Cell_counter"] = intrinsic["Cell_counter"].astype(int)
    intrinsic = intrinsic.merge(
        behavior, on=["Mouse_ID", "Cell_counter"], how="left")
    return char_data, intrinsic

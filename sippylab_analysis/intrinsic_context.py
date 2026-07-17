"""Reusable intrinsic-table preparation for independently runnable GUI steps."""

from __future__ import annotations

import pandas as pd

from .analysis_helpers import _compute_baseline_ap_rate, _scalar


INTRINSIC_COLUMNS = [
    "Mouse_ID", "Cell_counter", "Cell_type_raw", "Cell_type",
    "Resting_Vm_mV", "Rheobase_pA", "Voltage_Sag_mV",
    "AP_halfwidth_ms", "Membrane_Res_MOhm", "Baseline_AP_Hz", "FI_curve",
]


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

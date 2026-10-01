import numpy as np
import pandas as pd

from sippylab_analysis.intrinsic_context import (
    build_intrinsic_context,
    characterization_sweep_records,
    deduplicate_characterization_rows,
    fi_curve_from_characterization_records,
)


def test_build_intrinsic_context_needs_only_steps_1_to_3_datasets():
    master = pd.DataFrame([{
        "Sweep_type": "Characterization",
        "Mouse_ID": "M1", "Cell_counter": 2, "Cell_type": "D1",
        "Resting_Membrane_Potential_mV": -72.0,
        "Rheobase_pA": 125.0,
        "Voltage_Sag_mV": 4.0,
        "AP_1_2_width_ms": 0.8,
        "Membrane_Resistance_MΩ": 110.0,
        "F-I_curve": {25: 0.0, 50: 2.0},
        "Sweep_ws_Vm": np.full(1000, -72.0),
    }])
    pooled = pd.DataFrame([{
        "Mouse_ID": "M1", "Cell_counter": 2,
        "Behavior_Category": "Expert",
    }])

    char_data, intrinsic = build_intrinsic_context(
        master, pooled, {("M1", 2)}, ws_fs=1000,
        baseline_sec=0.5, apply_exclusions=lambda frame, **_: frame,
        is_lfp=False)

    assert len(char_data) == 1
    assert intrinsic.loc[0, "Resting_Vm_mV"] == -72.0
    assert intrinsic.loc[0, "Cell_type"] == "D1"
    assert intrinsic.loc[0, "Behavior_Category"] == "Expert"


def test_duplicate_flat_characterization_recording_is_processed_once():
    fs = 10
    full_sweeps = 3
    width = 2 * fs
    vm = np.arange(full_sweeps * width + 7, dtype=float)
    current = np.r_[
        np.full(width, -200.0),
        np.full(width, -175.0),
        np.full(width, -150.0),
        np.zeros(7),
    ]
    base = {
        "Sweep_type": "Characterization",
        "Mouse_ID": "M1",
        "Cell_counter": 2,
        "Cell_type": "D2",
        "Sweep_counter": 1,
        "Sweep_ws_sampling_rate": fs,
        "Sweep_ws_Vm": vm,
        "Sweep_ws_Currentinjection": current,
    }
    duplicate_rows = pd.DataFrame([base, dict(base)])

    unique_rows = deduplicate_characterization_rows(
        duplicate_rows, report=False)
    records = characterization_sweep_records(unique_rows, default_fs=fs)

    assert len(unique_rows) == 1
    assert len(records) == full_sweeps
    assert [record[2] for record in records] == [-200.0, -175.0, -150.0]
    assert all(len(record[0]) == width for record in records)


def test_deduplication_preserves_genuinely_different_characterization_rows():
    common = {
        "Sweep_type": "Characterization",
        "Mouse_ID": "M1",
        "Cell_counter": 2,
        "Sweep_counter": 1,
        "Sweep_ws_sampling_rate": 10,
        "Sweep_ws_Currentinjection": np.zeros(20),
    }
    rows = pd.DataFrame([
        {**common, "Sweep_ws_Vm": np.zeros(20)},
        {**common, "Sweep_ws_Vm": np.r_[np.zeros(19), 1.0]},
    ])

    result = deduplicate_characterization_rows(rows, report=False)

    assert len(result) == 2


def test_raw_characterization_fi_keeps_recorded_negative_and_positive_steps():
    fs = 1000
    records = []
    for step in (-200.0, 0.0, 200.0):
        vm = np.full(2 * fs, -70.0)
        current = np.zeros(2 * fs)
        current[fs // 2:fs] = step
        records.append((vm, current, step, fs))

    currents, rates = fi_curve_from_characterization_records(
        records, cell_type="D2")

    np.testing.assert_array_equal(currents, [-200.0, 0.0, 200.0])
    np.testing.assert_array_equal(rates, [0.0, 0.0, 0.0])

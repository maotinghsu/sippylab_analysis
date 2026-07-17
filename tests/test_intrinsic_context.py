import numpy as np
import pandas as pd

from sippylab_analysis.intrinsic_context import build_intrinsic_context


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

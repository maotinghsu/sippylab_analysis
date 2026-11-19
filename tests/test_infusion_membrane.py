"""Membrane time constant (tau) and membrane capacitance (Cm) characterization tests."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import Qt

from sippylab_analysis.infusion_resistance import (
    ResistanceParameters,
    analyze_resistance,
    ensure_resistance,
    METRICS as RES_METRICS,
)
from sippylab_analysis.infusion_membrane import (
    MembraneParameters,
    analyze_membrane,
    ensure_membrane,
    METRICS,
    _exp_decay,
)
from sippylab_analysis.infusion_dataset import (
    _read_node,
    _write_node,
    save_dataset,
    load_dataset,
    INTRINSIC_COLUMNS,
)
from sippylab_analysis.infusion_group import read_catalog
from sippylab_analysis.infusion_group_resistance import (
    discover_resistance_rows,
    analyze_resistance_rows,
    compare_resistance_groups,
    validate_rows,
    resistance_figure,
    sweep_figure,
    export_resistance_tables,
    save_resistance_intermediates,
    save_resistance_results,
    GROUP_METRICS,
)
from sippylab_analysis.infusion_group_membership import GroupExclusions
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_batch import app, wait_until
from test_infusion_workflow import acquisition, aligned_session, dataset_for
from test_infusion_saved_test_previews import source_data, write_source


def rc_waveform(level=-100, series=20., total=120., tau_ms=15., fs=20000., onset=.5, sag_rebound=False):
    """Synthetic RC charging waveform: V = V_baseline + I*Rs + I*Rm*(1 - exp(-t/tau))."""
    times = np.arange(round(1.6 * fs)) / fs
    vm = np.full(len(times), -70.)
    current = np.full(len(times), 13.)
    active = (times >= onset) & (times < onset + .5)
    current[active] += level
    tau_s = tau_ms / 1000.
    rm = total - series
    t_inj = times[active] - onset
    deflection = (level * series / 1000.) + (level * rm / 1000.) * (1.0 - np.exp(-t_inj / tau_s))
    if sag_rebound:
        # After 40 ms, rebound towards less negative
        rebound = np.maximum(0., (t_inj - 0.04) * 80.0)
        deflection += np.minimum(4., rebound)
    vm[active] += deflection
    return dict(vm_mV=vm, current_pA=current, sampling_rate_hz=fs,
                injection_window_s=np.array([onset, onset + .5]))


def recording(**sweeps):
    return dict(source=dict(path="synthetic.h5", size=123, mtime_ns=1), sweeps=sweeps,
                clock_at_run_start=np.array([2026, 9, 14, 12, 0, 0]))


def cell_data(recordings=None):
    return dict(metadata=dict(raw_cell_id="4", cell_type="D2", selected_current_pA=-200,
                brain_regions=dict(whole_cell="DMS"), QC_decisions=dict(accepted=True)),
                characterization=dict(recordings=recordings or {"before": recording(a=rc_waveform())}),
                intrinsic_properties={})


@pytest.mark.parametrize("fs", [10000, 12500, 20000, 40000])
def test_rc_waveform_tau_and_capacitance_at_multiple_sampling_rates(fs):
    tau_true_ms = 15.0
    sweep = rc_waveform(level=-100, series=20., total=120., tau_ms=tau_true_ms, fs=fs)
    rec = recording(a=sweep)
    res = analyze_resistance({"rec": rec}, "MSN")
    mem = analyze_membrane({"rec": rec}, "MSN", res)

    item = mem["per_sweep_results"]["rec__a"]
    assert item["accepted"]
    assert item["r_squared"] > 0.999
    # Tau recovered within 1%
    assert item["tau_ms"] == pytest.approx(tau_true_ms, rel=0.01)
    # Capacitance is exactly 1000 * tau_ms / Rm
    expected_cm = 1000.0 * item["tau_ms"] / item["membrane_MOhm"]
    assert item["capacitance_pF"] == pytest.approx(expected_cm)
    assert mem["summary"]["tau_ms"] == pytest.approx(tau_true_ms, rel=0.01)
    assert mem["summary"]["capacitance_pF"] == pytest.approx(expected_cm)


def test_gaussian_noise_robustness():
    np.random.seed(42)
    fs = 20000.
    sweep = rc_waveform(level=-100, series=20., total=120., tau_ms=20., fs=fs)
    noise = np.random.normal(0, 0.5, len(sweep["vm_mV"]))
    sweep["vm_mV"] += noise
    rec = recording(a=sweep)
    res = analyze_resistance({"rec": rec}, "MSN")
    mem = analyze_membrane({"rec": rec}, "MSN", res)
    item = mem["per_sweep_results"]["rec__a"]
    assert item["accepted"]
    # Tau recovered within 5% even with 0.5 mV noise
    assert item["tau_ms"] == pytest.approx(20.0, rel=0.05)


def test_sag_waveform_fit_stops_at_trough():
    # Waveform with sag rebound after 40 ms
    fs = 20000.
    sweep = rc_waveform(level=-100, series=20., total=120., tau_ms=10., fs=fs, sag_rebound=True)
    rec = recording(a=sweep)
    res = analyze_resistance({"rec": rec}, "MSN")
    mem = analyze_membrane({"rec": rec}, "MSN", res)
    item = mem["per_sweep_results"]["rec__a"]
    assert item["accepted"]
    # Fit window ends before the maximum window (0.1 s) because of the sag trough
    assert item["fit_end_s"] < 0.5 + 0.08
    assert item["tau_ms"] == pytest.approx(10.0, rel=0.05)


def test_equal_current_level_weighting_and_rejections():
    data = recording(
        a=rc_waveform(-200, series=10, total=100, tau_ms=10),
        b=rc_waveform(-200, series=30, total=200, tau_ms=30),
        c=rc_waveform(-25, series=40, total=400, tau_ms=50),
    )
    res = analyze_resistance({"rec": data}, "D1")
    mem = analyze_membrane({"rec": data}, "D1", res)
    # Level -200 mean tau is (10 + 30)/2 = 20; level -25 tau is 50. Equal level mean: (20 + 50)/2 = 35.
    assert mem["summary"]["tau_ms"] == pytest.approx(35.0, rel=0.02)

    # Reject sweep b in resistance QC
    res_rej = analyze_resistance({"rec": data}, "D1", {"rec__b": dict(accepted=False, reason="noise artifact")})
    mem_rej = analyze_membrane({"rec": data}, "D1", res_rej)
    assert not mem_rej["per_sweep_results"]["rec__b"]["accepted"]
    assert mem_rej["per_sweep_results"]["rec__b"]["exclusion_reason"] == "noise artifact"
    # Level -200 now has only sweep a (tau=10); level -25 has 50. Mean = (10 + 50)/2 = 30.
    assert mem_rej["summary"]["tau_ms"] == pytest.approx(30.0, rel=0.02)


def test_non_msn_first_accepted_selected_sweep():
    rec = recording(
        a=rc_waveform(-200, series=10, total=100, tau_ms=10),
        b=rc_waveform(-200, series=50, total=150, tau_ms=25),
        c=rc_waveform(-25, series=90, total=250, tau_ms=40),
    )
    res = analyze_resistance({"rec": rec}, "Other", selected_current_pA=-200)
    mem = analyze_membrane({"rec": rec}, "Other", res)
    assert mem["summary"]["tau_ms"] == pytest.approx(10.0, rel=0.02)
    assert not mem["per_sweep_results"]["rec__b"]["accepted"]


@pytest.mark.parametrize("failure", ["flat", "nan_vm", "short_window", "negative_rm"])
def test_membrane_failure_reasons(failure):
    fs = 20000.
    sweep = rc_waveform(fs=fs)
    if failure == "flat":
        # Flat Vm -> no deflection, poor R^2
        sweep["vm_mV"][:] = -70.
    elif failure == "nan_vm":
        sweep["vm_mV"][round(0.51 * fs)] = np.nan
    elif failure == "short_window":
        sweep["injection_window_s"][1] = 0.5015  # only 1.5 ms injection
    elif failure == "negative_rm":
        # Make Vm rise on negative current -> Rm < 0
        sweep["vm_mV"][round(0.5 * fs):round(1.0 * fs)] = -50.
    rec = recording(a=sweep)
    res = analyze_resistance({"rec": rec}, "Other")
    mem = analyze_membrane({"rec": rec}, "Other", res)
    assert np.isnan(mem["summary"]["tau_ms"])
    assert mem["per_sweep_results"]["rec__a"]["exclusion_reason"]


def test_ensure_membrane_origins_and_invalidation(tmp_path, monkeypatch):
    import sippylab_analysis.infusion_membrane as mem_core
    cell = cell_data()
    res, _ = ensure_resistance(cell)
    cell["intrinsic_properties"]["resistance_analysis"] = res

    result, origin = ensure_membrane(cell, resistance=res)
    assert origin == "calculated"
    assert result["summary"]["tau_ms"] == pytest.approx(15.0, rel=0.02)
    cell["intrinsic_properties"]["membrane_analysis"] = result

    # Save to HDF5 and reload
    with h5py.File(tmp_path / "cell.h5", "w") as f:
        _write_node(f, "cell", cell)
    with h5py.File(tmp_path / "cell.h5", "r") as f:
        cell_loaded = _read_node(f["cell"])

    # Re-reading should reuse saved
    reused, origin = ensure_membrane(cell_loaded, resistance=res)
    assert origin == "saved"
    assert reused["summary"]["tau_ms"] == pytest.approx(15.0, rel=0.02)

    # Force reanalyzes
    assert ensure_membrane(cell_loaded, resistance=res, force=True)[1] == "reanalyzed"

    # Parameter change reanalyzes
    new_params = MembraneParameters(fit_max_s=0.08)
    assert ensure_membrane(cell_loaded, parameters=new_params, resistance=res)[1] == "reanalyzed"

    # Resistance parameter change reanalyzes
    new_res, _ = ensure_resistance(cell_loaded, ResistanceParameters(total_start_s=0.3), force=True)
    assert ensure_membrane(cell_loaded, resistance=new_res)[1] == "reanalyzed"

    # Trace edit reanalyzes
    cell_loaded["characterization"]["recordings"]["before"]["sweeps"]["a"]["vm_mV"][10020] -= 1.0
    new_res2, _ = ensure_resistance(cell_loaded, force=True)
    assert ensure_membrane(cell_loaded, resistance=new_res2)[1] == "reanalyzed"


def test_save_dataset_readback_and_csv_exports(acquisition, tmp_path):
    data = dataset_for(aligned_session(acquisition))
    cell = data["cells"]["4"]
    cell["metadata"]["brain_regions"] = dict(whole_cell="DMS", lfp="RSC")
    cell["characterization"]["recordings"] = {"before": recording(a=rc_waveform())}

    path = save_dataset(data, tmp_path / "output")
    folder = path.parent
    assert (folder / "intrinsic_summary.csv").exists()
    assert (folder / "membrane_recordings.csv").exists()

    # Verify intrinsic_summary.csv has membrane columns
    import csv
    with (folder / "intrinsic_summary.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        row = next(reader)
        assert "membrane_tau_ms" in row
        assert "membrane_capacitance_pF" in row
        assert float(row["membrane_tau_ms"]) == pytest.approx(15.0, rel=0.02)
        assert float(row["membrane_capacitance_pF"]) > 0

    # Verify membrane_recordings.csv
    with (folder / "membrane_recordings.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        row = next(reader)
        assert float(row["tau_ms"]) == pytest.approx(15.0, rel=0.02)
        assert float(row["capacitance_pF"]) > 0
        assert row["raw_cell_id"] == "4"


def assigned_rows(catalog):
    rows = discover_resistance_rows(catalog)
    for row in rows:
        row["period"] = "PRE" if row["recording_id"] == "before" else "POST"
        if not row["treatment"]:
            row.update(treatment="Saline", dose_mg_kg="0")
    return rows


def make_group(condition, cells, period="PRE"):
    return dict(treatment=condition, dose_mg_kg="0", region="DLS", cell_type="D2", period=period,
                units=[dict(unit=[mouse, "2026-09-14", raw], mouse_id=mouse,
                    tau_ms=tau, capacitance_pF=cm, series_MOhm=20, total_MOhm=120, membrane_MOhm=100)
                    for mouse, raw, tau, cm in cells])


def test_group_analysis_membrane_metrics_and_v14_export(tmp_path):
    data = source_data()
    cell = data["cells"]["4"]
    cell["metadata"].update(QC_decisions=dict(accepted=True), selected_current_pA=-100)
    cell["characterization"]["recordings"] = {
        "before": recording(a=rc_waveform(tau_ms=12.)),
        "after": recording(a=rc_waveform(tau_ms=18., total=150.)),
    }
    src_path = write_source(tmp_path / "source.h5", data)
    catalog = read_catalog([src_path])
    rows = assigned_rows(catalog)

    result = analyze_resistance_rows(rows)
    assert "membrane_parameters" in result
    assert len(result["records"]) == 2
    rec_before = next(r for r in result["records"] if r["metadata"]["recording_id"] == "before")
    rec_after = next(r for r in result["records"] if r["metadata"]["recording_id"] == "after")
    assert rec_before["summary"]["tau_ms"] == pytest.approx(12.0, rel=0.05)
    assert rec_after["summary"]["tau_ms"] == pytest.approx(18.0, rel=0.05)
    assert rec_before["summary"]["capacitance_pF"] > 0

    # Group metrics
    group = result["groups"][0]
    assert "tau_ms" in group["summary"]
    assert "capacitance_pF" in group["summary"]

    # Comparisons
    pre_group = make_group("Saline", [("M1", "1", 12.0, 100.0), ("M2", "1", 14.0, 110.0)], "PRE")
    post_group = make_group("Saline", [("M1", "1", 18.0, 150.0), ("M2", "1", 20.0, 160.0)], "POST")
    comp_tau = compare_resistance_groups(pre_group, post_group, "tau_ms", paired=True)
    assert comp_tau["test_status"] == "ok"
    assert comp_tau["difference_second_minus_first"] == pytest.approx(6.0, rel=0.1)

    comp_cm = compare_resistance_groups(pre_group, post_group, "capacitance_pF", paired=True)
    assert comp_cm["test_status"] == "ok"

    result["comparisons"] = [comp_tau, comp_cm]
    tables = export_resistance_tables(result)
    assert len(tables["resistance_comparisons"]) == 2
    assert "tau_ms" in tables["resistance_recordings"][0]

    # Save results
    out_folder = save_resistance_results(result, tmp_path / "out", save_figures=False)
    assert json.loads((out_folder / "complete.json").read_text())["schema"] == "infusion_group_v14"
    assert (out_folder / "membrane_parameters.json").exists()

    with h5py.File(out_folder / "group_results.h5", "r") as handle:
        saved = _read_node(handle["resistance"])
        assert "membrane_parameters" in saved
        assert len(saved["comparisons"]) == 2


def test_save_resistance_intermediates_preserves_membrane(acquisition, tmp_path):
    data = dataset_for(aligned_session(acquisition))
    cell = data["cells"]["4"]
    cell["metadata"]["brain_regions"] = dict(whole_cell="DMS", lfp="RSC")
    cell["characterization"]["recordings"] = {"before": recording(a=rc_waveform())}
    path = save_dataset(data, tmp_path / "original")
    result = analyze_resistance_rows(assigned_rows(read_catalog([path])), force=True)
    outputs = save_resistance_intermediates(result, tmp_path / "revised")
    saved = load_dataset(outputs[0])["cells"]["4"]["intrinsic_properties"]["membrane_analysis"]
    assert "parameters" in saved
    assert saved["summary"]["tau_ms"] == pytest.approx(15.0, rel=0.02)
    assert saved["summary"]["capacitance_pF"] > 0


def test_gui_passive_membrane_panel(app, tmp_path, monkeypatch):
    data = source_data()
    cell = data["cells"]["4"]
    cell["metadata"].update(QC_decisions=dict(accepted=True), selected_current_pA=-100)
    cell["characterization"]["recordings"] = {"before": recording(a=rc_waveform())}
    src_path = write_source(tmp_path / "source.h5", data)
    catalog = read_catalog([src_path])

    window = InfusionGroupWindow()
    try:
        window.catalog_ready(catalog)
        window.show_page("resistance")
        panel = window.resistance_panel
        assert window.run_button.text() == "Run passive membrane analysis"
        # Measurement combo has all 5 metrics
        assert panel.metric.count() == 5
        items = [panel.metric.itemData(i) for i in range(panel.metric.count())]
        assert "tau_ms" in items
        assert "capacitance_pF" in items

        panel.populate(assigned_rows(catalog))
        panel.run()
        wait_until(app, lambda: window.worker is None)
        assert panel.result is not None

        # Changing membrane timing invalidates results
        panel.membrane_timing["fit_delay_s"].setValue(2.0)
        assert panel.result is None
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()

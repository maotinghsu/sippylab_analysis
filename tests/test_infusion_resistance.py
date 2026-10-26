"""Protocol timing, persisted provenance, cell statistics and resistance GUI contracts."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import Qt

from sippylab_analysis.infusion_resistance import (ResistanceParameters, analyze_resistance,
    ensure_resistance, METRICS)
from sippylab_analysis.infusion_dataset import _read_node, _write_node, save_dataset, load_dataset
from sippylab_analysis.infusion_group import read_catalog
from sippylab_analysis.infusion_group_resistance import (discover_resistance_rows, analyze_resistance_rows,
    compare_resistance_groups, validate_rows, resistance_figure, sweep_figure, export_resistance_tables,
    save_resistance_intermediates, save_resistance_results)
from sippylab_analysis.infusion_group_membership import GroupExclusions
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_batch import app, wait_until
from test_infusion_workflow import acquisition, aligned_session, dataset_for
from test_infusion_saved_test_previews import source_data, write_source


def waveform(level=-100, series=20., total=120., fs=20000., onset=.5):
    times = np.arange(round(1.6*fs))/fs
    vm = np.full(len(times), -70.)
    current = np.full(len(times), 13.)
    active = (times >= onset) & (times < onset+.5)
    current[active] += level
    vm[active] += level*total/1000
    early = (times >= onset) & (times < onset+.01)
    vm[early] = -70+level*series/1000
    # Deflect an irrelevant transient to prove total does not use the full step.
    vm[(times >= onset+.05) & (times < onset+.2)] = -120
    return dict(vm_mV=vm, current_pA=current, sampling_rate_hz=fs,
                injection_window_s=np.array([onset, onset+.5]))


def recording(**sweeps):
    return dict(source=dict(path="synthetic.h5", size=123, mtime_ns=1), sweeps=sweeps,
                clock_at_run_start=np.array([2026, 9, 14, 12, 0, 0]))


def cell_data(recordings=None):
    return dict(metadata=dict(raw_cell_id="4", cell_type="D2", selected_current_pA=-200,
                brain_regions=dict(whole_cell="DMS"), QC_decisions=dict(accepted=True)),
                characterization=dict(recordings=recordings or {"before": recording(a=waveform())}),
                intrinsic_properties={})


@pytest.mark.parametrize("fs", [1000, 20000, 40000, 12500])
def test_protocol_values_and_half_open_total_window(fs):
    sweep = waveform(fs=fs)
    sweep["vm_mV"][round(fs)] = 1000.  # Injection offset is excluded.
    result = analyze_resistance({"rec": recording(a=sweep)}, "MSN")
    for key, expected in zip(METRICS, (20., 120., 100.)):
        assert result["summary"][key] == pytest.approx(expected)
    item = result["per_sweep_results"]["rec__a"]
    assert item["series_time_s"] == pytest.approx(.501)
    np.testing.assert_equal(item["total_samples"], [int(.7*fs), int(fs)])
    assert item["measured_step_pA"] == -100.


def test_series_fractional_sample_interpolation():
    sweep = waveform(fs=12500)
    sweep["vm_mV"][6262:6264] = [-71, -73]
    result = analyze_resistance({"rec": recording(a=sweep)}, "MSN")
    item = result["per_sweep_results"]["rec__a"]
    assert item["series_sample_position"] == 6262.5
    assert item["series_voltage_mV"] == -72
    assert item["series_MOhm"] == 20


def test_equal_current_level_weighting_and_rejections():
    data = recording(a=waveform(-200, 10, 100), b=waveform(-200, 30, 200), c=waveform(-25, 40, 400))
    result = analyze_resistance({"rec": data}, "D1")
    assert result["summary"]["series_MOhm"] == 30
    assert result["summary"]["total_MOhm"] == 275
    assert result["summary"]["membrane_MOhm"] == 245
    rejected = analyze_resistance({"rec": data}, "D1", {"rec__b": dict(accepted=False, reason="artifact")})
    assert rejected["summary"]["series_MOhm"] == 25
    assert rejected["per_sweep_results"]["rec__b"]["exclusion_reason"] == "artifact"
    assert rejected["summary"]["valid_level_count"] == 2


@pytest.mark.parametrize("failure", ["short", "missing_current", "nan_baseline", "nan_series", "nan_total", "zero"])
def test_unavailable_values_have_reasons(failure):
    sweep = waveform()
    if failure == "short":
        sweep["injection_window_s"][1] = .9
    elif failure == "missing_current":
        del sweep["current_pA"]
    elif failure == "zero":
        sweep["current_pA"][:] = 0
    else:
        sample = {"nan_baseline": 500, "nan_series": 10020, "nan_total": 16000}[failure]
        sweep["vm_mV"][sample] = np.nan
    result = analyze_resistance({"rec": recording(a=sweep)}, "Other")
    assert np.isnan(result["summary"]["membrane_MOhm"])
    assert result["per_sweep_results"]["rec__a"]["exclusion_reason"]


def test_non_msn_first_accepted_selected_sweep_and_fallback():
    rec = recording(a=waveform(-200, 10), b=waveform(-200, 50), c=waveform(-25, 90))
    result = analyze_resistance({"rec": rec}, "Other", selected_current_pA=-125)
    assert result["summary"]["series_MOhm"] == 10
    assert result["per_recording"]["rec"]["accepted_sweep_count"] == 1
    assert not result["per_sweep_results"]["rec__b"]["accepted"]


def test_missing_saved_reuse_reanalysis_and_qc_change(tmp_path, monkeypatch):
    import sippylab_analysis.infusion_resistance as core
    cell = cell_data()
    result, origin = ensure_resistance(cell)
    assert origin == "calculated"
    cell["intrinsic_properties"]["resistance_analysis"] = result
    with h5py.File(tmp_path/"cell.h5", "w") as f:
        _write_node(f, "cell", cell)
    with h5py.File(tmp_path/"cell.h5", "r") as f:
        cell = _read_node(f["cell"])
    original = core.analyze_resistance
    monkeypatch.setattr(core, "analyze_resistance", lambda *a, **k: pytest.fail("should reuse"))
    reused, origin = ensure_resistance(cell)
    assert origin == "saved"
    assert reused["summary"]["membrane_MOhm"] == 100
    monkeypatch.setattr(core, "analyze_resistance", original)
    assert ensure_resistance(cell, force=True)[1] == "reanalyzed"
    assert ensure_resistance(cell, ResistanceParameters(total_start_s=.3))[1] == "reanalyzed"
    cell["metadata"]["QC_decisions"]["resistance"] = {"before__a": dict(accepted=False, reason="bad")}
    rejected, origin = ensure_resistance(cell)
    assert origin == "reanalyzed"
    assert np.isnan(rejected["summary"]["series_MOhm"])


def test_cached_results_detect_changed_traces_and_partial_results():
    cell = cell_data()
    cell["intrinsic_properties"]["resistance_analysis"], _ = ensure_resistance(cell)
    saved = deepcopy(cell)
    cell["characterization"]["recordings"]["before"]["sweeps"]["a"]["vm_mV"][10020] -= 1
    result, origin = ensure_resistance(cell)
    assert origin == "reanalyzed"
    assert result["summary"]["series_MOhm"] == 30
    del saved["intrinsic_properties"]["resistance_analysis"]["per_sweep_results"]["before__a"]["series_MOhm"]
    assert ensure_resistance(saved)[1] == "reanalyzed"


def test_per_sweep_saved_qc_remains_authoritative():
    cell = cell_data()
    cell["intrinsic_properties"]["membrane_resistance"] = dict(per_sweep_results={
        "before__a": dict(accepted=False, QC_decision=dict(accepted=False, reason="manual rejection"))})
    result, _ = ensure_resistance(cell)
    assert np.isnan(result["summary"]["total_MOhm"])
    assert result["per_sweep_results"]["before__a"]["exclusion_reason"] == "manual rejection"
    cell["metadata"]["QC_decisions"]["resistance"] = {"before__a": dict(accepted=True, reason="reviewed")}
    assert ensure_resistance(cell)[0]["summary"]["total_MOhm"] == 120


def test_repeats_pool_within_cells_before_group_mean():
    from sippylab_analysis.infusion_group_resistance import build_resistance_groups
    records = []
    for mouse, raw, region, value in (("M1", "1", "DMS", 10), ("M1", "1", "DMS", 30), ("M2", "1", "DLS", 100)):
        records.append(dict(metadata=dict(mouse_id=mouse, raw_cell_id=raw, recording_date="2026-09-14",
            treatment="Saline", dose_mg_kg="0", period="PRE", cell_type="D2", vm_region=region),
            summary={m: value for m in METRICS}, group_exclusion_reason=""))
    groups = build_resistance_groups(records)
    ds = next(g for g in groups if g["region"] == "DS")
    assert ds["n"] == ds["mouse_count"] == 2
    assert ds["summary"]["series_MOhm"]["mean"] == 60
    assert ds["summary"]["series_MOhm"]["sem"] == 40
    records[0]["group_exclusion_reason"] = records[1]["group_exclusion_reason"] = "Excluded"
    assert next(g for g in build_resistance_groups(records) if g["region"] == "DS")["n"] == 1


@pytest.fixture
def source(tmp_path):
    data = source_data()
    cell = data["cells"]["4"]
    cell["metadata"].update(QC_decisions=dict(accepted=True), selected_current_pA=-100)
    cell["characterization"]["recordings"] = {
        "before": recording(a=waveform()), "after": recording(a=waveform(series=30, total=150))}
    path = write_source(tmp_path/"source.h5", data)
    return path, read_catalog([path])


def assigned(catalog):
    rows = discover_resistance_rows(catalog)
    for row in rows:
        row["period"] = "PRE" if row["recording_id"] == "before" else "POST"
        if not row["treatment"]:
            row.update(treatment="Saline", dose_mg_kg="0")
    return rows


def test_catalog_deduplication_missing_analysis_and_native_sweep(source, monkeypatch):
    path, catalog = source
    before = hashlib.sha256(path.read_bytes()).digest()
    rows = assigned(catalog + catalog)
    assert len(rows) == 2
    result = analyze_resistance_rows(rows)
    assert len(result["records"]) == 2
    assert len(result["cell_analyses"]) == 1
    assert all(g["n"] == 1 for g in result["groups"])
    assert all(r["origin"] == "calculated" for r in result["records"])
    rec = next(r for r in result["records"] if r["metadata"]["recording_id"] == "before")
    assert rec["summary"]["membrane_MOhm"] == 100
    fig = sweep_figure(rec["metadata"], "before__a", result["cell_analyses"][0]["analysis"])
    assert len(fig.axes[0].lines[0].get_xdata()) == 32000
    assert not fig.axes[0].lines[0].get_path().should_simplify
    fig.clear()
    assert hashlib.sha256(path.read_bytes()).digest() == before


def test_missing_condition_assignment_requires_choice(source):
    _, catalog = source
    original = [r for r in catalog if r["raw_cell_id"] == "4"]
    rows = discover_resistance_rows(original + [dict(original[0], treatment="different", dose_mg_kg="2")])
    assert rows[0]["treatment"] == ""
    with pytest.raises(ValueError, match="Assign treatment"):
        analyze_resistance_rows(rows)


def test_revision_conflict_lfp_only_and_exclusions(source):
    _, catalog = source
    rows = assigned(catalog)
    with pytest.raises(ValueError, match="one saved dataset revision"):
        validate_rows(rows+[dict(rows[0], path="another.h5")])
    assert discover_resistance_rows([dict(catalog[0], raw_cell_id=None)]) == []
    exclusions = GroupExclusions(excluded_mouse_ids=(rows[0]["mouse_id"],))
    result = analyze_resistance_rows(rows, group_exclusions=exclusions)
    assert len(result["records"]) == 2
    assert result["groups"] == []
    assert all(r["group_exclusion_reason"] for r in result["records"])


def group(condition, cells, period="PRE"):
    return dict(treatment=condition, dose_mg_kg="0", region="DMS", cell_type="D2", period=period,
                units=[dict(unit=[mouse, "2026-09-14", raw], mouse_id=mouse,
                    **{m: value for m in METRICS}) for mouse, raw, value in cells])


def test_selected_independent_and_paired_statistics():
    first = group("A", [("M1", "1", 100), ("M2", "1", 110)])
    second = group("B", [("M3", "1", 150), ("M4", "1", 160)])
    independent = compare_resistance_groups(first, second, "total_MOhm")
    assert independent["test_status"] == "ok"
    assert independent["difference_second_minus_first_MOhm"] == 50
    post = group("A", [("M1", "1", 120), ("M2", "1", 130), ("M9", "1", 200)], "POST")
    paired = compare_resistance_groups(first, post, "total_MOhm", paired=True)
    assert paired["n_first"] == paired["n_second"] == 2
    assert paired["difference_second_minus_first_MOhm"] == 20
    assert paired["first_mean_MOhm"] == 105
    assert paired["second_mean_MOhm"] == 125
    assert all(p["delta"] == 20 for p in paired["pairs"])
    assert "share cells" in compare_resistance_groups(first, post, "total_MOhm")["test_status"]
    same = deepcopy(first)
    same["period"] = "POST"
    assert compare_resistance_groups(first, same, "total_MOhm", paired=True)["p_value"] == 1
    same["units"] = same["units"][:1]
    assert "Insufficient" in compare_resistance_groups(first, same, "total_MOhm", paired=True)["test_status"]


def test_export_group_and_comparison_data(source, tmp_path):
    _, catalog = source
    result = analyze_resistance_rows(assigned(catalog))
    groups = [g for g in result["groups"] if g["region"] == "DLS"]
    result["comparisons"] = [compare_resistance_groups(groups[0], groups[1], "membrane_MOhm", True)]
    tables = export_resistance_tables(result)
    assert len(tables["resistance_comparisons"]) == 1
    assert len(tables["resistance_pairs"]) == 1
    folder = save_resistance_results(result, tmp_path/"out", save_figures=False)
    assert json.loads((folder/"complete.json").read_text())["schema"] == "infusion_group_v13"
    assert (folder/"resistance_sweeps.csv").exists()
    assert (folder/"resistance_selection.json").exists()
    with h5py.File(folder/"group_results.h5", "r") as handle:
        saved = _read_node(handle["resistance"])
        assert len(saved["comparisons"]) == 1
        assert saved["parameters"]["total_start_s"] == .2


def test_new_intermediate_revision_preserves_source(acquisition, tmp_path):
    data = dataset_for(aligned_session(acquisition))
    cell = data["cells"]["4"]
    cell["metadata"]["brain_regions"] = dict(whole_cell="DMS", lfp="RSC")
    cell["characterization"]["recordings"] = {"before": recording(a=waveform())}
    path = save_dataset(data, tmp_path/"original")
    before = hashlib.sha256(path.read_bytes()).digest()
    result = analyze_resistance_rows(assigned(read_catalog([path])), ResistanceParameters(total_start_s=.3), force=True)
    outputs = save_resistance_intermediates(result, tmp_path/"revised")
    saved = load_dataset(outputs[0])["cells"]["4"]["intrinsic_properties"]["resistance_analysis"]
    assert saved["parameters"]["total_start_s"] == .3
    assert saved["assignments"]["before"]["period"] == "PRE"
    assert saved["summary"]["series_MOhm"] == 20
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert str(path) != outputs[0]
    reused = analyze_resistance_rows(discover_resistance_rows(read_catalog(outputs)), ResistanceParameters(total_start_s=.3))
    assert reused["records"][0]["origin"] == "saved"


def test_resistance_figures_export_and_cancellation(source, tmp_path):
    _, catalog = source
    result = analyze_resistance_rows(assigned(catalog))
    # Save one group and one individual to exercise the shared figure saver.
    result["groups"] = result["groups"][:1]
    result["records"] = result["records"][:1]
    folder = save_resistance_results(result, tmp_path/"figures")
    assert len(list((folder/"Resistance").glob("*.png"))) == 2
    assert len(list((folder/"Resistance").glob("*.svg"))) == 2
    with pytest.raises(InterruptedError):
        save_resistance_results(result, tmp_path/"cancelled", cancel=lambda: True)
    assert not list((tmp_path/"cancelled").rglob("complete.json"))


def test_resistance_gui_runs_without_ramps_and_invalidates(app, source, monkeypatch):
    _, catalog = source
    window = InfusionGroupWindow()
    try:
        window.catalog_ready(catalog)
        window.show_page("resistance")
        panel = window.resistance_panel
        panel.populate(assigned(catalog))
        panel.run()
        wait_until(app, lambda: window.worker is None)
        assert panel.result is not None
        assert window.save_button.isEnabled()
        assert panel.record.count() == 2
        assert panel.sweep.count() == 1
        monkeypatch.setattr(panel, "display_figure", lambda fig, kind: fig.clear())
        panel.preview("individual")
        panel.preview("group")
        panel.test.setCurrentIndex(1)
        panel.compare()
        assert len(panel.result["comparisons"]) == 1
        panel.table.item(0, 5).setText("Later")
        assert panel.result is None
        assert not window.save_button.isEnabled()
        assert window.run_button.text() == "Run resistance analysis"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_non_msn_qc_keeps_recording_specific_acceptance(app):
    from sippylab_analysis.infusion_gui import IntrinsicQC
    sweeps = {"before__a": waveform(-200), "before__b": waveform(-200), "after__a": waveform(-200, series=30)}
    dialog = IntrinsicQC(sweeps, "resistance", cell_type="Other")
    try:
        result = dialog.resistance_analysis
        assert result["per_sweep_results"]["after__a"]["accepted"]
        assert not result["per_sweep_results"]["before__b"]["accepted"]
        assert result["per_recording"]["after"]["series_MOhm"] == 30
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()

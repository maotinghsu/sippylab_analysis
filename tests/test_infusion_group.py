"""Optional ramps, unit-aware group analyses, saved masks, exports and GUI."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import hashlib

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import Qt, QCoreApplication, QEvent
from PyQt5.QtWidgets import QDialog

from sippylab_analysis import infusion_gui as gui
from sippylab_analysis.infusion_dataset import (missing_ramp, session_ramp, add_session,
    save_dataset, load_dataset, summary_rows, validate_dataset)
from sippylab_analysis.infusion_group import (GroupParameters, read_catalog, discover_datasets,
    validate_selection, subthreshold_vm, window_summary, spectral_series, analyze_recording,
    analyze_datasets, build_groups, paired_statistics)
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, save_group_results
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_trimming import apply_exclusions
from sippylab_analysis.video_session import load_session
from test_infusion_workflow import acquisition, aligned_session, dataset_for, ramp
from test_infusion_batch import app, window, accepted_cells, files, wait_until


def metadata(mouse="M1", cell="1", source="recording", **updates):
    return dict(path="synthetic.h5", mouse_id=mouse, raw_cell_id=cell, session_id=source,
        source_recording_id=source, recording_date="2026-09-14", recording_mode="vm_lfp",
        treatment="Cocaine", dose_mg_kg="10", cell_type="D1", vm_region="DLS", lfp_region="RSC",
        include_vm=True, include_lfp=True, **updates)


def numerical_session(fs=1000., delta=5.):
    time = np.arange(round(150*fs))/fs
    vm = -70 + .2*np.sin(2*np.pi*2*time) + delta*(time >= 80)
    lfp = 3*np.sin(2*np.pi*2*time) + 2*np.sin(2*np.pi*8*time)
    ws = dict(vm_mV=vm, lfp_uV=lfp, sampling_rate_hz=fs)
    return dict(wavesurfer=ws, analysis_data=dict(wavesurfer=ws), qc_exclusions=dict(intervals=[]),
                infusions=dict(measured_WS=dict(onset_s=np.array([70.]), offset_s=np.array([80.]))))


@pytest.mark.parametrize("pre,post", [(False, False), (True, False), (False, True), (True, True)])
def test_optional_ramps_save_reopen_and_summaries(acquisition, tmp_path, pre, post):
    dataset = dataset_for(aligned_session(acquisition))
    cell = dataset["cells"]["4"]
    session = cell["sessions"].pop("2026-09-14T15-03-20")
    old = session["ramps"]
    add_session(dataset, "4", "2026-09-14T15-03-20", session, old["pre"] if pre else None, old["post"] if post else None)
    path = save_dataset(dataset, tmp_path)
    reopened = load_dataset(path)
    summary = summary_rows(reopened)[0]
    for period, recorded in (("pre", pre), ("post", post)):
        assert summary[f"ramp_{period}_status"] == ("recorded" if recorded else "not_recorded")
        if not recorded:
            assert np.isnan(summary[f"ramp_{period}_rheobase_pA"])
            assert summary[f"ramp_{period}_expected_count"] == 0
    assert "ramp_pre_status" in (path.parent / "intrinsic_summary.csv").read_text()


def test_legacy_ramps_and_invalid_missing_measurement(acquisition):
    dataset = dataset_for(aligned_session(acquisition))
    session = next(iter(dataset["cells"]["4"]["sessions"].values()))
    session["ramps"]["pre"].pop("status")
    assert session_ramp(session, "pre")["status"] == "recorded"
    session["ramps"]["pre"] = dict(missing_ramp(), mean_pA=0.)
    with pytest.raises(ValueError, match="Unrecorded ramps"):
        validate_dataset(dataset)


def test_pairing_requires_explicit_not_recorded(app, acquisition, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, message: messages.append(message))
    ws = files(tmp_path, "MTH146_4_0042.h5")[0]
    dialog = gui.PairingDialog(["4"], "MTH146")
    dialog.ws.setText(ws)
    dialog.video.setText(str(acquisition["video"].parent))
    dialog.infer_info()
    dialog.lfp.setText("DLS")
    dialog.confirmed.setChecked(True)
    dialog.confirm()
    assert "explicitly choose Not recorded" in messages[-1]
    for choice in dialog.ramp_choices.values():
        choice.setCurrentIndex(1)
    dialog.window.setText("unused when no ramps were recorded")
    dialog.confirm()
    assert dialog.result() == QDialog.Accepted
    assert dialog.pair["ramp_status"] == dict(pre="not_recorded", post="not_recorded")
    assert dialog.pair["ramp_window_s"] is None
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_no_ramps_can_enter_alignment_queue(window, app, tmp_path, monkeypatch):
    accepted_cells(window)
    window.output.setText(str(tmp_path))
    window.pairs = [dict(raw_cell_id="3", session_id="session", lfp_region="DLS", explicitly_confirmed=True,
        wavesurfer="MTH146_3_0040.h5", pre=[], post=[], ramp_status=dict(pre="not_recorded", post="not_recorded"))]
    window.start_ramps()
    assert window.tabs.currentIndex() == 5 and not window.test_errors
    calls = []
    monkeypatch.setattr(window, "run_alignment", lambda row: calls.append(row))
    window.start_alignment()
    assert calls == [0] and not window.test_errors


def test_no_ramps_alignment_acceptance_and_reopen(window, app, acquisition, tmp_path, monkeypatch):
    accepted_cells(window)
    window.output.setText(str(tmp_path))
    window.pairs = [dict(raw_cell_id="3", session_id="2026-09-14T15-03-20", lfp_region="DLS", explicitly_confirmed=True,
        video=str(acquisition["video"]), wavesurfer="MTH146_3_0040.h5", pre=[], post=[], ramp_window_s=None,
        ramp_status=dict(pre="not_recorded", post="not_recorded"),
        recording_info=dict(mouse_id="MTH146", treatment="Cocaine", dose_mg_kg="10", recording_date="2026-09-14"))]
    monkeypatch.setattr(gui, "read_recording", lambda *args: dict(sweeps={"only": deepcopy(acquisition["ws"])}, clock_at_run_start=np.array([])))
    monkeypatch.setattr(window.bridge, "start", lambda: window.bridge.tracking_ready.emit(
        (load_session(acquisition["video"]), acquisition["tracking"], dict(test_stub=True))))
    window.start_alignment()
    wait_until(app, lambda: bool(window.bridge.qc_windows) or bool(window.test_errors))
    assert not window.test_errors
    assert window.pending["ramps"]["pre"]["status"] == "not_recorded"
    window.bridge.qc_windows[-1].accept_qc()
    wait_until(app, lambda: window.queue.complete)
    reopened = load_dataset(save_dataset(window.dataset, tmp_path))
    session = reopened["cells"]["3"]["sessions"]["2026-09-14T15-03-20"]
    assert session["ramps"]["post"]["status"] == "not_recorded"


@pytest.mark.parametrize("absent", ["pre", "post"])
def test_only_recorded_ramps_are_queued(window, app, monkeypatch, absent):
    accepted_cells(window)
    recorded = "post" if absent == "pre" else "pre"
    window.pairs = [dict(raw_cell_id="3", session_id="test", lfp_region="DLS", explicitly_confirmed=True,
        wavesurfer="MTH146_3_0040.h5", **{absent: [], recorded: ["MTH146_3_0037.h5"]},
        ramp_status={absent: "not_recorded", recorded: "pending"})]
    calls = []
    monkeypatch.setattr(window, "run_ramp", lambda item: calls.append(item))
    window.start_ramps()
    assert calls == [(0, recorded)] and not window.test_errors


@pytest.mark.parametrize("change", [dict(pre_start_s=0), dict(pre_end_s=1), dict(post_start_s=-1),
                                     dict(min_coverage=0), dict(post_end_s=np.nan)])
def test_parameters_reject_invalid_windows(change):
    with pytest.raises(ValueError):
        GroupParameters(**change).validate()


def test_known_vm_shift_and_absolute_power():
    result = analyze_recording(numerical_session(), metadata(), GroupParameters(lfp_filter_enabled=False))
    vm, lfp = result["signals"]["vm"], result["signals"]["lfp"]
    assert vm["windows"]["pre"]["mean"] == pytest.approx(-70, abs=.01)
    assert vm["windows"]["post"]["mean"] == pytest.approx(-65, abs=.01)
    assert lfp["spectrum"]["pre_power"] == pytest.approx((3**2+2**2)/2, rel=.001)
    assert vm["spectrum"]["pre_power"] == pytest.approx(.2**2/2, rel=.001)
    f = lfp["spectrum"]["frequency_hz"]
    power = lfp["spectrum"]["pre_psd"]
    assert f[np.argmax(power)] == pytest.approx(2.)
    assert power[np.argmin(abs(f-8))] > power[np.argmin(abs(f-6))]*100
    assert lfp["spectrum"]["infusion_fraction"].sum() == 20


@pytest.mark.parametrize("fs", [500., 1000., 2000.])
def test_psd_native_sampling_rate_and_missing_windows(fs):
    session = numerical_session(fs)
    values = session["wavesurfer"]["lfp_uV"].copy()
    values[round(25*fs):round(26*fs)] = np.nan
    parameters = GroupParameters()
    result = spectral_series(values, fs, 70, [(70, 80)], dict(pre=(10, 70), post=(80, 140)), parameters)
    centers = result["time_s"]+70
    crosses = (centers+1 > 25) & (centers-1 < 26)
    assert np.isnan(result["psd"][:, crosses]).all()
    assert result["post_power"] == pytest.approx(6.5, rel=.001)
    assert np.diff(result["time_s"]).min() == .5


def test_ap_cleaning_does_not_bridge_invalid_segments():
    values = np.r_[np.ones(100), np.full(20, np.nan), np.ones(80)*3]
    result = subthreshold_vm(values, 1000, "D1")
    np.testing.assert_equal(result, values)


def test_real_ap_removal_preserves_gap_and_raw_input():
    fs = 20000
    time = np.arange(2*fs)/fs
    values = -70 + 100*np.exp(-((time-.5)/.0008)**2)
    values[fs:fs+1000] = np.nan
    before = values.copy()
    result = subthreshold_vm(values, fs, "D1")
    assert np.nanmax(result) < -69
    assert np.isnan(result[fs:fs+1000]).all()
    np.testing.assert_equal(values, before)


def test_window_coverage_uses_requested_duration_not_clipped_duration():
    result = window_summary(np.ones(1000), 1000, (-1, 1), .8)
    assert result["coverage"] == .5 and np.isnan(result["mean"])


def test_missing_pulses_skip_and_lfp_only_has_no_vm():
    session = numerical_session()
    row = metadata()
    row.update(raw_cell_id=None, recording_mode="lfp_only", include_vm=False)
    session["wavesurfer"].pop("vm_mV")
    assert set(analyze_recording(session, row, GroupParameters())["signals"]) == {"lfp"}
    session["infusions"]["measured_WS"] = dict(onset_s=[], offset_s=[])
    with pytest.raises(ValueError, match="complete measured"):
        analyze_recording(session, row, GroupParameters())


def test_multi_pulse_post_window_uses_final_offset_and_shading():
    session = numerical_session()
    session["infusions"]["measured_WS"] = dict(onset_s=[60., 75.], offset_s=[65., 80.])
    result = analyze_recording(session, metadata(), GroupParameters())
    assert result["signals"]["vm"]["windows"]["pre"]["start_s"] == 0
    assert result["signals"]["vm"]["windows"]["post"]["start_s"] == 80
    np.testing.assert_array_equal(result["infusion_intervals_s"], [[0, 5], [15, 20]])


def test_group_weights_are_cells_for_vm_and_first_trials_for_lfp():
    records = []
    for i, (mouse, cell, delta) in enumerate([("A", "1", 2), ("A", "1", 4), ("A", "2", 10), ("B", "1", 20)]):
        records.append(analyze_recording(numerical_session(delta=delta), metadata(mouse, cell, source=f"{mouse}_{cell}_infusion_{i}"), GroupParameters()))
    groups = build_groups(records)
    vm = next(g for g in groups if g["signal"] == "vm")
    lfp = next(g for g in groups if g["signal"] == "lfp")
    assert len(vm["units"]) == 3 and vm["mean_statistics"]["delta_mean"] == pytest.approx(11, abs=.01)
    assert len(lfp["units"]) == 2 and lfp["unit_type"] == "trial"
    assert lfp["mouse_count"] == 2
    assert all(u["recordings"] == 1 for u in lfp["units"])
    assert lfp["power_statistics"]["test"] == "descriptive"
    assert np.isnan(lfp["power_statistics"]["p_value"])
    assert max(lfp["contributing_units"]) == 2
    assert max(lfp["contributing_mice"]) == 2
    # Different dates are different patched cells even when raw numbers repeat.
    records[1]["metadata"]["recording_date"] = "2026-09-15"
    assert len(next(g for g in build_groups(records) if g["signal"] == "vm")["units"]) == 4


def test_group_psd_linear_average_and_variable_infusion_shading():
    first = analyze_recording(numerical_session(), metadata("A"), GroupParameters())
    second = deepcopy(first)
    second["metadata"]["mouse_id"] = "B"
    for signal in second["signals"].values():
        signal["spectrum"]["psd"] *= 9
        signal["spectrum"]["infusion_fraction"][:] = 0
    lfp = next(g for g in build_groups([first, second]) if g["signal"] == "lfp")
    source = first["signals"]["lfp"]["spectrum"]
    np.testing.assert_allclose(lfp["psd"], source["psd"]*5)
    expected = np.where(np.isfinite(source["psd"]).all(axis=0), source["infusion_fraction"]*.5, np.nan)
    np.testing.assert_allclose(lfp["infusion_fraction"], expected)


def test_condition_and_cell_type_separation_does_not_restrict_lfp():
    one = analyze_recording(numerical_session(), metadata(), GroupParameters())
    two = deepcopy(one)
    one["metadata"]["acquisition_start"] = "2026-09-14T10:00:00"
    two["metadata"]["acquisition_start"] = "2026-09-14T11:00:00"
    two["metadata"].update(cell_type="D2", raw_cell_id="2", session_id="recording2", source_recording_id="recording2")
    groups = build_groups([one, two])
    assert {(g["region"], g["cell_type"]) for g in groups if g["signal"] == "vm"} == {
        ("DLS", "D1"), ("DLS", "D2"), ("DS", "D1"), ("DS", "D2")}
    assert len([g for g in groups if g["signal"] == "lfp"]) == 1
    two["metadata"]["dose_mg_kg"] = "15"
    assert len(build_groups([one, two])) == 6


def test_paired_statistics_and_incomplete_pairs():
    assert paired_statistics([[1, 1], [2, 2]])["p_value"] == 1
    assert np.isnan(paired_statistics([[1, 2]])["p_value"])
    assert paired_statistics([[1, 2], [2, np.nan]])["n"] == 1
    assert paired_statistics([[1, 2], [2, 3], [3, 4]])["delta_mean"] == 1


@pytest.fixture
def saved_dataset(acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    dataset["cells"]["4"]["metadata"]["brain_regions"] = dict(whole_cell="DLS", lfp="RSC")
    path = save_dataset(dataset, tmp_path / "inputs")
    return dataset, path


def test_catalog_conflict_selection_and_no_mutation(saved_dataset, tmp_path):
    dataset, path = saved_dataset
    second = save_dataset(dataset, tmp_path / "inputs")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = read_catalog([path, path, second])
    assert len(rows) == 2 and all(r["version_conflict"] for r in rows)
    assert not any(r["include_vm"] for r in rows)
    rows[0].update(include_vm=True, include_lfp=True)
    assert len(validate_selection(rows)) == 1
    rows[1]["include_lfp"] = True
    with pytest.raises(ValueError, match="only one saved version"):
        validate_selection(rows)
    assert len(discover_datasets(path.parent.parent)) == 2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_saved_masks_and_independent_signal_exclusions(saved_dataset, tmp_path):
    dataset, path = saved_dataset
    session = next(iter(dataset["cells"]["4"]["sessions"].values()))
    apply_exclusions(session, [dict(start_s=3., end_s=10., scope="vm", reason="Vm lost")], reviewed=True)
    path = save_dataset(dataset, tmp_path / "masked")
    rows = read_catalog([path])
    result = analyze_datasets(rows, GroupParameters(pre_start_s=-10, post_end_s=12))
    data = result["records"][0]["signals"]
    assert data["vm"]["windows"]["pre"]["reason"]
    assert not data["lfp"]["windows"]["pre"]["reason"]
    assert not result["skipped"]


def test_dataset_changed_since_selection_blocks_analysis(saved_dataset):
    _, path = saved_dataset
    rows = read_catalog([path])
    rows[0]["file_size"] += 1
    with pytest.raises(ValueError, match="changed since selection"):
        analyze_datasets(rows)


def synthetic_result():
    record = analyze_recording(numerical_session(), metadata(), GroupParameters())
    return dict(parameters=asdict(GroupParameters()), selection=[record["metadata"]],
                records=[record], skipped=[], groups=build_groups([record]))


def test_figures_and_versioned_export(tmp_path):
    result = synthetic_result()
    choices = figure_choices(result)
    assert len(choices) == 43
    assert sum(c["kind"] == "moving" for c in choices) == 3
    assert sum(c["kind"] == "individual_moving" for c in choices) == 2
    assert sum(c["kind"] == "recording_intervals" for c in choices) == 3
    assert sum(c["kind"] == "power_series" for c in choices) == 3
    assert sum(c["kind"] == "individual_power_series" for c in choices) == 2
    for choice in choices:
        fig = make_figure(result, choice)
        assert fig.axes
        fig.clear()
    first = save_group_results(result, tmp_path, save_figures=False)
    second = save_group_results(result, tmp_path, save_figures=False)
    assert first.name == "run_001" and second.name == "run_002"
    assert (first / "complete.json").is_file()
    assert len(pd.read_csv(first / "recordings.csv")) == 2
    with h5py.File(first / "group_results.h5", "r") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v14"
    with pytest.raises(InterruptedError):
        save_group_results(result, tmp_path, cancel=lambda: True)
    assert not (first.parent / "run_003" / "complete.json").exists()


def test_group_gui_select_preview_and_invalidate(app, saved_dataset):
    _, path = saved_dataset
    window = InfusionGroupWindow()
    try:
        window.show()
        window.catalog_ready(read_catalog([path]))
        assert window.tabs.count() == 5 and window.table.rowCount() == 1
        window.analysis_ready(synthetic_result())
        app.processEvents()
        assert window.selectors["vm"].count() == 5
        assert window.individual_selectors["vm"].count() == 2
        assert window.selectors["power"].count() == 12
        assert window.individual_selectors["power"].count() == 8
        assert set(window.figures) == {"vm", "vm_individual", "vm_compare", "power", "power_individual",
                                       "variability", "intervals", "intervals_individual",
                                       "intervals_compare", "recording_intervals"}
        window.table.item(0, 0).setCheckState(Qt.Unchecked)
        assert window.result is None and not window.save_button.isEnabled()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_group_gui_background_load_analyze_and_save(app, saved_dataset, tmp_path, monkeypatch):
    _, path = saved_dataset
    window = InfusionGroupWindow()
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        window.load_paths([str(path)])
        wait_until(app, lambda: window.worker is None)
        assert window.table.rowCount() == 1 and not errors
        window.spins["pre_start_s"].setValue(-10)
        window.spins["post_end_s"].setValue(12)
        window.analyze(category="infusion")
        wait_until(app, lambda: window.worker is None)
        assert window.result is not None and not errors
        monkeypatch.setattr("sippylab_analysis.infusion_group_gui.QFileDialog.getExistingDirectory", lambda *args: str(tmp_path / "out"))
        window.save_figures.setChecked(False)
        window.save()
        wait_until(app, lambda: window.worker is None)
        assert (tmp_path / "out/Infusion_Group/Infusion/run_001/complete.json").is_file()
        assert not errors
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

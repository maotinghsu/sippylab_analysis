"""Independent categories, fixed intervals, saved ramp sources and native previews."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import h5py
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from PyQt5.QtCore import QSettings, QCoreApplication, QEvent, Qt

from sippylab_analysis import infusion_group as analysis
from sippylab_analysis import infusion_group_pupil as pupil
from sippylab_analysis.infusion_dataset import _read_node, _write_node
from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, analyze_followup, build_groups
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_ramps import build_ramp_groups, row_identity
from sippylab_analysis.infusion_group_movement import (MOVEMENT_TYPES, MovementParameters,
    analyze_movement, build_movement_bin_groups, review_signature)
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, export_tables, save_group_results
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_traces import lfp_preview
from sippylab_analysis.infusion_group_intrinsic import load_saved_cell_test, saved_test_figure
from sippylab_analysis.infusion_figure_gui import FigurePopup
from test_infusion_batch import app, wait_until
from test_infusion_workflow import acquisition
from test_infusion_group import metadata, numerical_session, synthetic_result, saved_dataset
from test_infusion_group_movement import synthetic_session, source_row
from test_infusion_saved_test_previews import source_data, write_source


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def movement(session=None, row=None, interval=5):
    session, row = session or synthetic_session(), row or source_row()
    criteria = MovementParameters()
    approvals = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
    return dict(metadata=row, movement=analyze_movement(session, row, criteria,
        GroupParameters(movement_interval_s=interval, lfp_filter_enabled=False), {}, approvals))


def test_movement_intervals_half_open_zero_and_missing_coverage():
    session = synthetic_session()
    session["analysis_data"]["video_metrics"].loc[450:599, "whisker_z"] = np.nan
    bins = movement(session)["movement"]["types"]["whisker"]["bins"]
    at = lambda start: list(bins["start_s"]).index(start)
    assert bins["count"][at(-35)] == 0  # event at 30 s belongs to [-30, -25)
    assert bins["count"][at(-30)] == 1
    assert bins["rate_hz"][at(-30)] == pytest.approx(.2)
    assert bins["rate_hz"][at(-35)] == 0
    assert np.isnan(bins["rate_hz"][at(-45)]) and bins["reason"][at(-45)]
    assert 0 in bins["start_s"] and 5 in bins["start_s"]
    assert set(movement()["movement"]["types"]) == {"whisker", "face"}
    changed = movement(interval=2.5)["movement"]["types"]["whisker"]["bins"]
    np.testing.assert_allclose(np.diff(changed["start_s"]), 2.5)


def test_movement_bins_pool_exposure_then_weight_mice_and_deduplicate_sources():
    first = movement()
    second, third, duplicate = deepcopy(first), deepcopy(first), deepcopy(first)
    second["metadata"].update(session_id="R2", source_recording_id="R2", acquisition_start="2026-09-24T11:00:00")
    third["metadata"]["mouse_id"] = "M2"
    duplicate["metadata"]["raw_cell_id"] = "5"
    for record, count, seconds in ((first, 1, 5), (second, 3, 4), (third, 0, 5)):
        bins = record["movement"]["types"]["whisker"]["bins"]
        bins["count"][0], bins["valid_duration_s"][0], bins["rate_hz"][0] = count, seconds, count/seconds
    groups = build_movement_bin_groups([first, second, third, duplicate])
    group = next(g for g in groups if g["movement_type"] == "whisker")
    # First infusion only per mouse/treatment: M1 uses `first` (1/5=0.2), NOT `second` (later Cocaine) or `duplicate`
    assert len(group["units"]) == 2
    assert group["units"][0]["rate_hz"][0] == pytest.approx(0.2)
    assert group["mean"][0] == pytest.approx(0.1)
    assert group["contributing_mice"][0] == 2

    # Switching treatment in the same animal (Saline -> Cocaine -> Cocaine) allows the first Saline and first Cocaine
    sal = movement()
    sal["metadata"].update(session_id="R1", source_recording_id="R1", raw_cell_id="1",
                           treatment="Saline", dose_mg_kg="0", acquisition_start="2026-09-24T09:00:00")
    sal["movement"]["types"]["whisker"]["bins"]["count"][0] = 2
    sal["movement"]["types"]["whisker"]["bins"]["valid_duration_s"][0] = 5.0
    sal["movement"]["types"]["whisker"]["bins"]["rate_hz"][0] = 0.4

    coc1 = deepcopy(first)
    coc1["metadata"].update(session_id="R2", source_recording_id="R2", raw_cell_id="2",
                            treatment="Cocaine", dose_mg_kg="10", acquisition_start="2026-09-24T10:00:00")
    coc1["movement"]["types"]["whisker"]["bins"]["count"][0] = 4
    coc1["movement"]["types"]["whisker"]["bins"]["valid_duration_s"][0] = 5.0
    coc1["movement"]["types"]["whisker"]["bins"]["rate_hz"][0] = 0.8

    coc2 = deepcopy(first)
    coc2["metadata"].update(session_id="R3", source_recording_id="R3", raw_cell_id="3",
                            treatment="Cocaine", dose_mg_kg="10", acquisition_start="2026-09-24T11:00:00")
    coc2["movement"]["types"]["whisker"]["bins"]["count"][0] = 1
    coc2["movement"]["types"]["whisker"]["bins"]["valid_duration_s"][0] = 5.0
    coc2["movement"]["types"]["whisker"]["bins"]["rate_hz"][0] = 0.2

    switched_groups = build_movement_bin_groups([coc2, sal, coc1])
    sal_grp = next(g for g in switched_groups if g["movement_type"] == "whisker" and g["treatment"] == "Saline")
    coc_grp = next(g for g in switched_groups if g["movement_type"] == "whisker" and g["treatment"] == "Cocaine")
    assert len(sal_grp["units"]) == 1 and sal_grp["units"][0]["rate_hz"][0] == pytest.approx(0.4)
    assert len(coc_grp["units"]) == 1 and coc_grp["units"][0]["rate_hz"][0] == pytest.approx(0.8)


def ramp_record(session_id, pre, post, following=None, reject=()):
    row = metadata(source=session_id, include_ramp=True)
    row.update(include_vm=False, include_lfp=False)
    if following:
        row["ramp_reference"] = list(row_identity(following["metadata"]))
    periods = {}
    for period, values in (("pre", pre), ("post", post)):
        sweeps = {f"s{i}": dict(accepted=i not in reject, rheobase_pA=value,
            provenance=dict(source=dict(path=f"{session_id}_{period}.h5"), sweep_id=f"s{i}"))
            for i, value in enumerate(values)}
        periods[period] = dict(status="recorded", sweeps=sweeps, mean_pA=-999, valid_count=0, expected_count=3)
    return analyze_recording(dict(ramps=periods), row, GroupParameters())


def test_ramp_averages_all_qualified_sweeps_and_deduplicates_provenance():
    first = ramp_record("first", [10, 20, 30, 40, 999, np.nan], [20, 30, 40, 50, 999, np.nan], reject=(4,))
    assert first["ramp"]["periods"]["pre"]["valid_count"] == 4
    assert first["ramp"]["periods"]["pre"]["expected_count"] == 6
    np.testing.assert_equal(first["ramp"]["pair"], [25, 35])
    duplicate = deepcopy(first)
    duplicate["metadata"]["session_id"] = "same saved ramps reused"
    group = build_ramp_groups([first, duplicate])[0]
    assert group["units"][0]["accepted_counts"] == [4, 4]
    np.testing.assert_equal(group["units"][0]["rheobase_pair"], [25, 35])
    small = ramp_record("small", [1, 2], [2, 3])
    assert np.isnan(small["ramp"]["pair"]).all()
    assert "at least 3" in small["ramp"]["reason"]


def test_following_ramps_ignore_own_pre_and_keep_timepoints_separate():
    original = ramp_record("original", [10]*4, [20]*4)
    first = ramp_record("later1", [], [30]*4, original)
    second = ramp_record("later2", [999]*4, [40]*4, original)
    groups = build_ramp_groups([original, first, second])
    assert {(g["region"], g["period_labels"][1]) for g in groups} == {
        (region, label) for region in ("DLS", "DS") for label in ("POST", "Following 1", "Following 2")}
    by_label = {g["period_labels"][1]: g for g in groups}
    for label, value in (("POST", 20), ("Following 1", 30), ("Following 2", 40)):
        np.testing.assert_equal(by_label[label]["units"][0]["rheobase_pair"], [10, value])
    assert first["ramp"]["ignored_pre"] and not first["ramp"]["reason"]
    np.testing.assert_equal(first["ramp"]["pair"], [10, 30])
    result = dict(records=[original, first, second], groups=groups, parameters=asdict(GroupParameters()), skipped=[])
    tables = export_tables(result)
    assert "pre_mean_pA" not in tables["ramps"][1]
    assert tables["ramps"][1]["following_mean_pA"] == 30
    assert any("following_mean" in row for row in tables["statistics"])
    assert first["metadata"].get("baseline_reference") == {}  # no continuous-clock changes


@pytest.mark.parametrize("numeric_sweep_ids", [False, True])
def test_ramp_provenance_survives_hdf5_roundtrip(tmp_path, numeric_sweep_ids):
    stamp = 1_791_312_345_678_901_234  # Nanoseconds must retain integer precision.
    session = dict(ramps={period: dict(status="recorded", sweeps={
        f"s{i}": dict(accepted=True, rheobase_pA=value,
            provenance=dict(source=dict(path=f"{period}.h5", size=123456, mtime_ns=stamp),
                            sweep_id=i if numeric_sweep_ids else f"s{i}"))
        for i, value in enumerate(values)})
        for period, values in (("pre", [10, 20, 30, 40]), ("post", [20, 30, 40, 50]))})
    row = metadata(include_ramp=True)
    row.update(include_vm=False, include_lfp=False)
    original = analyze_recording(session, row, GroupParameters())
    with h5py.File(tmp_path/"saved_ramps.h5", "w") as handle:
        _write_node(handle, "session", session)
    with h5py.File(tmp_path/"saved_ramps.h5", "r") as handle:
        saved = _read_node(handle["session"])
    assert isinstance(saved["ramps"]["pre"]["sweeps"]["s0"]["provenance"]["source"]["mtime_ns"], np.integer)
    # Aliases must count once, including when dictionary keys have been renamed.
    saved["ramps"]["pre"]["sweeps"]["alias"] = deepcopy(saved["ramps"]["pre"]["sweeps"]["s0"])
    reopened = analyze_recording(saved, dict(row, session_id="reopened"), GroupParameters())
    for period in ("pre", "post"):
        assert reopened["ramp"]["periods"][period]["sweep_values"] == original["ramp"]["periods"][period]["sweep_values"]
    unit = build_ramp_groups([original, reopened])[0]["units"][0]
    assert unit["accepted_counts"] == [4, 4]
    np.testing.assert_equal(unit["rheobase_pair"], [25, 35])
    # A distinct source revision one nanosecond later must remain a distinct sweep.
    alias = saved["ramps"]["pre"]["sweeps"]["alias"]
    alias["provenance"]["source"]["mtime_ns"] = np.int64(stamp + 1)
    alias["rheobase_pA"] = 100.
    revised = analyze_recording(saved, row, GroupParameters())
    assert revised["ramp"]["periods"]["pre"]["valid_count"] == 5
    np.testing.assert_equal(revised["ramp"]["pair"], [40, 35])
    alias["provenance"]["source"]["mtime_ns"] = np.int64(stamp)
    with pytest.raises(ValueError, match="Conflicting saved measurements"):
        analyze_recording(saved, row, GroupParameters())


def test_saved_following_link_and_invalid_override():
    original = ramp_record("original", [10]*3, [20]*3)
    later = ramp_record("later", [900]*3, [30]*3)
    later["metadata"]["baseline_reference"] = dict(role="followup", session_id="original", elapsed_from_infusion_s=200)
    assert len(build_ramp_groups([original, later])) == 4
    bad = deepcopy(later)
    bad["metadata"]["mouse_id"] = "different"
    with pytest.raises(ValueError, match="same mouse"):
        build_ramp_groups([original, bad])


def test_categories_only_calculate_their_own_results(monkeypatch):
    session = synthetic_session()
    session["metadata"] = {}
    session["ramps"] = dict(pre=dict(status="recorded", mean_pA=10, valid_count=4, expected_count=4),
                            post=dict(status="recorded", mean_pA=20, valid_count=4, expected_count=4))
    row = dict(source_row(), source_recording_id="R1", include_vm=True, include_lfp=True, include_ramp=True, include_movement=True)
    monkeypatch.setattr(analysis, "check_source", lambda row: None)
    monkeypatch.setattr(analysis, "load_dataset", lambda path: session)
    monkeypatch.setattr(analysis, "get_session", lambda dataset, cell, name: dataset)
    invalid_elsewhere = GroupParameters(pre_start_s=1, pre_end_s=0, spectral_step_s=100)
    intrinsic = analysis.analyze_datasets([row], invalid_elsewhere, analysis_category="intrinsic")
    assert {g["signal"] for g in intrinsic["groups"]} == {"ramp"}
    assert {g["region"] for g in intrinsic["groups"]} == {"DLS", "DS"}
    infusion = analysis.analyze_datasets([row], GroupParameters(lfp_filter_enabled=False), analysis_category="infusion")
    assert {g["signal"] for g in infusion["groups"]} == {"vm", "lfp"}
    assert all("ramp" not in r and "movement" not in r for r in infusion["records"])
    assert infusion["records"][0]["signals"]["vm"]["bins"]["interval_s"] == 5
    with pytest.raises(ValueError, match="QC pending"):
        analysis.analyze_datasets([row], analysis_category="movement")
    criteria = MovementParameters()
    row["movement_reviews"] = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
    moved = analysis.analyze_datasets([row], GroupParameters(spectral_step_s=99, lfp_filter_enabled=False), analysis_category="movement")
    assert not moved["groups"] and not moved["records"][0]["signals"]
    assert moved["movement_bin_groups"] and moved["movement_groups"]


def test_followup_vm_bins_keep_source_baseline_and_one_cell():
    session = numerical_session()
    session["metadata"] = {}
    p = GroupParameters(lfp_filter_enabled=False)
    original = analyze_recording(session, metadata(), p)
    later = deepcopy(session)
    later["metadata"] = dict(baseline_reference=dict(role="followup", session_id="recording", elapsed_from_infusion_s=300.))
    later["infusions"]["measured_WS"] = dict(onset_s=[], offset_s=[])
    record = analyze_followup(later, metadata(source="later"), p, original, session)
    bins = record["signals"]["vm"]["bins"]
    assert bins["start_s"][0] == 300
    assert bins["baseline_mean"] == original["signals"]["vm"]["bins"]["baseline_mean"]
    group = next(g for g in build_groups([original, record]) if g["signal"] == "vm")
    assert len(group["bins"]["units"]) == 1 and 300 in group["bins"]["start_s"]
    gap = np.flatnonzero(group["bins"]["start_s"] == 200)[0]
    assert np.isnan(group["bins"]["metrics"]["mean"]["mean"][gap])
    assert bins["baseline_coverage"] == original["signals"]["vm"]["bins"]["baseline_coverage"]
    assert bins["baseline_reference_session_id"] == "recording"


def test_pupil_dynamic_masks_gaps_and_needs_no_video_or_qc(monkeypatch):
    session, row = synthetic_session(), source_row()
    metrics = session["analysis_data"]["video_metrics"]
    metrics["pupil_z"] = (metrics["pupil_px"]-10)/2
    monkeypatch.setattr(pupil, "check_source", lambda row: None)
    monkeypatch.setattr(pupil, "load_dataset", lambda path: session)
    monkeypatch.setattr(pupil, "get_session", lambda dataset, cell, name: dataset)
    data = pupil.load_pupil_dynamics(row)
    assert np.isnan(data["pupil_px"][1500]) and np.isnan(data["pupil_z"][1500])
    for normalized, label in ((False, "pixels"), (True, "z-score")):
        fig = pupil.pupil_figure(data, normalized)
        assert label in fig.axes[0].get_ylabel()
        assert len(fig.axes[0].lines) == 2  # camera gap breaks the line
        assert len(fig.axes[0].patches) == 1
        fig.clear()


def test_native_preview_without_ttl_has_recording_clock():
    session = numerical_session()
    session["infusions"]["measured_WS"] = dict(onset_s=[], offset_s=[])
    data = lfp_preview(session, metadata(), GroupParameters(lfp_filter_enabled=False))
    assert data["signals"]["vm"]["line"]["time_s"][0] == 0
    assert "recording start" in data["time_label"]


def test_intrinsic_overlay_keeps_every_sweep_and_native_time(tmp_path):
    dataset = source_data()
    recordings = dataset["cells"]["4"]["characterization"]["recordings"]
    recordings["second"] = deepcopy(recordings["steps"])
    recordings["second"]["sweeps"]["sweep_0001"]["sampling_rate_hz"] = 1000.
    path = write_source(tmp_path/"saved.h5", dataset)
    row = next(r for r in analysis.read_catalog([path]) if r["raw_cell_id"] == "4")
    before = path.read_bytes()
    data = load_saved_cell_test(row, "intrinsic")
    figure = saved_test_figure(data, view="overlay")
    assert len(figure.axes) == 2
    assert len(figure.axes[0].lines) == len(figure.axes[1].lines) == 4
    first = next(line for line in figure.axes[0].lines if line.get_label().startswith("steps / sweep_0001"))
    third = next(line for line in figure.axes[0].lines if line.get_label().startswith("second / sweep_0001"))
    assert first.get_linestyle() == "--" and "rejected" in first.get_label()
    assert first.get_xdata()[0] == third.get_xdata()[0] == 0
    assert third.get_xdata()[-1] == 2*first.get_xdata()[-1]
    assert len(first.get_ydata()) == 3000 and np.isnan(first.get_ydata()[310:314]).all()
    assert path.read_bytes() == before
    figure.clear()


def test_category_gui_preserves_other_results_and_selections(app, tmp_path):
    w = InfusionGroupWindow(QSettings(str(tmp_path/"ui.ini"), QSettings.IniFormat))
    try:
        assert [w.tabs.tabText(i) for i in range(4)] == ["QC", "Movement-related analysis", "Infusion-aligned Vm/LFP analysis", "Intrinsic property analysis"]
        result = dict(synthetic_result(), analysis_category="infusion")
        w.analysis_ready(result)
        w.individual_selectors["intervals"].setCurrentIndex(1)
        choice = w.individual_selectors["intervals"].currentData()
        fig = w.figures["intervals_individual"]
        w.show_page("movement_rates")
        w.spins["movement_interval_s"].setValue(7)
        w.show_page("intervals")
        assert w.result is result and w.individual_selectors["intervals"].currentData() == choice
        assert w.figures["intervals_individual"] is fig
        w.ramp_minimum.setValue(4)
        assert w.results["infusion"] is result
        w.movement_min_events.setValue(6)
        assert w.save_button.isEnabled()  # movement's unapplied minimum cannot block infusion exports
        w.heatmap_start.setValue(-25)
        assert w.save_button.isEnabled()
        w.interval_mode.setCurrentIndex(1)
        assert result["display_settings"]["interval_mode"] == "delta"
        w.spins["interval_s"].setValue(10)
        assert "infusion" not in w.results
    finally:
        dispose(w)


def test_catalog_previews_and_ramp_cascade_before_analysis(app, saved_dataset, tmp_path, monkeypatch):
    _, path = saved_dataset
    w = InfusionGroupWindow(QSettings(str(tmp_path/"ui.ini"), QSettings.IniFormat))
    errors = []
    monkeypatch.setattr(w, "show_error", errors.append)
    try:
        w.catalog_ready(analysis.read_catalog([path]))
        assert w.result is None and w.pupil_record.count() == 1
        assert w.ramp_mouse.currentText() == w.rows[0]["mouse_id"]
        assert w.ramp_neuron.currentText() == w.rows[0]["raw_cell_id"]
        w.load_pupil()
        wait_until(app, lambda: w.worker is None)
        assert not errors and w.popups["pupil"].isVisible()
        w.load_trace()
        wait_until(app, lambda: w.worker is None)
        assert not errors and "traces" in w.figures
        w.load_ramps()
        wait_until(app, lambda: w.worker is None)
        assert not errors and w.result is None
    finally:
        dispose(w)


def test_popup_disposes_matplotlib_callbacks_before_qt_children(app, tmp_path, monkeypatch):
    settings = GroupSettings(QSettings(str(tmp_path/"ui.ini"), QSettings.IniFormat))
    popup = FigurePopup(settings)
    def unexpected_save(*args):
        pytest.fail("A disposed toolbar must not open a save dialog")
    monkeypatch.setattr("sippylab_analysis.infusion_figure_gui.QFileDialog.getSaveFileName", unexpected_save)
    try:
        figure = Figure()
        figure.subplots().plot([1, 2])
        popup.set_figure(figure, "test", "test")
        canvas, toolbar = popup.canvas, popup.toolbar
        ids = [toolbar._id_press, toolbar._id_release, toolbar._id_drag] + popup._callback_ids
        popup.invalidate()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        registered = {cid for entries in canvas.callbacks.callbacks.values() for cid in entries}
        assert not set(ids) & registered
        toolbar.set_message("late motion message")  # QLabel has already been deleted
        toolbar.save_figure()  # A queued action must not reach a replacement figure.
        canvas.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", canvas, 0, 0))
    finally:
        dispose(popup)


def test_category_exports_include_bins_and_correct_schema(tmp_path):
    record = movement()
    result = dict(analysis_category="movement", records=[dict(record, signals={}, infusion_intervals_s=np.array([[0, 5]]))],
        groups=[], movement_groups=[], movement_bin_groups=build_movement_bin_groups([record]),
        parameters=asdict(GroupParameters()), movement_parameters=asdict(MovementParameters()), selection=[], skipped=[])
    folder = save_group_results(result, tmp_path, save_figures=True)
    assert folder.parent.name == "Movement"
    assert (folder/"movement_bins_recordings.csv").is_file()
    assert not (folder/"ramps.csv").exists() and not (folder/"moving_groups.csv").exists()
    assert json.loads((folder/"complete.json").read_text())["schema"] == "infusion_group_v14"
    with h5py.File(folder/"group_results.h5") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v14"
    assert list(folder.rglob("*.png")) and list(folder.rglob("*.svg"))


def test_old_settings_migrate_independent_intervals_and_preserve_moving(tmp_path):
    store = QSettings(str(tmp_path/"ui.ini"), QSettings.IniFormat)
    store.setValue("setup_v4", json.dumps(dict(parameters=dict(interval_s=17, moving_window_s=11, moving_step_s=2))))
    settings = GroupSettings(store)
    values, display = settings.load()
    assert values["interval_s"] == values["movement_interval_s"] == 5
    assert values["moving_window_s"] == 11 and values["moving_step_s"] == 2
    assert values["ramp_min_accepted_sweeps"] == 3
    settings.save(values, display)
    assert store.contains("setup_v5")

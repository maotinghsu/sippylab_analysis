"""Trimming changes analysis views, never native recordings or time axes."""
from copy import deepcopy
import hashlib

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QMessageBox

from test_infusion_workflow import acquisition, aligned_session, dataset_for, ramp
from test_infusion_batch import app, wait_until, window, accepted_cells
from sippylab_analysis import infusion_gui as gui
from sippylab_analysis.infusion_intrinsic import ramp_rheobase
from sippylab_analysis.infusion_trimming import (
    validate_intervals, merged_ranges, native_inclusion_mask, calculate_exclusions,
    apply_exclusions, analysis_view, validate_exclusions, remember_exclusions, restore_exclusions,
    plot_connections)
from sippylab_analysis.infusion_dataset import (
    save_dataset, load_dataset, validate_dataset, dataset_with_edited_session)
from sippylab_analysis.infusion_gui import InfusionQC, InfusionWindow
from sippylab_analysis.infusion_saved_qc import SavedInfusionQC


def interval(start=3., end=6., scope="vm", reason="Cell unstable"):
    return dict(start_s=start, end_s=end, scope=scope, reason=reason)


@pytest.fixture
def session(acquisition):
    return aligned_session(acquisition)


@pytest.mark.parametrize("bad", [interval(-1), interval(3, 3), interval(3, 31),
    interval(float("nan")), interval(scope="bad"), interval(reason="  ")])
def test_invalid_intervals_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_intervals([bad], 30.)


def test_half_open_overlaps_and_between_frame_displacements():
    intervals = [interval(1, 2), interval(1.5, 3, "vm_lfp"), interval(4, 5, "all"), interval(0, 2, "lfp")]
    assert merged_ranges(intervals, "vm") == [[1, 3], [4, 5]]
    assert merged_ranges(intervals, "lfp") == [[0, 3], [4, 5]]
    assert merged_ranges(intervals, "pupil") == [[4, 5]]
    times = np.array([0., 1., 2., 3.])
    assert native_inclusion_mask(times, [[1, 2]]).tolist() == [True, False, True, True]
    assert native_inclusion_mask(times, [[1, 2]], True).tolist() == [True, False, False, True]
    # No frame lies inside this artifact; movement still crosses it.
    assert native_inclusion_mask(times, [[1.1, 1.2]], True).tolist() == [True, True, False, True]
    assert native_inclusion_mask(times, [[1.1, 1.2]]).all()
    assert plot_connections(times, np.ones(4), [[1.1, 1.2]]).tolist() == [True, False, True, False]


@pytest.mark.parametrize("scope,vm_excluded,lfp_excluded,behavior_excluded", [
    ("vm", True, False, False), ("lfp", False, True, False),
    ("vm_lfp", True, True, False), ("all", True, True, True)])
def test_scopes_preserve_raw_and_intrinsics(session, scope, vm_excluded, lfp_excluded, behavior_excluded):
    original = deepcopy(session)
    result = apply_exclusions(session, [interval(scope=scope)])
    assert np.isnan(result["wavesurfer"]["vm_mV"][30000:60000]).all() == vm_excluded
    assert np.isnan(result["wavesurfer"]["lfp_uV"][30000:60000]).all() == lfp_excluded
    for field, excluded in (("vm_mV", vm_excluded), ("lfp_uV", lfp_excluded)):
        if not excluded:
            np.testing.assert_array_equal(result["wavesurfer"][field], original["wavesurfer"][field])
        else:
            assert np.isfinite(result["wavesurfer"][field][29999])
            assert np.isfinite(result["wavesurfer"][field][60000])  # End is not excluded.
    inside = (original["video"]["cam0"]["metrics"].ws_time_s >= 3) & (original["video"]["cam0"]["metrics"].ws_time_s < 6)
    assert result["video_metrics"].loc[inside, "pupil_px"].isna().all() == behavior_excluded
    if not behavior_excluded:
        pd.testing.assert_frame_equal(result["video_metrics"], original["video"]["cam0"]["metrics"])
        pd.testing.assert_frame_equal(result["piezo_samples"], original["piezo"]["samples"])
        assert result["baseline_statistics"]["pupil"] == original["video"]["cam0"]["baseline_statistics"]["pupil"]
    for key in ("vm_mV", "lfp_uV", "do2_syringe_V", "do3_sync_V"):
        np.testing.assert_array_equal(session["wavesurfer"][key], original["wavesurfer"][key])
    for key in ("frames", "tracking", "metrics"):
        pd.testing.assert_frame_equal(session["video"]["cam0"][key], original["video"]["cam0"][key])
    pd.testing.assert_frame_equal(session["piezo"]["samples"], original["piezo"]["samples"])


def test_baseline_recomputed_and_after_infusion_uses_same_statistics(session):
    original = session["video"]["cam0"]["metrics"].copy()
    result = apply_exclusions(session, [interval(3, 6, "all")])
    onset = session["infusions"]["measured_WS"]["onset_s"][0]
    values = result["video_metrics"].pupil_px.to_numpy()
    times = original.ws_time_s.to_numpy()
    baseline = values[(times < onset) & np.isfinite(values)]
    expected = (values - baseline.mean()) / baseline.std(ddof=0)
    np.testing.assert_allclose(result["video_metrics"].pupil_z, expected)
    assert result["baseline_statistics"]["pupil"]["n"] == len(baseline)
    assert result["baseline_statistics"]["pupil"]["onset_s"] == onset
    assert len(result["piezo_samples"]) != len(result["video_metrics"])
    pd.testing.assert_series_equal(result["piezo_samples"].harp_elapsed_s, session["piezo"]["samples"].harp_elapsed_s)
    # Reset must start from originals, not the previous masked view.
    reset = apply_exclusions(session, [])
    pd.testing.assert_frame_equal(reset["video_metrics"], original)


def test_baseline_loss_never_moves_to_later_infusion(session):
    onset = session["infusions"]["measured_WS"]["onset_s"][0]
    session["infusions"]["measured_WS"]["onset_s"] = np.array([onset, 24.])
    result = apply_exclusions(session, [interval(0, onset + 1, "all")])
    assert result["video_metrics"].pupil_z.isna().all()
    assert result["baseline_statistics"]["pupil"]["onset_s"] == onset
    assert result["baseline_statistics"]["pupil"]["n"] == 0
    assert result["warnings"]


def test_constant_baseline_and_all_samples_excluded(session):
    session["piezo"]["samples"]["voltage_v"] = 1.
    result = apply_exclusions(session, [interval(3, 6, "all")])
    assert result["baseline_statistics"]["piezo"]["reason"] == "Zero baseline variability"
    assert result["piezo_samples"].piezo_z.isna().all()
    result = apply_exclusions(session, [interval(0, 30, "all")])
    assert all(c["finite_usable"] == 0 for c in result["sample_counts"].values())
    assert sum("no finite usable" in warning for warning in result["warnings"]) == 6


def test_between_camera_samples_masks_movement_but_not_pupil(session):
    metrics = session["video"]["cam0"]["metrics"]
    first, last = metrics.ws_time_s.iloc[30:32]
    result = apply_exclusions(session, [interval(first + .02, last - .02, "all")])
    assert np.isnan(result["video_metrics"].face_px.iloc[31])
    assert np.isnan(result["video_metrics"].whisker_z.iloc[31])
    assert np.isfinite(result["video_metrics"].pupil_px.iloc[31])
    assert result["sample_counts"]["piezo"]["user_excluded"] > 0


def test_review_and_corrupt_mask_cannot_be_published(session):
    apply_exclusions(session, [interval()])
    with pytest.raises(ValueError, match="Review and accept"):
        validate_exclusions(session)
    session["qc_exclusions"]["review_status"] = "accepted"
    validate_exclusions(session)
    session["analysis_data"]["included_masks"]["vm"][0] = False
    with pytest.raises(ValueError, match="mask does not match"):
        validate_exclusions(session)


@pytest.mark.parametrize("corruption", ["clock", "baseline", "counts"])
def test_corrupt_analysis_provenance_cannot_publish(session, corruption):
    apply_exclusions(session, [interval(3, 6, "all")], reviewed=True)
    if corruption == "clock":
        session["analysis_data"]["piezo_samples"]["ws_time_s"] += 1
    elif corruption == "baseline":
        session["analysis_data"]["baseline_statistics"]["pupil"]["mean"] += 1
    else:
        session["analysis_data"]["sample_counts"]["vm"]["included"] += 1
    with pytest.raises(ValueError):
        validate_exclusions(session)


def test_restore_after_refinement_recalculates_and_keeps_draft(session):
    apply_exclusions(session, [interval(3, 6, "all")], reviewed=True)
    session["qc_exclusion_draft"] = [interval(8, 30)]
    pending = dict(aligned_session=session)
    remember_exclusions(pending)
    rebuilt = {key: value for key, value in session.items() if key not in ("qc_exclusions", "qc_exclusion_draft", "analysis_data")}
    rebuilt["video"] = deepcopy(session["video"])
    rebuilt["video"]["cam0"]["metrics"]["pupil_px"] *= 2
    restore_exclusions(rebuilt, pending)
    assert rebuilt["qc_exclusions"]["review_status"] == "applied_needs_review"
    assert rebuilt["qc_exclusion_draft"] == [interval(8, 30)]
    assert rebuilt["analysis_data"]["baseline_statistics"]["pupil"]["mean"] == pytest.approx(
        2 * session["analysis_data"]["baseline_statistics"]["pupil"]["mean"])


@pytest.mark.parametrize("scope", ["vm", "lfp"])
def test_v1_to_v3_roundtrip_keeps_original_other_cells_and_intrinsics(session, tmp_path, scope):
    dataset = dataset_for(session)
    dataset["metadata"]["schema_version"] = "infusion_intermediate_v1"
    dataset["cells"]["3"] = deepcopy(dataset["cells"]["4"])
    dataset["cells"]["3"]["metadata"]["raw_cell_id"] = "3"
    source = save_dataset(dataset, tmp_path)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    loaded = load_dataset(source)
    sid = next(iter(loaded["cells"]["4"]["sessions"]))
    edited_session = dict(loaded["cells"]["4"]["sessions"][sid])
    apply_exclusions(edited_session, [interval(15, 30, scope)], reviewed=True)
    edited = dataset_with_edited_session(loaded, "4", sid, edited_session, source)
    assert "qc_exclusions" not in loaded["cells"]["4"]["sessions"][sid]
    destination = save_dataset(edited, tmp_path)
    assert destination.parent.name == "run_002"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    restored = load_dataset(destination)
    assert set(restored["cells"]) == {"3", "4"}
    assert "qc_exclusions" not in restored["cells"]["3"]["sessions"][sid]
    saved = restored["cells"]["4"]["sessions"][sid]
    assert saved["qc_exclusions"]["intervals"][0]["scope"] == scope
    np.testing.assert_equal(saved["analysis_data"]["wavesurfer"]["vm_mV"], edited_session["analysis_data"]["wavesurfer"]["vm_mV"])
    np.testing.assert_equal(saved["analysis_data"]["wavesurfer"]["lfp_uV"], edited_session["analysis_data"]["wavesurfer"]["lfp_uV"])
    assert saved["ramps"]["pre"]["mean_pA"] == session["ramps"]["pre"]["mean_pA"]
    with h5py.File(destination) as handle:
        assert handle.attrs["schema_version"] == "infusion_intermediate_v4"
        assert handle[f"cells/4/sessions/{sid}/video/cam0/frames/camera_timestamp_ns"].dtype == np.dtype("int64")
    edited["metadata"]["schema_version"] = "infusion_intermediate_v1"
    with pytest.raises(ValueError, match="v2"):
        validate_dataset(edited)


def dispose(widget, app):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_lfp_only_gui_shades_lfp_and_restores_scope(app, session):
    qc = InfusionQC(session, allow_accept=True)
    try:
        qc.show()
        qc.edit_exclusions_button.setChecked(True)
        editor = qc.trim_editor
        assert editor.scope.currentData() == "vm"  # Keep the existing default.
        index = editor.scope.findData("lfp")
        assert index >= 0 and editor.scope.itemText(index) == "LFP only"
        editor.scope.setCurrentIndex(index)
        editor.reason.setText("LFP electrode artifact")
        editor.set_selection(3, 6)
        editor.add_interval()
        assert editor.table.cellWidget(0, 2).currentData() == "lfp"
        assert editor.apply()
        assert np.isnan(qc.curves["lfp"].yData[30000:60000]).all()
        np.testing.assert_array_equal(qc.curves["vm"].yData, session["wavesurfer"]["vm_mV"])
        assert len(qc.exclusion_items) == 1
        assert qc.exclusion_items[0][0] is qc.plots["lfp"]
        qc.seek(int(np.searchsorted(qc.times, 4.)))
        assert qc.ttl_text.toPlainText().endswith("QC exclusions: lfp")
        qc.accept_qc()
    finally:
        dispose(qc, app)
    reopened = InfusionQC(session, allow_accept=False)
    try:
        assert reopened.trim_editor.table.cellWidget(0, 2).currentData() == "lfp"
        assert len(reopened.exclusion_items) == 1
        assert reopened.exclusion_items[0][0] is reopened.plots["lfp"]
    finally:
        dispose(reopened, app)


def test_editor_tail_undo_reset_apply_and_pause_draft(app, session):
    qc = InfusionQC(session, allow_accept=True)
    qc.show()
    qc.edit_exclusions_button.setChecked(True)
    editor = qc.trim_editor
    assert editor.scope.currentData() == "vm"
    editor.reason.setText("Cell lost")
    qc.cursor_time_s = 20.
    editor.exclude_tail()
    assert session["qc_exclusion_draft"][0]["end_s"] == "30.0"
    editor.undo()
    assert not editor.rows()
    editor.exclude_tail()
    assert editor.apply()
    assert np.isnan(qc.curves["vm"].yData[200000:]).all()
    assert np.isfinite(qc.curves["lfp"].yData).all()
    editor.reset()
    editor.undo()
    assert len(editor.rows()) == 1
    editor.set_selection(2, 4)
    editor.add_interval()
    draft = deepcopy(session["qc_exclusion_draft"])
    dispose(qc, app)
    reopened = InfusionQC(session, allow_accept=True)
    assert reopened.trim_editor.rows() == draft
    assert reopened.trim_editor.apply()
    reopened.accept_qc()
    assert session["qc_exclusions"]["review_status"] == "accepted"
    dispose(reopened, app)


def test_saved_qc_edits_isolated_and_saves_whole_mouse(app, session, tmp_path, monkeypatch):
    dataset = dataset_for(session)
    source = save_dataset(dataset, tmp_path)
    loaded = load_dataset(source)
    sid = next(iter(loaded["cells"]["4"]["sessions"]))
    window = InfusionWindow()
    window.dataset = {"sentinel": "active mouse is unrelated"}
    sentinel = window.dataset
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    qc = SavedInfusionQC(loaded, "4", sid, source, session["video"]["cam0"]["source_paths"]["local_video"], window)
    qc.trim_editor.reason.setText("Artifact")
    qc.trim_editor.set_selection(3, 6)
    qc.trim_editor.add_interval()
    assert qc.trim_editor.apply()
    assert "qc_exclusions" not in loaded["cells"]["4"]["sessions"][sid]
    qc.save_revision(tmp_path)
    wait_until(app, lambda: not qc.saving_revision, timeout=30)
    assert qc.source_path.parent.name == "run_002"
    assert not qc.has_unsaved_exclusions()
    assert window.dataset is sentinel
    assert not qc.refine_button.isEnabled()
    dispose(qc, app)
    dispose(window, app)


def test_unsaved_saved_qc_close_requires_confirmation(app, session, tmp_path, monkeypatch):
    dataset = dataset_for(session)
    sid = next(iter(dataset["cells"]["4"]["sessions"]))
    qc = SavedInfusionQC(dataset, "4", sid, None, session["video"]["cam0"]["source_paths"]["local_video"])
    qc.show()
    qc.trim_editor.reason.setText("Cell lost")
    qc.trim_editor.set_selection(15, 30)
    qc.trim_editor.add_interval()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
    assert not qc.close()
    assert qc.isVisible()
    assert "qc_exclusion_draft" not in dataset["cells"]["4"]["sessions"][sid]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    dispose(qc, app)


def test_queue_pause_and_refinement_rebuild_keep_exclusion_edits(window, app, acquisition, tmp_path, monkeypatch):
    accepted_cells(window, ("4",))
    window.output.setText(str(tmp_path / "out"))
    pair = dict(raw_cell_id="4", session_id="session_4", lfp_region="DLS", explicitly_confirmed=True,
        video=str(acquisition["video"]), wavesurfer="MTH146_4_0042.h5", pre=["MTH146_4_0039-0041.h5"],
        post=["MTH146_4_0043-0045.h5"], ramp_window_s=None, ramp_status=dict(pre="accepted", post="accepted"),
        recording_info=dict(mouse_id="MTH146", treatment="Cocaine", dose_mg_kg="10", recording_date="2026-09-14"))
    window.pairs = [pair]
    ramps = ramp_rheobase({"a": ramp(), "b": ramp(), "c": ramp()})
    window.session_drafts[0] = dict(ramps=dict(pre=ramps, post=ramps),
        wavesurfer=acquisition["ws"], ws_run_clock=np.array([]))
    calls = []
    prepared = (gui.load_session(acquisition["video"]), acquisition["tracking"], {})
    def track():
        calls.append("tracking")
        window.bridge.tracking_ready.emit(prepared)
    monkeypatch.setattr(window.bridge, "start", track)
    window.start_alignment()
    wait_until(app, lambda: bool(window.bridge.qc_windows) or bool(window.test_errors))
    assert not window.test_errors
    qc = window.bridge.qc_windows[-1]
    original = window.pending["aligned_session"]
    editor = qc.trim_editor
    editor.reason.setText("Common artifact")
    editor.scope.setCurrentIndex(editor.scope.findData("all"))
    editor.set_selection(3, 6)
    editor.add_interval()
    assert editor.apply()
    editor.scope.setCurrentIndex(0)
    editor.reason.setText("Later cell loss")
    editor.set_selection(25, 30)
    editor.add_interval()
    draft = deepcopy(original["qc_exclusion_draft"])
    qc.close()
    assert window.queue.states[0] == "paused"
    window.continue_queue()
    assert window.pending["aligned_session"] is original
    assert window.bridge.qc_windows[-1].trim_editor.rows() == draft
    # Simulate only the existing refinement worker's delivery, not DLC itself.
    window.bridge.refinement_transition = True
    window.bridge.close_qc_windows()
    window.bridge.refinement_transition = False
    changed_tracking = acquisition["tracking"].copy()
    changed_tracking.loc[:, ("model", "Pupil_up", "x")] += 1
    window.align_tracking((prepared[0], changed_tracking, {}))
    wait_until(app, lambda: ("aligned_session" in window.pending
               and window.pending["aligned_session"] is not original) or bool(window.test_errors))
    assert not window.test_errors
    assert window.pending["aligned_session"] is not original
    rebuilt = window.pending["aligned_session"]
    assert rebuilt["qc_exclusion_draft"] == draft
    assert rebuilt["qc_exclusions"]["intervals"] == original["qc_exclusions"]["intervals"]
    assert rebuilt["qc_exclusions"]["review_status"] == "applied_needs_review"
    new_qc = window.bridge.qc_windows[-1]
    assert new_qc.trim_editor.apply()
    new_qc.accept_qc()
    wait_until(app, lambda: window.queue.complete)
    assert calls == ["tracking"]
    assert len(window.dataset["cells"]["4"]["sessions"]["session_4"]["qc_exclusions"]["intervals"]) == 2

"""Pulse-free sweeps inherit a measured source baseline without a second neuron."""
from copy import deepcopy

import numpy as np
import pytest

from sippylab_analysis.infusion_dataset import add_session, load_dataset, save_dataset, missing_ramp
from sippylab_analysis.infusion_group import GroupParameters, analyze_datasets, read_catalog
from sippylab_analysis.infusion_group_plots import export_tables, figure_choices, make_figure, save_group_results
from sippylab_analysis.infusion_group_movement import (MovementParameters, MovementGroupParameters,
    MOVEMENT_TYPES, review_signature, analyze_movement, build_movement_groups,
    attach_followup_movement_groups, detect_recording)
from sippylab_analysis.infusion_linked import link_followup, import_followup
from sippylab_analysis.infusion_trimming import apply_exclusions
from sippylab_analysis.video_session import load_session
from sippylab_analysis.infusion_alignment import build_aligned_session
from sippylab_analysis.infusion_cache import cleanup_verified_infusion_caches
from sippylab_analysis.video_storage import atomic_json
from test_infusion_workflow import acquisition, aligned_session, dataset_for
from test_infusion_group_movement import synthetic_session, source_row
from test_infusion_batch import app
from sippylab_analysis.infusion_gui import PairingDialog
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_batch import wait_until


def test_link_save_and_three_timepoints(acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    dataset["cells"]["4"]["metadata"].update(cell_type="MSN", brain_regions=dict(whole_cell="DLS", lfp="RSC"))
    first = dataset["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    later = deepcopy(first)
    later["infusions"]["measured_WS"] = dict(onset_s=np.array([]), offset_s=np.array([]))
    later["wavesurfer"]["vm_mV"] = later["wavesurfer"]["vm_mV"] + 5
    add_session(dataset, "4", "2026-09-14T15-13-20", later, missing_ramp(), missing_ramp())
    stats = link_followup(dataset, "4", "2026-09-14T15-03-20", "2026-09-14T15-13-20", 300.)
    assert later["metadata"]["baseline_reference"]["elapsed_from_infusion_s"] == 300
    assert later["video"]["cam0"]["baseline_statistics"]["pupil"]["mean"] == stats["pupil"]["mean"]
    path = save_dataset(dataset, tmp_path)
    reopened = load_dataset(path)
    assert len(reopened["cells"]["4"]["sessions"]) == 2
    rows = read_catalog([path])
    for row in rows:
        row.update(include_vm=True, include_lfp=False, include_ramp=False, include_movement=False)
    result = analyze_datasets(rows, GroupParameters(lfp_filter_enabled=False, moving_window_s=2.,
                               moving_step_s=1., spectral_window_s=2., spectral_step_s=.5,
                               followup_end_s=10.))
    group = next(g for g in result["groups"] if g["signal"] == "vm")
    assert len(group["units"]) == 1
    assert group["linked_timepoints"]["mean"]["values"].shape == (1, 3)
    # This 30-s fixture cannot cover a 60-s source PRE/POST; no values are fabricated.
    assert group["linked_timepoints"]["mean"]["n"].tolist() == [0, 0, 1]
    assert any(c["kind"] == "linked_timepoints" for c in figure_choices(result))
    assert export_tables(result)["recordings"]
    choice = next(c for c in figure_choices(result) if c["kind"] == "linked_timepoints" and c["metric"] == "mean")
    assert make_figure(result, choice) is not None
    assert save_group_results(result, tmp_path / "group", save_figures=False).is_dir()


def test_alignment_accepts_no_syringe_pulse(acquisition):
    acquisition["do2"].iloc[:0].to_csv(acquisition["video"].parent / "DO2Pulses.csv", index=False)
    acquisition["ws"]["do2_syringe_V"][:] = 0
    video = load_session(acquisition["video"])
    session = build_aligned_session(video, acquisition["tracking"], acquisition["ws"], acquisition["do3"],
                                    dict(treatment="Cocaine", dose_mg_kg="10",
                                         recording_date="2026-09-14", source_pairing=dict(explicitly_confirmed=True)))
    assert len(session["infusions"]["measured_WS"]["onset_s"]) == 0
    assert np.isnan(session["video"]["cam0"]["metrics"]["pupil_z"]).all()


def test_real_no_pulse_link_reuses_qc_baseline(acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    first = dataset["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    first["metadata"]["recording_date"] = "2026-09-14"
    apply_exclusions(first, [], reviewed=True)
    acquisition["do2"].iloc[:0].to_csv(acquisition["video"].parent / "DO2Pulses.csv", index=False)
    acquisition["ws"]["do2_syringe_V"][:] = 0
    later = build_aligned_session(load_session(acquisition["video"]), acquisition["tracking"],
        acquisition["ws"], acquisition["do3"], dict(treatment="Cocaine", dose_mg_kg="10",
        recording_date="2026-09-14", source_pairing=dict(explicitly_confirmed=True)))
    later["alignment"]["QC_status"] = "accepted"
    apply_exclusions(later, [], reviewed=True)
    add_session(dataset, "4", "2026-09-14T15-13-20", later, missing_ramp(), missing_ramp())
    stats = link_followup(dataset, "4", "2026-09-14T15-03-20", "2026-09-14T15-13-20", 300.)
    assert np.isfinite(later["video"]["cam0"]["metrics"]["pupil_z"]).any()
    assert later["analysis_data"]["baseline_statistics"]["pupil"]["mean"] == stats["pupil"]["mean"]
    assert save_dataset(dataset, tmp_path).is_file()


def test_followup_movement_uses_saved_whisker_clock_and_one_unit():
    source = synthetic_session()
    later = deepcopy(source)
    later["infusions"]["measured_WS"] = dict(onset_s=np.array([]), offset_s=np.array([]))
    later["metadata"] = dict(baseline_reference=dict(role="followup", session_id="R1",
        elapsed_from_infusion_s=300.))
    row = source_row()
    row.update(include_movement=True)
    later_row = dict(row, session_id="R2")
    criteria = MovementParameters()
    approvals = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
    later_approvals = {name: dict(status="approved", signature=review_signature(later_row, criteria)) for name in MOVEMENT_TYPES}
    params = GroupParameters(lfp_filter_enabled=False, followup_end_s=60.)
    detection = detect_recording(later, criteria, source)
    assert len(detection["onsets"]["whisker"]) > 0
    first_movement = analyze_movement(source, row, criteria, params, {}, approvals)
    later_movement = analyze_movement(later, later_row, criteria, params, {}, later_approvals,
                                      reference_session=source)
    records = [dict(metadata=row, movement=first_movement),
               dict(metadata=later_row, movement=later_movement, linked_followup=True)]
    groups = build_movement_groups(records[:1], MovementGroupParameters(min_events_per_unit_period=1))
    attach_followup_movement_groups(groups, records, 1)
    group = next(g for g in groups if g["signal"] == "rate" and g["movement_type"] == "whisker")
    assert len(group["units"]) == 1
    assert group["followup"]["included_events"] > 0


def test_verified_infusion_cache_cleanup_requires_original(acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    session = dataset["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    root = tmp_path / "VideoCache"
    cache = root / "Cocaine" / "recording"
    source_copy = cache / "source"
    source_copy.mkdir(parents=True)
    (source_copy / "copy.avi").write_bytes(b"cached")
    camera = session["video"]["cam0"]
    camera["source_paths"]["cache_dir"] = str(cache)
    atomic_json(cache / "recording.json", dict(video_identity=camera["source_identity"]))
    path = save_dataset(dataset, tmp_path / "results")
    result = cleanup_verified_infusion_caches(path, root)
    assert result[0]["status"] == "cleaned" and not source_copy.exists()
    source_copy.mkdir()
    (source_copy / "copy.avi").write_bytes(b"cached")
    acquisition["video"].unlink()
    result = cleanup_verified_infusion_caches(path, root)
    assert result[0]["status"] == "retained" and source_copy.exists()


def test_bulk_pairing_can_choose_earlier_confirmed_same_cell(app):
    planned = [dict(raw_cell_id="6", session_id="MTH155_6_0038", explicitly_confirmed=True)]
    dialog = PairingDialog({"6": dict(sessions={})}, "MTH155", planned_pairs=planned,
                           pair=dict(raw_cell_id="6", session_id="MTH155_6_0063", wavesurfer="MTH155_6_0063.h5"))
    try:
        assert dialog.reference_session.findData("MTH155_6_0038") >= 0
    finally:
        dialog.close()


def test_group_tracking_tab_opens_saved_video_without_tracking(app, acquisition, tmp_path, monkeypatch):
    path = save_dataset(dataset_for(aligned_session(acquisition)), tmp_path)
    window = InfusionGroupWindow()
    try:
        window.catalog_ready(read_catalog([path]))
        window.load_tracking_preview()
        wait_until(app, lambda: window.worker is None)
        assert window.tracking_preview is not None
        assert window.tracking_preview.refine_button.isHidden()
        assert window.tracking_preview.result.tracking.shape[0] == len(acquisition["frames"])
        preview = window.tracking_preview
        assert preview.isWindow() and preview.isVisible()
        assert len(preview.workspace.docks) == len(preview.plots)+2  # Video and pupil blink editor.
        preview.seek(20)
        assert preview.frame == preview.slider.value() == 20
        assert all(line.value() == pytest.approx(preview.times[20]) for line in preview.playheads.values())
        image = tmp_path / "tracking_popup.png"
        monkeypatch.setattr("sippylab_analysis.infusion_group_tracking_gui.QFileDialog.getSaveFileName",
                            lambda *a: (str(image), "PNG (*.png)"))
        assert preview.snapshot_button.isVisible()
        preview.snapshot_button.click()
        assert image.is_file()
    finally:
        window.close()


def test_import_followup_from_other_saved_revision(acquisition):
    reference = dataset_for(aligned_session(acquisition))
    later = deepcopy(reference)
    source_id = "2026-09-14T15-03-20"
    followup_id = "2026-09-14T15-13-20"
    followup = later["cells"]["4"]["sessions"].pop(source_id)
    followup["infusions"]["measured_WS"] = dict(onset_s=np.array([]), offset_s=np.array([]))
    later["cells"]["4"]["sessions"][followup_id] = followup
    import_followup(reference, later, "4", followup_id)
    link_followup(reference, "4", source_id, followup_id, offset_s=300.)
    assert later["cells"]["4"]["sessions"][followup_id]["metadata"].get("baseline_reference") is None
    assert set(reference["cells"]["4"]["sessions"]) == {source_id, followup_id}

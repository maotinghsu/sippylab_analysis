"""Multi-cell queues, readable input validation and Optopatch scientific rules."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from copy import deepcopy
from pathlib import Path
from time import monotonic
import threading

import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QThread, Qt, QTimer, QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QDialog

from sippylab_analysis import infusion_gui as gui
from sippylab_analysis.infusion_batch import StageQueue, group_recording_paths, read_recording_sheet
from sippylab_analysis.infusion_intrinsic import (characterization, ramp_rheobase, classify_optopatch,
    confirm_optopatch, read_recording)
from sippylab_analysis.infusion_dataset import (new_dataset, cell_from_characterization, flatten_sweeps,
    save_dataset, load_dataset)
from sippylab_analysis.infusion_reviews import CellOverview, MouseSheetReview, OptopatchTypeReview
from sippylab_analysis.video_session import load_session
from test_infusion_workflow import step, ramp, acquisition, aligned_session, dataset_for


def files(tmp_path, *names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.touch()
        paths.append(str(path))
    return paths


def optical(delta=6., count=10):
    return dict(sampling_rate_hz=20000., vm_mV=np.r_[np.full(count, -70.), np.full(count, -70. + delta)],
                optical_stimulation=dict(voltage_V=np.r_[np.zeros(count), np.full(count, 5.)]))


def opto_record(delta=6., count=10):
    return dict(sweeps={"sweep_0001": optical(delta, count)})


def test_grouping_numeric_raw_ids_and_acquisition_order(tmp_path):
    paths = files(tmp_path, "MTH146_10_0001-0010.h5", "MTH146_3_0030-0031.h5",
                  "MTH146_4_0001-0033.h5", "MTH146_3_0001-0029.h5")
    grouped = group_recording_paths(paths)
    assert list(grouped) == ["3", "4", "10"]
    assert grouped["3"] == [paths[3], paths[1]]
    assert list(group_recording_paths([paths[2]])) == ["4"]  # never renumber


@pytest.mark.parametrize("names,match", [
    (["MTH146_3_0001-0031.h5", "MTH147_4_0001.h5"], "One mouse"),
    (["MTH146_3_0001-0031.h5", "MTH146_3_0030-0035.h5"], "Overlapping"),
    (["MTH146_3_0001.h5", "MTH146_03_0002.h5"], "Ambiguous raw"),
    (["MTH146_3_0031-0001.h5"], "Reversed"),
    (["MTH146_3_unknown.h5"], "Expected"),
])
def test_bad_bulk_selection_is_rejected_atomically(tmp_path, names, match):
    with pytest.raises(ValueError, match=match):
        group_recording_paths(files(tmp_path, *names))


def test_duplicate_and_wrong_mouse(tmp_path):
    paths = files(tmp_path, "MTH146_3_0001.h5")
    with pytest.raises(ValueError, match="Duplicate"):
        group_recording_paths(paths * 2)
    with pytest.raises(ValueError, match="expected MTH147"):
        group_recording_paths(paths, "MTH147")


def test_queue_pause_failure_retry_and_rejection():
    queue = StageQueue()
    queue.configure("characterization", ["3", "4", "10"])
    assert queue.next() == "3"
    queue.finish("rejected")
    assert queue.next() == "4"
    queue.finish("failed")
    assert queue.next() == "10"  # failed cell does not block another cell
    queue.finish("paused")
    assert queue.next() == "10"
    queue.finish("accepted")
    assert queue.next() is None and not queue.complete
    assert queue.next(retry=True) == "4"
    queue.finish("accepted")
    assert queue.complete


@pytest.mark.parametrize("delta,expected", [(5., "D1"), (5.001, "D2"), (-2., "D1")])
def test_optopatch_threshold_and_human_confirmation(delta, expected):
    result = classify_optopatch({"one": opto_record(delta)}, "MSN", "Drd2-cre: +; YFP: +", "positive")
    assert result["proposed_type"] == expected
    assert result["per_recording"]["one"]["delta_mV"] == pytest.approx(delta)
    confirmed = confirm_optopatch(result, expected)
    assert confirmed["human_confirmed"] and not confirmed["override"]


def test_optopatch_strict_ttl_and_finite_paired_samples():
    sweep = dict(vm_mV=np.array([-70., -60., 900., np.nan, 1000.]),
                 optical_stimulation=dict(voltage_V=np.array([0., 5., 1., 5., np.nan])))
    result = classify_optopatch({"file": dict(sweeps={"s": sweep})}, "MSN", "confirmed positive", "positive")
    entry = result["per_recording"]["file"]
    assert entry["on_sample_count"] == entry["off_sample_count"] == 1
    assert entry["delta_mV"] == 10


def test_optopatch_file_disagreement_not_duration_pooling():
    recordings = {"long": opto_record(9., 1000), "short": opto_record(1., 3)}
    result = classify_optopatch(recordings, "MSN", "positive", "positive")
    assert result["status"] == "file_disagreement" and result["proposed_type"] is None
    with pytest.raises(ValueError, match="reason"):
        confirm_optopatch(result, "D2")
    assert confirm_optopatch(result, "Undetermined MSN", "Conflicting recordings")["override"]
    decisions = {"short__sweep_0001": dict(accepted=False, reason="Artifact")}
    result = classify_optopatch(recordings, "MSN", "positive", "positive", decisions)
    assert result["proposed_type"] == "D2"
    assert not result["per_recording"]["short"]["accepted"]


@pytest.mark.parametrize("eligibility,genotype,status,proposed", [
    ("unknown", "Drd2-cre: +; YFP: +", "genotype_unavailable", None),
    ("positive", "", "genotype_unavailable", None),
    ("negative", "Drd2-cre: -", "negative_genotype", "Undetermined MSN"),
    ("positive", "Drd2-cre: +", "optical_data_unavailable", None),
])
def test_optopatch_missing_genotype_or_data(eligibility, genotype, status, proposed):
    result = classify_optopatch({}, "MSN", genotype, eligibility)
    assert result["status"] == status and result["proposed_type"] == proposed


@pytest.mark.parametrize("kind", ["D1", "D2", "CIN", "FSI", "Other"])
def test_explicit_types_are_never_overwritten(kind):
    result = classify_optopatch({"one": opto_record()}, kind, "negative", "negative")
    assert result["proposed_type"] == kind
    assert confirm_optopatch(result, kind)["final_type"] == kind
    with pytest.raises(ValueError, match="preserved"):
        confirm_optopatch(result, "D2" if kind != "D2" else "D1", "manual")


def test_optopatch_missing_on_or_off_never_guesses_d1():
    bad = optical()
    bad["optical_stimulation"]["voltage_V"][:] = 0.
    result = classify_optopatch({"bad": dict(sweeps={"s": bad}), "good": opto_record(1.)}, "MSN", "+", "positive")
    assert result["proposed_type"] is None and result["requires_resolution"]


@pytest.mark.parametrize("genotype", [None, np.nan, "unknown", ""])
def test_unknown_genotype_never_shows_a_per_file_type(genotype):
    result = classify_optopatch({"one": opto_record(1.)}, "MSN", genotype, "positive")
    assert result["proposed_type"] is None
    assert result["per_recording"]["one"]["proposed_type"] is None


def test_characterization_peak_height_reaches_spike_count_and_ap_properties_not_ramps():
    sweep = step(25)
    sweep["vm_mV"] = ramp()["vm_mV"]
    ordinary = characterization({"a": sweep}, "MSN", peak_height_mV=-15.)
    strict = characterization({"a": sweep}, "MSN", peak_height_mV=40.)
    assert ordinary["F_I_curve"]["a"]["spike_count"] == 2
    assert ordinary["AP_properties"]
    assert strict["F_I_curve"]["a"]["spike_count"] == 0
    assert not strict["AP_properties"]
    assert strict["parameters"]["peak_height_mV"] == 40.
    assert ramp_rheobase({"a": ramp()})["sweeps"]["a"]["dvdt_threshold_mV_ms"] == 20.


def test_sheet_reader_keeps_row_provenance_and_session_metadata_separate(tmp_path, monkeypatch):
    path = tmp_path / "recording.xlsx"
    path.touch()  # Reader is mocked; no workbook is authored or changed.
    data = pd.DataFrame({"Mouse Name": ["MTH146", "MTH146"], "Genotype": [np.nan, "Drd2-cre: +; YFP: +"],
                         "Brain Region": [np.nan, "DLS"], "Date": [pd.Timestamp("2026-09-13"), pd.Timestamp("2026-09-14")],
                         "Treatment": ["Saline", "Cocaine"], "Dose (mg/kg)": [0, 10]})
    monkeypatch.setattr(pd, "read_excel", lambda source, sheet_name: data.copy() if sheet_name == "Information" else None)
    rows = read_recording_sheet(path)
    assert rows[0]["values"]["genotype"] == ""
    assert rows[0]["values"]["whole_cell_region_default"] == ""
    assert rows[1]["provenance"]["excel_row"] == 3
    assert rows[1]["values"]["sheet_treatment"] == "Cocaine"
    assert rows[1]["values"]["sheet_dose_mg_kg"] == 10
    assert "treatment" not in rows[1]["values"] and "dose_mg_kg" not in rows[1]["values"]
    assert path.stat().st_size == 0


@pytest.fixture
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance
    instance.processEvents()


def wait_until(app, predicate, timeout=10):
    end = monotonic() + timeout
    while not predicate() and monotonic() < end:
        app.processEvents()
        QThread.msleep(2)
    assert predicate(), "GUI worker/queue did not reach the expected state"


@pytest.fixture
def window(app, monkeypatch):
    errors = []
    monkeypatch.setattr(gui, "attention", lambda parent, message, *args: errors.append(message))
    view = gui.InfusionWindow()
    view.test_errors = errors
    yield view
    view.stop_queue()
    wait_until(app, lambda: not view.active_workers())
    view.unsaved_changes = False
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def mocked_characterization(paths, mouse, raw, window, log, cancel):
    return {Path(paths[0]).stem: dict(source=dict(path=paths[0]), sweeps={"sweep_0001": step(-200), "sweep_0002": step(-25)})}


def accept_review(dialog):
    if isinstance(dialog, CellOverview):
        dialog.region.setText("DLS")
        dialog.confirm(True)
    elif isinstance(dialog, OptopatchTypeReview):
        dialog.eligibility.setCurrentIndex(dialog.eligibility.findData("positive"))
        dialog.final_type.setCurrentText("D2")
        dialog.confirm()
    else:
        dialog.accept_review()
    return dialog.result() == QDialog.Accepted


def test_screenshot_regression_multicell_without_raw_id_or_lfp(window, app, tmp_path, monkeypatch):
    paths = files(tmp_path, "MTH146_4_0001-0033.h5", "MTH146_3_0001-0031.h5")
    monkeypatch.setattr(gui, "prepare_characterization", mocked_characterization)
    monkeypatch.setattr(gui, "reviewed", accept_review)
    window.mouse_fields["genotype"].setText("Drd2-cre: +; YFP: +")
    window.char_files.setPlainText("\n".join(paths))
    window.load_cells()
    wait_until(app, lambda: window.queue.complete or bool(window.test_errors))
    assert not window.test_errors
    assert list(window.dataset["cells"]) == ["3", "4"]
    assert window.mouse.text() == "MTH146"
    assert not hasattr(window, "raw_cell") and not hasattr(window, "lfp_region")
    for cell in window.dataset["cells"].values():
        assert cell["metadata"]["brain_regions"] == dict(whole_cell="DLS", lfp=None)
        assert not cell["optopatch"]["recordings"]
    opto_paths = files(tmp_path, "MTH146_4_0034-0038.h5", "MTH146_3_0032-0036.h5")
    window.opto_files.setPlainText("\n".join(opto_paths))
    monkeypatch.setattr(gui, "read_cell_recordings", lambda paths, *args, **kwargs: {Path(paths[0]).stem: opto_record()})
    window.start_optopatch()
    wait_until(app, lambda: window.queue.complete or bool(window.test_errors))
    assert not window.test_errors
    assert all(cell["metadata"]["cell_type"] == "D2" for cell in window.dataset["cells"].values())
    behavior = files(tmp_path, "MTH146_4_0042.h5", "MTH146_3_0040.h5")
    window.add_behavior_paths(behavior)
    assert [pair["raw_cell_id"] for pair in window.pairs] == ["3", "4"]
    assert all(not pair["explicitly_confirmed"] and not pair["pre"] and not pair["post"] for pair in window.pairs)
    with pytest.raises(ValueError, match="confirm every"):
        window.validate_pairings()


def test_rejected_cell_preserves_other_raw_id_and_review_reason(window, app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "prepare_characterization", mocked_characterization)
    def review(dialog):
        if isinstance(dialog, CellOverview) and "cell 3:" in dialog.windowTitle():
            dialog.reason.setText("Unstable Vm")
            dialog.confirm(False)
            return True
        return accept_review(dialog)
    monkeypatch.setattr(gui, "reviewed", review)
    window.char_files.setPlainText("\n".join(files(tmp_path, "MTH146_3_0001.h5", "MTH146_4_0001.h5")))
    window.load_cells()
    wait_until(app, lambda: window.queue.complete)
    assert list(window.dataset["cells"]) == ["4"]
    assert window.dataset["metadata"]["cell_reviews"]["3"]["settings"]["reason"] == "Unstable Vm"


def test_failed_cell_continue_other_then_retry_keeps_completed_cell(window, app, tmp_path, monkeypatch):
    attempts = []
    def prepare(paths, mouse, raw, *args):
        attempts.append(raw)
        if raw == "3" and attempts.count(raw) == 1:
            raise ValueError("Synthetic read failure")
        return mocked_characterization(paths, mouse, raw, *args)
    monkeypatch.setattr(gui, "prepare_characterization", prepare)
    monkeypatch.setattr(gui, "reviewed", accept_review)
    window.char_files.setPlainText("\n".join(files(tmp_path, "MTH146_3_0001.h5", "MTH146_4_0001.h5")))
    window.load_cells()
    wait_until(app, lambda: bool(window.test_errors))
    assert window.queue.states["3"] == "failed"
    window.continue_queue()
    wait_until(app, lambda: "4" in window.dataset["cells"])
    cell4 = window.dataset["cells"]["4"]
    wait_until(app, lambda: not window.queue.running)
    window.continue_queue(retry=True)
    wait_until(app, lambda: window.queue.complete)
    assert window.dataset["cells"]["4"] is cell4
    assert attempts == ["3", "4", "3"]


def test_close_review_pauses_and_restores_decisions(window, app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "prepare_characterization", mocked_characterization)
    paused = []
    def review(dialog):
        if isinstance(dialog, gui.IntrinsicQC) and not paused:
            dialog.table.item(0, 0).setCheckState(Qt.Unchecked)
            dialog.table.item(0, 5).setText("Artifact")
            paused.append(True)
            return False
        if isinstance(dialog, gui.IntrinsicQC):
            assert dialog.table.item(0, 0).checkState() == Qt.Unchecked
            assert dialog.table.item(0, 5).text() == "Artifact"
        return accept_review(dialog)
    monkeypatch.setattr(gui, "reviewed", review)
    window.char_files.setPlainText(files(tmp_path, "MTH146_4_0001.h5")[0])
    window.load_cells()
    wait_until(app, lambda: window.queue.states.get("4") == "paused")
    assert not window.dataset["cells"]
    window.continue_queue()
    wait_until(app, lambda: window.queue.complete)
    assert window.dataset["cells"]["4"]["intrinsic_properties"]["membrane_resistance"]["valid_level_count"] == 1


def test_stop_worker_never_commits_late_result(window, app, tmp_path, monkeypatch):
    release = threading.Event()
    def prepare(*args):
        release.wait(5)
        return mocked_characterization(*args)
    monkeypatch.setattr(gui, "prepare_characterization", prepare)
    monkeypatch.setattr(gui, "reviewed", lambda dialog: pytest.fail("Stopped worker must not open QC"))
    window.char_files.setPlainText(files(tmp_path, "MTH146_4_0001.h5")[0])
    window.load_cells()
    window.stop_queue()
    release.set()
    wait_until(app, lambda: not window.active_workers())
    assert window.queue.states["4"] == "paused"
    assert not window.dataset["cells"] and not window.test_errors


def test_overview_native_sampling_and_missing_region_validation(app, monkeypatch):
    import sippylab_analysis.infusion_reviews as reviews
    errors = []
    monkeypatch.setattr(reviews, "attention", lambda parent, message, *args: errors.append(message))
    dialog = CellOverview("4", {"a": step(fs=10000), "b": step(fs=20000)}, {})
    assert dialog.boundaries == [("a", 0., 10000), ("b", 2., 20000)]
    dialog.confirm(True)
    assert errors and "Whole-cell" in errors[0] and dialog.decision is None
    dialog.region.setText("RSP")
    dialog.confirm(True)
    assert dialog.values()["whole_cell"] == "RSC"
    dialog.close()
    dialog.deleteLater()


def test_sheet_row_chooser_does_not_default_to_first_row(app):
    rows = [dict(values=dict(mouse_id="MTH146", sheet_treatment=treatment), provenance=dict(excel_row=i+2))
            for i, treatment in enumerate(("Saline", "Cocaine"))]
    dialog = MouseSheetReview(rows)
    assert dialog.table.currentRow() == -1
    dialog.table.setCurrentCell(1, 0)
    dialog.confirm()
    assert dialog.selected["provenance"]["excel_row"] == 3
    dialog.close()
    dialog.deleteLater()


def test_new_metadata_roundtrips_with_existing_v1_schema(acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    dataset["metadata"]["cell_reviews"] = {"3": dict(characterization_status="rejected", reason="Unstable Vm"),
                                            "4": dict(characterization_status="accepted", optopatch_status="accepted")}
    result = classify_optopatch({"record": opto_record()}, "MSN", "positive", "positive")
    cell = dataset["cells"]["4"]
    cell["optopatch"]["classification"] = confirm_optopatch(result, "D2")
    cell["metadata"]["cell_type"] = "D2"
    loaded = load_dataset(save_dataset(dataset, tmp_path))
    assert list(loaded["cells"]) == ["4"]
    assert loaded["metadata"]["cell_reviews"]["3"]["reason"] == "Unstable Vm"
    assert loaded["cells"]["4"]["optopatch"]["classification"]["per_recording"]["record"]["delta_mV"] == 6


def accepted_cells(window, raw_ids=("3", "4")):
    window.mouse.setText("MTH146")
    window.dataset = new_dataset("MTH146")
    for raw in raw_ids:
        cell = cell_from_characterization(raw, {f"MTH146_{raw}_0001": dict(source={}, sweeps={"a": step()})},
                                          "D2", dict(whole_cell="DLS", lfp="DLS"))
        cell["metadata"]["QC_decisions"]["accepted"] = True
        window.dataset["cells"][raw] = cell
        window.roster[raw] = dict(characterization_files=[], characterization_status="accepted", optopatch_status="accepted")


def test_all_ramps_then_alignment_pause_continue_two_cells(window, app, acquisition, tmp_path, monkeypatch):
    accepted_cells(window)
    window.output.setText(str(tmp_path / "output"))
    for raw in ("3", "4"):
        window.pairs.append(dict(raw_cell_id=raw, session_id=f"session_{raw}", lfp_region="DLS", explicitly_confirmed=True,
            video=str(acquisition["video"]), wavesurfer=f"MTH146_{raw}_0040.h5", pre=[f"MTH146_{raw}_0037-0039.h5"],
            post=[f"MTH146_{raw}_0041-0043.h5"], ramp_window_s=None,
            recording_info=dict(mouse_id="MTH146", treatment="Cocaine", dose_mg_kg="10", recording_date="2026-09-14")))
    ramp_calls = []
    def prepare(paths, mouse, raw, *args):
        ramp_calls.append((raw, paths[0]))
        return ramp_rheobase({f"s{i}": ramp() for i in range(3)})
    monkeypatch.setattr(gui, "prepare_ramps", prepare)
    monkeypatch.setattr(gui, "reviewed", accept_review)
    window.start_ramps()
    wait_until(app, lambda: window.queue.complete or bool(window.test_errors))
    assert not window.test_errors and len(ramp_calls) == 4
    assert not any(cell["sessions"] for cell in window.dataset["cells"].values())
    monkeypatch.setattr(gui, "read_recording", lambda *args: dict(sweeps={"only": deepcopy(acquisition["ws"])}, clock_at_run_start=np.array([])))
    tracking_calls = []
    def track():
        tracking_calls.append(window.bridge.pair["raw_cell_id"])
        assert all(pair["ramp_status"][period] == "accepted" for pair in window.pairs for period in ("pre", "post"))
        video = load_session(acquisition["video"])
        window.bridge.tracking_ready.emit((video, acquisition["tracking"], dict(test_stub=True)))
    monkeypatch.setattr(window.bridge, "start", track)
    window.start_alignment()
    wait_until(app, lambda: bool(window.bridge.qc_windows) or bool(window.test_errors))
    assert not window.test_errors
    first = window.pending["aligned_session"]
    assert not window.dataset["cells"]["3"]["sessions"]
    window.bridge.qc_windows[-1].close()
    assert window.queue.states[0] == "paused"
    window.continue_queue()
    assert window.pending["aligned_session"] is first
    assert tracking_calls == ["3"]  # QC resume must not run tracking again.
    window.bridge.qc_windows[-1].accept_qc()
    wait_until(app, lambda: window.pending is not None and window.pending["row"] == 1
               and "aligned_session" in window.pending or bool(window.test_errors))
    assert not window.test_errors
    assert "session_3" in window.dataset["cells"]["3"]["sessions"]
    window.bridge.qc_windows[-1].accept_qc()
    wait_until(app, lambda: window.queue.complete)
    assert tracking_calls == ["3", "4"]
    assert "session_4" in window.dataset["cells"]["4"]["sessions"]
    destination = save_dataset(window.dataset, tmp_path / "versions")
    loaded = load_dataset(destination)
    assert set(loaded["cells"]) == {"3", "4"}
    for raw in ("3", "4"):
        session = loaded["cells"][raw]["sessions"][f"session_{raw}"]
        assert session["metadata"]["source_pairing"]["raw_cell_id"] == raw
        assert session["ramps"]["pre"]["valid_count"] == 3


def test_lfp_validation_belongs_to_pairing_not_characterization(app, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(gui, "attention", lambda parent, message, *args: messages.append(message))
    dialog = gui.PairingDialog(["4"], "MTH146")
    dialog.video.setText(str(tmp_path))
    dialog.ws.setText("MTH146_4_0042.h5")
    dialog.confirm()
    assert messages == ["Enter LFP region"]
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("treatment_dose,dose", [("cocaine075", "0.75"), ("Cocaine1000", "10")])
def test_recording_dialogs_decode_folder_dose_and_keep_manual_units(app, tmp_path, monkeypatch,
                                                                  treatment_dose, dose):
    from sippylab_analysis.video_gui import RecordingInfoDialog

    folder = tmp_path / f"MTH146_{treatment_dose}_2026-09-14T15-03-20"
    folder.mkdir()
    files(folder, folder.name + "_cam0.avi")
    ws, = files(tmp_path, "MTH146_4_0042.h5")
    standalone = RecordingInfoDialog(folder.name)
    pairing = gui.PairingDialog(["4"], "MTH146")
    messages = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, message: messages.append(message))
    try:
        assert standalone.fields["dose_mg_kg"].text() == dose
        assert standalone.read_info().dose_mg_kg == dose
        assert f"/{dose}mg_kg/" in standalone.folder_preview.text().replace("\\", "/")
        pairing.video.setText(str(folder))
        pairing.video.editingFinished.emit()
        assert pairing.dose.text() == dose
        assert pairing.treatment.text() == standalone.read_info().treatment
        assert pairing.date.text() == "2026-09-14"
        assert pairing.session_id.text() == "2026-09-14T15-03-20"
        pairing.ws.setText(ws)
        pairing.lfp.setText("DLS")
        for choice in pairing.ramp_choices.values():
            choice.setCurrentIndex(1)
        pairing.confirmed.setChecked(True)
        pairing.confirm()
        assert not messages and pairing.result() == QDialog.Accepted
        assert pairing.pair["recording_info"]["dose_mg_kg"] == dose

        # Explicit entries are already mg/kg, even when they contain 3/4 digits.
        standalone.fields["dose_mg_kg"].setText("1000")
        standalone.confirm()
        assert standalone.info.dose_mg_kg == "1000"
        pairing.dose.setText("1000")
        pairing.confirm()
        assert not messages and pairing.pair["recording_info"]["dose_mg_kg"] == "1000"
    finally:
        for dialog in (standalone, pairing):
            dialog.close()
            dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


def test_pairing_checks_raw_identity_and_explicit_pre_post_roles(app, acquisition, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda parent, title, message: messages.append(message))
    ws, pre, post, wrong = files(tmp_path, "MTH146_4_0042.h5", "MTH146_4_0039-0041.h5",
                                  "MTH146_4_0043-0045.h5", "MTH146_3_0043-0045.h5")
    dialog = gui.PairingDialog(["4"], "MTH146")
    dialog.video.setText(str(acquisition["video"].parent))
    dialog.infer_info()
    dialog.ws.setText(ws)
    dialog.lfp.setText("DLS")
    dialog.pre.setPlainText(pre)
    dialog.post.setPlainText(wrong)
    dialog.confirmed.setChecked(True)
    dialog.confirm()
    assert messages and "identity mismatch" in messages[0]
    assert dialog.result() != QDialog.Accepted
    dialog.post.setPlainText(post)
    dialog.confirm()
    assert dialog.result() == QDialog.Accepted
    assert dialog.pair["pre"] == [pre] and dialog.pair["post"] == [post]
    assert dialog.pair["recording_info"]["dose_mg_kg"] == "10"
    dialog.close()
    dialog.deleteLater()


def test_refinement_closure_is_not_a_pause(window, acquisition, monkeypatch):
    accepted_cells(window, ("4",))
    window.pairs = [dict(raw_cell_id="4", wavesurfer="MTH146_4_0042.h5")]
    session = aligned_session(acquisition)
    window.pending = dict(row=0, aligned_session=session)
    window.queue.configure("alignment", [0])
    window.queue.next()
    window.bridge.aligned_session = session
    window.bridge.pair = dict(explicitly_confirmed=True)
    window.bridge.result = gui.qc_video_result(session)
    window.bridge.open_aligned_qc(session, allow_accept=True)
    def pretend_refinement(bridge):
        bridge.close_qc_windows()
        bridge.set_busy(True)
    monkeypatch.setattr(gui.VideoWindow, "refine_tracking", pretend_refinement)
    window.bridge.refine_tracking()
    assert window.queue.running and window.queue.states[0] == "running"
    window.bridge.set_busy(False)


def test_tracking_chooser_cancel_pauses_queue(window, monkeypatch):
    accepted_cells(window, ("4",))
    window.pairs = [dict(raw_cell_id="4", wavesurfer="MTH146_4_0042.h5")]
    window.queue.configure("alignment", [0])
    window.queue.next()
    monkeypatch.setattr(gui.VideoWindow, "session_ready", lambda bridge, session: bridge.set_busy(False))
    window.bridge.session_ready(object())
    assert window.queue.states[0] == "paused"


def test_real_example_sheet_and_two_cells_read_only():
    root = Path(__file__).resolve().parents[2] / "example"
    workbook = root / "MTH146_Recording.xlsx"
    if not workbook.is_file():
        pytest.skip("Local example workbook unavailable")
    stamp = (workbook.stat().st_size, workbook.stat().st_mtime_ns)
    rows = read_recording_sheet(workbook)
    assert len(rows) == 5
    assert rows[-1]["values"]["genotype"] == "Drd2-cre: +; YFP: +"
    assert rows[-1]["values"]["whole_cell_region_default"] == "DLS"
    assert rows[-1]["values"]["sheet_dose_mg_kg"] == 10
    assert (workbook.stat().st_size, workbook.stat().st_mtime_ns) == stamp
    expected = [("3", "0001-0031", "0032-0036", 107.567297), ("4", "0001-0033", "0034-0038", 49.096882)]
    for raw, char, opto, resistance in expected:
        path = root / "Data" / f"MTH146_{raw}_{char}.h5"
        char_data = read_recording(path, "characterization")
        cell = cell_from_characterization(raw, {path.stem: char_data}, "MSN", dict(whole_cell="DLS", lfp=None))
        assert cell["intrinsic_properties"]["membrane_resistance"]["mean_MOhm"] == pytest.approx(resistance, abs=1e-5)
        opto_path = root / "Data" / f"MTH146_{raw}_{opto}.h5"
        result = classify_optopatch({opto_path.stem: read_recording(opto_path, "optopatch")}, "MSN",
                                    rows[-1]["values"]["genotype"], "positive")
        assert result["status"] == "files_agree" and result["proposed_type"] in {"D1", "D2"}

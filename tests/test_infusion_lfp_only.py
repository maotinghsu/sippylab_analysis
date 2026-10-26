"""Unpatched recordings use real LFP/TTL inputs, never a fabricated Vm/cell."""
from copy import deepcopy
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QDialog, QMessageBox

from sippylab_analysis import infusion_gui as gui
from sippylab_analysis.infusion_alignment import build_aligned_session
from sippylab_analysis.infusion_dataset import (SCHEMA_VERSION, new_dataset, add_lfp_session,
    save_dataset, load_dataset, iter_sessions, get_session, dataset_with_edited_session, validate_dataset,
    validate_session)
from sippylab_analysis.infusion_intrinsic import read_recording, behavior_channels
from sippylab_analysis.infusion_saved_qc import SavedInfusionQC
from sippylab_analysis.infusion_signals import available_signals, waveform_sample_count
from sippylab_analysis.infusion_trimming import (apply_exclusions, analysis_view,
    available_scopes, recording_duration, validate_exclusions)
from sippylab_analysis.video_session import load_session
from test_infusion_workflow import acquisition, aligned_session, dataset_for
from test_infusion_batch import (app, window, wait_until, files, accepted_cells,
    mocked_characterization, accept_review)


def write_wave_surfer(path, channels=(0, 1, 2, 3), vm_active=False):
    """Small genuine HDF5 reader fixture: ADC counts -> native units -> uV."""
    units = [b"mV", b"mV", b"V", b"V"]
    scales = [.01, .1, 1., 1.]
    names, terminals = [b"Cell", b"LFP", b"Harp", b"Syringe"], [0, 2, 19, 17]
    active = [channel != 0 or vm_active for channel in channels]
    counts = np.asarray([np.full(200, [-200, 20, 5000, 3000][channel], dtype=np.int16)
                         for channel, enabled in zip(channels, active) if enabled])
    with h5py.File(path, "w") as handle:
        header = handle.create_group("header")
        header["VersionString"] = np.bytes_("0.982")
        header["NAIChannels"] = len(channels)
        header["AcquisitionSampleRate"] = 1000.
        header["AIChannelNames"] = np.asarray([names[n] for n in channels])
        header["AIChannelTerminalIDs"] = [terminals[n] for n in channels]
        header["AIChannelDeviceNames"] = np.asarray([b"Dev1"] * len(channels))
        header["AIChannelUnits"] = np.asarray([units[n] for n in channels])
        header["AIChannelScales"] = [scales[n] for n in channels]
        header["IsAIChannelActive"] = active
        header["AIScalingCoefficients"] = np.tile([0., .001], (sum(active), 1))
        sweep = handle.create_group("sweep_0001")
        sweep["analogScans"] = counts
        sweep["timestamp"] = 0.
    return path


@pytest.mark.parametrize("channels,vm_active,lfp_row", [
    ((0, 1, 2, 3), False, 0),  # Channel 1 disabled, rows shift left.
    ((0, 1, 2, 3), True, 1),   # Channel 1 acquired but unused; do not store it.
    ((1, 2, 3), False, 0),     # Channel 1 absent from configuration entirely.
    ((3, 0, 2, 1), False, 2),  # Recorded names resolve a reordered configured list.
])
def test_reader_maps_recorded_channels_and_does_not_create_vm(tmp_path, channels, vm_active, lfp_row):
    path = write_wave_surfer(tmp_path / "MTH146_LFP_0001.h5", channels, vm_active)
    stamp = path.stat().st_mtime_ns
    sweep = read_recording(path, "behavior", recording_mode="lfp_only")["sweeps"]["sweep_0001"]
    assert "vm_mV" not in sweep
    assert sweep["recording_mode"] == "lfp_only"
    np.testing.assert_allclose(sweep["lfp_uV"], 200.)
    np.testing.assert_allclose(sweep["do3_sync_V"], 5.)
    np.testing.assert_allclose(sweep["do2_syringe_V"], 3.)
    assert waveform_sample_count(sweep) == 200
    assert sweep["provenance"]["channel_map"]["lfp_uV"]["acquired_row"] == lfp_row
    assert sweep["provenance"]["channel_map"]["lfp_uV"]["terminal_id"] == 2
    assert sweep["provenance"]["channel_map"]["do3_sync_V"]["terminal_id"] == 19
    assert path.stat().st_mtime_ns == stamp


def test_patched_reader_still_requires_vm_and_keeps_its_units(tmp_path):
    path = write_wave_surfer(tmp_path / "MTH146_4_0042.h5", vm_active=True)
    sweep = read_recording(path, "behavior")["sweeps"]["sweep_0001"]
    np.testing.assert_allclose(sweep["vm_mV"], -20.)
    np.testing.assert_allclose(sweep["lfp_uV"], 200.)
    path = write_wave_surfer(tmp_path / "MTH146_LFP_0001.h5")
    with pytest.raises(ValueError, match="channel 1"):
        read_recording(path, "behavior")
    with pytest.raises(ValueError, match="only to behavior"):
        read_recording(path, "characterization", recording_mode="lfp_only")


def test_unnamed_full_header_uses_configured_order_not_daq_terminals(tmp_path):
    path = write_wave_surfer(tmp_path / "MTH146_LFP_0001.h5")
    with h5py.File(path, "r+") as handle:  # synthetic fixture only
        del handle["header/AIChannelNames"]
    sweep = read_recording(path, "behavior", recording_mode="lfp_only")["sweeps"]["sweep_0001"]
    np.testing.assert_allclose(sweep["lfp_uV"], 200.)
    assert sweep["provenance"]["channel_map"]["do3_sync_V"]["mapping_source"] == "configured_channel_order"


def test_reduced_unnamed_header_cannot_guess_signal_roles(tmp_path):
    path = write_wave_surfer(tmp_path / "MTH146_LFP_0001.h5", channels=(1, 2, 3))
    with h5py.File(path, "r+") as handle:
        del handle["header/AIChannelNames"]
    with pytest.raises(ValueError, match="reduced header must name"):
        read_recording(path, "behavior", recording_mode="lfp_only")


def test_real_behavior_logical_channels_are_not_sequential_terminals():
    path = Path(__file__).resolve().parents[2] / "example" / "Data" / "MTH146_4_0042.h5"
    if not path.is_file():
        pytest.skip("Local real behavior example unavailable")
    stamp = (path.stat().st_size, path.stat().st_mtime_ns)
    with h5py.File(path, "r") as handle:
        header = handle["header"]
        terminals = header["AIChannelTerminalIDs"][()].ravel()
        assert terminals.tolist() == [0., 2., 19., 17.]
        scales = header["AIChannelScales"][()].ravel()
        coefficients = header["AIScalingCoefficients"][()]
        key = next(name for name in handle if name.startswith("sweep_"))
        counts = handle[key]["analogScans"][:, :1000]
        native = np.asarray([np.polyval(coefficients[i, ::-1], counts[i]) / scales[i] for i in range(4)])
    with pytest.warns(RuntimeWarning, match="WaveSurfer file version"):
        recording = read_recording(path, "behavior")
    sweep = next(iter(recording["sweeps"].values()))
    for field, expected in (("vm_mV", native[0]), ("lfp_uV", native[1] * 1000),
                            ("do3_sync_V", native[2]), ("do2_syringe_V", native[3])):
        np.testing.assert_allclose(sweep[field][:1000], expected)
    assert sweep["provenance"]["channel_map"]["lfp_uV"]["channel"] == 2
    assert sweep["provenance"]["channel_map"]["lfp_uV"]["terminal_id"] == 2  # AI2, NOT AI1
    assert (path.stat().st_size, path.stat().st_mtime_ns) == stamp


@pytest.mark.parametrize("mutation,message", [
    ({"AIChannelNames": [b"LFP", b"Harp", b"Unknown"]}, "channel 4"),
    ({"AIChannelTerminalIDs": [1, 1, 3]}, "Ambiguous"),
    ({"AIChannelUnits": [b"mV", b"mV", b"V"]}, "must be volts"),
    ({"AIChannelScales": [.1, 0., 1.]}, "invalid calibration"),
    ({"IsAIChannelActive": [True, False, True]}, "rows do not match"),
])
def test_bad_channel_metadata_fails_instead_of_guessing(mutation, message):
    header = dict(AIChannelUnits=[b"mV", b"V", b"V"], AIChannelScales=[.1, 1., 1.],
                  AIChannelNames=[b"LFP", b"Harp", b"Syringe"],
                  AIChannelTerminalIDs=[2, 19, 17], IsAIChannelActive=[True, True, True])
    header.update(mutation)
    with pytest.raises(ValueError, match=message):
        behavior_channels(header, np.zeros((3, 10)), "lfp_only")


@pytest.mark.parametrize("unit,scale,native,expected_uV", [
    (b"mV", .1, .2, 200.), (b"uV", .0001, 200., 200.), (b"V", 1., .02, 200.),
])
def test_lfp_calibration_keeps_native_unit_and_legacy_gain_rules(unit, scale, native, expected_uV):
    header = dict(AIChannelUnits=[unit, b"V", b"V"], AIChannelScales=[scale, 1., 1.],
                  AIChannelNames=[b"LFP", b"Harp", b"Syringe"], AIChannelTerminalIDs=[2, 19, 17])
    values, _ = behavior_channels(header, np.asarray([[native], [5.], [3.]]), "lfp_only")
    np.testing.assert_allclose(values["lfp_uV"], expected_uV)


@pytest.fixture
def lfp_session(acquisition):
    ws = {key: value for key, value in acquisition["ws"].items() if key != "vm_mV"}
    ws["recording_mode"] = "lfp_only"
    ws["lfp_uV"] = 100 * np.sin(np.arange(len(ws["lfp_uV"])) / 30)
    metadata = dict(recording_mode="lfp_only", lfp_region="DLS", treatment="Cocaine", dose_mg_kg="10",
                    intrinsic_status="not_applicable_no_patch", source_recording_id="MTH146_LFP_0001",
                    source_pairing=dict(wavesurfer="MTH146_LFP_0001.h5", explicitly_confirmed=True))
    session = build_aligned_session(load_session(acquisition["video"]), acquisition["tracking"], ws,
                                    acquisition["do3"], metadata)
    session["alignment"]["QC_status"] = "accepted"
    return session


def exclusion(scope="lfp", start=3., end=6.):
    return dict(start_s=start, end_s=end, scope=scope, reason="LFP artifact")


def test_lfp_native_time_alignment_and_baseline_without_vm(lfp_session, acquisition):
    reference = aligned_session(acquisition)
    assert recording_duration(lfp_session) == 30.
    assert available_signals(lfp_session) == ("lfp", "pupil", "whisker", "face", "piezo")
    assert "vm_mV" not in analysis_view(lfp_session)["wavesurfer"]
    pd.testing.assert_frame_equal(lfp_session["video"]["cam0"]["frames"], reference["video"]["cam0"]["frames"])
    pd.testing.assert_frame_equal(lfp_session["video"]["cam0"]["metrics"], reference["video"]["cam0"]["metrics"])
    pd.testing.assert_frame_equal(lfp_session["piezo"]["samples"], reference["piezo"]["samples"])
    np.testing.assert_equal(lfp_session["alignment"]["clock_transforms"], reference["alignment"]["clock_transforms"])


@pytest.mark.parametrize("scope", ["lfp", "all"])
def test_lfp_trimming_only_masks_available_signals_and_preserves_raw(lfp_session, scope):
    native = deepcopy(lfp_session)
    result = apply_exclusions(lfp_session, [exclusion(scope)], reviewed=True)
    assert set(result["wavesurfer"]) == {"lfp_uV"}
    assert set(result["included_masks"]) == set(available_signals(lfp_session))
    assert result["sample_counts"]["lfp"]["user_excluded"] == 30000
    assert np.isnan(result["wavesurfer"]["lfp_uV"][30000:60000]).all()
    if scope == "lfp":
        pd.testing.assert_frame_equal(result["video_metrics"], native["video"]["cam0"]["metrics"])
        pd.testing.assert_frame_equal(result["piezo_samples"], native["piezo"]["samples"])
    else:
        assert result["sample_counts"]["piezo"]["user_excluded"] > 0
        assert result["baseline_statistics"]["piezo"] != native["piezo"]["baseline_statistics"]
    np.testing.assert_array_equal(lfp_session["wavesurfer"]["lfp_uV"], native["wavesurfer"]["lfp_uV"])
    pd.testing.assert_frame_equal(lfp_session["video"]["cam0"]["tracking"], native["video"]["cam0"]["tracking"])
    validate_exclusions(lfp_session)
    apply_exclusions(lfp_session, [], reviewed=True)
    np.testing.assert_array_equal(analysis_view(lfp_session)["wavesurfer"]["lfp_uV"], native["wavesurfer"]["lfp_uV"])


@pytest.mark.parametrize("scope", ["vm", "vm_lfp"])
def test_lfp_rejects_vm_exclusion_scopes(lfp_session, scope):
    assert list(available_scopes(lfp_session)) == ["lfp", "all"]
    with pytest.raises(ValueError, match="not applicable"):
        apply_exclusions(lfp_session, [exclusion(scope)])
    assert "analysis_data" not in lfp_session


@pytest.mark.parametrize("change,message", [
    ("vm", "must not contain a Vm"), ("short_ttl", "lengths differ"),
    ("no_lfp", "missing acquired signal"), ("region", "requires an LFP region"),
    ("cell", "raw cell ID"), ("ramps", "not applicable"),
])
def test_lfp_publication_guards(lfp_session, change, message):
    if change == "vm":
        lfp_session["wavesurfer"]["vm_mV"] = np.zeros(300000)
    elif change == "short_ttl":
        lfp_session["wavesurfer"]["do3_sync_V"] = lfp_session["wavesurfer"]["do3_sync_V"][:-1]
    elif change == "no_lfp":
        lfp_session["wavesurfer"].pop("lfp_uV")
    elif change == "region":
        lfp_session["metadata"]["lfp_region"] = None
    elif change == "cell":
        lfp_session["metadata"]["raw_cell_id"] = "4"
    else:
        lfp_session["ramps"] = {}
    with pytest.raises(ValueError, match=message):
        add_lfp_session(new_dataset("MTH146"), "LFP_0001", lfp_session)


@pytest.mark.parametrize("version", ["infusion_intermediate_v3", SCHEMA_VERSION])
def test_lfp_storage_empty_cells_and_header_only_intrinsics(lfp_session, tmp_path, version):
    dataset = new_dataset("MTH146")
    add_lfp_session(dataset, "LFP_0001", lfp_session)
    dataset["metadata"]["schema_version"] = version
    destination = save_dataset(dataset, tmp_path)
    restored = load_dataset(destination)
    assert restored["metadata"]["schema_version"] == version
    assert not restored["cells"]
    assert list(restored["lfp_sessions"]) == ["LFP_0001"]
    with h5py.File(destination) as handle:
        assert handle.attrs["schema_version"] == version
        group = handle["lfp_sessions/LFP_0001"]
        assert "vm_mV" not in group["wavesurfer"]
        assert "ramps" not in group and "intrinsic_properties" not in group
    assert pd.read_csv(destination.parent / "intrinsic_summary.csv").empty
    summary = pd.read_csv(destination.parent / "session_summary.csv")
    assert summary.recording_mode.tolist() == ["lfp_only"]
    assert summary.raw_cell_id.isna().all()
    assert summary.intrinsic_status.tolist() == ["not_applicable_no_patch"]
    with pytest.raises(ValueError, match="already exists"):
        add_lfp_session(dataset, "LFP_0001", lfp_session)


@pytest.mark.parametrize("version", ["infusion_intermediate_v3", SCHEMA_VERSION])
@pytest.mark.parametrize("mixed", [False, True])
def test_saved_lfp_schemas_load_directly_into_group_analysis(lfp_session, acquisition, tmp_path, version, mixed):
    from sippylab_analysis.infusion_group import read_catalog, analyze_datasets, GroupParameters
    lfp_session["metadata"]["recording_date"] = "2026-09-14"
    dataset = dataset_for(aligned_session(acquisition)) if mixed else new_dataset("MTH146")
    add_lfp_session(dataset, "LFP_0001", lfp_session)
    destination = save_dataset(dataset, tmp_path)
    # Represent a file written before the current schema was introduced.
    # Both schema markers must agree, exactly as in a real saved v3 file.
    with h5py.File(destination, "r+") as handle:
        handle.attrs["schema_version"] = version
        handle["metadata/schema_version"][()] = version
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    restored = load_dataset(destination)
    assert restored["metadata"]["schema_version"] == version
    assert len(restored["cells"]) == int(mixed)
    rows = [row for row in read_catalog([destination]) if row["recording_mode"] == "lfp_only"]
    assert len(rows) == 1 and rows[0]["schema"] == version
    result = analyze_datasets(rows, GroupParameters(pre_start_s=-10., post_end_s=12.,
                             lfp_filter_enabled=False), analysis_category="infusion")
    assert len(result["records"]) == 1 and not result["skipped"]
    assert set(result["records"][0]["signals"]) == {"lfp"}
    assert len(result["groups"]) == 1 and result["groups"][0]["signal"] == "lfp"
    assert result["groups"][0]["region"] == "DLS"
    assert len(result["groups"][0]["units"]) == 1
    pre = result["records"][0]["signals"]["lfp"]["windows"]["pre"]
    fs = lfp_session["wavesurfer"]["sampling_rate_hz"]
    values = lfp_session["wavesurfer"]["lfp_uV"]
    times = np.arange(len(values)) / fs
    onset = lfp_session["infusions"]["measured_WS"]["onset_s"][0]
    assert pre["mean"] == pytest.approx(values[(times >= onset - 10.) & (times < onset)].mean())
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("version", ["infusion_intermediate_v1", "infusion_intermediate_v2"])
def test_older_schemas_cannot_contain_lfp_only_sessions(lfp_session, version):
    dataset = new_dataset("MTH146")
    add_lfp_session(dataset, "LFP_0001", lfp_session)
    dataset["metadata"]["schema_version"] = version
    with pytest.raises(ValueError, match="LFP-only sessions require infusion_intermediate_v3"):
        validate_dataset(dataset)
    with pytest.raises(ValueError, match="LFP-only sessions require infusion_intermediate_v3"):
        validate_session(lfp_session, version)


def test_mixed_dataset_versioned_edit_preserves_both_recording_types(lfp_session, acquisition, tmp_path):
    dataset = dataset_for(aligned_session(acquisition))
    add_lfp_session(dataset, "LFP_0001", lfp_session)
    source = save_dataset(dataset, tmp_path)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    loaded = load_dataset(source)
    edited_session = dict(get_session(loaded, None, "LFP_0001"))
    apply_exclusions(edited_session, [exclusion()], reviewed=True)
    revised = dataset_with_edited_session(loaded, None, "LFP_0001", edited_session, source)
    assert "qc_exclusions" not in get_session(loaded, None, "LFP_0001")
    destination = save_dataset(revised, tmp_path)
    restored = load_dataset(destination)
    assert destination.parent.name == "run_002"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert len(list(iter_sessions(restored))) == 2
    np.testing.assert_equal(restored["cells"]["4"]["intrinsic_properties"], loaded["cells"]["4"]["intrinsic_properties"])
    assert len(pd.read_csv(destination.parent / "intrinsic_summary.csv")) == 1
    assert set(pd.read_csv(destination.parent / "session_summary.csv").recording_mode) == {"lfp_only", "vm_lfp"}
    # Editing the patched session also retains the unrelated LFP session.
    sid = next(iter(restored["cells"]["4"]["sessions"]))
    patched = dict(get_session(restored, "4", sid))
    apply_exclusions(patched, [exclusion("vm")], reviewed=True)
    edited = dataset_with_edited_session(restored, "4", sid, patched, destination)
    assert edited["lfp_sessions"] is restored["lfp_sessions"]
    validate_dataset(edited)


@pytest.mark.parametrize("version", ["infusion_intermediate_v1", "infusion_intermediate_v2"])
def test_legacy_files_without_mode_or_lfp_container_still_reopen(acquisition, tmp_path, version):
    dataset = dataset_for(aligned_session(acquisition))
    dataset.pop("lfp_sessions")
    dataset["metadata"]["schema_version"] = version
    session = next(iter(dataset["cells"]["4"]["sessions"].values()))
    session["metadata"].pop("recording_mode")
    if version.endswith("v2"):
        apply_exclusions(session, [exclusion()], reviewed=True)
    restored = load_dataset(save_dataset(dataset, tmp_path))
    assert len(list(iter_sessions(restored))) == 1
    assert "lfp_sessions" not in restored


def dispose(widget, app):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_lfp_qc_no_vm_plot_trim_selection_and_saved_revision(app, lfp_session, tmp_path, monkeypatch):
    dataset = new_dataset("MTH146")
    add_lfp_session(dataset, "LFP_0001", lfp_session)
    source = save_dataset(dataset, tmp_path)
    video = lfp_session["video"]["cam0"]["source_paths"]["local_video"]
    qc = SavedInfusionQC(dataset, None, "LFP_0001", source, video)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    try:
        qc.show()
        app.processEvents()
        assert set(qc.plots) == {"lfp", "pupil", "whisker", "face", "piezo"}
        assert qc.selection_signal == "lfp"
        assert qc.trim_editor.scope.currentData() == "lfp"
        assert qc.trim_editor.scope.count() == 2
        qc.edit_exclusions_button.setChecked(True)
        qc.trim_editor.select_region.setChecked(True)
        assert qc.selection.isVisible()
        qc.trim_editor.reason.setText("LFP artifact")
        qc.trim_editor.set_selection(3, 6)
        qc.trim_editor.add_interval()
        assert qc.trim_editor.apply()
        qc.trim_editor.raw_overlay.setChecked(True)
        qc.units.setCurrentIndex(1)
        qc.seek(25)
        assert "vm" not in qc.raw_exclusion_curves
        assert "vm" not in qc.ttl_text.toPlainText().split("QC exclusions:")[-1]
        app.processEvents()
        assert qc.grab().save(str(tmp_path / "lfp_only_qc.png"))
        qc.save_revision(tmp_path)
        wait_until(app, lambda: not qc.saving_revision, timeout=30)
        assert qc.source_path.parent.name == "run_002"
        assert not qc.has_unsaved_exclusions()
        assert "qc_exclusions" not in get_session(dataset, None, "LFP_0001")
        assert not load_dataset(qc.source_path)["cells"]
    finally:
        dispose(qc, app)


def confirm_lfp_pair(window, app, acquisition, row=0):
    dialog = gui.PairingDialog(window.dataset["cells"], "MTH146", window, window.pairs[row])
    try:
        assert not dialog.cell.isEnabled() and dialog.ramp_box.isHidden()
        dialog.video.setText(str(acquisition["video"].parent))
        dialog.infer_info()
        dialog.lfp.setText("DLS")
        dialog.confirmed.setChecked(True)
        dialog.confirm()
        assert dialog.result() == QDialog.Accepted
        window.confirm_pair(row, dialog.pair)
    finally:
        dispose(dialog, app)


def test_lfp_queue_skips_patch_and_resumes_qc_without_retracking(window, app, acquisition, tmp_path, monkeypatch):
    window.mouse.setText("MTH146")
    paths = files(tmp_path, "MTH146_LFP_0001.h5")
    window.add_lfp_paths(paths)
    confirm_lfp_pair(window, app, acquisition)
    assert not window.dataset["cells"] and not window.roster
    assert window.pairs[0]["raw_cell_id"] is None
    assert window.pairs[0]["ramp_status"]["pre"] == "not_applicable"
    window.start_ramps()
    assert window.tabs.currentIndex() == 5 and not window.queue.running
    window.output.setText(str(tmp_path / "output"))
    read_modes, tracking_calls = [], []
    def read(path, kind, *, recording_mode):
        read_modes.append(recording_mode)
        ws = deepcopy(acquisition["ws"])
        ws.pop("vm_mV")
        ws["recording_mode"] = recording_mode
        return dict(sweeps={"s": ws}, clock_at_run_start=np.array([]))
    def track():
        tracking_calls.append(True)
        window.bridge.tracking_ready.emit((load_session(acquisition["video"]), acquisition["tracking"], {}))
    monkeypatch.setattr(gui, "read_recording", read)
    monkeypatch.setattr(window.bridge, "start", track)
    window.start_alignment()
    wait_until(app, lambda: bool(window.bridge.qc_windows) or bool(window.test_errors))
    assert not window.test_errors
    assert read_modes == ["lfp_only"]
    session = window.pending["aligned_session"]
    assert "ramps" not in window.pending
    window.bridge.qc_windows[-1].close()
    assert window.queue.states[0] == "paused"
    window.continue_queue()
    assert window.pending["aligned_session"] is session
    assert tracking_calls == [True]
    window.bridge.qc_windows[-1].accept_qc()
    wait_until(app, lambda: window.queue.complete or bool(window.test_errors))
    assert not window.test_errors
    assert len(window.dataset["lfp_sessions"]) == 1 and not window.dataset["cells"]
    validate_dataset(window.dataset)


def test_add_cells_after_lfp_keeps_the_same_mouse_dataset(window, app, lfp_session, tmp_path, monkeypatch):
    window.mouse.setText("MTH146")
    window.add_lfp_paths(files(tmp_path, "MTH146_LFP_0001.h5"))
    add_lfp_session(window.dataset, "LFP_0001", lfp_session)
    original = window.dataset
    monkeypatch.setattr(gui, "prepare_characterization", mocked_characterization)
    monkeypatch.setattr(gui, "reviewed", accept_review)
    window.char_files.setPlainText(files(tmp_path, "MTH146_4_0001.h5")[0])
    window.load_cells()
    wait_until(app, lambda: window.queue.complete or bool(window.test_errors))
    assert not window.test_errors
    assert window.dataset is original
    assert get_session(window.dataset, None, "LFP_0001") is lfp_session
    assert set(window.dataset["cells"]) == {"4"}


def test_add_lfp_after_cells_preserves_roster_and_rejects_wrong_mouse_or_duplicates(window, tmp_path):
    accepted_cells(window)
    original = window.dataset["cells"]["4"]
    path = files(tmp_path, "MTH146_LFP_0001.h5")[0]
    window.add_lfp_paths([path])
    assert window.dataset["cells"]["4"] is original and set(window.roster) == {"3", "4"}
    with pytest.raises(ValueError, match="already has a pairing"):
        window.add_lfp_paths([path])
    with pytest.raises(ValueError, match="MTH146"):
        window.add_lfp_paths(files(tmp_path, "MTH147_LFP_0001.h5"))
    assert len(window.pairs) == 1


def test_patched_pairing_still_requires_characterization_and_own_opto(window, tmp_path):
    window.mouse.setText("MTH146")
    window.add_lfp_paths(files(tmp_path, "MTH146_LFP_0001.h5"))
    path = files(tmp_path, "MTH146_4_0042.h5")[0]
    with pytest.raises(ValueError, match="accepted characterization"):
        window.add_behavior_paths([path])
    accepted_cells(window)
    window.roster["4"]["optopatch_status"] = "pending"
    with pytest.raises(ValueError, match="Optopatch"):
        window.add_behavior_paths([path])
    # An unrelated unpaired cell waiting for Optopatch does not block cell 4.
    window.roster["4"]["optopatch_status"] = "accepted"
    window.roster["3"]["optopatch_status"] = "pending"
    window.add_behavior_paths([path])
    assert window.pairs[-1]["recording_mode"] == "vm_lfp"

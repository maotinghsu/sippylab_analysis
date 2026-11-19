"""Scientific/timebase and GUI contracts for the standalone video workflow."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QTimer, QProcess, QThread, QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QDialog
from PyQt5.QtGui import QFont, QFontDatabase

from sippylab_analysis.video_session import (
    BODY_PARTS, RISE, FALL, load_session, validate_tracking, analyze_session,
    baseline_z, ttl_mask, save_result, tracking_candidates, atomic_json,
)
from sippylab_analysis.video_gui import (
    VideoQC, VideoWindow, ModeDialog, SafeZonesDialog, frame_at_time, infusion_label,
)


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    # Windows' offscreen Qt platform has no system font database.
    if not QFontDatabase().families():
        import matplotlib
        QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
        application.setFont(QFont("DejaVu Sans", 10))
    return application


@pytest.fixture
def recording(tmp_path):
    folder = tmp_path / "Mouse session"
    folder.mkdir()
    video = folder / "Mouse session_cam0.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20., (80, 60))
    assert writer.isOpened()
    for i in range(40):
        writer.write(np.full((60, 80, 3), i * 5, np.uint8))
    writer.release()
    camera_ns = np.arange(40, dtype=np.int64) * 50_000_000
    camera_ns[20:] += 100_000_000  # two missed acquisitions; saved indices stay continuous
    host = 1.2 + camera_ns / 1e9
    host[10] += .035  # host jitter, not a camera-clock gap
    pd.DataFrame(dict(frame_index=np.arange(40), host_elapsed_s=host,
                      camera_timestamp_ns=camera_ns + 781898065231808)).to_csv(
                          folder / "VideoTimestamps_cam0.csv", index=False)
    pd.DataFrame({RISE: [2., 2.8], FALL: [2.25, 2.95]}).to_csv(folder / "DO2Pulses.csv", index=False)
    piezo_t = np.arange(.3, 3.5, .001)
    pd.DataFrame(dict(harp_elapsed_s=piezo_t, voltage_v=np.sin(piezo_t * 3))).to_csv(
        folder / "PiezoTrace.csv", index=False)
    pd.DataFrame(dict(pulse_index=np.arange(42), harp_elapsed_s=1.2 + np.arange(42) * .05)).to_csv(
        folder / "CameraPulses_cam0.csv", index=False)
    (folder / "recording_summary.json").write_text(json.dumps({"cameras": {"0": {"dropped": 0, "saved": 40}}}))
    return video


def predictions(n=40):
    columns = pd.MultiIndex.from_product([["model"], BODY_PARTS, ["x", "y", "likelihood"]])
    data = pd.DataFrame(0., index=np.arange(n), columns=columns)
    for i, bp in enumerate(BODY_PARTS):
        data[("model", bp, "x")] = 15 + i * 5 + np.sin(np.arange(n) / 3 + i)
        data[("model", bp, "y")] = 20 + i + np.cos(np.arange(n) / 7)
        data[("model", bp, "likelihood")] = .95
    for bp in BODY_PARTS[:4]:
        data.loc[5:7, ("model", bp, "likelihood")] = .05
        data.loc[5:7, ("model", bp, "x")] = np.nan
    return data


def test_audit_distinguishes_host_jitter_from_acquisition_gaps(recording):
    session = load_session(recording)
    assert session.report["decoded_frames"] == 40
    assert len(session.report["camera"]["gaps"]) == 1
    assert session.report["camera"]["gaps"][0]["estimated_missing"] == 2
    assert session.report["camera"]["frame_index_source"] == "recorded"
    assert session.report["camera_pulses"]["index_discontinuities"] == 0
    assert session.report["host"]["long_interval_count"] == 2
    assert session.frames.host_elapsed_s.iloc[0] == pytest.approx(1.2)
    assert any("zero drops" in w for w in session.report["warnings"])


def test_missing_optional_indices_use_saved_frame_order(recording):
    frame_path = recording.parent / "VideoTimestamps_cam0.csv"
    pulse_path = recording.parent / "CameraPulses_cam0.csv"
    pd.read_csv(frame_path).drop(columns="frame_index").to_csv(frame_path, index=False)
    pd.read_csv(pulse_path).drop(columns="pulse_index").to_csv(pulse_path, index=False)

    session = load_session(recording)
    assert np.array_equal(session.frames.frame_index.to_numpy(), np.arange(40))
    assert session.report["camera"]["frame_index_source"] == "row_order"
    assert session.report["camera"]["gaps"][0]["estimated_missing"] == 2
    assert session.report["camera_pulses"]["count"] == 42
    assert session.report["camera_pulses"]["index_discontinuities"] is None
    assert np.array_equal(analyze_session(session, predictions()).metrics.frame_index, np.arange(40))


@pytest.mark.parametrize("missing_column", ["host_elapsed_s", "camera_timestamp_ns"])
def test_recorded_clocks_remain_required_without_frame_index(recording, missing_column):
    path = recording.parent / "VideoTimestamps_cam0.csv"
    pd.read_csv(path).drop(columns=["frame_index", missing_column]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"missing columns.*{missing_column}"):
        load_session(recording)


@pytest.mark.parametrize("camera_has_gap", [False, True])
def test_missing_frame_detection_ignores_pc_jitter(recording, camera_has_gap):
    path = recording.parent / "VideoTimestamps_cam0.csv"
    frames = pd.read_csv(path)
    if not camera_has_gap:
        frames["camera_timestamp_ns"] = 781898065231808 + np.arange(len(frames)) * 50_000_000
    frames["host_elapsed_s"] = 1.2 + np.arange(len(frames)) * .05
    frames.to_csv(path, index=False)
    without_jitter = load_session(recording).report

    # Change ONLY the PC clock, introducing many long intervals but keeping it ordered.
    frames.loc[frames.index % 3 == 1, "host_elapsed_s"] += .035
    frames.to_csv(path, index=False)
    with_jitter = load_session(recording).report
    assert with_jitter["host"]["long_interval_count"] > without_jitter["host"]["long_interval_count"]
    assert with_jitter["camera"]["timestamp_column"] == "camera_timestamp_ns"
    assert len(with_jitter["camera"]["gaps"]) == int(camera_has_gap)
    # Only the plotted host positions may change; camera detection/estimates must not.
    for report in (without_jitter, with_jitter):
        for gap in report["camera"]["gaps"]:
            gap.pop("host_start_s")
            gap.pop("host_end_s")
    assert with_jitter["camera"] == without_jitter["camera"]


def test_frame_mismatch_and_bad_indices_stop(recording):
    path = recording.parent / "VideoTimestamps_cam0.csv"
    data = pd.read_csv(path)
    data.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Frame mismatch"):
        load_session(recording)
    data.loc[10, "frame_index"] = 9
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="consecutive"):
        load_session(recording)


def test_nonmonotonic_timestamp_stops(recording):
    path = recording.parent / "VideoTimestamps_cam0.csv"
    data = pd.read_csv(path)
    data.loc[10, "host_elapsed_s"] = data.loc[9, "host_elapsed_s"]
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="strictly increasing"):
        load_session(recording)


@pytest.mark.parametrize("pulse_index", [False, True])
def test_exact_harp_replays_preserve_native_data_and_audit(recording, tmp_path, pulse_index):
    piezo_path = recording.parent / "PiezoTrace.csv"
    pulse_path = recording.parent / "CameraPulses_cam0.csv"
    native = pd.read_csv(piezo_path)
    pulses = pd.read_csv(pulse_path)
    if not pulse_index:
        pulses = pulses.drop(columns="pulse_index")
    # Reproduce a replay of the preceding 316 piezo samples and camera pulses.
    replay = pd.concat([native.iloc[:1000], native.iloc[684:1000], native.iloc[1000:]], ignore_index=True)
    replay.to_csv(piezo_path, index=False)
    pd.concat([pulses.iloc[:20], pulses.iloc[17:20], pulses.iloc[20:]], ignore_index=True).to_csv(
        pulse_path, index=False)
    original_bytes = {path: path.read_bytes() for path in (piezo_path, pulse_path)}
    log = []
    session = load_session(recording, log.append)
    pd.testing.assert_frame_equal(session.piezo[native.columns], pd.read_csv(piezo_path).iloc[
        np.r_[np.arange(1000), np.arange(1316, len(replay))]].reset_index(drop=True))
    np.testing.assert_allclose(session.piezo.harp_elapsed_s, native.harp_elapsed_s, rtol=0, atol=1e-15)
    np.testing.assert_allclose(session.piezo.voltage_v, native.voltage_v, rtol=0, atol=1e-15)
    audit = session.report["piezo"]
    assert audit["source_count"] == len(native) + 316
    assert audit["count"] == len(native)
    assert audit["removed_duplicate_count"] == 316
    assert audit["duplicate_csv_line_ranges"] == [dict(
        first_csv_line=1002, last_csv_line=1317, retained_first_csv_line=686, retained_last_csv_line=1001)]
    assert session.piezo.source_csv_line.iloc[1000] == 1318
    pulse_audit = session.report["camera_pulses"]
    assert pulse_audit["count"] == len(pulses)
    assert pulse_audit["removed_duplicate_count"] == 3
    assert pulse_audit["index_discontinuities"] == (0 if pulse_index else None)
    assert sum("exact duplicate Harp rows" in message for message in log) == 2
    assert sum("exact duplicate Harp rows" in message for message in session.report["warnings"]) == 2
    result = analyze_session(session, predictions())
    expected = native.loc[native.harp_elapsed_s < 2., "voltage_v"]
    assert result.baseline["piezo"]["n"] == len(expected)
    assert result.baseline["piezo"]["mean"] == pytest.approx(expected.mean())
    assert result.baseline["piezo"]["std"] == pytest.approx(expected.std(ddof=0))
    output = save_result(result, tmp_path / "repaired", tmp_path / "tracking.h5", {})
    assert json.loads((output / "timing_qc.json").read_text())["piezo"] == audit
    assert "source_csv_line" in pd.read_csv(output / "piezo.csv")
    assert all(path.read_bytes() == content for path, content in original_bytes.items())


@pytest.mark.parametrize("fault", ["conflicting_voltage", "out_of_order", "reset", "nonfinite", "extra_column"])
def test_ambiguous_piezo_timestamps_still_stop(recording, fault):
    path = recording.parent / "PiezoTrace.csv"
    data = pd.read_csv(path)
    if fault == "conflicting_voltage":
        data.loc[10, "harp_elapsed_s"] = data.loc[9, "harp_elapsed_s"]
        data.loc[10, "voltage_v"] = data.loc[9, "voltage_v"] + 1
    elif fault == "out_of_order":
        data.iloc[[9, 10]] = data.iloc[[10, 9]].to_numpy()
    elif fault == "reset":
        data.loc[10:, "harp_elapsed_s"] -= 10.
    elif fault == "nonfinite":
        data.loc[10, "harp_elapsed_s"] = np.nan
    else:
        data["sample_tag"] = np.arange(len(data))
        data.loc[10, ["harp_elapsed_s", "voltage_v"]] = data.loc[9, ["harp_elapsed_s", "voltage_v"]].to_numpy()
    # Even if a separate exact replay is recoverable, the unresolved fault stops.
    data = pd.concat([data.iloc[:5], data.iloc[3:5], data.iloc[5:]], ignore_index=True)
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="PiezoTrace.csv.*Only exact duplicate rows") as error:
        load_session(recording)
    if fault != "nonfinite":
        assert "unresolved CSV lines 13 and 14" in str(error.value)


def test_conflicting_camera_pulse_metadata_stops(recording):
    path = recording.parent / "CameraPulses_cam0.csv"
    data = pd.read_csv(path)
    data.loc[10, "harp_elapsed_s"] = data.loc[9, "harp_elapsed_s"]
    # A different recorded pulse_index prevents treating this as an exact replay.
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="CameraPulses_cam0.csv.*strictly increasing"):
        load_session(recording)


def test_harp_replay_audit_reconstructs_multiple_source_blocks(recording):
    from sippylab_analysis.video_session import _read_harp_csv
    path = recording.parent / "PiezoTrace.csv"
    data = pd.read_csv(path)
    replay = pd.concat([data.iloc[:20], data.iloc[10:20], data.iloc[20:30], data.iloc[25:28],
                        data.iloc[28:30], data.iloc[29:30], data.iloc[30:]], ignore_index=True)
    replay.to_csv(path, index=False)
    source = pd.read_csv(path)
    samples, audit = _read_harp_csv(path, ["harp_elapsed_s", "voltage_v"], "Piezo clock")
    reconstructed = samples.set_index("source_csv_line").reindex(np.arange(2, len(source) + 2))
    for block in audit["duplicate_csv_line_ranges"]:
        duplicate_lines = np.arange(block["first_csv_line"], block["last_csv_line"] + 1)
        retained_lines = np.arange(block["retained_first_csv_line"], block["retained_last_csv_line"] + 1)
        reconstructed.loc[duplicate_lines] = reconstructed.loc[retained_lines].to_numpy()
    pd.testing.assert_frame_equal(reconstructed.reset_index(drop=True), source)
    assert audit["removed_duplicate_count"] == 16
    assert len(audit["duplicate_csv_line_ranges"]) == 3


def test_baseline_uses_first_infusion_and_finite_samples(recording, tmp_path):
    session = load_session(recording)
    tracking = predictions()
    path = tmp_path / "tracking.h5"
    tracking.to_hdf(path, key="df_with_missing")
    result = analyze_session(session, validate_tracking(path, session))
    assert result.metrics.loc[5:7, "pupil_z"].isna().all()
    assert np.isnan(result.metrics.loc[20, "whisker_px"])
    assert np.isnan(result.metrics.loc[0, "face_px"])
    baseline = result.metrics.loc[result.metrics.host_elapsed_s < 2., "pupil_z"].dropna()
    assert baseline.mean() == pytest.approx(0., abs=1e-12)
    assert baseline.std(ddof=0) == pytest.approx(1.)
    assert result.baseline["pupil"]["onset_s"] == 2.
    assert len(result.piezo) == len(session.piezo)
    output = tmp_path / "analyzed"
    run = save_result(result, output, path, {})
    assert (run / "complete.json").exists()
    assert len(pd.read_csv(run / "frames.csv")) == 40
    assert len(pd.read_csv(run / "piezo.csv")) == len(session.piezo)


def test_baseline_unavailable_and_half_open_ttl():
    for values, onset in (([1, 1, 2], 2), ([np.nan, np.nan, 1], 2), ([1, 2, 3], None)):
        normalized, meta = baseline_z(values, [0, 1, 2], onset)
        assert np.isnan(normalized).all()
        assert not meta["available"]
    pulses = pd.DataFrame({RISE: [2., 4.], FALL: [3., 5.]})
    assert ttl_mask(np.array([1.9, 2., 3., 4., 5.]), pulses).tolist() == [False, True, False, True, False]
    assert "TTL ON" in infusion_label(2., pulses)
    assert "TTL OFF" in infusion_label(3., pulses)


def test_tracking_shape_and_completed_cache(recording, tmp_path):
    session = load_session(recording)
    output = tmp_path / "output"
    complete = output / "tracking" / "valid"
    complete.mkdir(parents=True)
    path = complete / "cleaned.h5"
    predictions().to_hdf(path, key="df_with_missing")
    metadata = dict(video_identity=session.identity, cleaned_file="cleaned.h5")
    atomic_json(complete / "complete.json", metadata)
    incomplete = output / "tracking" / "incomplete"
    incomplete.mkdir()
    predictions().to_hdf(incomplete / "cleaned.h5", key="df_with_missing")
    candidates, problems = tracking_candidates(output, session)
    assert not problems
    assert [candidate[0] for candidate in candidates] == [path]
    validate_tracking(path, session)
    predictions(39).to_hdf(path, key="df_with_missing", mode="w")
    with pytest.raises(ValueError, match="frame mismatch"):
        validate_tracking(path, session)
    data = predictions().drop(columns=[("model", "face_2", "x")])
    data.to_hdf(path, key="df_with_missing", mode="w")
    with pytest.raises(ValueError, match="missing required"):
        validate_tracking(path, session)


def test_cancellation_does_not_publish_results(recording, tmp_path):
    with pytest.raises(InterruptedError):
        load_session(recording, cancel=lambda: True)
    result = analyze_session(load_session(recording), predictions())
    output = tmp_path / "cancelled"
    with pytest.raises(InterruptedError):
        save_result(result, output, tmp_path / "x.h5", {}, cancel=lambda: True)
    assert not list(output.rglob("complete.json"))
    assert not (output / "latest_analysis.json").exists()


def test_qc_layout_frame_mapping_and_overlay(app, recording, tmp_path):
    import pyqtgraph as pg
    from PyQt5.QtCore import Qt

    result = analyze_session(load_session(recording), predictions())
    qc = VideoQC(result)
    qc.show()
    app.processEvents()
    assert qc.top.count() == 3
    assert qc.bottom.count() == 2
    assert qc.top.widget(0) is qc.plots["pupil"]
    assert qc.top.widget(1) is qc.plots["whisker"]
    assert qc.top.widget(2) is qc.plots["face"]
    assert qc.bottom.widget(0) is qc.plots["piezo"]
    assert qc.overlay_legend.isVisible()
    for meaning in ("Yellow dashed boundaries", "camera timing gap", "possible missing frames",
                    "camera_timestamp_ns", "not PC jitter",
                    "Solid yellow line", "current video frame time", "infusion TTL ON", "eye closed"):
        assert meaning in qc.overlay_legend.text()
    gap_regions = [item for item in qc.plots["pupil"].items()
                   if isinstance(item, pg.LinearRegionItem) and "Camera timing gap" in item.toolTip()]
    assert len(gap_regions) == len(result.session.report["camera"]["gaps"]) == 1
    assert all(line.pen.style() == Qt.DashLine for line in gap_regions[0].lines)
    assert all(line.pen.style() == Qt.SolidLine for line in qc.playheads.values())
    qc.seek(16)
    assert qc.frame == 16
    assert "TTL ON" in qc.ttl_text.toPlainText()
    assert all(line.value() == qc.times[16] for line in qc.playheads.values())
    assert float(qc.video_image.image.mean()) == pytest.approx(80, abs=3)
    qc.step(-1)
    assert qc.frame == 15
    qc.units.setCurrentIndex(1)
    app.processEvents()
    qc.plots["pupil"].setXRange(1.4, 2.7, padding=0)
    app.processEvents()
    for name in ("whisker", "face", "piezo"):
        assert qc.plots[name].viewRange()[0] == pytest.approx([1.4, 2.7], abs=.05)
    assert frame_at_time(qc.times, qc.times[20] - .01) == 19
    screenshot = Path(__file__).resolve().parents[1] / ".pytest_video_qc.png"
    assert qc.grab().save(str(screenshot))
    qc.close()
    assert not qc.cap.isOpened()


def test_mode_roi_and_folder_cancellation(app, recording, monkeypatch):
    dialog = ModeDialog()
    dialog.choose("wavesurfer")
    assert dialog.mode == "wavesurfer" and dialog.result() == QDialog.Accepted
    zones = SafeZonesDialog(recording)
    zones.roi.setPos((10, 5))
    zones.roi.setSize((30, 20))
    zones.use_box()
    zones.skip_zone()
    zones.use_box()
    assert zones.result() == QDialog.Accepted
    assert zones.bounds == {"Pupil": dict(x_min=10, x_max=40, y_min=5, y_max=25),
                            "Whisker": dict(x_min=10, x_max=40, y_min=5, y_max=25)}
    window = VideoWindow()
    monkeypatch.setattr("sippylab_analysis.video_gui.QFileDialog.getExistingDirectory", lambda *a: "")
    window.start()
    assert not window.busy
    window.close()


def test_gui_reuses_tracking_without_dlc_and_reopens(app, recording, tmp_path, monkeypatch):
    session = load_session(recording)
    output = tmp_path / "saved" / recording.parent.name
    track_dir = output / "tracking" / "existing"
    track_dir.mkdir(parents=True)
    predictions().to_hdf(track_dir / "cleaned.h5", key="df_with_missing")
    atomic_json(track_dir / "complete.json", dict(video_identity=session.identity, cleaned_file="cleaned.h5"))
    window = VideoWindow()
    window.dlc_python.setText(str(tmp_path / "missing_dlc_python.exe"))
    window.model_config.setText(str(tmp_path / "missing_model.yaml"))
    window.output_dir = output
    window.preview.setChecked(False)
    window.set_busy(True)
    monkeypatch.setattr(window, "new_tracking", lambda: pytest.fail("Should reuse completed tracking"))
    monkeypatch.setattr(window, "require_dlc", lambda *a: pytest.fail("Saved tracking must not check DLC"))
    errors = []
    monkeypatch.setattr(window, "failed", errors.append)
    window.session_ready(session)
    deadline = __import__("time").monotonic() + 15
    while window.jobs and __import__("time").monotonic() < deadline:
        app.processEvents()
        QThread.msleep(5)
    assert not errors
    assert window.result is not None and not window.busy
    window.show_qc()
    app.processEvents()
    assert len(window.qc_windows) == 1
    window.close()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not window.qc_windows


def test_failed_qc_releases_local_cache(app, recording, tmp_path, monkeypatch):
    from sippylab_analysis.video_storage import cache_lock

    window = VideoWindow()
    window.result = analyze_session(load_session(recording), predictions())
    cache = tmp_path / "cache"
    cache.mkdir()
    window.result.session.cache_dir = cache
    errors = []
    monkeypatch.setattr(window, "failed", errors.append)

    def broken_viewer(*args):
        raise ValueError("Cannot open local video")

    monkeypatch.setattr("sippylab_analysis.video_gui.VideoQC", broken_viewer)
    window.show_qc()
    assert errors and "Cannot open local video" in errors[0]
    assert window.qc_cache_context is None
    with cache_lock(cache):
        pass  # No orphaned QC lock blocks later tracking or cleanup.
    window.close()


def test_declining_retraining_does_not_launch_dlc(app, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox

    window = VideoWindow()
    window.set_busy(True)
    monkeypatch.setattr("sippylab_analysis.video_gui.QMessageBox.question",
                        lambda *args: QMessageBox.No)
    monkeypatch.setattr(window, "launch_worker",
                        lambda *args: pytest.fail("Retraining needs explicit confirmation"))
    window.offer_retraining()
    assert not window.busy and window.process is None
    assert "Retraining skipped" in window.log_view.toPlainText()
    window.close()


def test_pupil_default_likelihood_per_point_masking_and_membrane_geometry_rescue(app, recording):
    from sippylab_analysis.dlc_kinematics import (
        PUPIL_CLOSE_P,
        PUPIL_AXIS_RATIO_THRESH,
        compute_pupil_diameter,
    )
    from sippylab_analysis.video_gui import RefinementOptionsDialog

    assert PUPIL_CLOSE_P == pytest.approx(0.5)
    assert PUPIL_AXIS_RATIO_THRESH == pytest.approx(0.80)

    track = predictions(40)
    # Frame 10: vertical axis = 20 px, horizontal axis compressed to 10 px by nictitating membrane
    track.loc[10, ("model", "Pupil_up", "x")] = 30.0
    track.loc[10, ("model", "Pupil_up", "y")] = 10.0
    track.loc[10, ("model", "Pupil_down", "x")] = 30.0
    track.loc[10, ("model", "Pupil_down", "y")] = 30.0
    track.loc[10, ("model", "Pupil_left", "x")] = 25.0
    track.loc[10, ("model", "Pupil_left", "y")] = 20.0
    track.loc[10, ("model", "Pupil_right", "x")] = 35.0
    track.loc[10, ("model", "Pupil_right", "y")] = 20.0
    for bp in BODY_PARTS[:4]:
        track.loc[10, ("model", bp, "likelihood")] = 0.85

    # Frame 11: Pupil_left has low likelihood (0.30 < 0.50) with corrupted x=0, other 3 points valid (0.90)
    track.loc[11, ("model", "Pupil_up", "x")] = 30.0
    track.loc[11, ("model", "Pupil_up", "y")] = 10.0
    track.loc[11, ("model", "Pupil_down", "x")] = 30.0
    track.loc[11, ("model", "Pupil_down", "y")] = 30.0
    track.loc[11, ("model", "Pupil_left", "x")] = 0.0
    track.loc[11, ("model", "Pupil_left", "y")] = 20.0
    track.loc[11, ("model", "Pupil_left", "likelihood")] = 0.30
    track.loc[11, ("model", "Pupil_right", "x")] = 40.0
    track.loc[11, ("model", "Pupil_right", "y")] = 20.0
    for bp in ("Pupil_up", "Pupil_down", "Pupil_right"):
        track.loc[11, ("model", bp, "likelihood")] = 0.90

    rescued = compute_pupil_diameter(track, p_thresh=0.5, geometry_fix=True, axis_ratio_thresh=0.80)
    unrescued = compute_pupil_diameter(track, p_thresh=0.5, geometry_fix=False, axis_ratio_thresh=0.80)
    assert bool(rescued["axis_mismatch"][10]) is True
    assert rescued["diameter"][10] == pytest.approx(20.0)
    assert unrescued["diameter"][10] == pytest.approx(15.0)
    # Frame 11 falls back to vertical axis (20.0) at p_thresh=0.5 because Pupil_left is masked out
    assert not bool(rescued["eye_closed"][11])
    assert rescued["diameter"][11] == pytest.approx(20.0)

    session = load_session(recording)
    result = analyze_session(session, track)
    qc = VideoQC(result)
    try:
        qc.units.setCurrentIndex(1)  # Raw units (pixels)
        qc.seek(11)
        # At p_thresh=0.50, Pupil_left (lik=0.30) is hidden on the video frame -> 3 pupil + 1 whisker + 1 face = 5 spots
        assert len(qc.scatter.data) == 5
        qc.toggle_mark_current_frame()
        assert qc.marked_refinement_frames == [11]
        # Lowering p_thresh to 0.20 includes Pupil_left (lik=0.30) -> 6 spots
        qc.apply_pupil_settings(dict(pupil_close_p=0.20, pupil_geometry_fix=False, pupil_axis_ratio_thresh=0.80))
        assert len(qc.scatter.data) == 6
        assert qc.result.metrics.loc[10, "pupil_px"] == pytest.approx(15.0)
        qc.apply_pupil_settings(dict(pupil_close_p=0.50, pupil_geometry_fix=True, pupil_axis_ratio_thresh=0.80))
        assert qc.result.metrics.loc[10, "pupil_px"] == pytest.approx(20.0)

        dlg = RefinementOptionsDialog(marked_frames=qc.marked_refinement_frames, pupil_close_p=0.50)
        opts = dlg.read_options()
        assert opts["outlieralgorithm"] == "manual"
        assert opts["frames"] == "11"
        dlg.close()
    finally:
        qc.close()

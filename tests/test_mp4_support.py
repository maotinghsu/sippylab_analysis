"""Tests for .mp4 video support across loading, PairingDialog, QC seek, and DLC workers."""
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from PyQt5.QtWidgets import QMessageBox

from sippylab_analysis import infusion_gui as gui
from sippylab_analysis.video_session import load_session
from sippylab_analysis.video_storage import (
    VIDEO_EXTENSIONS,
    _io_path,
    file_digest,
    find_cam0_videos,
    is_cam0_video,
    video_file_filter,
)
from test_video_session import app, predictions


def _write_mp4_session(folder: Path, stem: str, n_frames: int = 10) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    video_path = folder / f"{stem}_cam0.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (64, 48),
    )
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((48, 64, 3), fill_value=20 + (i * 15) % 200, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    ts_ns = np.arange(n_frames, dtype=np.int64) * 50_000_000 + 1_000_000_000
    host_s = np.arange(n_frames, dtype=float) * 0.05
    pd.DataFrame({"frame_index": np.arange(n_frames), "host_elapsed_s": host_s, "camera_timestamp_ns": ts_ns}).to_csv(
        folder / "VideoTimestamps_cam0.csv", index=False
    )
    pd.DataFrame({"rising_host_elapsed_s": [0.1, 0.3], "falling_host_elapsed_s": [0.12, 0.32]}).to_csv(
        folder / "DO3Pulses.csv", index=False
    )
    return video_path


def test_video_storage_helpers_accept_avi_and_mp4(tmp_path):
    assert VIDEO_EXTENSIONS == (".avi", ".mp4")
    assert "*.avi" in video_file_filter() and "*.mp4" in video_file_filter()

    p_avi = tmp_path / "a_cam0.avi"
    p_mp4 = tmp_path / "b_cam0.mp4"
    p_cam1 = tmp_path / "c_cam1.mp4"
    p_txt = tmp_path / "notes.txt"
    for p in (p_avi, p_mp4, p_cam1, p_txt):
        p.write_bytes(b"x")

    assert is_cam0_video(p_avi) and is_cam0_video(p_mp4)
    assert not is_cam0_video(p_cam1) and not is_cam0_video(p_txt)
    found = find_cam0_videos(tmp_path)
    assert [p.name for p in found] == ["a_cam0.avi", "b_cam0.mp4"]


def test_load_session_reads_mp4_frames_and_timestamps(tmp_path):
    video = _write_mp4_session(tmp_path / "MTH175_Saline_2026-11-23T10-00-00", "MTH175_Saline_2026-11-23T10-00-00", n_frames=12)
    session = load_session(video)
    assert len(session.frames) == 12
    assert session.report["decoded_frames"] == 12
    assert session.report["header_frames"] == 12
    assert session.video.resolve() == video.resolve()


def test_pairing_dialog_rejects_ambiguous_avi_and_mp4_and_videoqc_seeks(app, tmp_path, monkeypatch):
    from sippylab_analysis.video_gui import VideoQC
    from sippylab_analysis.video_session import analyze_session

    folder = tmp_path / "MTH175_Saline_2026-11-23T10-00-00"
    mp4 = _write_mp4_session(folder, "MTH175_Saline_2026-11-23T10-00-00", n_frames=8)
    # Add an ambiguous _cam0.avi in the same folder
    (folder / "MTH175_Saline_2026-11-23T10-00-00_cam0.avi").write_bytes(b"dummy")
    ws = tmp_path / "MTH175_FP_0001.h5"
    ws.write_bytes(b"h5")

    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    dlg = gui.PairingDialog({}, "MTH175")
    try:
        dlg.video.setText(str(folder))
        dlg.infer_info()
        dlg.ws.setText(str(ws))
        dlg.chk_fp_red.setChecked(True)
        dlg.fp_red_virus.setText("GRAB-rDA3m")
        dlg.fp_red_region.setText("DMS")
        dlg.chk_lfp.setChecked(False)
        dlg.confirmed.setChecked(True)
        dlg.confirm()
        assert warnings and "exactly one *_cam0.avi or *_cam0.mp4" in warnings[-1]
    finally:
        dlg.close()
        dlg.deleteLater()

    # Now test VideoQC seek on the real mp4
    (folder / "MTH175_Saline_2026-11-23T10-00-00_cam0.avi").unlink()
    session = load_session(mp4)
    result = analyze_session(session, predictions(len(session.frames)))
    qc = VideoQC(result)
    try:
        qc.seek(4)
        assert qc.frame == 4
    finally:
        qc.close()
        qc.deleteLater()


def test_dlc_tracking_and_refinement_workers_pass_mp4_videotype(tmp_path, monkeypatch):
    import run_video_refinement as ref_worker
    import run_video_tracking as trk_worker

    monkeypatch.setattr(sys, "path", list(sys.path))
    project = tmp_path / "project"
    (project / "videos").mkdir(parents=True)
    config = project / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_path=str(project), engine="pytorch",
                                          iteration=1, snapshotindex=-1, video_sets={})), encoding="utf-8")
    video = _write_mp4_session(tmp_path / "sess", "MTH175_Saline_2026-11-23T10-00-00", n_frames=5)

    scorer = "DLC_Resnet50_Testshuffle1"
    bodyparts = ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right", "face_1", "face_2", "face_3", "Whisker_1")
    df = pd.DataFrame(1.0, index=np.arange(5), columns=pd.MultiIndex.from_product(
        [[scorer], bodyparts, ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]))
    seen_videotypes = []

    def analyze(cfg, videos, **kwargs):
        seen_videotypes.append(("analyze", kwargs["videotype"]))
        out = Path(kwargs["destfolder"])
        with (out / f"{video.stem}{scorer}_meta.pickle").open("wb") as fh:
            pickle.dump({"nframes": 5}, fh)
        df.to_hdf(out / f"{video.stem}{scorer}.h5", key="df_with_missing", format="table")

    def filt(cfg, videos, **kwargs):
        seen_videotypes.append(("filter", kwargs["videotype"]))
        out = Path(kwargs["destfolder"])
        df.to_hdf(out / f"{video.stem}{scorer}_filtered.h5", key="df_with_missing", format="table")

    def clean(path, bounds, **kwargs):
        pd.read_hdf(path).to_hdf(path, key="df_with_missing", mode="w")

    fake_dlc = SimpleNamespace(
        analyze_videos=analyze,
        filterpredictions=filt,
        extract_outlier_frames=lambda cfg, vids, **kw: seen_videotypes.append(("extract", kw["videotype"])),
        add_new_videos=lambda *a, **kw: None,
        __version__="synthetic",
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    constants = SimpleNamespace(CONFIG_PATH=str(config), SHUFFLE=1, P_CUTOFF=0.6,
                                JUMP_THRESHOLD=25, PUPIL_CLOSE_P=0.25, PUPIL_MIN_OPEN_POINTS=3,
                                PUPIL_CLOSE_MIN_FRAMES=2, PUPIL_AXIS_RATIO_THRESH=0.80)
    monkeypatch.setitem(sys.modules, "whisker_dlc", SimpleNamespace(config=constants))
    monkeypatch.setitem(sys.modules, "whisker_dlc.tracking", SimpleNamespace(clean_dlc_tracking=clean))

    dest = tmp_path / "trk_run"
    trk_worker.track_video(dict(
        video=str(video), config=str(config), shuffle=1, frames=5,
        bounds={"Pupil": {"x_min": 0, "x_max": 50}},
        video_identity=dict(path=str(video), size=video.stat().st_size, digest=file_digest(video)),
        destination=str(dest),
    ))
    assert ("analyze", ".mp4") in seen_videotypes and ("filter", ".mp4") in seen_videotypes

    ref_dest = tmp_path / "ref_run"
    ref_dest.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="No outlier labels"):
        ref_worker.prepare_refinement(dict(
            video=str(video), tracking_run=str(dest), destination=str(ref_dest),
            extract_new=True, outlier_algorithm="manual", manual_frames=[0, 2],
        ), fake_dlc, yaml)
    assert ("extract", ".mp4") in seen_videotypes

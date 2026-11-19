"""Storage lifecycle and refinement handoff tests, with no real model mutations."""
import json
import hashlib
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess

import numpy as np
import pandas as pd
import pytest

from sippylab_analysis.video_storage import (
    RecordingInfo, parse_recording_info, reserve_session_folder, reserve_run,
    stage_recording, copy_verified, file_digest, video_identity, atomic_json,
    cache_lock, cleanup_cache, publish_tracking,
)
from sippylab_analysis.video_session import baseline_z, tracking_candidates
from sippylab_analysis.video_gui import QC_BODY_PARTS


def save_test_labels(folder, name="CollectedData_MTH.h5", frames=(0,)):
    """Real label HDF5 fixture, never a DLC training or extraction operation."""
    paths = []
    for frame in frames:
        path = folder / f"img{frame}.png"
        path.touch()
        paths.append(tuple(path.relative_to(folder.parent.parent).parts))
    index = pd.MultiIndex.from_tuples(paths)
    columns = pd.MultiIndex.from_product([["MTH"], ["face_2"], ["x", "y"]],
                                        names=["scorer", "bodyparts", "coords"])
    labels = pd.DataFrame(1., index=index, columns=columns)
    labels.to_hdf(folder / name, key="keypoints", mode="w")
    return labels


@pytest.mark.parametrize("name,treatment,dose", [
    ("MTH144_Cocaine3_2026-09-10T10-56-55", "Cocaine", "3"),
    ("MTH144_Cocaine10_2026-09-10T10-56-55", "Cocaine", "10"),
    ("MTH144_Cocaine15_2026-09-10T10-56-55", "Cocaine", "15"),
    ("MTH144_Ketamine25_2026-09-10T10-56-55", "Ketamine", "25"),
    ("MTH144_Saline_2026-09-10T10-56-55", "Saline", "0"),
    ("MTH144_Cocaine7.50_2026-09-10T10-56-55", "Cocaine", "7.5"),
    ("MTH144_Cocaine100.0_2026-09-10T10-56-55", "Cocaine", "100"),
    ("MTH144_Cocaine10000_2026-09-10T10-56-55", "Cocaine", "10000"),
    ("MTH144_Cocaine001_2026-09-10T10-56-55", "Cocaine", "0.01"),
    ("MTH144_cocaine075_2026-09-10T10-56-55", "cocaine", "0.75"),
    ("MTH144_Cocaine100_2026-09-10T10-56-55", "Cocaine", "1"),
    ("MTH144_Cocaine150_2026-09-10T10-56-55", "Cocaine", "1.5"),
    ("MTH144_Cocaine1000_2026-09-10T10-56-55", "Cocaine", "10"),
    ("MTH144_Cocaine1500_2026-09-10T10-56-55", "Cocaine", "15"),
    ("MTH144_Ketamine2500_2026-09-10T10-56-55", "Ketamine", "25"),
    ("MTH144_Saline000_2026-09-10T10-56-55", "Saline", "0"),
])
def test_parse_treatment_and_dose(name, treatment, dose):
    info = parse_recording_info(name)
    assert info.treatment == treatment and info.dose_mg_kg == dose
    assert info.mouse_id == "MTH144" and info.recording_date == "2026-09-10"
    assert str(info.relative_folder).replace("\\", "/") == f"{treatment}/{dose}mg_kg/2026-09-10_MTH144"


def test_invalid_metadata_requires_correction():
    for name in ("unknown", "MTH144_Unknown_2026-09-10T10-56-55"):
        with pytest.raises(ValueError):
            parse_recording_info(name)
    for treatment, dose, day, mouse in (("../bad", "15", "2026-09-10", "M1"),
                                       ("Cocaine", "NaN", "2026-09-10", "M1"),
                                       ("Cocaine", "15", "2026-02-31", "M1")):
        with pytest.raises(ValueError):
            RecordingInfo(treatment, dose, day, mouse)


def test_same_session_reopens_and_different_session_gets_integer(tmp_path):
    info = RecordingInfo("Saline", "0", "2026-09-11", "MTH144")
    first = reserve_session_folder(tmp_path, info, {"path": "server/session1.avi"})
    again = reserve_session_folder(tmp_path, info, {"path": "server/session1.avi"})
    second = reserve_session_folder(tmp_path, info, {"path": "server/session2.avi"})
    assert first == again and first.name == "2026-09-11_MTH144"
    assert second.name == "2026-09-11_MTH144_2"
    assert reserve_run(first / "tracking").name == "run_001"
    assert reserve_run(first / "tracking").name == "run_002"


def make_source(tmp_path):
    source = tmp_path / "server"
    source.mkdir()
    video = source / "MTH144_Saline_2026-09-11T15-47-40_cam0.avi"
    video.write_bytes(b"sample video bytes" * 1000)
    (source / "VideoTimestamps_cam0.csv").write_text("frame_index,host_elapsed_s,camera_timestamp_ns\n0,1,100\n")
    return video, RecordingInfo("Saline", "0", "2026-09-11", "MTH144")


def test_cache_is_local_verified_and_reused(tmp_path):
    video, info = make_source(tmp_path)
    local, cache, identity = stage_recording(video, tmp_path / "cache", info)
    assert identity == video_identity(video)
    assert local != video and local.read_bytes() == video.read_bytes()
    assert (local.parent / "VideoTimestamps_cam0.csv").exists()
    reopened, same_cache, same_identity = stage_recording(video, tmp_path / "cache", info)
    assert (local, cache, identity) == (reopened, same_cache, same_identity)
    # A corrupt local copy is never reused or silently overwritten.
    local.write_bytes(b"corrupted")
    repaired, _, _ = stage_recording(video, tmp_path / "cache", info)
    assert repaired.parent.name == "run_002"
    assert repaired.read_bytes() == video.read_bytes()


def test_cancelled_copy_and_existing_destination_are_safe(tmp_path):
    source = tmp_path / "original"
    source.write_bytes(b"original")
    destination = tmp_path / "copy"
    with pytest.raises(InterruptedError):
        copy_verified(source, destination, cancel=lambda: True)
    assert not destination.exists()
    assert not destination.with_name("copy.partial").exists()
    destination.write_bytes(b"keep existing")
    with pytest.raises(FileExistsError):
        copy_verified(source, destination)
    assert destination.read_bytes() == b"keep existing"
    partial = tmp_path / "other.partial"
    partial.write_bytes(b"keep unrelated partial")
    with pytest.raises(FileExistsError):
        copy_verified(source, tmp_path / "other")
    assert partial.read_bytes() == b"keep unrelated partial"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MAX_PATH regression")
@pytest.mark.parametrize("path_length", [254, 285])
def test_windows_long_tracking_publication_and_retry(tmp_path, path_length):
    name = ("MTH146_Cocaine10_2026-09-14T15-03-20_cam0"
            "DLC_Resnet50_Pupil_Whisker_movementJan7shuffle7_snapshot_120_filtered.h5")
    local_run = reserve_run(tmp_path / "local")
    payload = b"tracking predictions" * 1000
    source = local_run / name
    source.write_bytes(payload)
    os.utime(source, (1700000000, 1700000000))
    (local_run / "cleaned.h5").write_bytes(payload)
    atomic_json(local_run / "complete.json", dict(cleaned_file="cleaned.h5", filtered_file=name))
    padding = path_length - len(str(tmp_path / "x" / "tracking" / "run_002" / name)) + 1
    assert 1 <= padding <= 255
    output = tmp_path / ("x" * padding)
    # A previous failed save must remain incomplete and must never be reused.
    failed = reserve_run(output / "tracking")
    (failed / "cleaned.h5").write_bytes(b"previous incomplete save")
    tracking, metadata = publish_tracking(local_run, output)
    saved = tracking.parent / name
    assert len(str(saved)) == path_length
    assert len(str(saved) + ".partial") >= 260
    # Use the native extended path independently of the production helper.
    native_saved = Path("\\\\?\\" + str(saved))
    assert native_saved.read_bytes() == payload
    assert native_saved.stat().st_mtime_ns == source.stat().st_mtime_ns
    assert not native_saved.with_name(name + ".partial").exists()
    assert file_digest(saved) == hashlib.sha256(payload).hexdigest()
    assert metadata["files"][name]["sha256"] == file_digest(source)
    assert json.loads((tracking.parent / "complete.json").read_text())["filtered_file"] == name
    published = json.loads((local_run / "published.json").read_text())
    assert published["destination"] == str(tracking.parent.resolve())
    assert tracking.parent.name == "run_002"
    assert (failed / "cleaned.h5").read_bytes() == b"previous incomplete save"
    assert not (failed / "complete.json").exists()
    # Long paths must also work when reading, and overwrite protection must hold.
    restored = tmp_path / "restored.h5"
    copy_verified(saved, restored)
    assert restored.read_bytes() == payload
    with pytest.raises(FileExistsError):
        copy_verified(source, saved)
    assert native_saved.read_bytes() == payload


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MAX_PATH regression")
def test_windows_long_copy_cancellation_and_existing_partial(tmp_path):
    source = tmp_path / "source.h5"
    source.write_bytes(b"tracking predictions")
    destination = tmp_path / ("x" * 80) / ("y" * 120 + ".h5")
    assert len(str(destination)) >= 260
    native_destination = Path("\\\\?\\" + str(destination))
    partial = native_destination.with_name(destination.name + ".partial")
    with pytest.raises(InterruptedError):
        copy_verified(source, destination, cancel=lambda: True)
    assert not native_destination.exists() and not partial.exists()
    partial.write_bytes(b"unrelated partial")
    with pytest.raises(FileExistsError):
        copy_verified(source, destination)
    assert partial.read_bytes() == b"unrelated partial"
    assert not native_destination.exists()


def test_cache_cancellation_does_not_publish(tmp_path):
    video, info = make_source(tmp_path)
    with pytest.raises(InterruptedError):
        stage_recording(video, tmp_path / "cache", info, cancel=lambda: True)
    assert not list((tmp_path / "cache").rglob("cache_complete.json"))


def test_publish_then_cleanup_preserves_sources_and_durable_results(tmp_path):
    video, info = make_source(tmp_path)
    root = tmp_path / "cache"
    local_video, cache, identity = stage_recording(video, root, info)
    output = reserve_session_folder(tmp_path / "saved", info, identity)
    local_run = reserve_run(cache / "tracking")
    (local_run / "cleaned.h5").write_bytes(b"test predictions")
    atomic_json(local_run / "complete.json", dict(cleaned_file="cleaned.h5", video_identity=identity))
    tracking, metadata = publish_tracking(local_run, output)
    assert tracking.read_bytes() == b"test predictions"
    analysis = reserve_run(output / "analysis")
    for name in ("frames.csv", "piezo.csv", "infusions.csv", "baseline.json",
                 "timing_qc.json", "parameters.json", "analysis_parameters.txt"):
        (analysis / name).write_text("test saved result")
    atomic_json(analysis / "complete.json", dict(video_identity=identity))
    atomic_json(output / "latest_analysis.json", dict(run=str(analysis.relative_to(output))))
    with cache_lock(cache):
        with pytest.raises(RuntimeError, match="in use"):
            cleanup_cache(cache, root, output)
    cleanup_cache(cache, root, output)
    assert not local_video.exists()
    assert tracking.exists() and video.exists()
    assert (cache / "recording.json").exists()
    with pytest.raises(ValueError, match="managed session"):
        cleanup_cache(root, root, output)


def test_legacy_uuid_tracking_is_still_discovered(tmp_path):
    legacy = tmp_path / "original_name"
    track = legacy / "tracking" / "e0ef735d8ce2"
    track.mkdir(parents=True)
    (track / "cleaned.h5").write_bytes(b"placeholder")
    identity = {"path": "server/video.avi"}
    atomic_json(track / "complete.json", dict(video_identity=identity, cleaned_file="cleaned.h5"))
    session = SimpleNamespace(identity=identity, cache_dir=None, video=Path("video.avi"))
    candidates, errors = tracking_candidates(tmp_path / "new_layout", session, legacy)
    assert not errors and candidates[0][0] == track / "cleaned.h5"


def test_baseline_sd_is_not_entire_recording_sd_and_overlay_uses_face2():
    values = np.array([10., 12., 14., 100., 200.])
    times = np.arange(5)
    z, stats = baseline_z(values, times, 3)
    np.testing.assert_allclose(z, (values - 12.) / np.std(values[:3], ddof=0))
    assert stats["std"] != pytest.approx(np.std(values))
    assert "face_2" in QC_BODY_PARTS
    assert "face_1" not in QC_BODY_PARTS and "face_3" not in QC_BODY_PARTS


@pytest.mark.parametrize("existing_labels", [True, False])
def test_refinement_preserves_project_paths_and_video(tmp_path, monkeypatch, existing_labels):
    import run_video_refinement as worker
    import yaml
    video, _ = make_source(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    config = project / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_path=str(project), video_sets={}, iteration=27)))
    track = tmp_path / "tracking"
    track.mkdir()
    (track / "model_config.yaml").write_text(config.read_text())
    # The live project can advance while the selected tracking uses an older model.
    config.write_text(yaml.safe_dump(dict(project_path=str(project), video_sets={}, iteration=28)))
    (track / "raw.h5").write_bytes(b"raw predictions")
    if not existing_labels:
        (track / "raw_meta.pickle").write_bytes(b"DLC metadata")
    atomic_json(track / "complete.json", dict(raw_file="raw.h5", config=str(config),
                shuffle=7, video_identity=video_identity(video)))
    labels = project / "labeled-data" / video.stem
    labels.mkdir(parents=True)
    if existing_labels:
        save_test_labels(labels, frames=(0, 1))
        (labels / "img2.png").touch()  # An intentionally unlabeled image must not block reopening.
    destination = tmp_path / "refine"
    destination.mkdir()
    calls = []
    extraction_configs = []
    def extract_outlier_frames(config_path, videos, **kwargs):
        assert not existing_labels, "Do not extract labels twice"
        active = Path(config_path)
        selected = yaml.safe_load(active.read_text())
        # Reproduce DLC's project relocation: models are resolved from this parent.
        assert active.parent == project
        assert Path(selected["project_path"]) == project
        assert selected["iteration"] == 27  # never silently switch to the live iteration
        assert kwargs["shuffle"] == 7
        assert (Path(kwargs["destfolder"]) / "raw.h5").exists()
        assert (Path(kwargs["destfolder"]) / "raw_meta.pickle").exists()
        extraction_configs.append(active)
        save_test_labels(labels, "machinelabels-iter27.h5")

    dlc = SimpleNamespace(add_new_videos=lambda config, videos, **kw: calls.append((videos, kw)),
                          extract_outlier_frames=extract_outlier_frames)
    worker.prepare_refinement(dict(video=str(video), tracking_run=str(track), destination=str(destination)), dlc, yaml)
    durable_video = project / "videos" / video.name
    assert durable_video.read_bytes() == video.read_bytes()
    assert calls == [([str(durable_video)], {"copy_videos": False})]
    assert json.loads((destination / "complete.json").read_text())["labeled_folder"] == str(labels)
    assert all(not path.exists() for path in extraction_configs)
    assert (destination / "inference_config.yaml").read_bytes() == (track / "model_config.yaml").read_bytes()
    assert yaml.safe_load(config.read_text())["iteration"] == 28


@pytest.mark.parametrize("worker_fails", [False, True])
def test_saved_dlc_config_is_preserved_and_temporary_copy_removed(tmp_path, worker_fails):
    from sippylab_analysis.video_dlc import dlc_config_path

    project = tmp_path / "project"
    project.mkdir()
    live = project / "config.yaml"
    live.write_text("live model - preserve")
    saved = tmp_path / "saved_model.yaml"
    saved.write_text("selected model - preserve")
    temporary = None
    try:
        with dlc_config_path(saved, project) as temporary:
            assert temporary.parent == project and temporary != live
            assert temporary.read_bytes() == saved.read_bytes()
            temporary.write_text("DLC may update its working config")
            if worker_fails:
                raise RuntimeError("Simulated DLC failure")
    except RuntimeError:
        assert worker_fails
    assert temporary is not None and not temporary.exists()
    assert saved.read_text() == "selected model - preserve"
    assert live.read_text() == "live model - preserve"
    with dlc_config_path(live, project) as unchanged:
        assert unchanged == live
    assert live.exists()


@pytest.mark.parametrize("success", [True, False])
def test_training_publishes_only_after_success(tmp_path, monkeypatch, success):
    import run_video_refinement as worker
    labels = tmp_path / "labels"
    labels.mkdir()
    save_test_labels(labels, frames=range(18))
    save_test_labels(labels, "machinelabels-iter27.h5", frames=range(20))
    label_digest = file_digest(labels / "CollectedData_MTH.h5")
    config = tmp_path / "config.yaml"
    config.write_text("iteration: 27\n")
    prepared = tmp_path / "prepared.json"
    atomic_json(prepared, dict(labeled_folder=str(labels), project_config=str(config)))
    destination = tmp_path / "training"
    destination.mkdir()
    monkeypatch.setitem(sys.modules, "whisker_dlc", SimpleNamespace())
    def retrain(prepared_info, output, validator):
        assert output == destination and validator is worker.validate_refinement_labels
        assert len(pd.read_hdf(labels / "CollectedData_MTH.h5")) == 18
        assert len(list(labels.glob("img*.png"))) == 20
        if not success:
            raise RuntimeError("Training failed")
        return dict(previous_iteration=27, iteration=28)
    import video_training
    monkeypatch.setattr(video_training, "train_new_iteration", retrain)
    request = dict(prepared_manifest=str(prepared), destination=str(destination))
    if success:
        worker.retrain_model(request)
        assert (destination / "complete.json").exists()
        result = json.loads((destination / "complete.json").read_text())["label_validation"]
        assert result["image_count"] == 20
        assert result["files"]["CollectedData_MTH.h5"]["row_count"] == 18
    else:
        with pytest.raises(RuntimeError, match="Training failed"):
            worker.retrain_model(request)
        assert not (destination / "complete.json").exists()
    assert (destination / "project_before_training.yaml").read_text() == "iteration: 27\n"
    assert file_digest(labels / "CollectedData_MTH.h5") == label_digest


@pytest.mark.parametrize("index_format", ["multiindex", "windows", "posix"])
def test_label_validation_allows_18_of_20_and_preserves_labels(tmp_path, index_format):
    from run_video_refinement import validate_refinement_labels
    folder = tmp_path / "labeled-data" / "session"
    folder.mkdir(parents=True)
    frame = save_test_labels(folder, frames=range(18))
    save_test_labels(folder, "machinelabels-iter27.h5", frames=range(20))
    frame.iloc[0, :] = np.nan  # Missing keypoints/occlusions are not invented or removed.
    if index_format != "multiindex":
        separator = "\\" if index_format == "windows" else "/"
        frame.index = pd.Index([separator.join(entry) for entry in frame.index])
    path = folder / "CollectedData_MTH.h5"
    frame.to_hdf(path, key="keypoints", mode="w")
    before = {path.name: file_digest(path) for path in folder.iterdir()}
    report = validate_refinement_labels(folder, require_collected=True)
    assert report["image_count"] == 20
    assert report["files"][path.name] == dict(row_count=18, unlabeled_images=["img18.png", "img19.png"])
    assert report["files"]["machinelabels-iter27.h5"]["row_count"] == 20
    assert {path.name: file_digest(path) for path in folder.iterdir()} == before


@pytest.mark.parametrize("problem,message", [
    ("missing_image", "missing extracted image"),
    ("wrong_folder", "outside this labeled-data folder"),
    ("duplicate", "duplicate frame entry"),
    ("empty", "no saved labeled frames"),
    ("unreadable", "Cannot read labels"),
    ("bad_columns", "coordinate columns"),
])
def test_label_validation_still_rejects_invalid_saved_data(tmp_path, problem, message):
    from run_video_refinement import validate_refinement_labels
    folder = tmp_path / "labeled-data" / "session"
    folder.mkdir(parents=True)
    frame = save_test_labels(folder)
    path = folder / "CollectedData_MTH.h5"
    if problem == "missing_image":
        frame.index = pd.MultiIndex.from_tuples([("labeled-data", "session", "img999.png")])
    elif problem == "wrong_folder":
        frame.index = pd.MultiIndex.from_tuples([("labeled-data", "other_session", "img0.png")])
    elif problem == "duplicate":
        frame = pd.concat([frame, frame])
    elif problem == "empty":
        frame = frame.iloc[:0]
    elif problem == "bad_columns":
        frame.columns = ["x", "y"]
    frame.to_hdf(path, key="keypoints", mode="w")
    if problem == "unreadable":
        path.write_bytes(b"Not HDF5")
    with pytest.raises(ValueError, match=message):
        validate_refinement_labels(folder, require_collected=True)


def test_machine_predictions_alone_cannot_start_training(tmp_path, monkeypatch):
    import run_video_refinement as worker
    folder = tmp_path / "labeled-data" / "session"
    folder.mkdir(parents=True)
    save_test_labels(folder, "machinelabels-iter27.h5")
    assert worker.validate_refinement_labels(folder)["image_count"] == 1
    prepared = tmp_path / "prepared.json"
    atomic_json(prepared, dict(labeled_folder=str(folder)))
    calls = []
    monkeypatch.setitem(sys.modules, "whisker_dlc", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "whisker_dlc.training", SimpleNamespace(retrain=lambda **kw: calls.append(kw)))
    with pytest.raises(ValueError, match="Save CollectedData"):
        worker.retrain_model(dict(prepared_manifest=str(prepared), destination=str(tmp_path / "training")))
    assert not calls and not (tmp_path / "training").exists()


def test_label_validator_initializes_h5py_before_pandas(tmp_path, monkeypatch):
    import builtins
    from run_video_refinement import validate_refinement_labels
    folder = tmp_path / "labeled-data" / "session"
    folder.mkdir(parents=True)
    save_test_labels(folder)
    imported = []
    original_import = builtins.__import__
    def record_import(name, *args, **kwargs):
        if name in {"h5py", "pandas"}:
            imported.append(name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", record_import)
    validate_refinement_labels(folder, require_collected=True)
    assert imported[0] == "h5py"
    assert imported.index("h5py") < imported.index("pandas")


def test_fresh_dlc_process_can_validate_then_import_training(tmp_path):
    """Exercise real DLL loading, without merge/create/train/evaluate calls."""
    python = Path(os.environ.get("SIPPYLAB_TEST_DLC_PYTHON",
                                 r"C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe"))
    root = Path(__file__).resolve().parents[1]
    tracking_repo = root.parent / "Pupil_whisker_tracking"
    if not python.is_file() or not (tracking_repo / "whisker_dlc" / "training.py").is_file():
        pytest.skip("Local DEEPLABCUT environment / training helper unavailable")
    folder = tmp_path / "labeled-data" / "session"
    folder.mkdir(parents=True)
    save_test_labels(folder, frames=range(18))
    save_test_labels(folder, "machinelabels-iter27.h5", frames=range(20))
    before = {path.name: file_digest(path) for path in folder.iterdir()}
    script = """
import sys
from pathlib import Path
import deeplabcut
from run_video_refinement import validate_refinement_labels
folder = Path(sys.argv[1])
report = validate_refinement_labels(folder, require_collected=True)
assert report['files']['CollectedData_MTH.h5']['row_count'] == 18
sys.path.insert(0, sys.argv[2])
from whisker_dlc.training import retrain
import h5py
import pandas as pd
assert callable(retrain)  # DO NOT call it; imports alone exercise the regression.
with h5py.File(folder / 'CollectedData_MTH.h5', 'r') as handle:
    assert 'keypoints' in handle
assert len(pd.read_hdf(folder / 'CollectedData_MTH.h5')) == 18
print('Read-only validation and training import OK')
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run([str(python), "-c", script, str(folder), str(tracking_repo)],
                            cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "Read-only validation and training import OK" in result.stdout
    assert {path.name: file_digest(path) for path in folder.iterdir()} == before


def test_refinement_algorithms_uncertain_manual_and_axis_mismatch(tmp_path):
    import run_video_refinement as worker
    import yaml

    assert worker.parse_frame_selection("5, 10-12, 5") == [5, 10, 11, 12]

    video, _ = make_source(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    config = project / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_path=str(project), video_sets={}, iteration=27)))
    track = tmp_path / "tracking"
    track.mkdir()
    (track / "model_config.yaml").write_text(config.read_text())

    # Build a synthetic raw.h5 with 20 frames where frame 8 has nictitating-membrane axis mismatch
    columns = pd.MultiIndex.from_product(
        [["model"], ["Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right", "Whisker_1", "face_2"], ["x", "y", "likelihood"]]
    )
    raw_df = pd.DataFrame(0.0, index=np.arange(20), columns=columns)
    for bp in ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right", "Whisker_1", "face_2"):
        raw_df[("model", bp, "likelihood")] = 0.90
    raw_df[("model", "Pupil_up", "x")] = 30.0
    raw_df[("model", "Pupil_up", "y")] = 10.0
    raw_df[("model", "Pupil_down", "x")] = 30.0
    raw_df[("model", "Pupil_down", "y")] = 30.0
    raw_df[("model", "Pupil_left", "x")] = 20.0
    raw_df[("model", "Pupil_left", "y")] = 20.0
    raw_df[("model", "Pupil_right", "x")] = 40.0
    raw_df[("model", "Pupil_right", "y")] = 20.0
    # Frame 8: horizontal compressed to 10 px vs vertical 20 px -> ratio = 0.50 < 0.80
    raw_df.loc[8, ("model", "Pupil_left", "x")] = 25.0
    raw_df.loc[8, ("model", "Pupil_right", "x")] = 35.0
    raw_df.to_hdf(track / "raw.h5", key="df_with_missing", mode="w")
    (track / "raw_meta.pickle").write_bytes(b"DLC metadata")
    atomic_json(track / "complete.json", dict(
        raw_file="raw.h5", config=str(config), shuffle=7, video_identity=video_identity(video)
    ))

    mismatch_frames = worker.select_axis_mismatch_frames(track / "raw.h5", p_thresh=0.50, axis_ratio_thresh=0.80)
    assert mismatch_frames == [8]

    labels = project / "labeled-data" / video.stem
    labels.mkdir(parents=True)
    recorded_calls = []

    def fake_extract_outlier_frames(config_path, videos, **kwargs):
        recorded_calls.append(("extract_outlier_frames", kwargs))
        frames = tuple(kwargs.get("frames2use") or (8, 12))
        save_test_labels(labels, "machinelabels-iter27.h5", frames=frames)

    def fake_extract_frames(config_path, mode=None, algo=None, userfeedback=None, **kwargs):
        recorded_calls.append(("extract_frames", dict(mode=mode, algo=algo)))
        for f in (8,):
            (labels / f"img{f:03d}.png").touch()

    def fake_convert2_h5(config_path, userfeedback=None, **kwargs):
        recorded_calls.append(("convert_machine_labels_to_h5", {}))
        save_test_labels(labels, "machinelabels-iter27.h5", frames=(8,))

    dlc = SimpleNamespace(
        add_new_videos=lambda *a, **kw: None,
        extract_outlier_frames=fake_extract_outlier_frames,
        extract_frames=fake_extract_frames,
        convert_machine_labels_to_h5=fake_convert2_h5,
    )

    # 1. Low likelihood ('uncertain') with pupil_only=True
    dest1 = tmp_path / "refine_uncertain"
    dest1.mkdir()
    worker.prepare_refinement(
        dict(
            video=str(video),
            tracking_run=str(track),
            destination=str(dest1),
            outlieralgorithm="uncertain",
            pupil_only=True,
            p_bound=0.45,
            numframes2pick=15,
            extract_new=True,
        ),
        dlc,
        yaml,
    )
    assert recorded_calls[-1][0] == "extract_outlier_frames"
    assert recorded_calls[-1][1]["outlieralgorithm"] == "uncertain"
    assert recorded_calls[-1][1]["p_bound"] == pytest.approx(0.45)
    assert recorded_calls[-1][1]["comparisonbodyparts"] == ["Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right"]

    # 2. Manual frame selection with existing CollectedData_MTH.h5 and extract_new=True
    save_test_labels(labels, "CollectedData_MTH.h5", frames=(0, 1))
    dest2 = tmp_path / "refine_manual"
    dest2.mkdir()
    worker.prepare_refinement(
        dict(
            video=str(video),
            tracking_run=str(track),
            destination=str(dest2),
            outlieralgorithm="manual",
            frames="8",
            extract_new=True,
        ),
        dlc,
        yaml,
    )
    collected = pd.read_hdf(labels / "CollectedData_MTH.h5")
    assert len(collected) == 3  # original 2 + newly extracted frame 8 appended from machinelabels

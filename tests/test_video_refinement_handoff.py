"""Recover omitted DLC sidecars without altering saved predictions or labels."""
import json
import os
from pathlib import Path
import pickle
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from sippylab_analysis.video_storage import _io_path, atomic_json, copy_verified, file_digest, publish_tracking
from run_video_refinement import prepare_refinement, stage_refinement_predictions


SCORER = "DLC_Resnet50_Pupil_Whisker_movementJan7shuffle7_snapshot_100"
VIDEO = "MTH157_Cocaine3_2026-10-05T12-14-48_cam0.avi"


def digests(folder):
    return {p.name: file_digest(p) for p in _io_path(folder).iterdir() if p.is_file()}


@pytest.fixture
def omitted_sidecars(tmp_path):
    project = tmp_path / "project"
    video = project / "videos" / VIDEO
    video.parent.mkdir(parents=True)
    video.write_bytes(b"Synthetic video; no decoding or model inference is permitted")
    config = project / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_path=str(project), video_sets={str(video): {}},
        iteration=29, bodyparts=["face_2"], start=0., stop=1., numframes2pick=2,
        TrainingFraction=[.95], scorer="MTH", multianimalproject=False)))
    raw = video.stem + SCORER + ".h5"
    meta = Path(raw).stem + "_meta.pickle"
    padding = 270 - len(str(tmp_path / "x" / meta)) + 1
    assert 1 <= padding <= 255
    original = tmp_path / ("x" * padding)
    source = _io_path(original)
    source.mkdir()
    frame = pd.DataFrame([[0., 0., 1.], [100., 0., 1.], [0., 0., 1.]],
        columns=pd.MultiIndex.from_product([[SCORER], ["face_2"], ["x", "y", "likelihood"]],
                                          names=["scorer", "bodyparts", "coords"]))
    frame.to_hdf(source / raw, key="df_with_missing", format="table")
    copy_verified(source / raw, source / "cleaned.h5")
    filtered = Path(raw).stem + "_filtered.h5"
    copy_verified(source / raw, source / filtered)
    (source / meta).write_bytes(pickle.dumps({"data": {"cropping": False, "nframes": 3}}))
    (source / (Path(raw).stem + "_full.pickle")).write_bytes(pickle.dumps({"synthetic": True}))
    copy_verified(config, source / "model_config.yaml")
    metadata = dict(raw_file=raw, filtered_file=filtered, cleaned_file="cleaned.h5", config=str(config),
        project_config=str(config), scorer=SCORER, shuffle=7, iteration=29, frames=3,
        config_sha256=file_digest(config), snapshotindex=-1, video_identity={"path": str(video), "size": video.stat().st_size})
    atomic_json(source / "complete.json", metadata)
    # Reproduce a previous publication that omitted the long sidecar names.
    published = tmp_path / "published"
    published.mkdir()
    files = {name: copy_verified(source / name, published / name)
             for name in (raw, "cleaned.h5", "model_config.yaml")}
    saved = dict(metadata, local_run=str(original), files=files)
    atomic_json(published / "complete.json", saved)
    return SimpleNamespace(original=original, published=published, metadata=saved, frame=frame,
                           raw=raw, meta=meta, config=config, video=video, project=project)


@pytest.mark.parametrize("missing_raw", [False, True])
def test_recover_only_from_matching_completed_run(tmp_path, omitted_sidecars, missing_raw):
    state = omitted_sidecars
    if missing_raw:
        (state.published / state.raw).unlink()
    before = (digests(state.original), digests(state.published))
    output = tmp_path / "predictions"
    source = stage_refinement_predictions(state.published, output, state.metadata)
    assert source == state.original
    pd.testing.assert_frame_equal(pd.read_hdf(output / state.raw), state.frame)
    assert (output / state.meta).read_bytes() == (_io_path(state.original) / state.meta).read_bytes()
    assert set(digests(output)) == {state.raw, state.meta, Path(state.raw).stem + "_full.pickle"}
    assert (digests(state.original), digests(state.published)) == before


@pytest.mark.parametrize("mismatch", ["video_identity", "iteration", "raw_file", "raw_bytes",
                                     "cleaned_bytes", "config_bytes", "incomplete", "metadata_missing"])
def test_recovery_rejects_mismatched_or_incomplete_source(tmp_path, omitted_sidecars, mismatch):
    state = omitted_sidecars
    source = _io_path(state.original)
    if mismatch in {"video_identity", "iteration", "raw_file"}:
        metadata = json.loads((source / "complete.json").read_text())
        metadata[mismatch] = "different recording or model"
        atomic_json(source / "complete.json", metadata)
    elif mismatch == "incomplete":
        (source / "complete.json").unlink()
    elif mismatch == "metadata_missing":
        (source / state.meta).unlink()
    else:
        name = {"raw_bytes": state.raw, "cleaned_bytes": "cleaned.h5", "config_bytes": "model_config.yaml"}[mismatch]
        (source / name).write_bytes(b"Changed since publication")
    before = (digests(state.original), digests(state.published))
    output = tmp_path / "predictions"
    with pytest.raises(ValueError, match="does not match|unavailable"):
        stage_refinement_predictions(state.published, output, state.metadata)
    assert not output.exists()
    assert (digests(state.original), digests(state.published)) == before


def test_missing_metadata_fails_before_project_changes(tmp_path, omitted_sidecars):
    state = omitted_sidecars
    metadata = dict(state.metadata)
    metadata.pop("local_run")
    atomic_json(state.published / "complete.json", metadata)
    destination = tmp_path / "prepare"
    destination.mkdir()
    def forbidden(*args, **kwargs):
        pytest.fail("Do not register videos or run extraction when metadata is missing")
    dlc = SimpleNamespace(add_new_videos=forbidden, extract_outlier_frames=forbidden)
    with pytest.raises(ValueError, match="missing files and no original run"):
        prepare_refinement(dict(video=str(state.video), tracking_run=str(state.published),
                                destination=str(destination)), dlc, yaml)
    assert not list(destination.iterdir())


def test_complete_publication_needs_no_original_run(tmp_path, omitted_sidecars):
    state = omitted_sidecars
    saved, metadata = publish_tracking(state.original, tmp_path / "fixed_publication")
    metadata["local_run"] = str(tmp_path / "unavailable_original")
    output = tmp_path / "predictions"
    assert stage_refinement_predictions(saved.parent, output, metadata) == saved.parent
    assert file_digest(output / state.meta) == file_digest(state.original / state.meta)


def test_actual_dlc_reads_recovered_metadata_and_reaches_extraction(tmp_path, omitted_sidecars):
    python = Path(os.environ.get("SIPPYLAB_TEST_DLC_PYTHON",
                                 r"C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe"))
    if not python.is_file():
        pytest.skip("Local DEEPLABCUT interpreter unavailable")
    state = omitted_sidecars
    before = (digests(state.original), digests(state.published), file_digest(state.config))
    destination = tmp_path / "prepare"
    destination.mkdir()
    request = tmp_path / "request.json"
    atomic_json(request, dict(video=str(state.video), tracking_run=str(state.published), destination=str(destination)))
    script = r'''
import json, sys
from pathlib import Path
from unittest.mock import patch
import deeplabcut
import pandas as pd
import yaml
from deeplabcut.utils import auxiliaryfunctions as auxiliary
from deeplabcut.refine_training_dataset import outlier_frames
from run_video_refinement import prepare_refinement
request = json.loads(Path(sys.argv[1]).read_text())
scorer = sys.argv[2]
seen = []
def capture(indices, algorithm, frame, video, config, *args, **kwargs):
    assert list(indices) == [1, 2] and len(frame) == 3
    assert frame.columns.get_level_values('scorer').unique().tolist() == [scorer]
    assert frame[(scorer, 'face_2', 'x')].tolist() == [0., 100., 0.]
    folder = Path(config['project_path']) / 'labeled-data' / Path(video).stem
    folder.mkdir(parents=True)
    # Stand in for image/label writing only; DLC's real readers and jump detector ran.
    frame.to_hdf(folder / 'machinelabels-iter29.h5', key='machinelabels')
    seen.append(True)
with patch.object(auxiliary, 'get_scorer_name', return_value=(scorer, scorer.replace('DLC', 'DeepCut'))), \
     patch.object(outlier_frames, 'ExtractFramesbasedonPreselection', side_effect=capture):
    prepare_refinement(request, deeplabcut, yaml)
assert seen == [True]
print('Recovered predictions and metadata reached real DLC outlier extraction; no model or video decoding ran')
'''
    result = subprocess.run([str(python), "-c", script, str(request), SCORER],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8",
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"), timeout=60)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "reached real DLC outlier extraction" in result.stdout
    prepared = json.loads((destination / "complete.json").read_text())
    assert prepared["prediction_source_run"] == str(state.original)
    assert (digests(state.original), digests(state.published), file_digest(state.config)) == before

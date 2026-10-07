"""Direct DLC output must survive long Windows paths before publication."""
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from sippylab_analysis.video_storage import _io_path, file_digest, publish_tracking, reserve_run


SCORER = "DLC_Resnet50_Pupil_Whisker_movementJan7shuffle7_snapshot_100"
VIDEO = "MTH157_Saline_2026-10-05T11-04-18_cam0.avi"
BODY_PARTS = ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right",
              "face_1", "face_2", "face_3", "Whisker_1")


@pytest.fixture
def tracking_worker(tmp_path, monkeypatch):
    import run_video_tracking as worker
    # The isolated script adjusts sys.path when imported/run. Keep test isolation.
    monkeypatch.setattr(sys, "path", list(sys.path))
    project = tmp_path / "project"
    project.mkdir()
    config = project / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_path=str(project), engine="pytorch",
                                        iteration=27, snapshotindex=-1)), encoding="utf-8")
    video = tmp_path / VIDEO
    video.write_bytes(b"synthetic video; model inference is mocked")
    frame = pd.DataFrame(1., index=np.arange(5), columns=pd.MultiIndex.from_product(
        [[SCORER], BODY_PARTS, ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]))
    calls = []

    def check_output(kwargs):
        output = Path(kwargs["destfolder"])
        if os.name == "nt":
            assert str(output).startswith("\\\\?\\")
        assert not (output / "complete.json").exists()
        return output

    def analyze(config_path, videos, **kwargs):
        output = check_output(kwargs)
        assert Path(config_path) == config
        assert videos == [str(video)]
        calls.append("analyze")
        # Reproduce DLC's exact first post-inference write, then real HDF5 output.
        with (output / (video.stem + SCORER + "_meta.pickle")).open("wb") as stream:
            pickle.dump(dict(nframes=len(frame)), stream)
        frame.to_hdf(output / (video.stem + SCORER + ".h5"), key="df_with_missing", format="table")

    def filter_predictions(config_path, videos, **kwargs):
        output = check_output(kwargs)
        calls.append("filter")
        raw = output / (video.stem + SCORER + ".h5")
        pd.read_hdf(raw).to_hdf(output / (video.stem + SCORER + "_filtered.h5"),
                              key="df_with_missing", format="table")

    def clean(path, bounds):
        calls.append("clean")
        assert bounds == {"Pupil": {"x_min": 0, "x_max": 50}}
        assert not (Path(path).parent / "complete.json").exists()
        shutil.copy2(path, Path(path).with_suffix(".raw.bak"))
        pd.read_hdf(path).to_hdf(path, key="df_with_missing", mode="w")

    fake_dlc = SimpleNamespace(analyze_videos=analyze, filterpredictions=filter_predictions, __version__="synthetic")
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    constants = SimpleNamespace(CONFIG_PATH=str(config), SHUFFLE=7, P_CUTOFF=.6,
        JUMP_THRESHOLD=25, PUPIL_CLOSE_P=.25, PUPIL_MIN_OPEN_POINTS=3, PUPIL_CLOSE_MIN_FRAMES=2)
    monkeypatch.setitem(sys.modules, "whisker_dlc", SimpleNamespace(config=constants))
    monkeypatch.setitem(sys.modules, "whisker_dlc.tracking", SimpleNamespace(clean_dlc_tracking=clean))
    request = dict(video=str(video), config=str(config), shuffle=7, frames=len(frame),
                   bounds={"Pupil": {"x_min": 0, "x_max": 50}}, video_identity=dict(path=str(video), size=video.stat().st_size))
    return SimpleNamespace(worker=worker, request=request, config=config, calls=calls, frame=frame, dlc=fake_dlc)


@pytest.mark.parametrize("path_length", [240, 262, 310])
def test_direct_tracking_long_metadata_and_hdf_outputs(tmp_path, tracking_worker, path_length):
    state = tracking_worker
    name = Path(VIDEO).stem+SCORER+"_meta.pickle"
    padding = path_length - len(str(tmp_path / "x" / name)) + 1
    assert 1 <= padding <= 255
    destination = tmp_path / ("x"*padding)
    assert len(str(destination/name)) == path_length
    config_before = state.config.read_bytes()
    state.worker.track_video(dict(state.request, destination=str(destination)))
    output = _io_path(destination)
    assert state.calls == ["analyze", "filter", "clean"]
    manifest = json.loads((output / "complete.json").read_text())
    assert manifest["frames"] == 5
    assert manifest["processing_video"] == state.request["video"]
    assert manifest["video_identity"] == state.request["video_identity"]
    assert manifest["config"] == str(state.config)
    assert "\\\\?\\" not in json.dumps(manifest)
    assert state.config.read_bytes() == config_before
    for key in ("raw_file", "filtered_file", "cleaned_file"):
        pd.testing.assert_frame_equal(pd.read_hdf(output / manifest[key]), state.frame)
    assert (output / "cleaned.raw.bak").is_file()
    assert (output / "model_config.yaml").read_bytes() == config_before
    before = {p.name: file_digest(p) for p in output.iterdir()}
    with pytest.raises(ValueError, match="empty reserved run"):
        state.worker.track_video(dict(state.request, destination=str(destination)))
    assert {p.name: file_digest(p) for p in output.iterdir()} == before
    # Publication must retain files whose *source* paths exceed MAX_PATH too.
    saved, published = publish_tracking(destination, tmp_path / "published")
    expected = set(before) - {"complete.json"}
    assert set(published["files"]) == expected
    for name in expected:
        assert file_digest(saved.parent / name) == before[name]


@pytest.mark.parametrize("failure", ["filter", "frame_count"])
def test_failed_tracking_retains_outputs_and_retry_uses_a_new_run(tmp_path, tracking_worker, failure):
    state = tracking_worker
    failed = reserve_run(tmp_path / "tracking")
    original_filter = state.dlc.filterpredictions
    if failure == "filter":
        def broken(*args, **kwargs):
            raise OSError("Simulated interrupted filter")
        state.dlc.filterpredictions = broken
    request = dict(state.request, destination=str(failed), frames=999 if failure == "frame_count" else 5)
    with pytest.raises((ValueError, OSError)):
        state.worker.track_video(request)
    assert not (failed / "complete.json").exists()
    before = {p.name: file_digest(p) for p in failed.iterdir()}
    assert before  # Failed output is retained, never presented as completed.
    state.dlc.filterpredictions = original_filter
    retry = reserve_run(failed.parent)
    state.worker.track_video(dict(state.request, destination=str(retry)))
    assert retry.name == "run_002" and (retry / "complete.json").is_file()
    assert {p.name: file_digest(p) for p in failed.iterdir()} == before


@pytest.mark.skipif(os.name != "nt", reason="Installed Windows DLC HDF5 libraries")
def test_long_file_io_in_the_actual_dlc_environment(tmp_path):
    python = Path(os.environ.get("SIPPYLAB_TEST_DLC_PYTHON",
                                 r"C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe"))
    if not python.is_file():
        pytest.skip("Local DEEPLABCUT interpreter unavailable")
    script = r'''
import sys, pickle, shutil
from pathlib import Path
import h5py  # Initialize the native HDF5 runtime before pandas/PyTables.
import pandas as pd
sys.path.insert(0, str(Path.cwd() / 'sippylab_analysis'))
from video_storage import _io_path
stem = 'MTH157_Saline_2026-10-05T11-04-18_cam0DLC_Resnet50_Pupil_Whisker_movementJan7shuffle7_snapshot_100'
parent = Path(sys.argv[1])
padding = max(1, 310 - len(str(parent / 'x' / (stem+'_meta.pickle'))) + 1)
folder = parent / ('x'*padding)
output = _io_path(folder)
output.mkdir(parents=True)
assert len(str(folder / (stem+'_meta.pickle'))) > 260
with (output / (stem+'_meta.pickle')).open('wb') as stream:
    pickle.dump({'nframes': 3}, stream)
frame = pd.DataFrame({'x': [1., 2., 3.]})
frame.to_hdf(output / (stem+'.h5'), key='df_with_missing', format='table')
data = pd.read_hdf(output / (stem+'.h5'))
data.to_hdf(output / (stem+'_filtered.h5'), key='df_with_missing', format='table')
shutil.copy2(output / (stem+'_filtered.h5'), output / 'cleaned.h5')
pd.testing.assert_frame_equal(pd.read_hdf(output / 'cleaned.h5'), frame)
print('DLC-environment long metadata and HDF5 I/O passed; no model loaded')
'''
    result = subprocess.run([str(python), "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8",
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"), timeout=45)
    assert result.returncode == 0, result.stdout+"\n"+result.stderr
    assert "HDF5 I/O passed" in result.stdout

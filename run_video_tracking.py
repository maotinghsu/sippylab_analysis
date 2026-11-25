"""Isolated DLC worker, launched with DEEPLABCUT/python.exe by the video GUI.

Never import sippylab_analysis here: its Qt/scientific environment is separate.
Input: one JSON request file. Success: complete.json in a unique output folder.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

# Import shared filesystem helpers without importing the analysis package/Qt.
sys.path.insert(0, str(Path(__file__).parent / "sippylab_analysis"))
from video_storage import VIDEO_EXTENSIONS, cache_lock, _io_path
from video_dlc import dlc_config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if request.get("config"):
        os.environ["WHISKER_DLC_CONFIG"] = request["config"]
    if request.get("shuffle") is not None:
        os.environ["WHISKER_DLC_SHUFFLE"] = str(request["shuffle"])
    print(f"Tracking interpreter: {sys.executable}", flush=True)
    if request.get("cache_dir"):
        with cache_lock(request["cache_dir"]):
            track_video(request)
    else:
        track_video(request)  # also supports the existing short smoke-test CLI


def track_video(request):
    """Infer, filter, and clean one local cam0 video using the existing model."""
    # Import the user's existing cleanup, without its destructive temp-directory runner.
    tracking_repo = Path(request.get("tracking_repo", Path(__file__).parent.parent / "Pupil_whisker_tracking"))
    sys.path.insert(0, str(tracking_repo))
    print("Loading the existing DeepLabCut environment and trained model...", flush=True)
    import pandas as pd
    import numpy as np
    import deeplabcut
    import yaml
    from whisker_dlc import config
    from whisker_dlc.tracking import clean_dlc_tracking

    video = Path(request["video"]).resolve()
    destination = Path(request["destination"]).resolve()
    # DLC appends a long scorer/snapshot name before writing metadata and HDF5.
    # Use extended drive/UNC paths at every output I/O boundary, including DLC
    # itself; publication-only handling is too late for direct network tracking.
    output = _io_path(destination)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Tracking destination must be an empty reserved run: {destination}")
    model_path = Path(request.get("config") or config.CONFIG_PATH)
    model_text = model_path.read_text(encoding="utf-8")
    project = yaml.safe_load(model_text)
    shuffle = int(request.get("shuffle", config.SHUFFLE))
    if project.get("engine", "pytorch") != "pytorch":
        raise ValueError("This workflow expects the existing PyTorch DLC project.")
    print(f"Model: {model_path}; iteration {project['iteration']}; shuffle {shuffle}", flush=True)
    # A previous run's saved config may be selected after cancelled retraining.
    # Keep it immutable and prevent DLC from relocating its project into outputs.
    videotype = video.suffix.lower()
    if videotype not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format {videotype!r}; expected {VIDEO_EXTENSIONS}.")
    with dlc_config_path(model_path, project["project_path"]) as active_config:
        deeplabcut.analyze_videos(str(active_config), [str(video)], videotype=videotype,
                                  save_as_csv=False, shuffle=shuffle,
                                  destfolder=str(output))
        deeplabcut.filterpredictions(str(active_config), [str(video)], videotype=videotype,
                                     save_as_csv=False, shuffle=shuffle,
                                     destfolder=str(output))
    filtered = list(output.glob(video.stem + "*_filtered.h5"))
    if len(filtered) != 1:
        raise ValueError(f"Expected one filtered tracking file; found {len(filtered)}.")
    raw = [p for p in output.glob(video.stem + "*.h5") if p not in filtered]
    if len(raw) != 1:
        raise ValueError(f"Expected one raw tracking file; found {len(raw)}.")
    cleaned = output / "cleaned.h5"
    shutil.copy2(filtered[0], cleaned)
    pupil_close_p = float(request.get("pupil_close_p", config.PUPIL_CLOSE_P))
    clean_dlc_tracking(str(cleaned), bounds=request["bounds"],
                       pupil_close_p=pupil_close_p, mask_low_p_coords=False)
    data = pd.read_hdf(cleaned)
    expected_n = request["frames"]
    if len(data) != expected_n or not np.array_equal(data.index, np.arange(expected_n)):
        raise ValueError(f"DLC produced {len(data)} frames; expected {expected_n}. No completion marker saved.")
    bodyparts = ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right",
                 "face_1", "face_2", "face_3", "Whisker_1")
    scorer = data.columns[0][0]
    for bp in bodyparts:
        for coord in ("x", "y", "likelihood"):
            if (scorer, bp, coord) not in data.columns:
                raise ValueError(f"Model output missing {bp}/{coord}")
    metadata = dict(schema=1, video_identity=request["video_identity"],
                    processing_video=str(video), interpreter=sys.executable,
                    cleaned_file=cleaned.name, raw_file=raw[0].name,
                    filtered_file=filtered[0].name, frames=len(data),
                    scorer=str(scorer), config=str(model_path),
                    config_sha256=hashlib.sha256(model_text.encode()).hexdigest(),
                    iteration=project["iteration"], shuffle=shuffle,
                    project_config=request.get("project_config", str(model_path)),
                    snapshotindex=project.get("snapshotindex"),
                    deeplabcut_version=deeplabcut.__version__, bounds=request["bounds"],
                    cleanup=dict(p_cutoff=config.P_CUTOFF, jump_threshold=config.JUMP_THRESHOLD,
                                 pupil_close_p=pupil_close_p,
                                 pupil_min_open=config.PUPIL_MIN_OPEN_POINTS,
                                 pupil_close_min_frames=config.PUPIL_CLOSE_MIN_FRAMES,
                                 pupil_geometry_fix=bool(request.get("pupil_geometry_fix", True)),
                                 pupil_axis_ratio_thresh=float(request.get("pupil_axis_ratio_thresh", config.PUPIL_AXIS_RATIO_THRESH))))
    # Keep the exact inference configuration as provenance without modifying the model.
    (output / "model_config.yaml").write_text(model_text, encoding="utf-8")
    temp = output / "complete.json.tmp"
    temp.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, output / "complete.json")
    print(f"Tracking complete: {destination / cleaned.name}", flush=True)


if __name__ == "__main__":
    main()

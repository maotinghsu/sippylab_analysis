"""DLC-only preparation/retraining worker; napari is launched separately by Qt.

Actions are deliberately separate: prepare outliers -> human edits in napari ->
explicit GUI confirmation -> retrain. Importing this file never changes a model.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "sippylab_analysis"))
from video_storage import atomic_json, cache_lock, copy_verified, file_digest, read_json, _io_path
from video_dlc import dlc_config_path


def validate_refinement_labels(folder, require_collected=False, collected_only=False):
    """Read-only validation of saved frame paths, allowing a labeled subset.

    Extracted images may intentionally have no human labels. They must not be
    filled from machine predictions or deleted just to make row counts match.
    Every saved row must instead identify a unique, existing image in this
    labeled-data folder. Missing bodypart coordinates (occlusions) stay intact.
    """
    # On this Windows DLC environment, PyTables can load an HDF5 DLL that
    # breaks a later h5py import. Initialize h5py before opening pandas HDFStore;
    # whisker_dlc's training helper needs h5py after label validation completes.
    import h5py  # noqa: F401 -- intentional native-library initialization
    import pandas as pd

    folder = Path(folder).resolve(strict=True)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    images = {path.resolve() for path in folder.glob("img*.*")
              if path.is_file() and path.suffix.lower() in image_extensions}
    collected = sorted(folder.glob("CollectedData_*.h5"))
    label_files = collected if collected_only else collected + sorted(folder.glob("machinelabels-iter*.h5"))
    if require_collected and not collected:
        raise ValueError(f"Save CollectedData labels in napari before retraining: {folder}")
    if not label_files:
        raise ValueError(f"No saved DLC label files in {folder}")
    report = dict(image_count=len(images), files={})
    for path in label_files:
        try:
            with pd.HDFStore(path, mode="r") as store:
                keys = store.keys()
                if len(keys) == 1:
                    key = keys[0]
                elif path not in collected and "/machinelabels" in keys:
                    # Match the existing launcher's handling of DLC issue #3072.
                    key = "/machinelabels"
                else:
                    raise ValueError("Expected one label table (or the named machinelabels table)")
                labels = store[key]
        except Exception as error:
            raise ValueError(f"Cannot read labels in {path.name}: {error}") from error
        if not isinstance(labels, pd.DataFrame) or labels.empty:
            raise ValueError(f"{path.name}: no saved labeled frames; save labels in napari first")
        if not isinstance(labels.columns, pd.MultiIndex) or "coords" not in labels.columns.names:
            raise ValueError(f"{path.name}: expected DLC bodypart/coordinate columns")
        if not {"x", "y"}.issubset(labels.columns.get_level_values("coords")):
            raise ValueError(f"{path.name}: missing x/y label coordinates")
        labeled_images = set()
        for entry in labels.index:
            parts = entry if isinstance(entry, tuple) else (entry,)
            if not all(isinstance(part, str) and part for part in parts):
                raise ValueError(f"{path.name}: invalid saved frame path {entry!r}")
            relative = Path("/".join(parts).replace("\\", "/"))
            frame_path = (folder.parent.parent / relative).resolve()
            if frame_path.parent != folder:
                raise ValueError(f"{path.name}: frame points outside this labeled-data folder: {entry!r}")
            if frame_path not in images or not frame_path.is_file():
                raise ValueError(f"{path.name}: missing extracted image: {entry!r}")
            if frame_path in labeled_images:
                raise ValueError(f"{path.name}: duplicate frame entry: {entry!r}")
            labeled_images.add(frame_path)
        report["files"][path.name] = dict(row_count=len(labels),
            unlabeled_images=sorted(image.name for image in images - labeled_images))
    return report


def stage_refinement_predictions(tracking, destination, metadata, require_metadata=True):
    """Copy selected raw predictions, recovering omitted sidecars from their run.

    Older publication could silently skip long Windows filenames. Only the
    recorded original completed run is eligible; compare provenance and actual
    files before using it. Never repair/overwrite the published or original run.
    """
    tracking, destination = Path(tracking), Path(destination)
    source = tracking
    raw_name = metadata["raw_file"]
    meta_name = Path(raw_name).stem + "_meta.pickle"
    required = [raw_name] + ([meta_name] if require_metadata else [])
    if any(not (_io_path(source) / name).is_file() for name in required):
        original = metadata.get("local_run")
        if not original:
            raise ValueError("Refinement needs the saved raw predictions and DLC metadata; "
                             "the selected tracking has missing files and no original run reference. "
                             "Existing cleaned tracking remains available.")
        source = Path(original)
        source_io = _io_path(source)
        original_metadata = read_json(source_io / "complete.json")
        if not original_metadata or any(not (source_io / name).is_file() for name in required):
            raise ValueError(f"Original completed tracking or its prediction files are unavailable: {source}. "
                             "Existing cleaned tracking remains available.")
        for key in ("video_identity", "raw_file", "cleaned_file", "scorer", "frames", "iteration",
                    "shuffle", "config_sha256", "snapshotindex"):
            if original_metadata.get(key) != metadata.get(key):
                raise ValueError(f"Original run does not match selected tracking ({key}); refusing recovery.")
        # The cleaned file allows recovery even if publication omitted raw.h5.
        compare = ["model_config.yaml", metadata["cleaned_file"]]
        if (_io_path(tracking) / raw_name).is_file():
            compare.append(raw_name)
        for name in compare:
            if file_digest(source / name) != file_digest(tracking / name):
                raise ValueError(f"Original run does not match selected tracking ({name}); refusing recovery.")
        print(f"Recovering prediction files from the matching original completed run: {source}", flush=True)

    output = _io_path(destination)
    output.mkdir()
    copy_verified(source / raw_name, output / raw_name)
    for sidecar in sorted(_io_path(source).glob(Path(raw_name).stem + "*.pickle")):
        copy_verified(sidecar, output / sidecar.name)
    return source


def prepare_refinement(request, deeplabcut, yaml):
    """Keep a durable project video and reuse the selected run's raw predictions."""
    video = Path(request["video"])
    tracking = Path(request["tracking_run"])
    destination = Path(request["destination"])
    metadata = read_json(_io_path(tracking) / "complete.json")
    if not metadata or not metadata.get("raw_file"):
        raise ValueError("Refinement needs a completed raw prediction run; run new tracking first.")
    project_config = Path(metadata.get("project_config", metadata["config"]))
    project = yaml.safe_load(project_config.read_text(encoding="utf-8"))
    project_folder = Path(project["project_path"])
    labels = project_folder / "labeled-data" / video.stem
    existing = list(labels.glob("CollectedData_*.h5")) + list(labels.glob("machinelabels-iter*.h5"))
    if existing:
        validate_refinement_labels(labels)
    raw_predictions = destination / "predictions"
    prediction_source = stage_refinement_predictions(tracking, raw_predictions, metadata,
                                                    require_metadata=not existing)
    inference_config = destination / "inference_config.yaml"
    copy_verified(tracking / "model_config.yaml", inference_config)

    durable_video = project_folder / "videos" / video.name
    if durable_video.exists():
        if file_digest(durable_video) != file_digest(video):
            raise ValueError(f"Another video already uses this project filename: {durable_video}")
    else:
        copy_verified(video, durable_video, print)

    # Register a real file, not a cache path that a later cleanup could invalidate.
    if str(durable_video) not in project.get("video_sets", {}):
        deeplabcut.add_new_videos(str(project_config), [str(durable_video)], copy_videos=False)

    if existing:
        print("Reusing existing labels; no second outlier set will be extracted.", flush=True)
    else:
        # DLC relocates project_path to the supplied config's parent directory.
        # Keep the chosen run's settings, but load them from the real project root.
        with dlc_config_path(inference_config, project_folder) as active_config:
            print(f"Refinement model project: {project_folder}; shuffle {metadata['shuffle']}", flush=True)
            deeplabcut.extract_outlier_frames(
                str(active_config), [str(durable_video)], videotype=".avi",
                shuffle=metadata["shuffle"], outlieralgorithm="jump", p_bound=0.8,
                automatic=True, destfolder=str(_io_path(raw_predictions)))
    if not (list(labels.glob("CollectedData_*.h5")) or list(labels.glob("machinelabels-iter*.h5"))):
        raise ValueError("No outlier labels were produced. Inspect the tracking and try manual extraction in DLC.")
    result = dict(action="prepare", labeled_folder=str(labels), durable_video=str(durable_video),
                  project_folder=str(project_folder),
                  project_config=str(project_config), shuffle=metadata["shuffle"],
                  prediction_source_run=str(prediction_source),
                  video_identity=metadata["video_identity"], interpreter=sys.executable)
    atomic_json(destination / "complete.json", result)


def retrain_model(request):
    """Called only after the GUI's explicit merge/retrain confirmation."""
    prepared = read_json(request["prepared_manifest"])
    labels = Path(prepared["labeled_folder"])
    label_report = validate_refinement_labels(labels, require_collected=True)
    for name, result in label_report["files"].items():
        if name.startswith("CollectedData_"):
            print(f"Accepting {name}: {result['row_count']} labeled frames from "
                  f"{label_report['image_count']} extracted images. "
                  f"{len(result['unlabeled_images'])} unlabeled images will not be added to training.", flush=True)
    destination = Path(request["destination"])
    copy_verified(prepared["project_config"], destination / "project_before_training.yaml")
    # Keep the sibling's training settings, but do not call its unsafe merge
    # wrapper: DLC can refuse that merge without raising an exception.
    from video_training import train_new_iteration
    training = train_new_iteration(prepared, destination, validate_refinement_labels)
    atomic_json(destination / "complete.json", dict(action="retrain", trained=True,
                project_config=prepared["project_config"], interpreter=sys.executable,
                label_validation=label_report, training=training))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    print(f"DLC refinement/training interpreter: {sys.executable}", flush=True)
    tracking_repo = Path(__file__).parent.parent / "Pupil_whisker_tracking"
    sys.path.insert(0, str(tracking_repo))
    if request["action"] == "retrain":
        prepared = read_json(request["prepared_manifest"])
        os.environ["WHISKER_DLC_CONFIG"] = prepared["project_config"]
        os.environ["WHISKER_DLC_SHUFFLE"] = str(prepared["shuffle"])
    import deeplabcut
    import yaml

    destination = Path(request["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Refinement destination must be an empty reserved run.")
    if request["action"] == "prepare":
        metadata = read_json(Path(request["tracking_run"]) / "complete.json")
        project_config = metadata.get("project_config", metadata["config"])
    else:
        project_config = prepared["project_config"]
    project_folder = Path(yaml.safe_load(Path(project_config).read_text(encoding="utf-8"))["project_path"])
    with cache_lock(request["cache_dir"]), cache_lock(project_folder):
        if request["action"] == "prepare":
            prepare_refinement(request, deeplabcut, yaml)
        elif request["action"] == "retrain":
            retrain_model(request)
        else:
            raise ValueError(f"Unknown refinement action: {request['action']}")


if __name__ == "__main__":
    main()

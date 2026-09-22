"""Version-safe DLC retraining, imported only by the separate DLC worker.

In DLC 3.0.0rc9, merge_datasets only checks folders and advances the iteration;
it does not merge label rows. An unfinished folder makes it return silently
without advancing. Here we explicitly choose saved human labels and reserve a
fresh iteration. DLC's create_training_dataset performs the actual label merge.
No folder is renamed, deleted, or automatically labeled to bypass that check.
"""
from copy import deepcopy
from pathlib import Path

from video_dlc import dlc_config_path
from video_storage import atomic_json, copy_verified, file_digest


# A partial/failed iteration is occupied too; retries must never overwrite it.
ITERATION_ROOTS = ("training-datasets", "dlc-models", "dlc-models-pytorch",
                   "evaluation-results", "evaluation-results-pytorch")


def iteration_paths(project, iteration):
    return [Path(project) / root / f"iteration-{iteration}" for root in ITERATION_ROOTS]


def next_iteration(project, current):
    """Choose above both the live config and every existing output iteration."""
    occupied = [int(current)]
    for root in ITERATION_ROOTS:
        for path in (Path(project) / root).glob("iteration-*"):
            suffix = path.name.removeprefix("iteration-")
            if suffix.isdecimal():
                occupied.append(int(suffix))
    return max(occupied) + 1


def plan_training(prepared, validate_labels):
    """Read-only preflight; also usable to inspect a real project without training."""
    import yaml

    config_path = Path(prepared["project_config"]).resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    project = Path(config["project_path"]).resolve(strict=True)
    if config_path.parent != project:
        raise ValueError("Retraining requires the live config inside the DLC project folder")
    if config.get("multianimalproject", False):
        raise ValueError("This refinement worker supports single-animal DLC projects only")
    selected = Path(prepared["labeled_folder"]).resolve(strict=True)
    videos, included, skipped = {}, [], []
    seen = set()
    for video, settings in config["video_sets"].items():
        # Configs may contain Windows paths even in a portable validation run.
        stem = Path(str(video).replace("\\", "/")).stem
        if stem in seen:
            raise ValueError(f"Multiple project videos share the labeled-data folder {stem}")
        seen.add(stem)
        folder = project / "labeled-data" / stem
        labels = folder / f"CollectedData_{config['scorer']}.h5"
        if not labels.is_file():
            skipped.append(dict(folder=str(folder), reason="No saved CollectedData for project scorer"))
            continue
        report = validate_labels(folder, require_collected=True, collected_only=True)
        included.append(dict(folder=str(folder), labels=str(labels), sha256=file_digest(labels),
                             row_count=report["files"][labels.name]["row_count"]))
        videos[video] = deepcopy(settings)
    if not any(Path(item["folder"]).resolve() == selected for item in included):
        raise ValueError("The selected refinement folder must be registered in video_sets and have "
                         f"saved CollectedData_{config['scorer']}.h5 labels")
    previous = int(config["iteration"])
    iteration = next_iteration(project, previous)
    training_config = deepcopy(config)
    training_config.update(iteration=iteration, video_sets=videos)
    return dict(project=str(project), project_config=str(config_path),
                config_sha256=file_digest(config_path), previous_iteration=previous,
                iteration=iteration, shuffle=int(prepared["shuffle"]),
                included=included, skipped=skipped, training_config=training_config)


def check_training_config(active_config, plan, auxiliary):
    """Fail closed if DLC resolves the config to another project/iteration."""
    config = auxiliary.read_config(str(active_config))
    expected = plan["training_config"]
    if (Path(config["project_path"]).resolve() != Path(plan["project"]).resolve()
            or int(config["iteration"]) != plan["iteration"]
            or config["video_sets"] != expected["video_sets"]):
        raise RuntimeError("DLC training config changed project, iteration, or label selection; stopping")
    return config


def verify_training_dataset(plan, config, auxiliary):
    """Require the new merged HDF5 to contain exactly the saved human label rows."""
    import h5py  # noqa: F401 -- initialize before PyTables on this Windows environment
    import pandas as pd

    tables = []
    for item in plan["included"]:
        if file_digest(item["labels"]) != item["sha256"]:
            raise RuntimeError(f"Labels changed during training preparation: {item['labels']}")
        frame = pd.read_hdf(item["labels"])
        # DLC normalizes old string indices into three-level image paths.
        paths = []
        for entry in frame.index:
            parts = entry if isinstance(entry, tuple) else (entry,)
            relative = Path("/".join(parts).replace("\\", "/"))
            resolved = (Path(plan["project"]) / relative).resolve()
            paths.append(resolved.relative_to(Path(plan["project"])).parts)
        frame.index = pd.MultiIndex.from_tuples(paths)
        tables.append(frame)
    expected = pd.concat(tables).sort_index()
    expected = expected.reindex(config["bodyparts"], axis=1, level="bodyparts")
    merged_path = (Path(plan["project"]) / auxiliary.get_training_set_folder(config)
                   / f"CollectedData_{config['scorer']}.h5")
    if not merged_path.is_file():
        raise RuntimeError("DLC did not create the new iteration's merged training dataset")
    actual = pd.read_hdf(merged_path).sort_index()
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_names=False)
    except AssertionError as error:
        raise RuntimeError("Merged training labels differ from the saved human labels; stopping") from error
    pupil = None
    if "Pupil_up" in config["bodyparts"]:
        pupil = int(actual.xs("Pupil_up", level="bodyparts", axis=1).notna().any(axis=1).sum())
        print(f"Pupil_up labeled frames in merged set: {pupil}/{len(actual)}", flush=True)
        if pupil < 50:
            print("Warning: fewer than 50 pupil-labeled frames; consider labeling more open-eye frames.", flush=True)
    print(f"Verified {len(actual)} saved rows in iteration-{plan['iteration']}: {merged_path}", flush=True)
    return dict(merged_file=str(merged_path), rows=len(actual), pupil_frames=pupil)


def train_new_iteration(prepared, destination, validate_labels):
    """Create, verify, train, evaluate; activate the new model only after success.

    The caller holds the project/cache locks and has obtained GUI confirmation.
    All training uses a working config in the real project root (DLC relocates
    configs otherwise). The live config and every old iteration stay untouched
    on failure/cancellation. Failed new iterations remain available for inspection.
    """
    import h5py  # noqa: F401 -- must precede native HDF5 readers imported below
    import deeplabcut
    import yaml
    from deeplabcut.utils import auxiliaryfunctions as auxiliary
    from whisker_dlc.config import DISPLAYITERS, SAVEITERS, MAXITERS

    plan = plan_training(prepared, validate_labels)
    project = Path(plan["project"])
    destination = Path(destination)
    atomic_json(destination / "training_plan.json", plan)
    for item in plan["skipped"]:
        print(f"Not included in this training run (left untouched): {item['folder']} -- {item['reason']}", flush=True)
    print(f"New training iteration: {plan['previous_iteration']} -> {plan['iteration']}; "
          f"shuffle {plan['shuffle']}", flush=True)
    paths = iteration_paths(project, plan["iteration"])
    if any(path.exists() for path in paths):
        raise RuntimeError("The proposed training iteration is already occupied; retry to allocate a new one")
    # An exclusive reservation also marks interrupted preparation as occupied.
    paths[0].mkdir(parents=True, exist_ok=False)
    snapshot = destination / "training_config.yaml"
    auxiliary.write_config(str(snapshot), plan["training_config"])
    with dlc_config_path(snapshot, project) as active_config:
        config = check_training_config(active_config, plan, auxiliary)
        if any(path.exists() for path in paths[1:]):
            raise RuntimeError("Model/evaluation output appeared in the reserved iteration; stopping")
        print("Creating a new dataset from saved human labels...", flush=True)
        deeplabcut.create_training_dataset(str(active_config), Shuffles=[plan["shuffle"]], userfeedback=False)
        config = check_training_config(active_config, plan, auxiliary)
        verification = verify_training_dataset(plan, config, auxiliary)
        # Save DLC's effective defaults as provenance before the expensive work.
        copy_verified(active_config, destination / "effective_training_config.yaml")
        print(f"Training iteration-{plan['iteration']}...", flush=True)
        deeplabcut.train_network(str(active_config), shuffle=plan["shuffle"],
                                displayiters=DISPLAYITERS, saveiters=SAVEITERS, maxiters=MAXITERS)
        check_training_config(active_config, plan, auxiliary)
        deeplabcut.evaluate_network(str(active_config), Shuffles=[plan["shuffle"]],
                                   plotting=False, show_errors=True)
        check_training_config(active_config, plan, auxiliary)
        # Do not silently activate an empty/no-op training result.
        checkpoints = [p for root in paths[1:3] for p in root.rglob("snapshot*")
                       if p.is_file() and p.suffix in {".pt", ".index"}]
        if not checkpoints:
            raise RuntimeError("Training returned without new model checkpoints; live config unchanged")
        live = Path(plan["project_config"])
        if file_digest(live) != plan["config_sha256"]:
            raise RuntimeError("Live project config changed during training; new model was not activated")
        # Preserve ALL registered videos, including unfinished MTH146 labels.
        # Stage the update before atomic replacement; never publish a partial YAML.
        # DLC's read_config can rewrite missing defaults even while reading.
        # Read plain YAML here so only the final atomic replacement changes it.
        live_config = yaml.safe_load(live.read_text(encoding="utf-8"))
        live_config["iteration"] = plan["iteration"]
        auxiliary.write_config(str(active_config), live_config)
        copy_verified(active_config, destination / "project_after_training.yaml")
        Path(active_config).replace(live)
    print(f"Training/evaluation complete. Activated iteration-{plan['iteration']}.", flush=True)
    return dict(previous_iteration=plan["previous_iteration"], iteration=plan["iteration"],
                shuffle=plan["shuffle"], included=plan["included"], skipped=plan["skipped"],
                verification=verification)

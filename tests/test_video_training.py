"""Version-safety tests use synthetic projects; never train a real model."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

import run_video_refinement as worker
import video_training as training
from video_storage import atomic_json, file_digest


def save_labels(folder, count):
    folder.mkdir(parents=True)
    for index in range(count + 2):
        (folder / f"img{index}.png").touch()
    columns = pd.MultiIndex.from_product([["MTH"], ["Pupil_up", "face_2"], ["x", "y"]],
                                        names=["scorer", "bodyparts", "coords"])
    rows = pd.MultiIndex.from_tuples([("labeled-data", folder.name, f"img{i}.png") for i in range(count)])
    frame = pd.DataFrame(1., index=rows, columns=columns)
    frame.iloc[0, :2] = float("nan")  # Closed pupil coordinates stay missing.
    frame.to_hdf(folder / "CollectedData_MTH.h5", key="keypoints", mode="w")


def tree_digests(root):
    return {str(path.relative_to(root)): file_digest(path) for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    save_labels(root / "labeled-data" / "historical", 3)
    save_labels(root / "labeled-data" / "MTH147", 18)
    unfinished = root / "labeled-data" / "MTH146"
    unfinished.mkdir()
    (unfinished / "img0.png").touch()
    (unfinished / "machinelabels-iter27.h5").write_bytes(b"unreviewed predictions, not training labels")
    config = dict(project_path=str(root), iteration=27, scorer="MTH", Task="Test", date="Jan7",
                  bodyparts=["Pupil_up", "face_2"], TrainingFraction=[0.95],
                  video_sets={str(root / "videos" / (name + ".avi")): {"crop": "0, 10, 0, 10"}
                              for name in ["historical", "MTH147", "MTH146"]})
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    for name in training.ITERATION_ROOTS:
        old = root / name / "iteration-27"
        old.mkdir(parents=True)
        (old / "previous.bin").write_bytes(b"preserve previous iteration")
    destination = tmp_path / "train_001"
    destination.mkdir()
    prepared = dict(project_config=str(root / "config.yaml"),
                    labeled_folder=str(root / "labeled-data" / "MTH147"), shuffle=7)
    return SimpleNamespace(root=root, prepared=prepared, destination=destination, config=config)


def fake_dlc(monkeypatch, project, failure=None):
    """Small filesystem-writing fake exercises the real orchestration/guards."""
    calls = []
    def read_config(path):
        return yaml.safe_load(Path(path).read_text())
    def write_config(path, config):
        Path(path).write_text(yaml.safe_dump(config))
    def dataset_folder(config):
        return Path("training-datasets") / f"iteration-{config['iteration']}" / "UnaugmentedDataSet_TestJan7"
    def create(config_path, **kwargs):
        calls.append("create")
        config = read_config(config_path)
        assert config["iteration"] > 27
        assert Path(config_path).parent == project.root
        assert len(config["video_sets"]) == 2
        assert kwargs == dict(Shuffles=[7], userfeedback=False)
        if failure == "create":
            raise RuntimeError("create failed")
        if failure == "no_dataset":
            return
        rows = [pd.read_hdf(project.root / "labeled-data" / Path(v).stem / "CollectedData_MTH.h5")
                for v in config["video_sets"]]
        merged = pd.concat(rows).sort_index()
        if failure == "missing_rows":
            merged = merged.iloc[:-1]
        elif failure == "changed_points":
            merged.iloc[-1, -1] = 99.
        folder = project.root / dataset_folder(config)
        folder.mkdir(parents=True)
        merged.to_hdf(folder / "CollectedData_MTH.h5", key="df_with_missing", mode="w")
        if failure == "old_iteration":
            config["iteration"] = 27
            write_config(config_path, config)
        if failure == "labels_changed":
            label = project.root / "labeled-data" / "MTH147" / "CollectedData_MTH.h5"
            row = pd.read_hdf(label)
            row.iloc[-1, -1] = 123.
            row.to_hdf(label, key="keypoints", mode="w")
    def train(config_path, **kwargs):
        calls.append("train")
        assert kwargs == dict(shuffle=7, displayiters=1000, saveiters=10000, maxiters=50000)
        if failure == "train":
            raise RuntimeError("train failed")
        if failure == "cancel":
            raise KeyboardInterrupt("cancelled")
        config = read_config(config_path)
        assert config["iteration"] > 27
        assert read_config(project.root / "config.yaml")["iteration"] == 27
        if failure != "no_checkpoint":
            model = project.root / "dlc-models-pytorch" / f"iteration-{config['iteration']}" / "model" / "train"
            model.mkdir(parents=True)
            (model / "snapshot-best-10.pt").write_bytes(b"fake checkpoint")
        if failure == "live_changed":
            live = read_config(project.root / "config.yaml")
            live["user_edit"] = "preserve this concurrent change"
            write_config(project.root / "config.yaml", live)
    def evaluate(config_path, **kwargs):
        calls.append("evaluate")
        assert kwargs == dict(Shuffles=[7], plotting=False, show_errors=True)
        if failure == "evaluate":
            raise RuntimeError("evaluate failed")
    auxiliary = SimpleNamespace(read_config=read_config, write_config=write_config,
                                get_training_set_folder=dataset_folder)
    dlc = SimpleNamespace(create_training_dataset=create, train_network=train, evaluate_network=evaluate)
    monkeypatch.setitem(sys.modules, "deeplabcut", dlc)
    monkeypatch.setitem(sys.modules, "deeplabcut.utils", SimpleNamespace(auxiliaryfunctions=auxiliary))
    monkeypatch.setitem(sys.modules, "whisker_dlc", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "whisker_dlc.config", SimpleNamespace(DISPLAYITERS=1000, SAVEITERS=10000, MAXITERS=50000))
    return calls


def test_read_only_plan_keeps_unfinished_folder_and_18_of_20(project):
    before = tree_digests(project.root)
    plan = training.plan_training(project.prepared, worker.validate_refinement_labels)
    assert plan["iteration"] == 28 and plan["previous_iteration"] == 27
    assert {Path(item["folder"]).name: item["row_count"] for item in plan["included"]} == {
        "historical": 3, "MTH147": 18}
    assert len(plan["skipped"]) == 1 and Path(plan["skipped"][0]["folder"]).name == "MTH146"
    assert tree_digests(project.root) == before


@pytest.mark.parametrize("root", training.ITERATION_ROOTS)
def test_allocator_skips_occupied_or_failed_iteration(project, root):
    (project.root / root / "iteration-28").mkdir()
    assert training.next_iteration(project.root, 27) == 29
    assert training.next_iteration(project.root, 30) == 31


def test_success_only_activates_new_iteration_after_evaluation(project, monkeypatch):
    before = tree_digests(project.root)
    calls = fake_dlc(monkeypatch, project)
    prepared = project.destination / "prepared.json"
    atomic_json(prepared, project.prepared)
    worker.retrain_model(dict(prepared_manifest=str(prepared), destination=str(project.destination)))
    result = json.loads((project.destination / "complete.json").read_text())
    assert calls == ["create", "train", "evaluate"]
    assert result["training"]["iteration"] == 28
    assert result["training"]["verification"]["rows"] == 21
    live = yaml.safe_load((project.root / "config.yaml").read_text())
    assert live == dict(project.config, iteration=28)  # ALL video registrations preserved.
    for path, digest in before.items():
        if path != "config.yaml":
            assert file_digest(project.root / path) == digest
    assert not list(project.root.glob(".sippylab_inference_*.yaml"))


@pytest.mark.parametrize("failure,expected_calls", [
    ("create", ["create"]), ("no_dataset", ["create"]),
    ("old_iteration", ["create"]), ("missing_rows", ["create"]),
    ("changed_points", ["create"]), ("train", ["create", "train"]),
    ("cancel", ["create", "train"]), ("evaluate", ["create", "train", "evaluate"]),
    ("no_checkpoint", ["create", "train", "evaluate"]),
])
def test_failures_never_touch_live_config_old_iterations_or_labels(project, monkeypatch, failure, expected_calls):
    before = tree_digests(project.root)
    calls = fake_dlc(monkeypatch, project, failure)
    with pytest.raises((RuntimeError, KeyboardInterrupt)):
        training.train_new_iteration(project.prepared, project.destination, worker.validate_refinement_labels)
    assert calls == expected_calls
    for path, digest in before.items():
        assert file_digest(project.root / path) == digest
    assert not (project.destination / "complete.json").exists()
    assert not list(project.root.glob(".sippylab_inference_*.yaml"))
    assert training.next_iteration(project.root, 27) == 29  # Never reuse failed 28.


@pytest.mark.parametrize("failure,expected_calls", [
    ("labels_changed", ["create"]), ("live_changed", ["create", "train", "evaluate"]),
])
def test_concurrent_edits_stop_training_or_activation(project, monkeypatch, failure, expected_calls):
    calls = fake_dlc(monkeypatch, project, failure)
    with pytest.raises(RuntimeError, match="changed during"):
        training.train_new_iteration(project.prepared, project.destination, worker.validate_refinement_labels)
    assert calls == expected_calls
    assert yaml.safe_load((project.root / "config.yaml").read_text())["iteration"] == 27


def test_iteration_guard_rejects_non_advancing_config_before_create(project, monkeypatch):
    before = tree_digests(project.root)
    calls = fake_dlc(monkeypatch, project)
    original = training.plan_training
    def bad_plan(*args):
        plan = original(*args)
        plan["training_config"]["iteration"] = 27
        return plan
    monkeypatch.setattr(training, "plan_training", bad_plan)
    with pytest.raises(RuntimeError, match="changed project, iteration"):
        training.train_new_iteration(project.prepared, project.destination, worker.validate_refinement_labels)
    assert calls == []
    for path, digest in before.items():
        assert file_digest(project.root / path) == digest


def test_occupied_iteration_detected_before_any_dlc_calls(project, monkeypatch):
    calls = fake_dlc(monkeypatch, project)
    plan = training.plan_training(project.prepared, worker.validate_refinement_labels)
    (project.root / "dlc-models-pytorch" / "iteration-28").mkdir()
    monkeypatch.setattr(training, "plan_training", lambda *args: plan)
    with pytest.raises(RuntimeError, match="already occupied"):
        training.train_new_iteration(project.prepared, project.destination, worker.validate_refinement_labels)
    assert calls == []


def test_selected_folder_without_matching_scorer_never_trains(project, monkeypatch):
    project.prepared["labeled_folder"] = str(project.root / "labeled-data" / "MTH146")
    calls = fake_dlc(monkeypatch, project)
    with pytest.raises(ValueError, match="selected refinement folder"):
        training.train_new_iteration(project.prepared, project.destination, worker.validate_refinement_labels)
    assert calls == []
    assert not (project.root / "training-datasets" / "iteration-28").exists()


def test_fresh_dlc_config_and_merge_compatibility(project):
    """Real DLC YAML/label merger, with model creation/training/evaluation stubbed.

    Writes only this synthetic pytest project; no GPU work or weight downloads.
    A fresh process also exercises this workstation's native HDF5 import order.
    """
    python = Path(os.environ.get("SIPPYLAB_TEST_DLC_PYTHON",
                                 r"C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe"))
    repo = Path(__file__).resolve().parents[1]
    sibling = repo.parent / "Pupil_whisker_tracking"
    if not python.is_file() or not (sibling / "whisker_dlc" / "config.py").is_file():
        pytest.skip("Local DEEPLABCUT environment / training settings unavailable")
    before = tree_digests(project.root)
    prepared_file = project.destination / "prepared.json"
    atomic_json(prepared_file, project.prepared)
    script = """
import sys
from pathlib import Path
import deeplabcut
import yaml
from run_video_refinement import validate_refinement_labels
from video_training import plan_training, train_new_iteration
from video_storage import read_json
sys.path.insert(0, sys.argv[3])
prepared = read_json(sys.argv[1])
plan = plan_training(prepared, validate_refinement_labels)
from deeplabcut.utils import auxiliaryfunctions as aux
from deeplabcut.generate_training_dataset.trainingsetmanipulation import merge_annotateddatasets
def create(config_path, **kwargs):
    cfg = aux.read_config(config_path)
    assert cfg['iteration'] == 28
    output = Path(cfg['project_path']) / aux.get_training_set_folder(cfg)
    output.mkdir(parents=True)
    merge_annotateddatasets(cfg, output)  # Real DLC row merger, synthetic images/labels.
def train(config_path, **kwargs):
    cfg = aux.read_config(config_path)
    assert cfg['iteration'] == 28
    assert yaml.safe_load(Path(prepared['project_config']).read_text())['iteration'] == 27
    output = Path(cfg['project_path']) / 'dlc-models-pytorch' / 'iteration-28' / 'train'
    output.mkdir(parents=True)
    (output / 'snapshot-fake.pt').write_bytes(b'synthetic test marker, NOT model weights')
deeplabcut.create_training_dataset = create
deeplabcut.train_network = train
deeplabcut.evaluate_network = lambda *args, **kwargs: None
result = train_new_iteration(prepared, Path(sys.argv[2]), validate_refinement_labels)
assert result['verification']['rows'] == 21
assert aux.read_config(prepared['project_config'])['iteration'] == 28
print('Real DLC config and label-merge compatibility OK; no actual model training')
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run([str(python), "-c", script, str(prepared_file), str(project.destination), str(sibling)],
                            cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "compatibility OK" in result.stdout
    for path, digest in before.items():
        if path != "config.yaml":
            assert file_digest(project.root / path) == digest

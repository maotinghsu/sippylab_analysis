"""A new trained iteration must not silently reopen an older run's predictions."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sippylab_analysis.video_dlc import model_selection, tracking_matches_model, newer_trained_config
from sippylab_analysis import video_gui
from sippylab_analysis.video_gui import VideoWindow
from sippylab_analysis.infusion_gui import TrackingBridge
from test_video_session import app


SCORER = "DLC_Resnet50_Pupil_Whisker_movementJan7shuffle7_snapshot_100"


@pytest.fixture
def models(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    config = dict(project_path=str(project), Task="Pupil_Whisker_movement", date="Jan7",
                  engine="pytorch", iteration=39, snapshotindex=-1, TrainingFraction=[.95])
    live = project / "config.yaml"
    live.write_text(yaml.safe_dump(config), encoding="utf-8")
    saved = tmp_path / "previous_model.yaml"
    saved.write_text(yaml.safe_dump(dict(config, iteration=34)), encoding="utf-8")
    checkpoint = (project / "dlc-models-pytorch" / "iteration-39"
                  / "Pupil_Whisker_movementJan7-trainset95shuffle7" / "train" / "snapshot-best-080.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"mock checkpoint; inference is never run")
    metadata = dict(project_config=str(live), iteration=34, snapshotindex=-1, shuffle=7, scorer=SCORER)
    return SimpleNamespace(live=live, saved=saved, checkpoint=checkpoint, metadata=metadata)


def test_iterations_are_distinct_even_with_the_same_scorer_and_snapshot(models):
    selection = model_selection(models.live, 7)
    assert tracking_matches_model(models.metadata, selection) is False
    assert tracking_matches_model(dict(models.metadata, iteration=39), selection) is True
    assert tracking_matches_model(dict(models.metadata, iteration=39, shuffle=1), selection) is False
    assert tracking_matches_model(dict(models.metadata, iteration=39, snapshotindex=0), selection) is False
    config = yaml.safe_load(models.live.read_text())
    config.update(video_sets={"another.avi": {}}, pcutoff=.9)
    models.live.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert model_selection(models.live, 7) == selection  # unrelated config edits do not invalidate tracking


def test_unavailable_or_legacy_models_do_not_block_saved_tracking(models, tmp_path):
    assert model_selection(tmp_path / "unavailable.yaml") is None
    assert tracking_matches_model({}, model_selection(models.live)) is None
    assert tracking_matches_model(models.metadata, None) is None
    models.live.write_text("invalid: [yaml", encoding="utf-8")
    assert model_selection(models.live) is None


def test_fallback_is_released_only_for_a_newer_trained_live_selection(models):
    before = models.saved.read_bytes()
    assert newer_trained_config(models.live, models.saved, 7)
    assert not newer_trained_config(models.live, models.saved, 1)
    assert not newer_trained_config(models.live, models.live, 7)
    models.checkpoint.unlink()
    assert not newer_trained_config(models.live, models.saved, 7)
    assert models.saved.read_bytes() == before


@pytest.mark.parametrize("window_type", [VideoWindow, TrackingBridge])
@pytest.mark.parametrize("choose_saved", [False, True])
def test_single_old_run_requires_visible_model_choice(app, models, tmp_path, monkeypatch, window_type, choose_saved):
    window = window_type()
    window.model_config.setText(str(models.live))
    window.output_dir = tmp_path / "output"
    old = window.output_dir / "tracking" / "run_001" / "cleaned.h5"
    calls, prompts = [], []
    monkeypatch.setattr(video_gui, "tracking_candidates", lambda *a: ([(old, models.metadata)], []))
    monkeypatch.setattr(window, "new_tracking", lambda: calls.append("new"))
    monkeypatch.setattr(window, "begin_analysis", lambda path, meta: calls.append((path, meta)))
    def choose(parent, title, prompt, choices, initial, editable):
        prompts.append(prompt)
        assert initial == 0 and "iteration 39" in choices[0]
        assert "iteration 34" in choices[1]
        return choices[int(choose_saved)], True
    monkeypatch.setattr(video_gui.QInputDialog, "getItem", choose)
    before = models.live.read_bytes(), models.saved.read_bytes()
    window.set_busy(True)
    try:
        window.session_ready(SimpleNamespace())
        assert calls == ([(old, models.metadata)] if choose_saved else ["new"])
        assert prompts and "Current iteration: 39" in prompts[0]
        assert (models.live.read_bytes(), models.saved.read_bytes()) == before
    finally:
        window.close()


def test_matching_model_is_preferred_over_first_alphabetical_run(app, models, tmp_path, monkeypatch):
    window = VideoWindow()
    window.output_dir = tmp_path
    window.model_config.setText(str(models.live))
    old, current = tmp_path / "run_001" / "cleaned.h5", tmp_path / "run_002" / "cleaned.h5"
    current_meta = dict(models.metadata, iteration=39)
    monkeypatch.setattr(video_gui, "tracking_candidates", lambda *a: ([(old, models.metadata), (current, current_meta)], []))
    choices_seen, opened = [], []
    def choose(parent, title, prompt, choices, initial, editable):
        choices_seen.extend(choices)
        return choices[initial], True
    monkeypatch.setattr(video_gui.QInputDialog, "getItem", choose)
    monkeypatch.setattr(window, "begin_analysis", lambda path, meta: opened.append(path))
    monkeypatch.setattr(window, "new_tracking", lambda: pytest.fail("The current model already has saved tracking"))
    try:
        window.session_ready(SimpleNamespace())
        assert opened == [current] and "iteration 39" in choices_seen[0]
        assert SCORER in choices_seen[0] and SCORER in choices_seen[1]
    finally:
        window.close()


def test_persisted_training_fallback_advances_without_modifying_provenance(app, models, tmp_path):
    window = VideoWindow()
    window.model_config.setText(str(models.live))
    window.inference_config = str(models.saved)
    before = models.saved.read_bytes()
    try:
        assert window.tracking_config() == str(models.live)
        assert window.inference_config == str(models.live)
        assert models.saved.read_bytes() == before
        window.inference_config = str(models.saved)
        models.checkpoint.unlink()
        assert window.tracking_config() == str(models.saved)  # incomplete live model retains fallback
    finally:
        window.close()


def test_fallback_honors_its_saved_shuffle(app, models, tmp_path):
    window = VideoWindow()
    window.model_config.setText(str(models.live))
    window.inference_config = str(models.saved)
    window.output_dir = tmp_path
    (tmp_path / "inference_model.json").write_text(json.dumps(dict(shuffle=1)), encoding="utf-8")
    try:
        assert window.tracking_config() == str(models.saved)  # only shuffle 7 has a new checkpoint
        assert window.tracking_model_selection()["shuffle"] == 1
    finally:
        window.close()


def test_old_qc_offers_updated_tracking_before_refining(app, models, tmp_path, monkeypatch):
    window = VideoWindow()
    window.model_config.setText(str(models.live))
    track = tmp_path / "tracking"
    track.mkdir()
    (track / "complete.json").write_text(json.dumps(models.metadata), encoding="utf-8")
    window.current_tracking_path = track / "cleaned.h5"
    window.refinement_options = {"outlier_algorithm": "manual", "frames": [12]}
    calls = []
    monkeypatch.setattr(video_gui.QInputDialog, "getItem", lambda parent, title, prompt, choices, *a: (choices[0], True))
    monkeypatch.setattr(window, "new_tracking", lambda: calls.append("new"))
    monkeypatch.setattr(window, "launch_worker", lambda *a: pytest.fail("Old predictions must not be extracted silently"))
    try:
        window.refine_tracking_ready()
        assert calls == ["new"] and window.refinement_options is None
        assert not (tmp_path / "refinement").exists()
    finally:
        window.close()

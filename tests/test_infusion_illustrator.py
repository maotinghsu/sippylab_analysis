"""Portable SVG typography and optional, transactional native Illustrator saves."""
from types import SimpleNamespace
import subprocess
import xml.etree.ElementTree as ET

import pytest
from matplotlib import rc_context, rcParams
from PyQt5.QtCore import QSettings

from sippylab_analysis import infusion_illustrator as illustrator
from sippylab_analysis import infusion_group_plots as plots
from sippylab_analysis.infusion_figure_layout import prepare_figure, save_exact_figure
from sippylab_analysis.infusion_figure_gui import FigurePopup
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_pupil_comparison import analyze_pupil_pairs, save_pupil_comparison
from test_infusion_batch import app
from test_infusion_trial_layouts import dispose, sample_figure
from test_infusion_group import synthetic_result
from test_infusion_pupil_comparison import mocked_load, pairs, params


def test_svg_uses_arial_preserves_explicit_fonts_and_embeds_images(tmp_path):
    fig = sample_figure()
    explicit = fig.axes[1].text(.5, .5, "Chosen font", fontfamily="Times New Roman")
    prepare_figure(fig, "illustrator_fonts")
    assert fig._suptitle.get_fontfamily() == ["Arial"]
    assert explicit.get_fontfamily() == ["Times New Roman"]
    with rc_context({"svg.fonttype": "path", "svg.image_inline": False}):
        save_exact_figure(fig, tmp_path/"figure.svg")
        assert rcParams["svg.image_inline"] is False
    root = ET.parse(tmp_path/"figure.svg").getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    text = root.findall(".//s:text", ns)
    assert text and all("font-family: 'Arial'" in t.get("style") or
                        "font-family: 'Times New Roman'" in t.get("style") for t in text)
    images = root.findall(".//s:image", ns)
    assert images and all(image.get("{http://www.w3.org/1999/xlink}href").startswith(
        "data:image/png;base64,") for image in images)
    assert list(tmp_path.iterdir()) == [tmp_path/"figure.svg"]


@pytest.mark.parametrize("outcome", ["success", "error", "missing", "invalid"])
def test_ai_stages_before_replacing_destination(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(illustrator, "require_illustrator", lambda: None)
    target = tmp_path/"figure.AI"
    target.write_bytes(b"existing figure")
    def convert(script_path):
        script = script_path.read_text(encoding="utf-8")
        assert "new IllustratorSaveOptions" in script and "options.pdfCompatible = true" in script
        assert "doc.textFrames.length != count" in script
        assert "previous.activate()" in script and "DONOTSAVECHANGES" in script
        assert target.read_bytes() == b"existing figure"
        assert (script_path.parent/"figure.svg").is_file()
        if outcome == "error":
            raise OSError("Illustrator busy")
        if outcome != "missing":
            (script_path.parent/"figure.ai").write_bytes(
                b"%PDF-mocked native save" if outcome == "success" else b"invalid")
    monkeypatch.setattr(illustrator, "_run_script", convert)
    if outcome == "success":
        save_exact_figure(sample_figure(), target)
        assert target.read_bytes() == b"%PDF-mocked native save"
    else:
        with pytest.raises(OSError):
            save_exact_figure(sample_figure(), target)
        assert target.read_bytes() == b"existing figure"
    assert list(tmp_path.iterdir()) == [target]


def test_ai_unavailable_does_not_affect_svg_or_create_ai(tmp_path, monkeypatch):
    monkeypatch.setattr(illustrator.sys, "platform", "unsupported")
    with pytest.raises(OSError, match="requires Adobe Illustrator"):
        save_exact_figure(sample_figure(), tmp_path/"figure.ai")
    assert not list(tmp_path.iterdir())
    save_exact_figure(sample_figure(), tmp_path/"figure.svg")
    assert (tmp_path/"figure.svg").is_file()


@pytest.mark.parametrize("failure", ["timeout", "busy", "no_acknowledgement"])
def test_automation_failures_are_actionable(tmp_path, monkeypatch, failure):
    def run(*args, **kwargs):
        assert kwargs["env"]["SIPPYLAB_AI_SCRIPT"] == str(tmp_path/"script.jsx")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args[0], 120)
        return SimpleNamespace(returncode=1 if failure == "busy" else 0,
                               stderr="Illustrator busy" if failure == "busy" else "", stdout="")
    monkeypatch.setattr(illustrator.subprocess, "run", run)
    with pytest.raises(OSError, match="Illustrator"):
        illustrator._run_script(tmp_path/"script.jsx")


def test_script_paths_are_escaped_without_replacing_path_text(tmp_path):
    source = tmp_path/"SOURCE_DESTINATION.svg"
    save_exact_figure(sample_figure(), source)
    script = illustrator._conversion_script(source, tmp_path/"it's a $WIDTH figure.ai")
    assert "SOURCE_DESTINATION.svg" in script
    assert "it's a $WIDTH figure.ai" in script


def test_toolbar_offers_ai_and_adds_extension(app, tmp_path, monkeypatch):
    popup = FigurePopup(GroupSettings(QSettings(str(tmp_path/"ai.ini"), QSettings.IniFormat)))
    saved = []
    def dialog(*args):
        assert "Adobe Illustrator (*.ai)" in args[-1]
        return str(tmp_path/"selected"), "Adobe Illustrator (*.ai)"
    monkeypatch.setattr("sippylab_analysis.infusion_figure_gui.QFileDialog.getSaveFileName", dialog)
    monkeypatch.setattr(illustrator, "save_ai_figure", lambda fig, dest, dpi: saved.append((dest, dpi)))
    try:
        popup.set_figure(sample_figure(), "ai_toolbar", "AI export")
        popup.toolbar._actions["save_figure"].trigger()
        assert saved == [(tmp_path/"selected.ai", popup.dpi.value())]
    finally:
        dispose(popup)


@pytest.mark.parametrize("enabled", [False, True])
def test_group_and_pupil_batches_include_ai_only_when_selected(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(illustrator, "require_illustrator", lambda: None)
    calls = []
    def save_ai(fig, path, dpi):
        assert path.with_suffix(".svg").is_file()
        assert path.with_suffix(".png").is_file()
        calls.append(path)
        path.write_bytes(b"%PDF-mocked native save")
    monkeypatch.setattr(illustrator, "save_ai_figure", save_ai)
    result = synthetic_result()
    choice = next(c for c in plots.figure_choices(result) if c["kind"] == "heatmap")
    monkeypatch.setattr(plots, "figure_choices", lambda _: [choice])
    group = plots.save_group_results(result, tmp_path, save_ai=enabled)
    mocked_load(monkeypatch)
    pupil = save_pupil_comparison(analyze_pupil_pairs(pairs(), params()), tmp_path, save_ai=enabled)
    for folder in (group, pupil):
        assert (folder/"complete.json").is_file()
        svgs, ais = list(folder.rglob("*.svg")), list(folder.rglob("*.ai"))
        assert len(ais) == (len(svgs) if enabled else 0)
    assert bool(calls) == enabled


def test_failed_native_batch_never_publishes_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(illustrator, "require_illustrator", lambda: None)
    def fail(*args):
        raise OSError("Illustrator busy")
    monkeypatch.setattr(illustrator, "save_ai_figure", fail)
    result = synthetic_result()
    choice = next(c for c in plots.figure_choices(result) if c["kind"] == "heatmap")
    monkeypatch.setattr(plots, "figure_choices", lambda _: [choice])
    with pytest.raises(OSError, match="busy"):
        plots.save_group_results(result, tmp_path, save_ai=True)
    mocked_load(monkeypatch)
    with pytest.raises(OSError, match="busy"):
        save_pupil_comparison(analyze_pupil_pairs(pairs(), params()), tmp_path, save_ai=True)
    assert not list(tmp_path.rglob("complete.json"))


def test_batch_ai_checkbox_is_optional_and_follows_figure_control(app, tmp_path):
    window = InfusionGroupWindow(QSettings(str(tmp_path/"batch.ini"), QSettings.IniFormat))
    try:
        assert not window.save_ai.isChecked()
        window.save_ai.setChecked(True)
        window.save_figures.setChecked(False)
        assert not window.save_ai.isEnabled()
        window.save_figures.setChecked(True)
        assert window.save_ai.isEnabled()
    finally:
        dispose(window)

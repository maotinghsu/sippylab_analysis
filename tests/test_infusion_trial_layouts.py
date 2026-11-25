"""Trial identities and the shared, persistent popup/export layout workflow."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
from PIL import Image
from matplotlib import rc_context, rcParams
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QSettings, QCoreApplication, QEvent

from sippylab_analysis.infusion_dataset import _read_node
from sippylab_analysis.infusion_group import (GroupParameters, analyze_recording, analyze_followup,
    build_groups, attach_followup_groups, validate_selection)
from sippylab_analysis.infusion_group_identity import trial_key, trial_fields
from sippylab_analysis.infusion_group_movement import (MovementGroupParameters,
    build_movement_groups, attach_followup_movement_groups)
from sippylab_analysis import infusion_group_plots as plots
from sippylab_analysis.infusion_figure_layout import (prepare_figure, capture_layout,
    apply_layout, valid_layout, save_exact_figure)
from sippylab_analysis.infusion_figure_gui import FigurePopup, DockWorkspace
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_batch import app
from test_infusion_group import metadata, numerical_session, synthetic_result


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_trial_identity_uses_recording_not_neuron_or_revision():
    first = metadata(source="M1_1_0038")
    same = dict(first, path="new_revision.h5", file_mtime_ns=999)
    second = dict(first, session_id="M1_1_0063", source_recording_id="M1_1_0063")
    assert trial_key(first) == trial_key(same)
    assert trial_key(first) != trial_key(second)
    assert "neuron 1" in trial_fields(first)["trial_label"]
    no_patch = dict(first, raw_cell_id=None)
    assert "neuron 1" in trial_fields(no_patch)["trial_label"]
    assert no_patch["raw_cell_id"] is None
    fallback = dict(first, raw_cell_id=None, source_recording_id="", session_id="LFP_session")
    assert trial_key(fallback)[-1] == "LFP_session"
    assert "neuron" not in trial_fields(fallback)["trial_label"]


def test_one_lfp_region_per_mouse_resolves_aliases_without_mutation():
    rows = [metadata(source="one"), metadata(source="two"), metadata(mouse="M2")]
    rows[0]["lfp_region"] = "RSP"
    rows[1]["lfp_region"] = ""
    rows[2]["lfp_region"] = "DLS"
    before = deepcopy(rows)
    chosen = validate_selection(rows)
    assert [r["lfp_region"] for r in chosen] == ["RSC", "RSC", "DLS"]
    assert rows == before
    rows[1]["lfp_region"] = "DMS"
    with pytest.raises(ValueError, match="Conflicting LFP regions for mouse M1"):
        validate_selection(rows)
    rows[0]["include_lfp"] = rows[1]["include_lfp"] = False
    assert len(validate_selection(rows)) == 3  # Vm selection is independent.


def test_lfp_heatmaps_moving_and_tables_keep_first_trial_per_mouse():
    first = analyze_recording(numerical_session(), metadata(source="M1_1_0038"), GroupParameters())
    records = [first, deepcopy(first), deepcopy(first)]
    records[1]["metadata"].update(session_id="M1_1_0063", source_recording_id="M1_1_0063")
    records[2]["metadata"].update(mouse_id="M2")
    for record, value in zip(records, (2., 6., 10.)):
        record["metadata"].update(trial_fields(record["metadata"]))
        record["signals"]["lfp"]["spectrum"]["psd"][:] = value
        record["signals"]["lfp"]["power_series"]["power"][:] = value
        record["signals"]["lfp"]["moving"]["mean_delta"][:] = value
    result = dict(records=records, groups=build_groups(records), skipped=[], parameters=asdict(GroupParameters()))
    group = next(g for g in result["groups"] if g["signal"] == "lfp")
    display = plots.group_heatmap(result, group, plots.HeatmapDisplay())
    np.testing.assert_allclose(display["psd"], 6.)
    assert (display["contributing_units"] == 2).all()
    assert (display["contributing_mice"] == 2).all()
    summary = group["power_series"]
    np.testing.assert_allclose(summary["mean"], 6.)
    np.testing.assert_allclose(summary["sem"], np.std([2, 10], ddof=1)/np.sqrt(2))
    np.testing.assert_allclose(group["moving"]["metrics"]["mean_delta"]["mean"], 6.)
    tables = plots.export_tables(result)
    rows = [r for r in tables["units"] if r["signal"] == "lfp"]
    assert len({r["trial_id"] for r in rows}) == 2
    assert all(r["recordings"] == 1 for r in rows)
    stats = [r for r in tables["statistics"] if r["signal"] == "lfp"]
    assert all(r["test"] == "descriptive" and np.isnan(r["p_value"]) for r in stats)
    assert all(r["n"] == 2 and r["mouse_count"] == 2 for r in stats)


def test_lfp_followups_attach_to_their_original_trial():
    params = GroupParameters(lfp_filter_enabled=False, followup_end_s=30.)
    first_row, second_row = metadata(source="M1_1_0038"), metadata(source="M1_1_0063")
    first = analyze_recording(numerical_session(), first_row, params)
    second = analyze_recording(numerical_session(), second_row, params)
    later_session = numerical_session()
    later_session["metadata"] = dict(baseline_reference=dict(role="followup", session_id="M1_1_0063", elapsed_from_infusion_s=300.))
    later = analyze_followup(later_session, metadata(source="later"), params, second, numerical_session())
    records = [first, second, later]
    groups = build_groups(records)
    attach_followup_groups(groups, records)
    lfp = next(g for g in groups if g["signal"] == "lfp")
    assert len(lfp["units"]) == 1 and lfp["mouse_count"] == 1
    assert "linked_timepoints" not in lfp  # The follow-up belongs to the excluded second trial.
    assert later["metadata"]["trial_id"] == second["metadata"]["trial_id"]
    assert later["metadata"]["session_id"] == "later"


def movement_record(source, count, value):
    periods = {p: dict(count=count, valid_duration_s=10., rate_hz=count/10.,
               traces={s: dict(events=np.full((count, 3), value)) for s in ("vm", "lfp")})
               for p in ("pre", "early", "late")}
    return dict(metadata=metadata(source=source), movement=dict(trace_time_s=np.arange(3.),
        types=dict(whisker=dict(review="approved", periods=periods))))


def test_movement_trial_threshold_and_followup_association():
    records = [movement_record("M1_1_0038", 2, 2.), movement_record("M1_1_0063", 4, 8.)]
    groups = build_movement_groups(records, MovementGroupParameters(3))
    lfp = next(g for g in groups if g["signal"] == "lfp")
    vm = next(g for g in groups if g["signal"] == "vm")
    rate = next(g for g in groups if g["signal"] == "rate")
    assert np.isnan(lfp["early_mean"]).all()
    assert lfp["included_event_counts"] == [0, 0, 0]
    assert len(lfp["units"]) == 1 and len(vm["units"]) == len(rate["units"]) == 1
    np.testing.assert_allclose(vm["early_mean"], 6.)  # Event pooling within the cell remains.
    later = movement_record("later", 3, 11.)
    later["linked_followup"] = True
    later["metadata"]["baseline_reference"] = dict(session_id="M1_1_0063")
    info = later["movement"]["types"]["whisker"]
    info["periods"] = dict(followup=info["periods"]["early"])
    attach_followup_movement_groups(groups, records+[later], 3)
    assert np.isnan(lfp["units"][0]["followup"]).all()
    assert (lfp["followup"]["n"] == 0).all() and len(lfp["units"]) == 1


def sample_figure():
    fig = Figure(figsize=(8, 6), constrained_layout=True)
    axes = fig.subplots(2, 1)
    mesh = axes[0].imshow(np.arange(12.).reshape(3, 4), aspect="auto")
    axes[1].plot([0, 1], [0, 1], label="Trace")
    axes[1].legend()
    fig.colorbar(mesh, ax=axes[0], label="PSD (units/Hz)")
    fig.suptitle("Editable panels, colorbar, title and legend")
    return fig


def test_svg_keeps_individual_labels_fonts_and_panel_groups(tmp_path):
    fig = sample_figure()
    fig.suptitle("Editable infusion\nSecond title line", fontsize=16, fontweight="bold")
    fig.axes[1].set_xlabel("Time (s)")
    fig.axes[1].set_ylabel("Vm (mV)")
    fig.axes[2].set_ylabel("PSD (µV²/Hz)")
    label = fig.axes[1].text(.2, .8, "Infusion Δ", transform=fig.axes[1].transAxes,
                             fontfamily="DejaVu Serif", fontsize=13, fontstyle="italic")
    fig.axes[1].text(.7, .2, r"$10^{-3}$", transform=fig.axes[1].transAxes)
    prepare_figure(fig, "editable_svg")
    positions = [ax.get_position().bounds for ax in fig.axes]
    output = tmp_path/"editable.svg"
    with rc_context({"svg.fonttype": "path", "savefig.bbox": "tight"}):
        save_exact_figure(fig, output)
        assert rcParams["svg.fonttype"] == "path"
        assert rcParams["savefig.bbox"] == "tight"
    root = ET.parse(output).getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    texts = root.findall(".//svg:text", ns)
    content = ["".join(text.itertext()).strip() for text in texts]
    for expected in ("Editable infusion", "Second title line", "Time (s)", "Vm (mV)",
                     "PSD (µV²/Hz)", "Infusion Δ", "Trace"):
        assert content.count(expected) == 1
    annotation = texts[content.index("Infusion Δ")]
    assert "DejaVu Serif" in annotation.attrib["style"]
    assert "italic" in annotation.attrib["style"] and "13px" in annotation.attrib["style"]
    assert root.findall(".//svg:tspan", ns)  # Scientific notation remains text too.
    groups = root.findall(".//svg:g", ns)
    text_groups = [group for group in groups if group.get("id", "").startswith("text_")]
    assert text_groups
    assert all(group.findall(".//svg:text", ns) for group in text_groups)
    assert all(not group.findall(".//svg:use", ns) for group in text_groups)
    assert len([g for g in groups if g.get("id", "").startswith("axes_")]) == 3
    assert root.attrib["viewBox"] == "0 0 576 432"
    assert (root.attrib["width"], root.attrib["height"]) == ("576pt", "432pt")
    np.testing.assert_allclose([ax.get_position().bounds for ax in fig.axes], positions)
    assert label.get_fontfamily() == ["DejaVu Serif"]
    fig.clear()


def test_failed_export_restores_global_settings(tmp_path, monkeypatch):
    fig = Figure()
    def fail(*args, **kwargs):
        raise OSError("Export unavailable")
    monkeypatch.setattr(fig, "savefig", fail)
    with rc_context({"svg.fonttype": "path", "savefig.bbox": "tight"}):
        with pytest.raises(OSError, match="Export unavailable"):
            save_exact_figure(fig, tmp_path/"failed.svg")
        assert rcParams["svg.fonttype"] == "path"
        assert rcParams["savefig.bbox"] == "tight"


def test_popup_edits_persist_and_export_exact_dimensions(app, tmp_path, monkeypatch):
    settings = GroupSettings(QSettings(str(tmp_path/"layouts.ini"), QSettings.IniFormat))
    popup = FigurePopup(settings)
    fig = sample_figure()
    try:
        popup.set_figure(fig, "test_heatmap", "Selected recording")
        popup.show()
        app.processEvents()
        popup.width.setValue(9.)
        popup.height.setValue(7.)
        popup.dpi.setValue(100)
        popup.elements.setCurrentIndex(0)
        for spin, value in zip(popup.geometry, (.15, .55, .6, .28)):
            spin.setValue(value)
        popup.elements.setCurrentIndex(2)  # Colorbar is independently positioned.
        popup.geometry[0].setValue(.86)
        popup.geometry[2].setValue(.025)
        config = deepcopy(popup.config)
        assert valid_layout(fig, config)
        np.testing.assert_allclose(fig.axes[0].get_position().bounds, [.15, .55, .6, .28])
        output = tmp_path/"edited.png"
        monkeypatch.setattr("sippylab_analysis.infusion_figure_gui.QFileDialog.getSaveFileName",
                            lambda *a: (str(output), "PNG (*.png)"))
        with rc_context({"savefig.bbox": "tight"}):
            popup.save_figure()
        with Image.open(output) as image:
            assert image.size == (900, 700)
        popup.width.setValue(8.37)
        popup.zoom.setValue(53)
        app.processEvents()
        assert fig.get_figwidth() == pytest.approx(8.37)
        popup.width.setValue(9.)
        popup.close()
        restored = prepare_figure(sample_figure(), "test_heatmap", settings.load_figure_layouts())
        np.testing.assert_allclose(restored.get_size_inches(), [9, 7])
        for ax, bounds in zip(restored.axes, config["axes"]):
            np.testing.assert_allclose(ax.get_position().bounds, bounds)
        assert "/" not in restored._layout_key  # Safe for HDF5 dictionary keys.
        popup.set_figure(restored, "test_heatmap", "Another recording")
        popup.reset_layout()
        np.testing.assert_allclose(restored.get_size_inches(), [8, 6])
        assert popup.canvas.width() == round(8*popup.zoom.value())
    finally:
        dispose(popup)


def test_popup_drag_changes_selected_panel_only(app, tmp_path):
    popup = FigurePopup(GroupSettings(QSettings(str(tmp_path/"drag.ini"), QSettings.IniFormat)))
    try:
        popup.set_figure(sample_figure(), "drag", "Drag test")
        popup.canvas.draw()
        old = deepcopy(popup.config["axes"])
        popup.edit.setChecked(True)
        box = popup.figure.axes[0].get_window_extent()
        x, y = box.x0+box.width/2, box.y0+box.height/2
        popup.press(SimpleNamespace(button=1, x=x, y=y))
        popup.motion(SimpleNamespace(x=x+20, y=y-20))
        popup.release(None)
        assert popup.config["axes"][0] != old[0]
        assert popup.config["axes"][1:] == old[1:]
    finally:
        dispose(popup)


@pytest.mark.parametrize("extension", ["png", "svg", "pdf"])
def test_toolbar_save_after_layout_reparenting(app, tmp_path, monkeypatch, extension):
    popup = FigurePopup(GroupSettings(QSettings(str(tmp_path/"toolbar.ini"), QSettings.IniFormat)))
    errors, validations = [], []
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args[1]))
    output = tmp_path/f"toolbar.{extension}"
    monkeypatch.setattr("sippylab_analysis.infusion_figure_gui.QFileDialog.getSaveFileName",
                        lambda *a: (str(output), f"{extension.upper()} (*.{extension})"))
    try:
        popup.set_figure(sample_figure(), "toolbar", "Toolbar export", lambda: validations.append(True))
        popup.show()
        app.processEvents()
        assert popup.toolbar.parent() is popup.body  # Qt reparents widgets inserted in a layout.
        popup.width.setValue(9.)
        popup.height.setValue(7.)
        popup.dpi.setValue(100)
        before = len(validations)
        with rc_context({"savefig.bbox": "tight", "svg.fonttype": "path"}):
            popup.toolbar._actions["save_figure"].trigger()
        assert not errors
        assert len(validations) == before + 2  # Source checked before and after the dialog.
        assert output.is_file() and output.stat().st_size > 0
        if extension == "png":
            with Image.open(output) as image:
                assert image.size == (900, 700)
        elif extension == "svg":
            root = ET.parse(output).getroot()
            assert root.findall(".//{http://www.w3.org/2000/svg}text")
            assert root.attrib["viewBox"] == "0 0 648 504"
        else:
            assert output.read_bytes().startswith(b"%PDF-")
    finally:
        dispose(popup)


def test_stale_popup_cannot_save_or_keep_old_canvas(app, tmp_path, monkeypatch):
    popup = FigurePopup(GroupSettings(QSettings(str(tmp_path/"stale.ini"), QSettings.IniFormat)))
    warnings = []
    monkeypatch.setattr("sippylab_analysis.infusion_figure_gui.QMessageBox.warning", lambda *a: warnings.append(a[-1]))
    def changed():
        raise ValueError("Source changed since selection")
    try:
        popup.set_figure(sample_figure(), "stale", "Old data", changed)
        popup.save_figure()
        assert warnings == ["Source changed since selection"]
        assert popup.figure is None and popup.canvas is None
        assert not popup.save_button.isEnabled()
    finally:
        dispose(popup)


def test_batch_export_reuses_popup_preset_and_saves_it_in_hdf5(app, tmp_path, monkeypatch):
    result = synthetic_result()
    choice = next(c for c in plots.figure_choices(result) if c["kind"] == "heatmap")
    fig = plots.make_figure(result, choice)
    config = capture_layout(fig, 100)
    config.update(width=8., height=7.)
    result["display_settings"] = dict(figure_layouts={fig._layout_key: config})
    monkeypatch.setattr(plots, "figure_choices", lambda _: [choice])
    with rc_context({"svg.fonttype": "path"}):
        folder = plots.save_group_results(result, tmp_path, save_figures=True)
    with Image.open(next(folder.rglob("*.png"))) as image:
        assert image.size == (800, 700)
    root = ET.parse(next(folder.rglob("*.svg"))).getroot()
    assert root.findall(".//{http://www.w3.org/2000/svg}text")
    assert root.attrib["viewBox"] == "0 0 576 504"
    with h5py.File(folder/"group_results.h5") as handle:
        restored = _read_node(handle["display_settings"])
        assert restored["figure_layouts"][fig._layout_key]["width"] == 8.


def test_all_steps_have_docks_and_popup_buttons_and_clear_stale_results(app, tmp_path, monkeypatch):
    from sippylab_analysis import infusion_group_gui
    monkeypatch.setattr(infusion_group_gui, "check_source", lambda row: None)
    window = InfusionGroupWindow(QSettings(str(tmp_path/"ui.ini"), QSettings.IniFormat))
    try:
        window.show()
        window.analysis_ready(synthetic_result())
        app.processEvents()
        assert len(window.dock_workspaces) == 23
        assert all(host.docks for host in window.dock_workspaces)
        assert set(window.preview_buttons) == set(window.preview_layouts)
        assert not window.popups  # Loading results does not force popup windows open.
        window.open_preview("power")
        assert window.popups["power"].isVisible()
        assert window.popups["power"].isWindow()
        window.invalidate()
        assert window.popups["power"].figure is None
        assert not window.popups["power"].save_button.isEnabled()
        assert window.preview_buttons["power"].text().startswith("Preview / Save")
        host = window.dock_workspaces[0]
        dock = host.docks[-1]
        host.addDockWidget(Qt.RightDockWidgetArea, dock)
        host.save_layout()
        restored = DockWorkspace(window.settings, host.key)
        from PyQt5.QtWidgets import QWidget
        for panel in host.docks:
            restored.add_panel(panel.windowTitle(), QWidget())
        restored.finish()
        assert restored.dockWidgetArea(restored.docks[-1]) == Qt.RightDockWidgetArea
        dispose(restored)
    finally:
        dispose(window)

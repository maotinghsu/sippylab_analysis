"""Tests for interactive cell/mouse hover inspection, click-to-pin, and legend sample sizes across group figures."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings

from sippylab_analysis import infusion_group_plots as plots
from sippylab_analysis.infusion_figure_gui import FigurePopup
from sippylab_analysis.infusion_figure_interactive import (
    format_sample_size,
    format_unit_identity,
    individual_trace_artists,
)
from sippylab_analysis.infusion_figure_layout import save_exact_figure, valid_layout
from sippylab_analysis.infusion_group import (
    GroupParameters,
    analyze_followup,
    analyze_recording,
    attach_followup_groups,
    build_groups,
)
from sippylab_analysis.infusion_group_movement import (
    MovementGroupParameters,
    build_movement_bin_groups,
    build_movement_groups,
)
from sippylab_analysis.infusion_group_ramp_comparison import (
    build_ramp_comparisons,
    compare_ramp_groups,
    ramp_comparison_figure,
)
from sippylab_analysis.infusion_group_ramps import build_ramp_groups
from sippylab_analysis.infusion_group_resistance import (
    compare_resistance_groups,
    resistance_figure,
)
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_pupil_comparison import (
    analyze_pupil_pairs,
    comparison_figure as pupil_comparison_figure,
)
from test_infusion_batch import app
from test_infusion_categories import ramp_record
from test_infusion_group import metadata, numerical_session
from test_infusion_group_movement import source_row as movement_source_row, synthetic_session as movement_session
from test_infusion_pupil_comparison import mocked_load as pupil_mocked_load, pairs as pupil_pairs, params as pupil_params
from sippylab_analysis.infusion_group_movement import MOVEMENT_TYPES, MovementParameters, analyze_movement, review_signature


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _legend_texts(fig):
    texts = []
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            texts.extend(t.get_text() for t in leg.get_texts())
    for leg in fig.legends:
        texts.extend(t.get_text() for t in leg.get_texts())
    return texts


def _multi_unit_infusion_result():
    p = GroupParameters(lfp_filter_enabled=False, followup_end_s=30.0)
    s1 = numerical_session()
    s1["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 28, 10, 0, 0.0]))
    m1 = metadata(mouse="MTH901", cell="41", source="rec_001")
    m1.update(recording_date="2026-09-28", session_id="rec_001_2026-09-28T10-00-00")
    r1 = analyze_recording(s1, m1, p)

    s2 = numerical_session()
    s2["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 28, 10, 30, 0.0]))
    s2["wavesurfer"]["vm_mV"] += 3.0
    m2 = metadata(mouse="MTH901", cell="42", source="rec_002")
    m2.update(recording_date="2026-09-28", session_id="rec_002_2026-09-28T10-30-00")
    r2 = analyze_recording(s2, m2, p)

    s3 = numerical_session()
    s3["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 29, 11, 0, 0.0]))
    s3["wavesurfer"]["vm_mV"] -= 2.0
    s3["wavesurfer"]["lfp_uV"] += 5.0
    m3 = metadata(mouse="MTH902", cell="77", source="rec_003")
    m3.update(recording_date="2026-09-29", session_id="rec_003_2026-09-29T11-00-00")
    r3 = analyze_recording(s3, m3, p)

    # Second treatment group for interval/moving comparisons
    s4 = numerical_session()
    s4["wavesurfer"]["vm_mV"] += 6.0
    m4 = metadata(mouse="MTH903", cell="88", source="rec_004")
    m4.update(treatment="Saline", dose_mg_kg="0", recording_date="2026-09-30")
    r4 = analyze_recording(s4, m4, p)

    # Linked follow-ups for r1 and r3
    f1_sess = deepcopy(s1)
    f1_sess["metadata"] = dict(
        baseline_reference=dict(role="followup", session_id=m1["session_id"], elapsed_from_infusion_s=300.0)
    )
    f1_meta = deepcopy(m1)
    f1_meta.update(session_id="followup_001", source_recording_id="followup_001")
    f1 = analyze_followup(f1_sess, f1_meta, p, r1, s1)

    f3_sess = deepcopy(s3)
    f3_sess["metadata"] = dict(
        baseline_reference=dict(role="followup", session_id=m3["session_id"], elapsed_from_infusion_s=300.0)
    )
    f3_meta = deepcopy(m3)
    f3_meta.update(session_id="followup_003", source_recording_id="followup_003")
    f3 = analyze_followup(f3_sess, f3_meta, p, r3, s3)

    # Ramp records across 2 mice / 3 cells
    rr1 = ramp_record("ramp_1", [100, 110, 120], [130, 140, 150])
    rr1["metadata"].update(mouse_id="MTH901", raw_cell_id="41", recording_date="2026-09-28", treatment="Cocaine", dose_mg_kg="10")
    rr2 = ramp_record("ramp_2", [120, 125, 130], [160, 165, 170])
    rr2["metadata"].update(mouse_id="MTH902", raw_cell_id="77", recording_date="2026-09-29", treatment="Cocaine", dose_mg_kg="10")
    rr3 = ramp_record("ramp_3", [90, 95, 100], [92, 97, 102])
    rr3["metadata"].update(mouse_id="MTH903", raw_cell_id="88", recording_date="2026-09-30", treatment="Saline", dose_mg_kg="0")

    records = [r1, r2, r3, r4, f1, f3]
    groups = build_groups(records) + build_ramp_groups([rr1, rr2, rr3])
    attach_followup_groups(groups, records)

    # Movement records
    mv_criteria = MovementParameters()
    mv_group_params = MovementGroupParameters(1)
    mv_records = []
    for mouse_id, cell_id, rec_id, shift in (("MTH901", "41", "mv1", 0.0), ("MTH902", "77", "mv2", 2.0)):
        ms = movement_session()
        ms["wavesurfer"]["vm_mV"] += shift
        mr = movement_source_row(mouse=mouse_id, session_id=rec_id)
        mr["raw_cell_id"] = cell_id
        sig = review_signature(mr, mv_criteria)
        approvals = {name: dict(status="approved", signature=sig) for name in MOVEMENT_TYPES}
        mv_data = analyze_movement(
            ms,
            mr,
            mv_criteria,
            GroupParameters(pre_start_s=-50, post_end_s=50, lfp_filter_enabled=False),
            {"vm": ms["wavesurfer"]["vm_mV"], "lfp": ms["wavesurfer"]["lfp_uV"]},
            approvals,
        )
        mv_records.append(dict(metadata=mr, movement=mv_data, infusion_intervals_s=[(60.0, 65.0)]))

    movement_groups = build_movement_groups(mv_records, mv_group_params)
    movement_bin_groups = build_movement_bin_groups(mv_records)

    return dict(
        analysis_category="all",
        parameters=asdict(p),
        movement_parameters=asdict(mv_criteria),
        movement_group_parameters=asdict(mv_group_params),
        selection=[r["metadata"] for r in records],
        records=records,
        skipped=[],
        groups=groups,
        ramp_comparisons=build_ramp_comparisons(groups),
        movement_groups=movement_groups,
        movement_bin_groups=movement_bin_groups,
    )


def test_format_sample_size_and_unit_identity():
    assert format_sample_size(8, "cell", 4) == "n = 8 cells, 4 mice"
    assert format_sample_size(1, "cell", 1) == "n = 1 cell, 1 mouse"
    assert format_sample_size(5, "trial", 5) == "n = 5 trials, 5 mice"
    assert format_sample_size(5, "mouse") == "n = 5 mice"
    assert format_sample_size(1, "mouse") == "n = 1 mouse"

    cell_lbl = format_unit_identity(["MTH901", "2026-09-28", "41"], "cell")
    assert "Mouse: MTH901" in cell_lbl and "Cell: 41" in cell_lbl and "2026-09-28" in cell_lbl
    trial_lbl = format_unit_identity(["MTH902", "2026-09-29", "rec_003"], "trial")
    assert "Mouse: MTH902" in trial_lbl and "Trial: rec_003" in trial_lbl
    mouse_lbl = format_unit_identity("MTH901", "mouse")
    assert mouse_lbl == "Mouse: MTH901"


def test_all_group_figures_include_sample_size_in_legend_and_hide_static_unit_ids(monkeypatch):
    result = _multi_unit_infusion_result()
    choices = plots.figure_choices(result)
    group_choices = [c for c in choices if plots.choice_level(c) == "group"]
    assert group_choices

    # Also test interval and moving comparison figures
    vm_bins = [c for c in choices if c["kind"] == "bins" and c["signal"] == "vm" and c["metric"] == "mean"]
    vm_moving = [c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["metric"] == "mean"]
    extra_choices = [
        dict(kind="bins_compare", first=vm_bins[0], second=vm_bins[1], title="Bins compare"),
        dict(kind="moving_compare", first=vm_moving[0], second=vm_moving[1], title="Moving compare"),
    ]

    forbidden_tokens = {"MTH901", "MTH902", "MTH903", "cell 41", "cell 42", "cell 77", "rec_001", "rec_002", "rec_003"}

    for choice in group_choices + extra_choices:
        fig = plots.make_figure(result, choice)
        try:
            if choice["kind"] == "heatmap":
                # Spectral PSD heatmaps must keep ax.get_legend() is None per domain invariant
                assert fig.axes[0].get_legend() is None
                assert "n = " in fig.axes[0].get_title() or "n = " in fig._suptitle.get_text()
                continue
            legends = _legend_texts(fig)
            assert legends, f"Expected legend on group figure kind={choice['kind']}"
            assert any("n = " in text for text in legends), f"Missing sample size in legend for {choice['kind']}: {legends}"
            # Verify no Mouse ID or Cell ID leaks into static legends or y-tick labels
            for text in legends:
                assert not any(tok in text for tok in forbidden_tokens), f"Leaked ID in legend of {choice['kind']}: {text}"
            for ax in fig.axes:
                for tick in ax.get_yticklabels():
                    t_str = tick.get_text()
                    assert not any(tok in t_str for tok in forbidden_tokens), f"Leaked ID in ytick of {choice['kind']}: {t_str}"
        finally:
            fig.clear()

    # Check Cocaine - Saline pupil comparison group figure
    pupil_mocked_load(monkeypatch)
    pupil_res = analyze_pupil_pairs(pupil_pairs(), pupil_params())
    p_fig = pupil_comparison_figure(pupil_res, mouse_id=None)
    try:
        p_legends = _legend_texts(p_fig)
        assert p_legends == ["Mouse mean ± SEM (n = 2 mice)"]
        assert all("M1" not in t and "M2" not in t for t in p_legends)
        p_indiv = individual_trace_artists(p_fig)
        assert p_indiv and all(not a.get_visible() for a in p_indiv)
    finally:
        p_fig.clear()

    # Check Passive Membrane Properties (resistance) group & comparison figures
    res_group_1 = dict(
        treatment="Cocaine",
        dose_mg_kg="10",
        cell_type="D1",
        region="DLS",
        period="PRE",
        n=2,
        mouse_count=2,
        units=[
            dict(unit=["MTH901", "2026-09-28", "41"], recording_count=1, series_MOhm=15.0, total_MOhm=180.0, membrane_MOhm=165.0, tau_ms=12.0, capacitance_pF=72.7),
            dict(unit=["MTH902", "2026-09-29", "77"], recording_count=1, series_MOhm=18.0, total_MOhm=210.0, membrane_MOhm=192.0, tau_ms=14.0, capacitance_pF=72.9),
        ],
        summary={m: dict(mean=100.0, sem=5.0, n=2) for m in ("series_MOhm", "total_MOhm", "membrane_MOhm", "tau_ms", "capacitance_pF")},
    )
    res_group_2 = deepcopy(res_group_1)
    res_group_2["period"] = "POST"
    res_comp = compare_resistance_groups(res_group_1, res_group_2, "membrane_MOhm", paired=True)
    res_result = dict(groups=[res_group_1, res_group_2], comparisons=[res_comp], records=[])

    for kind in ("group", "comparison"):
        r_fig = resistance_figure(res_result, kind, 0)
        try:
            r_legends = _legend_texts(r_fig)
            assert any("n = 2 cells, 2 mice" in t for t in r_legends)
            assert all("MTH901" not in t and "MTH902" not in t for t in r_legends)
        finally:
            r_fig.clear()


def test_hover_highlight_click_to_pin_and_clean_export_in_popup(app, tmp_path):
    result = _multi_unit_infusion_result()
    choice = next(
        c for c in plots.figure_choices(result)
        if c["kind"] == "mean" and result["groups"][c["index"]]["signal"] == "vm"
    )
    fig = plots.make_figure(result, choice)
    settings = GroupSettings(QSettings(str(tmp_path / "popup.ini"), QSettings.IniFormat))
    popup = FigurePopup(settings)
    try:
        popup.set_figure(fig, "paired_vm_mean", "Vm mean preview")
        popup.show()
        popup.canvas.draw()
        app.processEvents()

        # Single-group paired plot shows individual traces by default
        assert popup.show_individuals.isEnabled()
        assert popup.show_individuals.isChecked()

        ax = fig.axes[0]
        unit_line = next(line for line in ax.lines if getattr(line, "_hover_label", None))
        orig_lw = float(unit_line.get_linewidth())
        x0, y0 = float(unit_line.get_xdata()[0]), float(unit_line.get_ydata()[0])
        px, py = ax.transData.transform((x0, y0))

        # 1. Hover over the cell's paired line -> reveals Mouse ID & Cell ID and thickens line
        popup.motion(SimpleNamespace(x=px, y=py, inaxes=ax, xdata=x0, ydata=y0))
        assert popup.hover._annotation is not None
        hover_text = popup.hover._annotation.get_text()
        assert "Mouse: MTH901" in hover_text
        assert ("Cell: 41" in hover_text or "Cell: 42" in hover_text)
        assert float(unit_line.get_linewidth()) > orig_lw

        # 2. Move away to empty corner -> unpinned callout disappears and style restores
        empty_px, empty_py = ax.transData.transform((0.5, y0 + 500.0))
        popup.motion(SimpleNamespace(x=empty_px, y=empty_py, inaxes=ax, xdata=0.5, ydata=y0 + 500.0))
        assert popup.hover._annotation is None
        assert float(unit_line.get_linewidth()) == pytest.approx(orig_lw)

        # 3. Left-click on the trace -> pins the callout so moving away keeps it visible
        popup.press(SimpleNamespace(button=1, x=px, y=py, inaxes=ax, xdata=x0, ydata=y0))
        assert popup.hover._pinned is True
        assert popup.hover._annotation is not None
        assert "[Pinned" in popup.hover._annotation.get_text()

        popup.motion(SimpleNamespace(x=empty_px, y=empty_py, inaxes=ax, xdata=0.5, ydata=y0 + 500.0))
        assert popup.hover._pinned is True
        assert popup.hover._annotation is not None

        # 4. Exporting SVG & PNG while pinned must NOT bake the tooltip into exported files
        svg_path = tmp_path / "clean_export.svg"
        png_path = tmp_path / "clean_export.png"
        save_exact_figure(fig, svg_path)
        save_exact_figure(fig, png_path)
        svg_content = svg_path.read_text(encoding="utf-8")
        assert "Mouse: MTH901" not in svg_content
        assert "[Pinned" not in svg_content
        with Image.open(png_path) as img:
            assert img.size[0] > 0 and img.size[1] > 0
        # Live popup still retains the pinned callout after export completes
        assert popup.hover._pinned is True
        assert popup.hover._annotation is not None
        assert valid_layout(fig, popup.config)

        # 5. Clicking empty space unpins and clears the callout
        popup.press(SimpleNamespace(button=1, x=empty_px, y=empty_py, inaxes=ax, xdata=0.5, ydata=y0 + 500.0))
        assert popup.hover._pinned is False
        assert popup.hover._annotation is None

        # 6. Hovering a scatter point on delta_ax reveals Mouse ID & Cell ID
        delta_ax = fig.axes[1]
        sc = delta_ax.collections[0]
        offsets = np.asarray(sc.get_offsets(), float)
        s_px, s_py = delta_ax.transData.transform(offsets[0])
        popup.motion(SimpleNamespace(x=s_px, y=s_py, inaxes=delta_ax, xdata=float(offsets[0, 0]), ydata=float(offsets[0, 1])))
        assert popup.hover._annotation is not None
        assert "Mouse: MTH" in popup.hover._annotation.get_text()
    finally:
        dispose(popup)


def test_multi_curve_individual_traces_toggle_and_heatmap_bar_hover(app, tmp_path):
    result = _multi_unit_infusion_result()
    psd_choice = next(
        c for c in plots.figure_choices(result)
        if c["kind"] == "psd" and result["groups"][c["index"]]["signal"] == "vm"
    )
    psd_fig = plots.make_figure(result, psd_choice)
    settings = GroupSettings(QSettings(str(tmp_path / "toggle.ini"), QSettings.IniFormat))
    popup = FigurePopup(settings)
    try:
        popup.set_figure(psd_fig, "psd_group", "Group PSD")
        popup.canvas.draw()
        # Multi-curve PSD hides individual traces by default
        indiv = individual_trace_artists(psd_fig)
        assert indiv
        assert popup.show_individuals.isEnabled()
        assert not popup.show_individuals.isChecked()
        assert all(not a.get_visible() for a in indiv)

        # Toggling checkbox ON reveals individual unit traces for hover inspection
        popup.show_individuals.setChecked(True)
        assert all(a.get_visible() for a in indiv)
        target_line = indiv[0]
        ax = psd_fig.axes[0]
        x0, y0 = float(target_line.get_xdata()[1]), float(target_line.get_ydata()[1])
        px, py = ax.transData.transform((x0, y0))
        popup.motion(SimpleNamespace(x=px, y=py, inaxes=ax, xdata=x0, ydata=y0))
        assert popup.hover._annotation is not None
        assert "Mouse: MTH" in popup.hover._annotation.get_text()

        # Toggling checkbox OFF hides individual traces and clears active individual hover
        popup.show_individuals.setChecked(False)
        assert all(not a.get_visible() for a in indiv)
        assert popup.hover._annotation is None

        # Test unit-row hover on movement_heatmap and default-visible trace hover on movement_trace
        mv_trace_choice = next(
            c for c in plots.figure_choices(result)
            if c["kind"] == "movement_trace" and result["movement_groups"][c["index"]]["signal"] == "vm"
        )
        mv_trace_fig = plots.make_figure(result, mv_trace_choice)
        popup.set_figure(mv_trace_fig, "mv_trace", "Movement trace")
        popup.canvas.draw()
        assert popup.show_individuals.isEnabled()
        assert popup.show_individuals.isChecked()
        mv_indiv = individual_trace_artists(mv_trace_fig)
        assert mv_indiv and all(a.get_visible() for a in mv_indiv)
        t_ax = next(ax for ax in mv_trace_fig.axes if any(l in mv_indiv for l in ax.lines))
        target_mv_line = next(l for l in t_ax.lines if l in mv_indiv)
        tx, ty = float(target_mv_line.get_xdata()[1]), float(target_mv_line.get_ydata()[1])
        t_px, t_py = t_ax.transData.transform((tx, ty))
        popup.motion(SimpleNamespace(x=t_px, y=t_py, inaxes=t_ax, xdata=tx, ydata=ty))
        assert popup.hover._annotation is not None
        assert "Mouse: MTH" in popup.hover._annotation.get_text()
        assert "Cell:" in popup.hover._annotation.get_text()
        popup.hover.clear(redraw=False)

        mv_heat_choice = next(
            c for c in plots.figure_choices(result)
            if c["kind"] == "movement_heatmap" and result["movement_groups"][c["index"]]["signal"] == "vm"
        )
        mv_fig = plots.make_figure(result, mv_heat_choice)
        popup.set_figure(mv_fig, "mv_heatmap", "Movement heatmap")
        popup.canvas.draw()
        h_ax = next(ax for ax in mv_fig.axes if ax.images)
        h_px, h_py = h_ax.transData.transform((0.0, 0.5))
        popup.motion(SimpleNamespace(x=h_px, y=h_py, inaxes=h_ax, xdata=0.0, ydata=0.5))
        assert popup.hover._annotation is not None
        assert "Mouse: MTH901" in popup.hover._annotation.get_text()
        assert "Cell: 41" in popup.hover._annotation.get_text()

        # Test scatter point hover on grouped recording_intervals
        rec_int_choice = next(c for c in plots.figure_choices(result) if c["kind"] == "recording_intervals")
        rec_fig = plots.make_figure(result, rec_int_choice)
        popup.set_figure(rec_fig, "rec_intervals", "Recording intervals")
        popup.canvas.draw()
        r_ax = rec_fig.axes[0]
        coll = next(c for c in r_ax.collections if getattr(c, "_hover_labels", None))
        offsets = coll.get_offsets()
        idx = next(i for i, lbl in enumerate(coll._hover_labels) if "Cell 41 → Cell 42" in lbl)
        bx, by = float(offsets[idx, 0]), float(offsets[idx, 1])
        b_px, b_py = r_ax.transData.transform((bx, by))
        popup.motion(SimpleNamespace(x=b_px, y=b_py, inaxes=r_ax, xdata=bx, ydata=by))
        assert popup.hover._annotation is not None
        assert "Mouse: MTH901" in popup.hover._annotation.get_text()
        assert "Cell 41 → Cell 42" in popup.hover._annotation.get_text()
    finally:
        dispose(popup)

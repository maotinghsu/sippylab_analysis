"""Tests for editable font size, line thickness, and marker size across infusion figures."""
from copy import deepcopy
from dataclasses import asdict
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter
from PIL import Image
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings

from sippylab_analysis import infusion_group_plots as plots
from sippylab_analysis import infusion_pupil_comparison as pupil_comp
from sippylab_analysis.infusion_figure_gui import FigurePopup
from sippylab_analysis.infusion_figure_interactive import FigureHoverController, tag_unit_line
from sippylab_analysis.infusion_figure_layout import (
    GLOBAL_STYLE_KEY,
    STYLE_KEYS,
    apply_layout,
    apply_presets,
    apply_style,
    capture_layout,
    capture_style,
    merge_styles,
    prepare_figure,
    restore_default_style,
    save_exact_figure,
    valid_layout,
    valid_style,
)
from sippylab_analysis.infusion_group_fp import FPAnalysisParameters
from sippylab_analysis.infusion_group_fp_plots import fp_group_timecourse_figure, save_fp_group_results
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_resistance import resistance_figure, save_resistance_results
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_pupil_comparison import PupilComparisonParameters, comparison_figure, save_pupil_comparison
from test_infusion_batch import app
from test_infusion_group import metadata, numerical_session, synthetic_result
from test_infusion_pupil_comparison import mocked_load, pairs as pupil_pairs


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _rich_style_figure():
    fig = Figure(figsize=(8.5, 6.0), constrained_layout=True)
    ax, ax_bar = fig.subplots(2, 1)
    x = np.array([0.0, 1.0, 2.0])
    # Individual trace (tagged)
    indiv, = ax.plot(x, [0.5, 1.0, 1.5], color="0.7", linewidth=0.7, label="Unit 1")
    tag_unit_line(indiv, "Mouse: M1 | Cell: 1", individual=True, default_visible=True)
    # Main curve with markers
    main_line, = ax.plot(x, [1.0, 2.0, 3.0], "-o", color="black", linewidth=1.8, markersize=4.5, label="Mean")
    # Errorbar with caps
    eb = ax.errorbar([0.5, 1.5], [1.2, 2.2], yerr=[0.2, 0.3], fmt="ks", markersize=5.0, linewidth=1.4, capsize=4, label="EB")
    # Scatter PathCollection
    sc = ax.scatter([0.2, 1.2], [1.5, 2.5], s=16.0, color="tab:blue", label="Dots")
    # Reference lines and fill/span (fills must stay untouched)
    vline = ax.axvline(1.0, color="red", linestyle="--", linewidth=0.9, label="Infusion")
    hline = ax.axhline(0.0, color="0.5", linestyle=":", linewidth=0.6)
    span = ax.axvspan(0.2, 0.4, color="grey", alpha=0.2, linewidth=0.0)
    band = ax.fill_between(x, [0.8, 1.8, 2.8], [1.2, 2.2, 3.2], color="black", alpha=0.15, linewidth=0.0)
    # Bars
    bars = ax_bar.bar([0, 1], [2.0, 4.0], edgecolor="black", linewidth=1.1, label="Bars")
    # Heatmap + colorbar
    im = ax_bar.imshow(np.arange(6.0).reshape(2, 3), aspect="auto")
    cbar = fig.colorbar(im, ax=ax_bar, label="Power (uV^2)")
    cbar.ax.set_title("Scale", fontsize=8.0)

    fmt = ScalarFormatter(useOffset=False, useMathText=False)
    fmt.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fmt)

    ax.set_title("Main Panel")
    ax.set_xlabel("Time (s)", fontsize=9.5)
    ax.set_ylabel("Vm (mV)", fontsize=9.5)
    in_ax_text = ax.text(0.1, 0.85, "Note", transform=ax.transAxes, fontsize=8.5)
    ax.grid(True, linewidth=0.5)
    leg = ax.legend(fontsize=8.0, title="Legend")
    leg.get_title().set_fontsize(8.0)
    fig.suptitle("Top Suptitle", fontsize=14.0)

    prepare_figure(fig, "rich_style_test")
    return fig, {
        "ax": ax,
        "ax_bar": ax_bar,
        "cbar_ax": cbar.ax,
        "indiv": indiv,
        "main_line": main_line,
        "eb": eb,
        "sc": sc,
        "vline": vline,
        "hline": hline,
        "span": span,
        "band": band,
        "bars": bars,
        "in_ax_text": in_ax_text,
        "legend": leg,
    }


def test_style_validation_and_merging():
    assert valid_style({})
    assert valid_style({"title_fontsize": 14, "main_linewidth": 2.5, "marker_size": 7})
    assert not valid_style(None)
    assert not valid_style({"unknown_key": 10})
    assert not valid_style({"title_fontsize": True})
    assert not valid_style({"title_fontsize": np.nan})
    assert not valid_style({"title_fontsize": 2.0})
    assert not valid_style({"main_linewidth": 20.0})
    assert not valid_style({"marker_size": 0.1})

    merged = merge_styles({"title_fontsize": 14, "main_linewidth": 2.0}, {"main_linewidth": 3.0, "marker_size": 8})
    assert merged == {"title_fontsize": 14.0, "main_linewidth": 3.0, "marker_size": 8.0}


def test_apply_style_targets_all_artist_categories_and_restores_exact_defaults():
    fig, artists = _rich_style_figure()
    ax = artists["ax"]
    cbar_ax = artists["cbar_ax"]
    leg = artists["legend"]
    try:
        orig_captured = deepcopy(fig._default_style)
        assert set(orig_captured) == set(STYLE_KEYS)

        ok = apply_style(fig, {
            "title_fontsize": 18.0,
            "label_fontsize": 15.0,
            "tick_fontsize": 13.0,
            "legend_fontsize": 12.0,
            "main_linewidth": 3.2,
            "individual_linewidth": 1.9,
            "reference_linewidth": 2.4,
            "marker_size": 9.0,
        })
        assert ok

        # Fonts
        assert fig._suptitle.get_fontsize() == pytest.approx(18.0)
        assert ax.title.get_fontsize() == pytest.approx(18.0)
        assert cbar_ax.title.get_fontsize() == pytest.approx(18.0)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(15.0)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(15.0)
        assert cbar_ax.yaxis.label.get_fontsize() == pytest.approx(15.0)
        assert artists["in_ax_text"].get_fontsize() == pytest.approx(15.0)
        fig.canvas.draw()
        for tick_lbl in list(ax.xaxis.get_ticklabels()) + list(ax.yaxis.get_ticklabels()) + list(cbar_ax.yaxis.get_ticklabels()):
            assert tick_lbl.get_fontsize() == pytest.approx(13.0)
        assert ax.yaxis.get_offset_text().get_fontsize() == pytest.approx(13.0)
        for leg_txt in leg.get_texts():
            assert leg_txt.get_fontsize() == pytest.approx(12.0)
        assert leg.get_title().get_fontsize() == pytest.approx(12.0)

        # Lines
        assert artists["main_line"].get_linewidth() == pytest.approx(3.2)
        assert artists["indiv"].get_linewidth() == pytest.approx(1.9)
        assert artists["vline"].get_linewidth() == pytest.approx(2.4)
        assert artists["hline"].get_linewidth() == pytest.approx(2.4)
        for spine in ax.spines.values():
            assert spine.get_linewidth() == pytest.approx(2.4)
        for gl in ax.xaxis.get_gridlines():
            assert gl.get_linewidth() == pytest.approx(2.4)
        # Errorbar stems & caps
        _, caplines, barlinecols = artists["eb"]
        for col in barlinecols:
            assert list(col.get_linewidths()) == pytest.approx([3.2])
        for cap in caplines:
            assert cap.get_markeredgewidth() == pytest.approx(3.2)
            assert cap.get_markersize() == pytest.approx(8.0)  # capsize=4 -> 2*4=8, NOT marker_size=9
        # Bar outlines
        for patch in artists["bars"].patches:
            assert patch.get_linewidth() == pytest.approx(3.2)

        # Fills untouched
        assert artists["span"].get_linewidth() == pytest.approx(0.0)
        assert list(artists["band"].get_linewidths()) == pytest.approx([0.0])

        # Markers
        assert artists["main_line"].get_markersize() == pytest.approx(9.0)
        assert artists["eb"][0].get_markersize() == pytest.approx(9.0)
        np.testing.assert_allclose(artists["sc"].get_sizes(), [81.0])

        # Restore exact heterogeneous defaults
        assert restore_default_style(fig)
        assert fig._suptitle.get_fontsize() == pytest.approx(14.0)
        assert ax.title.get_fontsize() == pytest.approx(12.0)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(9.5)
        assert artists["in_ax_text"].get_fontsize() == pytest.approx(8.5)
        assert artists["main_line"].get_linewidth() == pytest.approx(1.8)
        assert artists["indiv"].get_linewidth() == pytest.approx(0.7)
        assert artists["vline"].get_linewidth() == pytest.approx(0.9)
        assert artists["hline"].get_linewidth() == pytest.approx(0.6)
        assert artists["main_line"].get_markersize() == pytest.approx(4.5)
        np.testing.assert_allclose(artists["sc"].get_sizes(), [16.0])
        assert capture_style(fig) == orig_captured
    finally:
        fig.clear()


def test_hover_controller_preserves_edited_individual_linewidth(app, tmp_path):
    settings = GroupSettings(QSettings(str(tmp_path / "hover.ini"), QSettings.IniFormat))
    popup = FigurePopup(settings)
    fig, artists = _rich_style_figure()
    try:
        popup.set_figure(fig, "rich_style_test", "Hover test")
        popup.canvas.draw()
        ax = artists["ax"]
        pt = ax.transData.transform((1.0, 1.0))
        from types import SimpleNamespace
        popup.press(SimpleNamespace(button=1, x=float(pt[0]), y=float(pt[1]), inaxes=ax, xdata=1.0, ydata=1.0))
        assert popup.hover._pinned
        assert artists["indiv"].get_linewidth() >= 2.0  # highlighted
        assert popup.hover._annotation is not None

        popup.individual_linewidth.setValue(2.1)
        assert popup.hover._annotation.get_fontsize() == pytest.approx(8.5)
        popup.hover.clear(redraw=False)
        assert artists["indiv"].get_linewidth() == pytest.approx(2.1)
    finally:
        dispose(popup)


def test_popup_persistence_global_default_and_live_refresh(app, tmp_path):
    settings = GroupSettings(QSettings(str(tmp_path / "styles.ini"), QSettings.IniFormat))
    assert settings.load_figure_layouts() == {}

    result = synthetic_result()
    c_vm = next(c for c in plots.figure_choices(result) if c["kind"] == "moving" and c["signal"] == "vm")
    c_psd = next(c for c in plots.figure_choices(result) if c["kind"] == "psd" and c["signal"] == "vm")

    p1 = FigurePopup(settings)
    p2 = FigurePopup(settings)
    try:
        fig1 = plots.make_figure(result, c_vm)
        fig2 = plots.make_figure(result, c_psd)
        orig_suptitle1 = fig1._suptitle.get_fontsize()
        orig_suptitle2 = fig2._suptitle.get_fontsize()
        p1.set_figure(fig1, fig1._layout_family, "VM")
        p2.set_figure(fig2, fig2._layout_family, "PSD")

        # Per-figure edit persists & validates
        p1.title_fontsize.setValue(16.0)
        p1.main_linewidth.setValue(3.0)
        p1.marker_size.setValue(8.0)
        assert valid_layout(fig1, p1.config)
        assert settings.load_figure_layouts()[fig1._layout_key]["style"] == {
            "title_fontsize": 16.0,
            "main_linewidth": 3.0,
            "marker_size": 8.0,
        }

        # Apply to all graphs saves global default and propagates
        p1.apply_style_to_all_graphs()
        global_style = settings.load_default_figure_style()
        assert global_style["title_fontsize"] == pytest.approx(16.0)
        assert global_style["main_linewidth"] == pytest.approx(3.0)
        assert global_style["marker_size"] == pytest.approx(8.0)
        assert GLOBAL_STYLE_KEY in settings.load_figure_layouts()

        # New figure of another family automatically inherits global default
        fig3 = plots.make_figure(result, c_psd)
        apply_presets(fig3, settings.load_figure_layouts())
        assert fig3._suptitle.get_fontsize() == pytest.approx(16.0)
        fig3.clear()

        # Refreshing open popup p2 updates it live
        p2.refresh_style_from_settings()
        assert p2.figure._suptitle.get_fontsize() == pytest.approx(16.0)
        assert p2.title_fontsize.value() == pytest.approx(16.0)

        # Per-figure override wins over global default
        p2.title_fontsize.setValue(20.0)
        assert p2.figure._suptitle.get_fontsize() == pytest.approx(20.0)
        p2.reset_style()
        assert p2.figure._suptitle.get_fontsize() == pytest.approx(16.0)

        # Clear global default reverts back to native defaults
        p1.clear_global_default_style()
        p2.refresh_style_from_settings()
        assert settings.load_default_figure_style() == {}
        assert GLOBAL_STYLE_KEY not in settings.load_figure_layouts()
        assert p1.figure._suptitle.get_fontsize() == pytest.approx(orig_suptitle1)
        assert p2.figure._suptitle.get_fontsize() == pytest.approx(orig_suptitle2)
        assert capture_style(p1.figure) == p1.figure._default_style
        assert capture_style(p2.figure) == p2.figure._default_style
    finally:
        dispose(p1)
        dispose(p2)


def test_exports_and_all_batch_pipelines_honor_saved_styles(app, tmp_path, monkeypatch):
    settings = GroupSettings(QSettings(str(tmp_path / "batch.ini"), QSettings.IniFormat))
    settings.save_default_figure_style({
        "title_fontsize": 17.0,
        "label_fontsize": 14.0,
        "main_linewidth": 2.8,
        "marker_size": 7.5,
    })
    layouts = settings.load_figure_layouts()

    # 1) Interactive PNG, SVG, PDF export
    fig, _ = _rich_style_figure()
    try:
        apply_presets(fig, layouts)
        out_png = tmp_path / "styled.png"
        out_svg = tmp_path / "styled.svg"
        out_pdf = tmp_path / "styled.pdf"
        with rc_context({"svg.fonttype": "path", "savefig.bbox": "tight"}):
            save_exact_figure(fig, out_png, dpi=100)
            save_exact_figure(fig, out_svg)
            save_exact_figure(fig, out_pdf)
        with Image.open(out_png) as im:
            assert im.size == (850, 600)
        svg_root = ET.parse(out_svg).getroot()
        svg_ns = {"svg": "http://www.w3.org/2000/svg"}
        styles = [el.attrib.get("style", "") for el in svg_root.findall(".//svg:text", svg_ns)]
        assert any("17px" in s for s in styles)
        assert any("14px" in s for s in styles)
        assert out_pdf.read_bytes().startswith(b"%PDF-")
    finally:
        fig.clear()

    # 2) Main group batch export
    result = synthetic_result()
    result["display_settings"] = dict(figure_layouts=deepcopy(layouts))
    vm_choice = next(c for c in plots.figure_choices(result) if c["kind"] == "moving" and c["signal"] == "vm")
    monkeypatch.setattr(plots, "figure_choices", lambda _: [vm_choice])
    grp_dir = plots.save_group_results(result, tmp_path / "group", save_figures=True)
    grp_svg = ET.parse(next(grp_dir.rglob("*.svg"))).getroot()
    assert any("17px" in el.attrib.get("style", "") for el in grp_svg.findall(".//{http://www.w3.org/2000/svg}text"))

    # 3) FP batch export
    fp_rec = dict(
        metadata=metadata(),
        fp_color="green",
        virus="GCaMP8m",
        fp_region="DMS",
        rel_time_s=np.array([-1.0, 0.0, 1.0]),
        time_origin_s=0.0,
        rel_infusion_intervals_s=[],
        first_infusion_s=0.0,
        values=np.array([0.0, 1.0, 2.0]),
        smoothed_values=None,
        pre_mean=0.0,
        post_mean=1.5,
        delta_mean=1.5,
        post_peak=2.0,
        post_auc=1.5,
        bleach=dict(
            fit_start_s=-1.0, fit_end_s=0.0, fit_rmse=0.01, fit_r2=0.99,
            fit_params={"A1": 1.0, "tau1_s": 50.0, "A2": 0.5, "tau2_s": 200.0, "C": 1.0}, message="",
            envelope=np.array([1.0, 1.0, 1.0]), predicted_f0=np.array([1.0, 1.0, 1.0]),
        ),
    )
    fp_grp = dict(
        title="Green DMS Cocaine",
        fp_color="green",
        virus="GCaMP8m",
        fp_region="DMS",
        treatment="Cocaine",
        dose_mg_kg="10",
        signal_metric="dff",
        output_hz=10.0,
        time_s=np.array([-1.0, 0.0, 1.0]),
        mean=np.array([0.0, 1.0, 2.0]),
        sem=np.array([0.1, 0.1, 0.1]),
        n_mice=np.array([1, 1, 1]),
        bin_centers_s=np.array([-0.5, 0.5]),
        bin_mean=np.array([0.0, 1.5]),
        bin_sem=np.array([0.1, 0.1]),
        bin_n=np.array([1, 1]),
        mouse_count=1,
        session_count=1,
        units=[dict(mouse_id="M1", session_count=1, trace=np.array([0.0, 1.0, 2.0]),
                    bins=np.array([0.0, 1.5]), pre_mean=0.0, post_mean=1.5, delta_mean=1.5, post_peak=2.0, post_auc=1.5)],
        pre_post_stats={"p_value": np.nan},
    )
    fp_res = dict(
        parameters=asdict(FPAnalysisParameters()),
        methods={},
        records=[fp_rec],
        groups=[fp_grp],
        movement_groups=[],
        dual_channels=[],
        display_settings=dict(figure_layouts=deepcopy(layouts)),
    )
    fp_dir = save_fp_group_results(fp_res, tmp_path / "fp", save_figures=True)
    fp_svg = ET.parse(next(fp_dir.rglob("group_*.svg"))).getroot()
    assert any("17px" in el.attrib.get("style", "") for el in fp_svg.findall(".//{http://www.w3.org/2000/svg}text"))

    # 4) Pupil comparison batch export
    mocked_load(monkeypatch)
    pupil_res = pupil_comp.analyze_pupil_pairs(pupil_pairs(), PupilComparisonParameters(10.0, 0.0))
    pupil_dir = save_pupil_comparison(pupil_res, tmp_path / "pupil", save_figures=True, figure_layouts=layouts)
    pupil_svg = ET.parse(pupil_dir / "group.svg").getroot()
    assert any("17px" in el.attrib.get("style", "") for el in pupil_svg.findall(".//{http://www.w3.org/2000/svg}text"))

    # 5) Resistance batch export
    monkeypatch.setattr(plots, "figure_choices", lambda _: [])
    from sippylab_analysis import infusion_group_resistance as res_mod
    from sippylab_analysis.infusion_group_membership import GroupExclusions
    from sippylab_analysis.infusion_membrane import MembraneParameters
    from sippylab_analysis.infusion_resistance import ResistanceParameters
    monkeypatch.setattr(res_mod, "validate_result_sources", lambda *_: None)
    unit_key = ("M1", "2026-09-14", "1")
    metric_vals = {"series_MOhm": 12.0, "total_MOhm": 120.0, "membrane_MOhm": 108.0, "tau_ms": 18.0, "capacitance_pF": 150.0}
    summary = {m: dict(mean=v, sem=np.nan) for m, v in metric_vals.items()}
    res_obj = dict(
        parameters=asdict(ResistanceParameters()),
        membrane_parameters=asdict(MembraneParameters()),
        selection=[],
        group_exclusions=asdict(GroupExclusions()),
        cell_analyses=[],
        records=[],
        groups=[dict(
            treatment="Cocaine", dose_mg_kg="10", cell_type="D1", region="DLS", period="PRE",
            n=1, mouse_count=1, summary=summary,
            units=[dict(unit=unit_key, recording_count=1, **metric_vals)],
        )],
        comparisons=[],
    )
    res_dir = save_resistance_results(res_obj, tmp_path / "resistance", save_figures=True, figure_layouts=layouts)
    res_svg = ET.parse(next(res_dir.rglob("group_*.svg"))).getroot()
    assert any("17px" in el.attrib.get("style", "") for el in res_svg.findall(".//{http://www.w3.org/2000/svg}text"))


def test_host_window_refreshes_open_popups_and_reset_layout_clears_style(app, tmp_path, monkeypatch):
    from sippylab_analysis import infusion_group_gui
    monkeypatch.setattr(infusion_group_gui, "check_source", lambda row: None)
    win = InfusionGroupWindow(QSettings(str(tmp_path / "host_ui.ini"), QSettings.IniFormat))
    try:
        result = synthetic_result()
        win.analysis_ready(result)
        win.results["fp"] = {"display_settings": {}}
        win.open_preview("power")
        win.open_preview("vm")
        p_power = win.popups["power"]
        p_vm = win.popups["vm"]
        orig_vm_title = p_vm.figure._suptitle.get_fontsize()

        p_power.title_fontsize.setValue(19.0)
        p_power.apply_style_to_all_graphs()

        # Sibling popup and cached FP display_settings updated automatically
        assert p_vm.figure._suptitle.get_fontsize() == pytest.approx(19.0)
        assert p_vm.title_fontsize.value() == pytest.approx(19.0)
        assert GLOBAL_STYLE_KEY in win.results["fp"]["display_settings"]["figure_layouts"]

        # Reset layout clears per-figure style overrides
        p_vm.title_fontsize.setValue(23.0)
        assert p_vm.figure._suptitle.get_fontsize() == pytest.approx(23.0)
        p_vm.reset_layout()
        assert "style" not in p_vm.config
        assert p_vm.figure._suptitle.get_fontsize() == pytest.approx(19.0)

        p_power.clear_global_default_style()
        assert p_vm.figure._suptitle.get_fontsize() == pytest.approx(orig_vm_title)
    finally:
        dispose(win)

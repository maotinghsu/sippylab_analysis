"""Editable intervals, recording baselines, SD windows and native display controls."""
from copy import deepcopy
from dataclasses import asdict
import json

import h5py
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm, Normalize
from PyQt5.QtCore import QCoreApplication, QEvent

from sippylab_analysis.infusion_group import (GroupParameters, spectral_series, interval_bins,
    analyze_recording, build_groups)
from sippylab_analysis.infusion_group_plots import (HeatmapDisplay, _heatmap, figure_choices,
    make_figure, export_tables, save_group_results, trace_figure)
from sippylab_analysis.infusion_group_traces import preview_line, lfp_preview
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_dataset import _read_node
from test_infusion_group import metadata, numerical_session, synthetic_result, saved_dataset
from test_infusion_workflow import acquisition
from test_infusion_batch import app, wait_until


def calculate(values, onset=20., raw=None, peaks=(), **options):
    p = GroupParameters(lfp_filter_enabled=False, **options)
    spectrum = spectral_series(values, 1000, onset, [(onset, onset+1)],
        dict(pre=(onset+p.pre_start_s, onset+p.pre_end_s), post=(onset+1, len(values)/1000)), p)
    return interval_bins(values, 1000, onset, [(onset, onset+1)], spectrum, p, raw, peaks)


@pytest.mark.parametrize("interval", [0, -1, np.nan])
def test_invalid_interval(interval):
    with pytest.raises(ValueError, match="finite|positive"):
        GroupParameters(interval_s=interval).validate()


def test_fractional_intervals_and_boundary_spikes():
    values = np.full(12000, -70.)
    bins = calculate(values, onset=7.3, interval_s=2.5, pre_start_s=-5, raw=values, peaks=[7299, 7300])
    np.testing.assert_allclose(bins["start_s"], [-7.5, -5, -2.5, 0, 2.5])
    np.testing.assert_allclose(bins["end_s"]-bins["start_s"], 2.5)
    assert bins["spike_count"][2] == bins["spike_count"][3] == 1
    assert bins["firing_rate"][3] == .4
    assert bins["firing_rate_delta"][3] == pytest.approx(.2)
    assert bins["coverage"][0] == pytest.approx(.92)


def test_baseline_is_native_pre_window_not_average_of_bins():
    values = np.repeat([-70., -60., -50.], 10000)
    bins = calculate(values, interval_s=7.5, pre_start_s=-15, pre_end_s=-5,
                     raw=values, peaks=[7000, 12000, 22000, 23000])
    i = np.flatnonzero(bins["start_s"] == 0)[0]
    assert bins["baseline_start_s"] == 5 and bins["baseline_end_s"] == 15
    assert bins["baseline_mean"] == -65 and bins["mean"][i] == -50
    assert bins["mean_delta"][i] == 15
    assert bins["baseline_firing_rate"] == .2
    assert bins["firing_rate_delta"][i] == pytest.approx(2/7.5-.2)


def test_power_baseline_uses_the_selected_band():
    time = np.arange(40000)/1000
    amplitude = np.where(time < 20, 2., 4.)
    values = amplitude*np.sin(2*np.pi*2*time) + 8*np.sin(2*np.pi*8*time)
    bins = calculate(values, interval_s=5, pre_start_s=-10, bin_power_low_hz=1, bin_power_high_hz=4)
    i = np.flatnonzero(bins["start_s"] == 0)[0]
    assert bins["baseline_power"] == pytest.approx(2, abs=1e-10)
    assert bins["power"][i] == pytest.approx(8, abs=1e-10)
    assert bins["power_delta"][i] == pytest.approx(6, abs=1e-10)
    assert bins["baseline_spectral_coverage"] == 1


def test_missing_baseline_keeps_absolute_values_and_silent_baseline_is_zero():
    values = np.full(30000, -70.)
    values[5000:20000] = np.nan
    bins = calculate(values, pre_start_s=-15, raw=values)
    assert np.isnan(bins["mean_delta"]).all() and np.isnan(bins["firing_rate_delta"]).all()
    assert bins["mean"][-1] == -70 and bins["firing_rate"][-1] == 0
    assert bins["mean_delta_reason"][-1].startswith("Baseline:")
    values[:] = -70
    silent = calculate(values, pre_start_s=-15, raw=values)
    assert silent["baseline_firing_rate"] == 0
    np.testing.assert_equal(silent["firing_rate_delta"], 0)


def test_short_intervals_preserve_means_and_rates_without_power():
    values = np.full(30000, -70.)
    bins = calculate(values, interval_s=.5, pre_start_s=-10, raw=values)
    assert np.isnan(bins["power"]).all()
    np.testing.assert_equal(bins["mean_delta"], 0)
    np.testing.assert_equal(bins["firing_rate_delta"], 0)
    assert bins["power_delta_reason"][0]


def test_delta_grouping_uses_recording_baselines_before_equal_unit_averages():
    first = analyze_recording(numerical_session(), metadata(), GroupParameters())
    second, third = deepcopy(first), deepcopy(first)
    first["metadata"]["acquisition_start"] = "2026-09-14T10:00:00"
    second["metadata"]["acquisition_start"] = "2026-09-14T11:00:00"
    second["metadata"].update(session_id="recording2", source_recording_id="recording2")
    third["metadata"]["mouse_id"] = "M2"
    for record, value, baseline in ((first, 10, 7), (second, 100, 91), (third, 40, 20)):
        for signal in record["signals"].values():
            bins = signal["moving"]
            bins["mean"][:] = value
            bins["baseline_mean"] = baseline
            bins["mean_delta"][:] = value-baseline
    third["signals"]["vm"]["moving"]["mean_delta"][0] = np.nan
    groups = build_groups([first, second, third])
    vm = next(g for g in groups if g["signal"] == "vm")
    delta = vm["moving"]["metrics"]["mean_delta"]
    assert delta["mean"][1] == 13 and delta["sem"][1] == 7
    assert delta["mean"][0] == 6 and delta["contributing_units"][0] == 1
    assert vm["moving"]["metrics"]["mean"]["mean"][0] == 47.5
    second["signals"]["vm"]["moving"]["window_s"] = 5
    with pytest.raises(ValueError, match="different moving"):
        build_groups([first, second])


def test_sd_windows_are_independent_and_export_their_bounds():
    session = numerical_session()
    session["wavesurfer"]["lfp_uV"][90000:100000] *= 5
    original = analyze_recording(session, metadata(), GroupParameters())
    p = GroupParameters(sd_pre_start_s=-10, sd_pre_end_s=-2, sd_post_start_s=10, sd_post_end_s=20)
    changed = analyze_recording(session, metadata(), p)
    for signal in ("vm", "lfp"):
        left, right = original["signals"][signal], changed["signals"][signal]
        for metric in ("mean", "firing_rate") if signal == "vm" else ("mean",):
            np.testing.assert_equal(left["moving"][metric+"_delta"], right["moving"][metric+"_delta"])
        np.testing.assert_equal(left["power_series"]["power"], right["power_series"]["power"])
        np.testing.assert_equal(left["spectrum"]["psd"], right["spectrum"]["psd"])
        assert left["windows"] == right["windows"]
    assert changed["signals"]["lfp"]["sd_windows"]["post"]["sd"] > original["signals"]["lfp"]["sd_windows"]["post"]["sd"]
    result = dict(records=[changed], groups=build_groups([changed]), parameters=asdict(p), skipped=[])
    row = next(r for r in export_tables(result)["recordings"] if r["signal"] == "lfp")
    assert row["sd_pre_start_s"] == 60 and row["sd_post_start_s"] == 90
    assert row["pre_start_s"] == 10 and row["post_start_s"] == 80
    assert row["post_sd"] == changed["signals"]["lfp"]["sd_windows"]["post"]["sd"]


@pytest.mark.parametrize("changes", [dict(sd_pre_start_s=0), dict(sd_pre_end_s=1),
    dict(sd_post_start_s=-1), dict(sd_post_end_s=0)])
def test_invalid_sd_windows(changes):
    with pytest.raises(ValueError, match="SD"):
        GroupParameters(**changes).validate()


def heatmap_data():
    return dict(time_s=np.arange(-2., 3), frequency_hz=np.array([1., 2.]),
                psd=np.array([[100., 1., 2., 3., 200.], [100., 4., 5., 6., 200.]]),
                infusion_fraction=np.zeros(5), contributing_units=np.ones(5), step_s=1.)


def test_heatmap_auto_visible_limits_and_manual_linear_scale():
    data = heatmap_data()
    original = data["psd"].copy()
    display = HeatmapDisplay(full_range=False, start_s=-1, end_s=1)
    fig = _heatmap(data, "test", "vm", display=display)
    norm = fig.axes[0].collections[0].norm
    assert isinstance(norm, Normalize) and (norm.vmin, norm.vmax) == (0, 6)
    assert fig.axes[0].get_xlim() == (-1, 1)
    assert len(fig.axes) == 2  # heatmap + colorbar, no count/fraction panels
    fig.clear()
    fig = _heatmap(data, "test", "vm", display=HeatmapDisplay(auto_color=False, color_min=0, color_max=20, scale="linear"))
    norm = fig.axes[0].collections[0].norm
    assert isinstance(norm, Normalize) and not isinstance(norm, LogNorm)
    assert (norm.vmin, norm.vmax) == (0, 20)
    np.testing.assert_equal(data["psd"], original)
    fig.clear()


@pytest.mark.parametrize("options", [dict(full_range=False, start_s=1, end_s=1),
    dict(scale="log"), dict(auto_color=False, color_min=2, color_max=1), dict(scale="invalid")])
def test_invalid_heatmap_settings(options):
    with pytest.raises(ValueError):
        HeatmapDisplay(**options).validate()


def test_empty_and_zero_heatmap_ranges():
    data = heatmap_data()
    data["psd"][:] = 0
    fig = _heatmap(data, "zero", "lfp", display=HeatmapDisplay(scale="linear"))
    assert fig.axes[0].collections[0].norm.vmin == 0
    assert fig.axes[0].collections[0].norm.vmax > 0
    fig.clear()
    fig = _heatmap(data, "outside", "lfp", display=HeatmapDisplay(full_range=False, start_s=20, end_s=30))
    assert "No valid PSD" in fig.axes[0].texts[0].get_text()
    fig.clear()


def test_native_trace_has_every_sample_and_disables_path_simplification():
    values = np.sin(np.arange(100001)*.1)
    values[123:146] = np.nan
    line = preview_line(values, 20000, 2)
    assert len(line["values"]) == len(values)
    np.testing.assert_equal(line["values"], values)
    np.testing.assert_equal(line["time_s"], np.arange(len(values))/20000-2)
    cropped = preview_line(values, 20000, 2, (-1.99, -1.98))
    np.testing.assert_equal(cropped["values"], values[200:400])
    session = numerical_session()
    preview = lfp_preview(session, metadata(), GroupParameters(), (-60, -59))
    fig = trace_figure(preview, "native")
    FigureCanvasAgg(fig).draw()
    for ax, signal in zip(fig.axes, ("vm", "lfp")):
        artist = ax.lines[0]
        assert len(artist.get_xdata()) == 1000
        np.testing.assert_equal(artist.get_ydata(), preview["signals"][signal]["line"]["values"])
        assert not artist.get_path().should_simplify
    fig.clear()


def test_result_exports_absolute_baseline_delta_and_display_settings(tmp_path):
    result = synthetic_result()
    result["display_settings"] = dict(heatmaps=dict(vm=asdict(HeatmapDisplay(auto_color=False, color_min=.1, color_max=10)),
                                                   lfp=asdict(HeatmapDisplay(scale="linear"))))
    folder = save_group_results(result, tmp_path, save_figures=False)
    frame = pd.read_csv(folder / "moving_recordings.csv")
    assert {"metric", "value", "baseline", "delta", "center_s", "window_s", "step_s"} <= set(frame.columns)
    np.testing.assert_allclose(frame.delta, frame.value-frame.baseline, equal_nan=True, atol=1e-12)
    display = json.loads((folder / "display_settings.json").read_text())
    assert display["heatmaps"]["vm"]["color_min"] == .1
    assert display["heatmaps"]["lfp"]["scale"] == "linear"
    with h5py.File(folder / "group_results.h5") as handle:
        assert _read_node(handle["display_settings"]) == display


def test_decimal_interval_boundaries_never_duplicate_samples_or_spikes():
    values = np.full(3000, -70.)
    bins = calculate(values, onset=.3, interval_s=.1, pre_start_s=-.3, raw=values, peaks=np.arange(0, 3000, 100))
    assert len(bins["start_s"]) == 30
    np.testing.assert_equal(bins["spike_count"], 1)
    np.testing.assert_allclose(bins["vm_valid_duration_s"], .1)
    np.testing.assert_allclose(bins["firing_rate"], 10)


def test_gui_controls_invalidation_and_display_only_redraw(app):
    window = InfusionGroupWindow()
    try:
        result = dict(synthetic_result(), analysis_category="infusion")
        window.analysis_ready(result)
        selection = window.selectors["power"]
        selection.setCurrentIndex(next(i for i in range(selection.count()) if selection.itemData(i)["kind"] == "heatmap"))
        before = result["groups"][0]["psd"].copy()
        window.heatmap_full.setChecked(False)
        window.heatmap_start.setValue(-20)
        window.heatmap_end.setValue(20)
        window.heatmap_colors["lfp"]["bin"].setValue(2)
        assert window.result is result and window.worker is None
        np.testing.assert_equal(before, result["groups"][0]["psd"])
        assert window.figures["power"].axes[0].get_xlim() == (-20, 20)
        window.spins["sd_post_end_s"].setValue(30)
        assert window.result is None and not window.save_button.isEnabled()
        assert window.spins["post_end_s"].value() == 60
        window.analysis_ready(synthetic_result())
        window.spins["moving_window_s"].setValue(2.5)
        assert window.result is None and "2.5-second" in window.moving_method_label.text()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_gui_apply_recalculates_and_returns_to_the_requested_tab(app, saved_dataset, monkeypatch):
    from sippylab_analysis.infusion_group import read_catalog
    _, path = saved_dataset
    window = InfusionGroupWindow()
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        window.catalog_ready(read_catalog([path]))
        window.spins["pre_start_s"].setValue(-10)
        window.spins["moving_window_s"].setValue(2.5)
        window.recalculate("vm")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.current_page() == "vm"
        assert window.result["parameters"]["moving_window_s"] == 2.5
        before = window.result["records"][0]["signals"]["vm"]["moving"]["mean_delta"].copy()
        window.spins["sd_pre_start_s"].setValue(-5)
        window.spins["sd_post_end_s"].setValue(5)
        window.recalculate("variability")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.current_page() == "variability"
        assert window.result["parameters"]["pre_start_s"] == -10
        assert window.result["parameters"]["sd_pre_start_s"] == -5
        np.testing.assert_equal(before, window.result["records"][0]["signals"]["vm"]["moving"]["mean_delta"])
        window.period_spins["power"]["pre_end_s"].setValue(-2)
        window.period_spins["power"]["post_end_s"].setValue(12)
        assert window.result is None
        assert window.period_spins["vm"]["pre_end_s"].value() == -2
        assert window.period_spins["vm"]["post_end_s"].value() == 12
        window.recalculate("power")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.current_page() == "power"
        assert window.result["parameters"]["pre_end_s"] == -2
        assert window.result["parameters"]["post_end_s"] == 12
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

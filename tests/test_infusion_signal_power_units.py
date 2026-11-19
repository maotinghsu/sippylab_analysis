"""Physical PSD, absolute comparisons and baseline-subtracted interval power."""
from dataclasses import asdict
import json

import h5py
import numpy as np
from PyQt5.QtCore import QSettings

from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, build_groups, spectral_series, interval_bins
from sippylab_analysis.infusion_group_spectral import binned_heatmap
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, export_tables, save_group_results, HeatmapDisplay
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_dataset import _read_node
from test_infusion_group import numerical_session, metadata


def result_with_constant_pre():
    p = GroupParameters(lfp_filter_enabled=False)
    record = analyze_recording(numerical_session(), metadata(), p)
    return dict(parameters=asdict(p), selection=[], records=[record], groups=build_groups([record]), skipped=[])


def test_vm_no_zscores_and_absolute_unsmoothed_power():
    result = result_with_constant_pre()
    vm = result["records"][0]["signals"]["vm"]
    assert "psd_zscore" not in vm["spectrum"] and "power_zscore" not in vm["moving"]
    assert vm["spectrum"]["normalization"] == "none"
    assert vm["spectrum"]["pre_comparison_reason"] == ""
    assert np.isclose(vm["spectrum"]["pre_comparison_power"], .02)
    series = vm["power_series"]
    np.testing.assert_allclose(series["power"][series["end_s"] <= -10], .02, atol=1e-10)
    choices = [c for c in figure_choices(result) if c.get("metric") == "power" and
               c.get("signal") == "vm"]
    assert len(choices) == 3  # DLS and DS groups plus the individual recording.
    for choice in choices:
        fig = make_figure(result, choice)
        values = next(line.get_ydata() for line in fig.axes[0].lines if line.get_label().startswith(("Recording", "Group mean")))
        curve = (result["groups"][choice["index"]]["power_series"] if choice["kind"] == "power_series"
                 else result["records"][choice["index"]]["signals"]["vm"]["power_series"])
        np.testing.assert_allclose(values[curve["time_s"] <= -11], .02, atol=1e-10)
        assert "mV²" in fig.axes[0].get_ylabel() and "z-score" not in choice["title"]
        fig.clear()


def test_vm_step3_spectra_heatmaps_and_comparison_use_physical_units():
    result = result_with_constant_pre()
    for choice in figure_choices(result):
        signal = choice.get("signal") or result["groups"][choice["index"]]["signal"]
        if choice["tab"] != "power" or signal != "vm":
            continue
        fig = make_figure(result, choice)
        assert "z =" not in fig._suptitle.get_text()
        if choice["kind"] in {"individual", "heatmap"}:
            assert "mV²/Hz" in fig.axes[-1].get_ylabel()
            assert fig.axes[0].collections[0].norm.vmin == 0
        elif choice["kind"] == "psd":
            assert fig.axes[0].get_ylabel() == "PSD (mV²/Hz)"
            np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(), result["groups"][choice["index"]]["pre_psd"])
        elif choice["kind"] == "power":
            assert "mV²" in fig.axes[0].get_ylabel()
            np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [.02,.02], atol=1e-10)
        fig.clear()


def test_vm_missing_pre_keeps_post_heatmap_and_power():
    fs = 1000
    t = np.arange(40000)/fs
    values = 2*np.sin(2*np.pi*2*t)
    values[:20000] = np.nan
    p = GroupParameters(lfp_filter_enabled=False, pre_start_s=-20, post_end_s=18)
    spec = spectral_series(values, fs, 20, [(20,22)], dict(pre=(0,20),post=(22,40)), p, signal="vm")
    heatmap = binned_heatmap(spec, 1, "vm")
    np.testing.assert_equal(binned_heatmap(spec, 1)["psd"], heatmap["psd"])
    assert heatmap["units"] == "mV²/Hz" and "baseline" not in heatmap
    assert np.isfinite(heatmap["psd"][:,heatmap["time_s"] > 2]).all()
    assert np.isclose(spec["post_comparison_power"], 2.)
    bins = interval_bins(values, fs, 20, [(20,22)], spec, p)
    np.testing.assert_allclose(bins["power"][-2:], 2., atol=1e-10)


def test_exports_physical_signal_units_without_zscores(tmp_path):
    result = result_with_constant_pre()
    tables = export_tables(result)
    assert "spectral_baselines" not in tables
    assert all(r["metric"] != "power_zscore" for r in tables["statistics"])
    assert all(r["metric"] != "power_zscore" for r in tables["moving_groups"])
    folder = save_group_results(result, tmp_path, save_figures=False)
    with h5py.File(folder/"group_results.h5") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v14"
        maps = _read_node(handle["heatmaps"])["recordings"]["0"]
        assert maps["vm"]["units"] == "mV²/Hz" and maps["vm"]["normalization"] == "none"
        assert maps["lfp"]["units"] == "µV²/Hz" and maps["lfp"]["normalization"] == "none"
        stored = _read_node(handle["records"])[0]["signals"]
        assert "psd_zscore" not in stored["vm"]["spectrum"]
        assert "psd_zscore" not in stored["lfp"]["spectrum"]
        removal = stored["vm"]["ap_removal"]
        assert removal["parameters"]["dvdt_threshold"] == 15
        assert removal["removal_windows"].shape[1] == 2


def test_legacy_settings_migrate_both_zscore_colors(tmp_path):
    store = QSettings(str(tmp_path/"legacy.ini"), QSettings.IniFormat)
    old_display = dict(heatmaps={s:asdict(HeatmapDisplay(auto_color=False, color_min=-5, color_max=9,
        frequency_bin_hz=2, full_range=False, start_s=-30, end_s=45)) for s in ("vm","lfp")})
    params = asdict(GroupParameters(interval_s=7.5, comparison_power_high_hz=6))
    params.pop("moving_window_s")
    params.pop("moving_step_s")
    store.setValue("setup_v1",json.dumps(dict(parameters=params,display_settings=old_display)))
    settings = GroupSettings(store)
    restored, display = settings.load()
    assert restored == dict(params, interval_s=5., moving_window_s=7.5, moving_step_s=1.)
    assert display["heatmaps"]["lfp"] == dict(old_display["heatmaps"]["lfp"], auto_color=True,color_min=0.,color_max=1.)
    assert display["heatmaps"]["vm"] == dict(old_display["heatmaps"]["vm"], auto_color=True,color_min=0.,color_max=1.)
    settings.save(restored,display)
    assert settings.load() == (restored,display)
    settings.reset()
    assert settings.load()[0] == asdict(GroupParameters())

from copy import deepcopy
from dataclasses import asdict
import json
import numpy as np
import pytest
from PyQt5.QtCore import QSettings, QCoreApplication, QEvent

from sippylab_analysis.infusion_group import GroupParameters, spectral_series, interval_bins, analyze_recording, build_groups
from sippylab_analysis.infusion_group_spectral import window_mask, binned_heatmap
from sippylab_analysis.infusion_group_traces import ap_preview, load_ramp_preview, load_ap_preview
from sippylab_analysis.infusion_group_plots import HeatmapDisplay, make_figure, figure_choices, group_heatmap, export_tables, save_group_results
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_group import numerical_session, metadata, saved_dataset
from test_infusion_workflow import acquisition
from test_infusion_workflow import ramp
from test_infusion_batch import app, wait_until


def changing_spectrum(**options):
    p = GroupParameters(lfp_filter_enabled=False, spectral_window_s=2, spectral_step_s=2,
                        pre_start_s=-20, post_end_s=20, **options)
    fs = 1000
    t = np.arange(42000)/fs
    a = 1 + (np.floor(t/2) % 10)/5
    values = a*np.sin(2*np.pi*2*t) + .5*np.sin(2*np.pi*8*t)
    bounds = dict(pre=(0,20), post=(22,42))
    return values, p, spectral_series(values, fs, 20, [(20,22)], bounds, p, signal="lfp")


def test_interval_power_uses_pre_windows_and_own_band():
    values, p, spec = changing_spectrum()
    assert spec["normalization"] == "none"
    bins = interval_bins(values, 1000, 20, [(20,22)], spec, p)
    np.testing.assert_allclose(bins["power_delta"], bins["power"]-bins["baseline_power"], equal_nan=True)
    assert bins["baseline_spectral_windows"] == 9
    assert bins["power_units"] == "µV²"


def test_missing_pre_coverage_preserves_post_absolute_power():
    values, p, _ = changing_spectrum()
    values[:16000] = np.nan
    spec = spectral_series(values, 1000, 20, [(20,22)], dict(pre=(0,20), post=(22,42)), p, signal="lfp")
    assert np.isfinite(spec["post_comparison_power"])
    assert "post_power_zscore" not in spec
    assert "Insufficient" in spec["pre_comparison_reason"]
    heatmap = binned_heatmap(spec, 1)
    assert np.isfinite(heatmap["psd"][:,heatmap["time_s"] > 2]).all()
    bins = interval_bins(values, 1000, 20, [(20,22)], spec, p)
    assert np.isnan(bins["power_delta"]).all()


def test_display_binning_preserves_analysis_and_references_binned_density():
    _, _, spec = changing_spectrum()
    original = deepcopy(spec)
    first, second = binned_heatmap(spec, 1), binned_heatmap(spec, 2)
    assert first["psd"].shape[0] == 9 and second["psd"].shape[0] == 5
    np.testing.assert_equal(spec["psd"], original["psd"])
    assert spec["post_comparison_power"] == original["post_comparison_power"]
    assert first["normalization"] == "none" and first["units"] == "µV²/Hz"
    assert second["frequency_bin_widths_hz"][-1] == 1
    from scipy.integrate import trapezoid
    np.testing.assert_allclose(np.sum(first["psd"]*first["frequency_bin_widths_hz"][:,None],axis=0),
                               trapezoid(spec["psd"], spec["frequency_hz"], axis=0))
    with pytest.raises(ValueError, match="native spacing"):
        binned_heatmap(spec, .1)


def test_independent_ranges_and_comparison_band():
    session = numerical_session()
    params = GroupParameters(vm_frequency_high_hz=20, lfp_frequency_low_hz=4, lfp_frequency_high_hz=30)
    record = analyze_recording(session, metadata(), params)
    assert record["signals"]["vm"]["spectrum"]["frequency_hz"][-1] == 20
    spec = record["signals"]["lfp"]["spectrum"]
    assert spec["frequency_hz"][0] == 4 and spec["frequency_hz"][-1] == 30
    assert spec["comparison_frequency_hz"][0] == 1 and spec["comparison_frequency_hz"][-1] == 4
    bad = analyze_recording(session, metadata(), GroupParameters(lfp_frequency_high_hz=501))
    assert "vm" in bad["signals"] and "lfp" not in bad["signals"]
    assert "Nyquist" in bad["issues"][0]["reason"]


def test_group_absolute_power_equal_first_trial_weights():
    first = analyze_recording(numerical_session(), metadata(), GroupParameters())
    second, third = deepcopy(first), deepcopy(first)
    first["metadata"]["acquisition_start"] = "2026-09-14T10:00:00"
    second["metadata"]["acquisition_start"] = "2026-09-14T11:00:00"
    second["metadata"].update(session_id="recording2", source_recording_id="recording2")
    third["metadata"]["mouse_id"] = "M2"
    for record, value in ((first, 2), (second, 6), (third, 10)):
        for signal in (record["signals"]["lfp"],):
            spec = signal["spectrum"]
            spec["psd"][:] = value
            spec["pre_comparison_power"], spec["post_comparison_power"] = 0., value
            signal["power_series"]["power"][:] = value
    group = next(g for g in build_groups([first,second,third]) if g["signal"] == "lfp")
    np.testing.assert_allclose(group["psd"], 6)
    np.testing.assert_allclose(group["power_series"]["mean"], 6)
    np.testing.assert_allclose(group["comparison_power_statistics"]["mean"], [0,6])


def test_ap_viewer_native_crop_is_full_processing_crop():
    session = numerical_session()
    session["wavesurfer"]["vm_mV"][15000:15030] = np.nan
    complete = ap_preview(session, metadata())
    cropped = ap_preview(session, metadata(), (-56,-54))
    for panel in ("cleaned_vm",):
        np.testing.assert_equal(cropped[panel]["line"]["values"], complete[panel]["line"]["values"][14000:16000])
    record = analyze_recording(session, metadata(), GroupParameters())
    result = dict(records=[record], groups=build_groups([record]), parameters=asdict(GroupParameters()))
    choice = next(c for c in figure_choices(result) if c.get("view") == "ap_removed")
    fig = make_figure(result, choice, cropped)
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert len(ax.lines[0].get_xdata()) == 2000
        assert not ax.lines[0].get_path().should_simplify
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    fig.clear()


def test_ap_viewer_removes_spikes_without_changing_raw():
    sweep = ramp()
    raw = sweep["vm_mV"].copy()
    ws = dict(vm_mV=raw, sampling_rate_hz=sweep["sampling_rate_hz"])
    session = dict(wavesurfer=ws, analysis_data=dict(wavesurfer=ws),
                   qc_exclusions=dict(intervals=[]),
                   infusions=dict(measured_WS=dict(onset_s=[.5], offset_s=[1.])))
    row = metadata()
    row["cell_type"] = "D1"  # Corrected onset/recovery boundaries also remove broad D1 spikes.
    preview = ap_preview(session, row)
    np.testing.assert_equal(preview["signals"]["vm"]["line"]["values"], raw)
    assert np.max(raw) > 0
    assert np.nanmax(preview["cleaned_vm"]["line"]["values"]) < -50
    assert len(preview["cleaned_vm"]["line"]["values"]) == len(raw)


def test_settings_roundtrip_and_invalid_fallback(tmp_path):
    store = QSettings(str(tmp_path/"test.ini"), QSettings.IniFormat)
    settings = GroupSettings(store)
    params = asdict(GroupParameters(interval_s=7.5, comparison_power_high_hz=6))
    display = dict(heatmaps={s: asdict(HeatmapDisplay(color_min=0, color_max=8, auto_color=False)) for s in ("vm","lfp")})
    settings.save(params, display)
    assert settings.load() == (params, dict(display, figure_layouts={}, interval_mode="absolute"))
    saved = json.loads(store.value("setup_v5"))
    saved["parameters"]["pre_start_s"] = 20
    store.setValue("setup_v5", json.dumps(saved))
    restored, _ = settings.load()
    assert restored["pre_start_s"] == -60 and restored["interval_s"] == 7.5
    settings.reset()
    assert settings.load()[0] == asdict(GroupParameters())


def test_gui_restores_applied_parameters_and_display(app, tmp_path):
    store = QSettings(str(tmp_path/"restart.ini"), QSettings.IniFormat)
    params = asdict(GroupParameters(moving_window_s=7.5, vm_frequency_high_hz=20,
                                    comparison_power_high_hz=6, pre_start_s=-45, post_end_s=80))
    display = dict(heatmaps={s: asdict(HeatmapDisplay(frequency_bin_hz=2, auto_color=False, color_min=0, color_max=7)) for s in ("vm","lfp")})
    GroupSettings(store).save(params, display)
    window = InfusionGroupWindow(store)
    try:
        assert asdict(window.parameters()) == params
        assert window.display_settings == dict(display, figure_layouts={}, interval_mode="absolute")
        for tab in ("vm", "power"):
            assert window.period_spins[tab]["pre_start_s"].value() == -45
            assert window.period_spins[tab]["post_end_s"].value() == 80
        window.spins["moving_window_s"].setValue(3)  # unapplied draft is not persisted
        assert GroupSettings(store).load()[0]["moving_window_s"] == 7.5
        window.reset_defaults()
        assert asdict(window.parameters()) == asdict(GroupParameters())
        for tab in ("vm", "power"):
            assert window.period_spins[tab]["pre_start_s"].value() == -60
            assert window.period_spins[tab]["post_end_s"].value() == 60
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)


def test_gui_native_ramp_and_ap_load(app, saved_dataset, monkeypatch):
    from sippylab_analysis.infusion_group import read_catalog
    _, path = saved_dataset
    window = InfusionGroupWindow()
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        window.catalog_ready(read_catalog([path]))
        window.show_page("ramp")
        assert not errors and window.tabs.count() == 4
        assert window.ramp_mouse.count() == 1 and window.ramp_neuron.count() == 1
        window.load_ramps()
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.ramp_sweep.count() > 0
        assert len(window.figures["ramp_individual"].axes) == 2
        window.ramp_period.setCurrentIndex(1)
        window.load_ramps()
        wait_until(app, lambda: window.worker is None)
        assert len(window.figures["ramp_individual"].axes) == 2
        window.load_trace(tab="ap_traces")
        wait_until(app, lambda: window.worker is None)
        assert not errors and len(window.figures["ap_traces"].axes) == 2
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)

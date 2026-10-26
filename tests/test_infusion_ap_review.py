"""Configurable AP review and physical spectral outputs share analysis inputs."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import numpy as np
import pytest
from PyQt5.QtCore import QSettings, QCoreApplication, QEvent

from sippylab_analysis.infusion_group_ap import APRemovalParameters, remove_action_potentials
from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, build_groups, read_catalog
from sippylab_analysis.infusion_group_traces import ap_preview
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_plots import HeatmapDisplay, figure_choices, make_figure
from test_infusion_group import metadata, numerical_session, saved_dataset
from test_infusion_workflow import acquisition
from test_infusion_batch import app, wait_until


def spikes(times=(.04, .044), width=.0008, duration=.1, fs=20000):
    t = np.arange(round(duration*fs))/fs
    return -70+sum(100*np.exp(-((t-event)/width)**2) for event in times)


def test_broad_spike_onset_recovery_and_merged_windows():
    raw = spikes()
    clean, info = remove_action_potentials(raw, 20000, APRemovalParameters(post_buffer_ms=3))
    np.testing.assert_array_equal(info["peak_indices"], [800, 880])
    assert np.all(info["onset_indices"] < info["peak_indices"])
    assert np.all(info["recovery_indices"] > info["peak_indices"])
    assert len(info["merged_windows"]) == 1
    assert np.max(clean) < -69
    assert raw[800] > 29


def test_gap_edge_and_recovery_failures_are_preserved_and_flagged():
    raw = spikes((.0008,.05))
    raw[1000:] = np.nan  # Second AP cannot recover before this QC gap.
    clean, info = remove_action_potentials(raw, 20000, APRemovalParameters(pre_buffer_ms=2))
    assert np.isnan(clean[0]) and np.isnan(clean[1000:]).all()
    assert any("missing_interpolation_anchor" in flag for flag in info["flags"])
    raw = spikes((.04,))
    clean, info = remove_action_potentials(raw, 20000, APRemovalParameters(recovery_search_ms=.1))
    assert "recovery_search_limit" in info["flags"][0]
    assert len(clean) == len(raw)


def test_multiple_upstrokes_mapping_to_one_voltage_peak_are_counted_once():
    raw = np.interp(np.arange(2000), [0,300,310,320,350,360,370,400,410,1999],
                    [-70,-70,-30,-28,-26,20,22,30,-70,-70])
    clean, info = remove_action_potentials(raw, 20000, APRemovalParameters())
    np.testing.assert_array_equal(info["peak_indices"], [400])
    assert len(info["removal_windows"]) == 1 and np.max(clean) < -69


@pytest.mark.parametrize("changes", [dict(dvdt_threshold=0), dict(post_buffer_ms=-1),
    dict(min_separation_ms=0), dict(recovery_search_ms=np.nan)])
def test_invalid_ap_settings(changes):
    with pytest.raises(ValueError):
        APRemovalParameters(**changes).validate()


def test_detection_changes_firing_rate_and_preview_together():
    fs = 1000
    session = numerical_session(fs)
    raw = session["wavesurfer"]["vm_mV"]
    t = np.arange(len(raw))/fs
    raw += 100*np.exp(-((t-20)/.002)**2)
    row = metadata()
    p = GroupParameters(lfp_filter_enabled=False)
    first = analyze_recording(session, row, p)
    preview = ap_preview(session, row)
    vm = first["signals"]["vm"]
    np.testing.assert_array_equal(vm["ap_removal"]["peak_indices"], preview["ap_removal"]["peak_indices"])
    expected = np.mean(preview["cleaned_vm"]["line"]["values"][10000:70000])
    assert vm["windows"]["pre"]["mean"] == pytest.approx(expected)
    assert np.max(vm["moving"]["spike_count"]) == 1
    row["ap_removal"] = asdict(APRemovalParameters(dvdt_threshold=10000))
    second = analyze_recording(session, row, p)
    unchanged = ap_preview(session, row)
    assert np.max(second["signals"]["vm"]["moving"]["spike_count"]) == 0
    np.testing.assert_array_equal(unchanged["cleaned_vm"]["line"]["values"], raw)
    np.testing.assert_array_equal(first["signals"]["lfp"]["spectrum"]["psd"], second["signals"]["lfp"]["spectrum"]["psd"])
    np.testing.assert_array_equal(vm["spectrum"]["psd"], second["signals"]["vm"]["spectrum"]["psd"])
    np.testing.assert_array_equal(vm["power_series"]["power"], second["signals"]["vm"]["power_series"]["power"])


@pytest.mark.parametrize("signal,unit", [("vm", "mV²"), ("lfp", "µV²")])
def test_known_sinusoid_absolute_power_and_labels(signal, unit):
    session = numerical_session()
    t = np.arange(150000)/1000
    waveform = np.where(t >= 80, 3., 1.)*np.sin(2*np.pi*2*t)
    session["wavesurfer"]["vm_mV"] = -70+waveform
    session["wavesurfer"]["lfp_uV"] = waveform.copy()
    p = GroupParameters(lfp_filter_enabled=False, spectral_window_s=4,
                        vm_frequency_high_hz=9.5, lfp_frequency_high_hz=9.5)
    record = analyze_recording(session, metadata(), p)
    data = record["signals"][signal]
    assert data["spectrum"]["pre_comparison_power"] == pytest.approx(.5)
    assert data["spectrum"]["post_comparison_power"] == pytest.approx(4.5)
    series = data["power_series"]
    np.testing.assert_allclose(series["power"][series["start_s"] >= 10], 4.5, atol=1e-10)
    result = dict(records=[record], groups=build_groups([record]), parameters=asdict(p))
    result["display_settings"] = dict(heatmaps={s:asdict(HeatmapDisplay(frequency_bin_hz=2)) for s in ("vm","lfp")})
    for choice in figure_choices(result):
        if choice["kind"] not in {"power_series", "individual_power_series", "heatmap", "individual", "psd", "power"}:
            continue
        selected = choice.get("signal") or result["groups"][choice["index"]]["signal"]
        if selected != signal or choice.get("metric", "power") != "power":
            continue
        fig = make_figure(result, choice)
        caption = fig._suptitle.get_text()
        assert "Native frequency spacing: 0.25 Hz" in caption and "Δf" not in caption
        if choice["kind"] in {"heatmap", "individual"}:
            assert "Heatmap bin width: 2 Hz" in caption and "final bin 9–9.5 Hz (0.5 Hz wide)" in caption
            assert fig.axes[-1].get_ylabel() == f"PSD ({unit}/Hz)"
            assert fig.axes[0].collections[0].norm.vmin == 0
        else:
            assert "Heatmap bin width" not in caption
            assert unit in fig.axes[0].get_ylabel()
        if choice["kind"] in {"power_series", "individual_power_series"}:
            assert "Δ" not in fig.axes[0].get_ylabel()
            line = next(l for l in fig.axes[0].lines if l.get_label().startswith(("Recording", "Group mean")))
            np.testing.assert_allclose(line.get_ydata()[series["start_s"] >= 10], 4.5, atol=1e-10)
        fig.clear()


def test_settings_separate_recordings_revisions_and_migrate_v2(tmp_path):
    store = QSettings(str(tmp_path/"setup.ini"), QSettings.IniFormat)
    settings = GroupSettings(store)
    a, b = metadata(source="a"), metadata(source="b")
    custom = APRemovalParameters(dvdt_threshold=8, post_buffer_ms=4)
    settings.save_ap(a, custom)
    assert settings.load_ap(a) == custom
    assert settings.load_ap(b) == APRemovalParameters()
    assert settings.load_ap(dict(a, file_mtime_ns=1)) == APRemovalParameters()
    old = dict(parameters=asdict(GroupParameters(interval_s=7.5)), display_settings=dict(heatmaps={
        "vm":asdict(HeatmapDisplay(auto_color=False, color_min=.1, color_max=4)),
        "lfp":asdict(HeatmapDisplay(auto_color=False, color_min=-3, color_max=3, frequency_bin_hz=2))}))
    old["parameters"].pop("moving_window_s")
    old["parameters"].pop("moving_step_s")
    store.setValue("setup_v2", json.dumps(old))
    params, display = settings.load()
    assert params["moving_window_s"] == 7.5
    assert display["heatmaps"]["vm"] == old["display_settings"]["heatmaps"]["vm"]
    assert display["heatmaps"]["lfp"]["auto_color"] and display["heatmaps"]["lfp"]["frequency_bin_hz"] == 2


def test_gui_ap_review_before_analysis_and_per_recording_state(app, saved_dataset, tmp_path, monkeypatch):
    _, path = saved_dataset
    store = QSettings(str(tmp_path/"review.ini"), QSettings.IniFormat)
    window = InfusionGroupWindow(store)
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        rows = read_catalog([path])
        window.catalog_ready(rows)
        assert list(window.pages)[:3] == ["datasets", "tracking", "ap_traces"]
        assert [k for k, c in window.page_categories.items() if c == "intrinsic"] == ["ramp", "resistance", "intrinsic", "optopatch", "traces"]
        assert window.result is None and window.selectors["ap_traces"].count() == 1
        window.ap_spins["post_buffer_ms"].setValue(4)
        window.apply_ap_preview()
        wait_until(app, lambda: window.worker is None)
        assert not errors and len(window.figures["ap_traces"].axes) == 2
        assert GroupSettings(store).load_ap(rows[0]).post_buffer_ms == 4
        window.analyze(category="infusion")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.result is not None
        assert window.result["records"][0]["metadata"]["ap_removal"]["post_buffer_ms"] == 4
        window.ap_spins["dvdt_threshold"].setValue(9)
        assert window.result is None and not window.save_button.isEnabled()
        assert window.selectors["ap_traces"].count() == 1
        second = deepcopy(rows[0])
        second["session_id"] += "_other"
        second.pop("ap_removal", None)
        window.catalog_ready([rows[0], second])
        window.selectors["ap_traces"].setCurrentIndex(1)
        assert window.ap_spins["post_buffer_ms"].value() != 4
        window.selectors["ap_traces"].setCurrentIndex(0)
        assert window.ap_spins["post_buffer_ms"].value() == 4
        assert window.ap_spins["dvdt_threshold"].value() == 9
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

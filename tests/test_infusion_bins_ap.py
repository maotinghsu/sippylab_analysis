"""Confirmed step APs, native 10-second metrics, and dual-signal previews."""
from copy import deepcopy

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.signal import find_peaks
from PyQt5.QtCore import QCoreApplication, QEvent

from sippylab_analysis.infusion_intrinsic import characterization, step_ap_properties
from sippylab_analysis.infusion_group import (GroupParameters, analyze_recording, build_groups,
    spectral_series, ten_second_bins, subthreshold_vm)
from sippylab_analysis.infusion_group_traces import lfp_preview
from sippylab_analysis.infusion_group_plots import (figure_choices, make_figure, export_tables,
    save_group_results, trace_figure)
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_dataset import _write_node, _read_node
from test_infusion_workflow import step
from test_infusion_group import numerical_session, metadata, synthetic_result
from test_infusion_batch import app


def spiking_step(level, events=(.65, .8), amplitude=100., fs=20000):
    sweep = step(level, fs=fs)
    time = np.arange(len(sweep["vm_mV"]))/fs
    sweep["vm_mV"] = -70 + sum(amplitude*np.exp(-((time-t)/.0008)**2) for t in events)
    if not events:
        sweep["vm_mV"] = np.full(len(time), -70.)
    return sweep


def test_rheobase_requires_next_25pa_and_averages_every_ap(tmp_path):
    sweeps = dict(isolated=spiking_step(25), first=spiking_step(100, (.6, .7, .8)),
                  repeat=spiking_step(100, (.75,), 80), confirm=spiking_step(125))
    result = characterization(sweeps, "D1")
    assert result["step_rheobase"]["Rheobase_pA"] == 100
    summary = result["rheobase_AP_properties"]
    assert summary["confirmation_current_pA"] == 125
    assert summary["detected_ap_count"] == summary["amplitude_mV_valid_count"] == summary["halfwidth_ms_valid_count"] == 4
    assert summary["sweep_count"] == 2
    aps = [ap for sweep in summary["per_sweep"].values() for ap in sweep.values()]
    assert summary["amplitude_mV_mean"] == pytest.approx(np.mean([a["amplitude_mV"] for a in aps]))
    for ap in aps:
        amplitude = 100 if ap["peak_vm_mV"] > 20 else 80
        fraction = ((ap["threshold_vm_mV"]+ap["peak_vm_mV"])/2+70)/amplitude
        expected_ms = 2*.8*np.sqrt(-np.log(fraction))
        assert ap["halfwidth_ms"] == pytest.approx(expected_ms, abs=.002)
    with h5py.File(tmp_path / "aps.h5", "w") as handle:
        _write_node(handle, "characterization", result)
    with h5py.File(tmp_path / "aps.h5") as handle:
        reopened = _read_node(handle["characterization"])
    assert reopened["rheobase_AP_properties"]["detected_ap_count"] == 4


@pytest.mark.parametrize("levels", [(100,), (100, 150), (0, 25)])
def test_unconfirmed_step_stays_unavailable(levels):
    result = characterization({str(i): spiking_step(i) for i in levels}, "D1")
    assert np.isnan(result["step_rheobase"]["Rheobase_pA"])
    assert result["rheobase_AP_properties"]["reason"]
    assert result["rheobase_AP_properties"]["detected_ap_count"] == 0


def test_incomplete_ap_and_missing_neighborhood_are_auditable():
    sweep = spiking_step(100, (.9994,))
    # Peak is in the injection, but its falling half-height crossing is outside.
    peaks, _ = find_peaks(sweep["vm_mV"][10000:20000], height=-15)
    result = step_ap_properties(sweep, peaks+10000)["0"]
    assert np.isfinite(result["amplitude_mV"])
    assert np.isnan(result["halfwidth_ms"]) and result["halfwidth_reason"]
    sweep["vm_mV"][19980] = np.nan
    result = step_ap_properties(sweep, peaks+10000)["0"]
    assert np.isnan(result["amplitude_mV"]) and result["amplitude_reason"]


def bins_for(values, fs=1000, onset=0., peaks=(), raw=None, **options):
    parameters = GroupParameters(lfp_filter_enabled=False, **dict(dict(interval_s=10), **options))
    spectrum = spectral_series(values, fs, onset, [(onset, onset+1)], dict(pre=(0, 10), post=(10, 20)), parameters)
    return ten_second_bins(values, fs, onset, [(onset, onset+1)], spectrum, parameters, raw, peaks)


def test_bin_means_power_editable_band_and_infusion_alignment():
    fs = 1000
    t = np.arange(40000)/fs
    values = -70 + 3*np.sin(2*np.pi*2*t) + 2*np.sin(2*np.pi*8*t)
    bins = bins_for(values, onset=10, bin_power_low_hz=1, bin_power_high_hz=4)
    np.testing.assert_equal(bins["start_s"], [-10, 0, 10, 20])
    np.testing.assert_allclose(bins["mean"], -70, atol=1e-10)
    np.testing.assert_allclose(bins["power"], 4.5, atol=1e-10)
    np.testing.assert_allclose(bins["infusion_fraction"], [0, .1, 0, 0])


def test_rate_boundary_unique_peaks_valid_duration_and_missing_bins():
    raw = np.full(30000, -70.)
    raw[11000:12000] = np.nan
    raw[22000:26000] = np.nan
    bins = bins_for(raw, raw=raw, peaks=[9999, 10000, 10000, 20000, 29999])
    np.testing.assert_equal(bins["spike_count"], [1, 1, 2])
    np.testing.assert_equal(bins["vm_valid_duration_s"], [10, 9, 6])
    np.testing.assert_allclose(bins["firing_rate"][:2], [.1, 1/9])
    assert np.isnan(bins["firing_rate"][2]) and bins["firing_rate_reason"][2]
    silent = bins_for(np.full(20000, -70.), raw=np.full(20000, -70.))
    np.testing.assert_equal(silent["firing_rate"], [0, 0])


def test_detection_before_removal_and_gap_isolation():
    sweep = spiking_step(100, (.6, .8))
    raw = sweep["vm_mV"].copy()
    raw[14000:15000] = np.nan
    cleaned, peaks = subthreshold_vm(raw, 20000, "D1", return_peaks=True)
    np.testing.assert_equal(peaks, [12000, 16000])
    assert np.isnan(cleaned[14000:15000]).all()
    assert cleaned[12000] < raw[12000]-10 and raw[12000] > 20


def test_recording_firing_rate_uses_spikes_before_interpolation():
    fs = 10000
    time = np.arange(20*fs)/fs
    vm = -70 + sum(100*np.exp(-((time-t)/.0008)**2) for t in (2, 4, 10, 12, 16))
    ws = dict(vm_mV=vm, sampling_rate_hz=fs)
    session = dict(wavesurfer=ws, analysis_data=dict(wavesurfer=ws), qc_exclusions=dict(intervals=[]),
                   infusions=dict(measured_WS=dict(onset_s=np.array([10.]), offset_s=np.array([11.]))))
    row = metadata()
    row["include_lfp"] = False
    result = analyze_recording(session, row, GroupParameters())
    moving = result["signals"]["vm"]["moving"]
    assert "firing_rate" not in moving and "spike_count" not in moving
    bins = result["signals"]["vm"]["bins"]
    index = np.flatnonzero(bins["start_s"] == 0)[0]
    assert bins["spike_count"][index] == 2
    assert bins["firing_rate"][index] == pytest.approx(.4)


    assert len(result["signals"]["vm"]["ap_removal"]["peak_indices"]) == 5
    assert set(result["signals"]) == {"vm"}
    assert vm[100000] == 30  # Analysis does not mutate the recorded signal.


def test_detected_ap_without_threshold_is_not_fabricated():
    sweep = spiking_step(100, ())
    times = np.arange(len(sweep["vm_mV"]))/20000
    sweep["vm_mV"] = -70 + 100*np.exp(-((times-.75)/.03)**2)
    higher = deepcopy(sweep)
    higher["current_pA"][10000:20000] += 25
    result = characterization(dict(candidate=sweep, confirm=higher), "D1")
    summary = result["rheobase_AP_properties"]
    assert result["step_rheobase"]["Rheobase_pA"] == 100
    assert summary["detected_ap_count"] == 1 and summary["amplitude_mV_valid_count"] == 0
    assert summary["per_sweep"]["candidate"]["0"]["amplitude_reason"]


def test_partial_bins_long_windows_and_nyquist_failure_preserve_other_metrics():
    values = np.full(25000, -70.)
    bins = bins_for(values, onset=2.5, raw=values, spectral_window_s=12)
    np.testing.assert_equal(bins["start_s"], [-10, 0, 10, 20])
    np.testing.assert_allclose(bins["coverage"], [.25, 1, 1, .25])
    assert np.isnan(bins["mean"][[0, 3]]).all() and np.isnan(bins["power"]).all()
    assert bins["firing_rate"][1] == 0
    invalid = bins_for(values, bin_power_high_hz=500)
    assert np.isnan(invalid["power"]).all() and "Nyquist" in invalid["power_reason"][0]
    assert invalid["mean"][0] == -70


def test_equal_unit_weighting_and_metric_specific_missingness():
    record = analyze_recording(numerical_session(), metadata(), GroupParameters())
    second, third = deepcopy(record), deepcopy(record)
    record["metadata"]["acquisition_start"] = "2026-09-14T10:00:00"
    second["metadata"]["acquisition_start"] = "2026-09-14T11:00:00"
    second["metadata"].update(session_id="recording2", source_recording_id="recording2")
    third["metadata"]["mouse_id"] = "M2"
    for item, value in zip((record, second, third), (1, 3, 10)):
        for signal in item["signals"].values():
            signal["moving"]["mean"][:] = value
        item["signals"]["vm"]["bins"]["firing_rate"][:] = value
    third["signals"]["vm"]["bins"]["firing_rate"][2] = np.nan
    group = next(g for g in build_groups([record, second, third]) if g["signal"] == "vm")
    np.testing.assert_allclose(group["moving"]["metrics"]["mean"]["mean"], 6)
    assert group["bins"]["metrics"]["firing_rate"]["mean"][2] == 2
    assert group["bins"]["metrics"]["firing_rate"]["contributing_units"][2] == 1
    assert np.isnan(group["bins"]["metrics"]["firing_rate"]["sem"][2])
    assert group["moving"]["metrics"]["mean"]["sem"][2] == 4


@pytest.mark.parametrize("signals", [("vm", "lfp"), ("vm",), ("lfp",)])
def test_preview_layout_and_signal_specific_gaps(signals):
    session = numerical_session()
    for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")):
        if signal not in signals:
            session["wavesurfer"].pop(field)
    if "vm" in signals:
        session["wavesurfer"]["vm_mV"][10000:11000] = np.nan
    preview = lfp_preview(session, metadata(), GroupParameters(), (-61, -57))
    fig = trace_figure(preview, "Test")
    assert len(fig.axes) == len(signals)
    assert ("Recorded Vm" in fig.axes[0].get_title()) == ("vm" in signals)
    if len(signals) == 2:
        assert "Filtered LFP" in fig.axes[1].get_title()
        assert not fig.axes[0].get_shared_y_axes().joined(*fig.axes)
        assert preview["signals"]["vm"]["gaps_s"] == [[-60, -59]]
        assert preview["signals"]["lfp"]["gaps_s"] == []
    fig.clear()


def test_moving_exports_hdf5_and_figures(tmp_path, monkeypatch):
    result = synthetic_result()
    tables = export_tables(result)
    assert "moving_recordings" in tables and "moving_groups" in tables and "moving_units" in tables
    assert all(row["metric"] == "mean" for row in tables["moving_recordings"])
    for row in tables["moving_recordings"]:
        if row["signal"] == "lfp":
            assert row["metric"] != "firing_rate"
    # Use synthetic native traces for saved previews; exercise actual figure exports.
    import sippylab_analysis.infusion_group_plots as plots
    monkeypatch.setattr(plots, "load_lfp_preview", lambda *args, **kwargs: lfp_preview(numerical_session(), metadata(), GroupParameters()))
    from sippylab_analysis.infusion_group_traces import ap_preview
    monkeypatch.setattr(plots, "load_ap_preview", lambda *args, **kwargs: ap_preview(numerical_session(), metadata()))
    monkeypatch.setattr(plots, "load_ramp_preview", lambda *args, **kwargs: {})
    folder = save_group_results(result, tmp_path, save_figures=True)
    assert (folder / "complete.json").exists()
    assert len(list(folder.rglob("*.png"))) == len(figure_choices(result))
    frame = pd.read_csv(folder / "moving_recordings.csv")
    assert frame.loc[(frame.signal == "vm") & (frame.metric == "mean"), "value"].notna().all()
    with h5py.File(folder / "group_results.h5") as handle:
        restored = _read_node(handle["records"])
    assert "firing_rate" not in restored[0]["signals"]["vm"]["moving"]


def test_gui_bin_band_controls_and_all_metric_choices(app):
    window = InfusionGroupWindow()
    try:
        window.analysis_ready(synthetic_result())
        vm_choices = [window.selectors["vm"].itemData(i) for i in range(window.selectors["vm"].count())]
        assert all(c.get("metric") != "firing_rate" for c in vm_choices)
        choices = [window.selectors["intervals"].itemData(i) for i in range(window.selectors["intervals"].count())]
        assert sum(c.get("metric") == "firing_rate" for c in choices) == 2  # DLS and DS.
        assert sum(window.individual_selectors["intervals"].itemData(i).get("metric") == "firing_rate"
                   for i in range(window.individual_selectors["intervals"].count())) == 1

        window.spins["bin_power_high_hz"].setValue(30)
        assert window.result is None and window.parameters().bin_power_high_hz == 30
        assert "1–30 Hz" in window.method_label.text()
        assert "1–30 Hz" not in window.moving_method_label.text()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

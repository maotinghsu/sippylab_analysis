"""Recorded-signal spectra, unsmoothed power, and exported provenance."""
from copy import deepcopy
from dataclasses import asdict, replace

import h5py
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.signal import periodogram

from sippylab_analysis.infusion_dataset import _read_node
from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, analyze_followup, build_groups
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, export_tables, save_group_results
from test_infusion_group import metadata, numerical_session


def sample():
    session = numerical_session()
    time = np.arange(150000)/1000
    session["wavesurfer"]["vm_mV"] += 100*np.exp(-((time-20)/.002)**2)
    # A short power burst must not spread over the 10-second moving window.
    session["wavesurfer"]["lfp_uV"] *= np.where((time >= 90) & (time < 92), 3., 1.)
    session["analysis_data"] = dict(wavesurfer=deepcopy(session["wavesurfer"]))
    session["analysis_data"]["wavesurfer"]["vm_mV"][30000:31000] = np.nan
    session["qc_exclusions"]["intervals"] = [dict(start_s=30., end_s=31., scope="vm", reason="artifact")]
    return session


@pytest.mark.parametrize("signal,field", [("vm", "vm_mV"), ("lfp", "lfp_uV")])
def test_each_power_value_is_one_recorded_periodogram(signal, field):
    session = sample()
    original = deepcopy(session["wavesurfer"])
    parameters = GroupParameters()
    record = analyze_recording(session, metadata(), parameters)
    data = record["signals"][signal]
    spectrum, series = data["spectrum"], data["power_series"]
    values = session["analysis_data"]["wavesurfer"][field]
    expected = []
    for start in series["start_s"]:
        index = round((70+start)*1000)
        segment = values[index:index+2000]
        if not np.isfinite(segment).all():
            expected.append(np.nan)
            continue
        frequency, psd = periodogram(segment, fs=1000, window="hann", detrend="constant", scaling="density")
        grid = (frequency >= 1) & (frequency <= 10)
        expected.append(trapezoid(psd[grid], frequency[grid]))
    np.testing.assert_allclose(series["power"], expected, rtol=1e-12, equal_nan=True)
    np.testing.assert_equal(series["time_s"], spectrum["time_s"])
    assert "power" not in data["moving"]
    assert not data.get("bins") or "power" not in data["bins"]
    assert spectrum["input_signal"] == series["input_signal"] == "recorded"
    assert not spectrum["ap_removal_applied"] and not spectrum["lfp_filter_applied"]
    if signal == "vm":
        assert len(data["ap_removal"]["peak_indices"]) == 1
        invalid = (series["start_s"] < -39) & (series["end_s"] > -40)
        assert np.isnan(series["power"][invalid]).all()
        assert all(series["reason"][i] for i in np.flatnonzero(invalid))
    else:
        unaffected = (series["end_s"] <= 20) | (series["start_s"] >= 22)
        np.testing.assert_allclose(series["power"][unaffected], 6.5, atol=1e-10)
        assert np.isfinite(series["power"][0])  # No voltage-filter edge guard in power.
    for name in ("vm_mV", "lfp_uV"):
        np.testing.assert_equal(session["wavesurfer"][name], original[name])


def test_power_independent_of_filter_ap_and_moving_settings():
    session = sample()
    parameters = GroupParameters()
    first = analyze_recording(session, metadata(), parameters)
    from sippylab_analysis.infusion_group_ap import APRemovalParameters
    row = dict(metadata(), ap_removal=asdict(APRemovalParameters(dvdt_threshold=10000)))
    changed = replace(parameters, lfp_filter_enabled=False, moving_window_s=20, moving_step_s=2, interval_s=7)
    second = analyze_recording(session, row, changed)
    for signal in ("vm", "lfp"):
        a, b = first["signals"][signal], second["signals"][signal]
        for key in ("psd", "pre_psd", "post_psd", "pre_comparison_power", "post_comparison_power"):
            np.testing.assert_equal(a["spectrum"][key], b["spectrum"][key])
        np.testing.assert_equal(a["power_series"]["power"], b["power_series"]["power"])
        assert len(a["moving"]["time_s"]) != len(b["moving"]["time_s"])
    assert first["signals"]["vm"]["windows"]["pre"]["mean"] != second["signals"]["vm"]["windows"]["pre"]["mean"]
    assert first["signals"]["lfp"]["windows"]["pre"]["sd"] != second["signals"]["lfp"]["windows"]["pre"]["sd"]


def test_power_pre_coverage_uses_recorded_samples_not_filter_guard():
    parameters = GroupParameters(pre_start_s=-70, pre_end_s=-65)
    record = analyze_recording(numerical_session(), metadata(), parameters)
    lfp = record["signals"]["lfp"]
    assert np.isnan(lfp["windows"]["pre"]["mean"])
    assert not lfp["spectrum"]["pre_spectral_reason"]
    assert lfp["spectrum"]["pre_comparison_power"] == pytest.approx(4.5)


def test_linked_followup_uses_raw_power_on_original_clock():
    parameters = GroupParameters(lfp_low_hz=3.)
    source_session = numerical_session()
    reference = analyze_recording(source_session, metadata(), parameters)
    later_session = numerical_session()
    later_session["metadata"] = dict(baseline_reference=dict(role="followup", session_id="recording", elapsed_from_infusion_s=300.))
    later = analyze_followup(later_session, metadata(source="later"), parameters, reference, source_session)
    series = later["signals"]["lfp"]["power_series"]
    assert series["time_s"][0] == 301.
    np.testing.assert_allclose(series["power"], 6.5, atol=1e-10)
    assert later["signals"]["lfp"]["spectrum"]["followup_comparison_power"] == pytest.approx(4.5)


def test_raw_power_plots_and_exports_match_analysis(tmp_path):
    parameters = GroupParameters()
    record = analyze_recording(sample(), metadata(), parameters)
    result = dict(parameters=asdict(parameters), records=[record], groups=build_groups([record]), selection=[], skipped=[])
    choices = figure_choices(result)
    assert not any(c.get("metric") == "power" and c["tab"] == "vm" for c in choices)
    curves = [c for c in choices if c["kind"] in {"power_series", "individual_power_series"}]
    assert len(curves) == 5  # Vm DLS/DS, LFP RSC, and two individual curves.
    for choice in curves:
        figure = make_figure(result, choice)
        line = next(line for line in figure.axes[0].lines if line.get_label().startswith(("Recording", "Group mean")))
        series = record["signals"][choice["signal"]]["power_series"]
        np.testing.assert_equal(line.get_xdata(), series["time_s"])
        np.testing.assert_equal(line.get_ydata(), series["power"])
        caption = figure._suptitle.get_text()
        assert "no moving average or PRE subtraction" in caption
        assert ("APs retained" if choice["signal"] == "vm" else "no bandpass filtering") in caption
        figure.savefig(tmp_path/(choice["kind"]+choice["signal"]+".png"))
        figure.clear()
    tables = export_tables(result)
    assert all(r["metric"] in {"mean", "firing_rate"} for r in tables["moving_recordings"])
    rows = [r for r in tables["power_recordings"] if r["signal"] == "vm"]
    np.testing.assert_equal([r["power"] for r in rows], record["signals"]["vm"]["power_series"]["power"])
    assert all(r["input_signal"] == "recorded" and r["smoothing"] == "none" for r in rows)
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert all((folder/(name+".csv")).is_file() for name in ("power_recordings", "power_units", "power_groups"))
    with h5py.File(folder/"group_results.h5", "r") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v14"
        stored = _read_node(handle["records"])[0]["signals"]["vm"]["power_series"]
    np.testing.assert_equal(stored["power"], record["signals"]["vm"]["power_series"]["power"])

"""Recorded-signal spectra, unsmoothed power, and exported provenance."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import QSettings
from scipy.integrate import trapezoid
from scipy.signal import periodogram

from sippylab_analysis.infusion_dataset import _read_node
from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, analyze_followup, build_groups, subthreshold_vm
from sippylab_analysis.infusion_group_ap import APRemovalParameters
from sippylab_analysis.infusion_group_cache import SessionAnalysisCache
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, export_tables, save_group_results
from sippylab_analysis.infusion_group_power import build_power_groups
from sippylab_analysis.infusion_group_settings import GroupSettings
from test_infusion_batch import app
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


def _spiking_sample():
    session = sample()
    time = np.arange(150000) / 1000
    # Add a second AP in POST (95 s) in addition to the PRE AP (20 s).
    session["analysis_data"]["wavesurfer"]["vm_mV"] += 100 * np.exp(-((time - 95) / .002) ** 2)
    session["wavesurfer"]["vm_mV"] = session["analysis_data"]["wavesurfer"]["vm_mV"].copy()
    return session


def test_vm_ap_removed_power_matches_subthreshold_periodograms_and_preserves_lfp():
    session = _spiking_sample()
    row = metadata()
    recorded_params = GroupParameters(vm_power_remove_ap=False)
    ap_removed_params = GroupParameters(vm_power_remove_ap=True)
    rec_recorded = analyze_recording(session, row, recorded_params)
    rec_ap_removed = analyze_recording(session, row, ap_removed_params)

    vm_rec = rec_recorded["signals"]["vm"]
    vm_clean = rec_ap_removed["signals"]["vm"]
    clean_trace = subthreshold_vm(session["analysis_data"]["wavesurfer"]["vm_mV"], 1000., row["cell_type"])

    expected_series = []
    for start in vm_clean["power_series"]["start_s"]:
        index = round((70 + start) * 1000)
        segment = clean_trace[index:index + 2000]
        if not np.isfinite(segment).all():
            expected_series.append(np.nan)
            continue
        freq, psd = periodogram(segment, fs=1000, window="hann", detrend="constant", scaling="density")
        grid = (freq >= 1) & (freq <= 10)
        expected_series.append(trapezoid(psd[grid], freq[grid]))

    np.testing.assert_allclose(vm_clean["power_series"]["power"], expected_series, rtol=1e-12, equal_nan=True)
    assert vm_clean["spectrum"]["input_signal"] == vm_clean["power_series"]["input_signal"] == "ap_removed"
    assert vm_clean["spectrum"]["ap_removal_applied"] is True
    assert vm_clean["power_series"]["ap_removal_applied"] is True
    assert vm_clean["spectrum"]["pre_comparison_power"] < vm_rec["spectrum"]["pre_comparison_power"]
    assert vm_clean["spectrum"]["post_comparison_power"] < vm_rec["spectrum"]["post_comparison_power"]
    assert not np.allclose(vm_clean["spectrum"]["psd"], vm_rec["spectrum"]["psd"], equal_nan=True)

    # LFP remains completely unchanged regardless of vm_power_remove_ap.
    for key in ("psd", "pre_psd", "post_psd", "pre_comparison_power", "post_comparison_power"):
        np.testing.assert_equal(rec_ap_removed["signals"]["lfp"]["spectrum"][key],
                                rec_recorded["signals"]["lfp"]["spectrum"][key])
    np.testing.assert_equal(rec_ap_removed["signals"]["lfp"]["power_series"]["power"],
                            rec_recorded["signals"]["lfp"]["power_series"]["power"])
    assert rec_ap_removed["signals"]["lfp"]["spectrum"]["input_signal"] == "recorded"
    assert rec_ap_removed["signals"]["lfp"]["spectrum"]["ap_removal_applied"] is False


def test_vm_power_stft_cache_isolates_ap_mode_and_per_recording_ap_params():
    session = _spiking_sample()
    cache = SessionAnalysisCache()
    row_default = metadata()
    row_high_thresh = dict(metadata(), ap_removal=asdict(APRemovalParameters(dvdt_threshold=10000.)))

    rec_off = analyze_recording(session, row_default, GroupParameters(vm_power_remove_ap=False), cache=cache)
    rec_on = analyze_recording(session, row_default, GroupParameters(vm_power_remove_ap=True), cache=cache)
    rec_high = analyze_recording(session, row_high_thresh, GroupParameters(vm_power_remove_ap=True), cache=cache)
    rec_off_again = analyze_recording(session, row_default, GroupParameters(vm_power_remove_ap=False), cache=cache)

    assert rec_on["signals"]["vm"]["spectrum"]["pre_comparison_power"] < rec_off["signals"]["vm"]["spectrum"]["pre_comparison_power"]
    # High dV/dt threshold skips the APs, so AP-removed power with threshold=10000 matches recorded power.
    np.testing.assert_allclose(rec_high["signals"]["vm"]["power_series"]["power"],
                               rec_off["signals"]["vm"]["power_series"]["power"], equal_nan=True)
    np.testing.assert_equal(rec_off_again["signals"]["vm"]["power_series"]["power"],
                            rec_off["signals"]["vm"]["power_series"]["power"])


def test_linked_followup_uses_ap_removed_vm_power_when_enabled():
    source_session = _spiking_sample()
    params = GroupParameters(vm_power_remove_ap=True)
    reference = analyze_recording(source_session, metadata(), params)
    later_session = _spiking_sample()
    later_session["metadata"] = dict(baseline_reference=dict(role="followup", session_id="recording", elapsed_from_infusion_s=300.))
    later = analyze_followup(later_session, metadata(source="later"), params, reference, source_session)
    later_rec = analyze_followup(later_session, metadata(source="later"), GroupParameters(vm_power_remove_ap=False),
                                 analyze_recording(source_session, metadata(), GroupParameters(vm_power_remove_ap=False)),
                                 source_session)
    assert later["signals"]["vm"]["spectrum"]["input_signal"] == "ap_removed"
    assert later["signals"]["vm"]["spectrum"]["ap_removal_applied"] is True
    assert later["signals"]["vm"]["power_series"]["ap_removal_applied"] is True
    assert later["signals"]["vm"]["spectrum"]["followup_comparison_power"] < later_rec["signals"]["vm"]["spectrum"]["followup_comparison_power"]
    assert later["signals"]["lfp"]["spectrum"]["input_signal"] == "recorded"
    assert later["signals"]["lfp"]["spectrum"]["ap_removal_applied"] is False


def test_ap_removed_power_grouping_rejection_exports_and_captions(tmp_path):
    session = _spiking_sample()
    row_a = metadata(mouse="M1", cell="1", source="rec1")
    row_b = dict(metadata(mouse="M2", cell="1", source="rec2"), treatment="Saline")
    params = GroupParameters(vm_power_remove_ap=True)
    rec_a = analyze_recording(session, row_a, params)
    rec_b = analyze_recording(session, row_b, params)
    rec_raw = analyze_recording(session, dict(row_a, include_lfp=False, session_id="rec1_raw", source_recording_id="rec1_raw"),
                                GroupParameters(vm_power_remove_ap=False))

    with pytest.raises(ValueError, match="AP-removal"):
        build_groups([rec_a, rec_raw])
    with pytest.raises(ValueError, match="AP-removal"):
        build_power_groups({("M1", "1"): [rec_a, rec_raw]}, "vm")

    groups = build_groups([rec_a, rec_b])
    result = dict(parameters=asdict(params), records=[rec_a, rec_b], groups=groups, selection=[], skipped=[])
    vm_groups = [i for i, g in enumerate(groups) if g["signal"] == "vm" and g["region"] == "DLS"]
    lfp_groups = [i for i, g in enumerate(groups) if g["signal"] == "lfp"]
    assert len(vm_groups) == 2 and len(lfp_groups) == 2
    assert groups[vm_groups[0]]["power_input_signal"] == "ap_removed"
    assert groups[vm_groups[0]]["power_ap_removal_applied"] is True
    assert groups[lfp_groups[0]]["power_input_signal"] == "recorded"
    assert groups[lfp_groups[0]]["power_ap_removal_applied"] is False

    choices = figure_choices(result)
    for kind in ("heatmap", "psd", "power", "power_series", "individual", "individual_power_series"):
        vm_choice = next(c for c in choices if c["kind"] == kind and c.get("signal") == "vm")
        fig = make_figure(result, vm_choice)
        assert "AP-removed Vm" in fig._suptitle.get_text()
        fig.clear()
        lfp_choice = next(c for c in choices if c["kind"] == kind and c.get("signal") == "lfp")
        fig = make_figure(result, lfp_choice)
        assert "no bandpass filtering" in fig._suptitle.get_text()
        fig.clear()

    first_vm = next(c for c in choices if c["kind"] == "power_series" and c["signal"] == "vm" and c["index"] == vm_groups[0])
    second_vm = next(c for c in choices if c["kind"] == "power_series" and c["signal"] == "vm" and c["index"] == vm_groups[1])
    cmp_ps = make_figure(result, dict(kind="power_series_compare", first=first_vm, second=second_vm))
    assert "Unsmoothed AP-removed Vm power comparison" in cmp_ps.axes[0].get_title()
    assert "AP-removed Vm" in cmp_ps._suptitle.get_text()
    cmp_ps.clear()
    for cmp_kind, item_kind in (("psd_compare", "psd"), ("heatmap_compare", "heatmap"), ("paired_metric_compare", "power")):
        c1 = next(c for c in choices if c["kind"] == item_kind and c["signal"] == "vm" and c["index"] == vm_groups[0])
        c2 = next(c for c in choices if c["kind"] == item_kind and c["signal"] == "vm" and c["index"] == vm_groups[1])
        fig = make_figure(result, dict(kind=cmp_kind, first=c1, second=c2))
        assert "AP-removed Vm" in fig._suptitle.get_text()
        fig.clear()

    tables = export_tables(result)
    for table_name in ("recordings", "psd_groups", "units", "statistics"):
        assert all(r["power_ap_removal_applied"] is True and r["power_input_signal"] == "ap_removed"
                   for r in tables[table_name] if r["signal"] == "vm")
    for table_name in ("power_recordings", "power_units", "power_groups"):
        assert all(r["ap_removal_applied"] is True and r["input_signal"] == "ap_removed"
                   for r in tables[table_name] if r["signal"] == "vm")
        assert all(r["ap_removal_applied"] is False and r["input_signal"] == "recorded"
                   for r in tables[table_name] if r["signal"] == "lfp")

    folder = save_group_results(result, tmp_path, save_figures=False)
    with h5py.File(folder / "group_results.h5", "r") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v14"
        assert bool(_read_node(handle["parameters"])["vm_power_remove_ap"]) is True


def test_gui_vm_power_remove_ap_control_invalidation_and_persistence(app, tmp_path):
    store = QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat)
    settings = GroupSettings(store)
    window = InfusionGroupWindow(settings=settings)
    try:
        assert not window.vm_power_remove_ap.isChecked()
        assert not window.parameters().vm_power_remove_ap
        assert "Recorded Vm (APs retained)" in window.method_label.text()

        window.results["infusion"] = dict(analysis_category="infusion")
        window.results["movement"] = dict(analysis_category="movement")
        window.results["intrinsic"] = dict(analysis_category="intrinsic")

        window.vm_power_remove_ap.setChecked(True)
        assert window.parameters().vm_power_remove_ap is True
        assert "AP-removed Vm (per-recording AP removal)" in window.method_label.text()
        assert "infusion" not in window.results
        assert "movement" in window.results and "intrinsic" in window.results

        window.settings.save(asdict(window.parameters()), window.display_settings)
    finally:
        window.close()

    # Older setup_v5 payloads without vm_power_remove_ap safely default to False.
    saved = json.loads(store.value("setup_v5"))
    saved["parameters"].pop("vm_power_remove_ap", None)
    store.setValue("setup_v5", json.dumps(saved))
    loaded, _ = GroupSettings(store).load()
    assert loaded["vm_power_remove_ap"] is False

    reopened = InfusionGroupWindow(settings=GroupSettings(store))
    try:
        assert not reopened.vm_power_remove_ap.isChecked()
    finally:
        reopened.close()

    # Re-save True, verify reload, and verify reset_defaults() resets back to False.
    store.setValue("setup_v5", json.dumps(dict(saved, parameters=dict(saved["parameters"], vm_power_remove_ap=True))))
    reopened = InfusionGroupWindow(settings=GroupSettings(store))
    try:
        assert reopened.vm_power_remove_ap.isChecked()
        assert reopened.parameters().vm_power_remove_ap is True
        assert "AP-removed Vm (per-recording AP removal)" in reopened.method_label.text()
        reopened.reset_defaults()
        assert not reopened.vm_power_remove_ap.isChecked()
        assert not reopened.parameters().vm_power_remove_ap
    finally:
        reopened.close()

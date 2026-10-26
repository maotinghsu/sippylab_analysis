"""Scientific and GUI regressions for filtered LFP, SD and reviewed ramps."""
from copy import deepcopy
from dataclasses import asdict
import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt, sosfreqz, welch
from PyQt5.QtCore import Qt, QCoreApplication, QEvent

from sippylab_analysis.infusion_group import (GroupParameters, spectral_series, window_summary,
    analyze_recording, analyze_datasets, build_groups, build_ramp_groups, read_catalog, validate_selection)
from sippylab_analysis.infusion_group_traces import filter_lfp, lfp_preview, load_lfp_preview, preview_line
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure, export_tables, save_group_results
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from test_infusion_group import numerical_session, metadata, saved_dataset, synthetic_result
from test_infusion_workflow import acquisition
from test_infusion_batch import app, wait_until


@pytest.mark.parametrize("changes", [dict(spectral_window_s=0), dict(spectral_step_s=0),
    dict(spectral_step_s=3), dict(lfp_low_hz=0), dict(lfp_high_hz=.5), dict(spectral_step_s=np.nan)])
def test_invalid_processing_parameters(changes):
    with pytest.raises(ValueError):
        GroupParameters(**changes).validate()


@pytest.mark.parametrize("width,step", [(2., .5), (10., 1.), (4., 1.5), (2.5, .3)])
def test_editable_timing_and_welch_equivalence(width, step):
    fs = 1000
    p = GroupParameters(spectral_window_s=width, spectral_step_s=step)
    values = np.random.default_rng(12).normal(size=100*fs)
    bounds = dict(pre=(0., 45.), post=(55., 100.))
    result = spectral_series(values, fs, 45., [(45, 55)], bounds, p)
    np.testing.assert_allclose(np.diff(result["time_s"]), step)
    assert result["overlap_fraction"] == pytest.approx(1-step/width)
    assert result["native_frequency_spacing_hz"] == pytest.approx(1/width)
    assert result["frequency_hz"][0] == 1 and result["frequency_hz"][-1] == 10
    # Compare to a direct Welch call on exactly the same native-sample grid.
    centers = result["time_s"]+45
    eligible = centers[(centers-width/2 >= 0) & (centers+width/2 <= 45)]
    start, stop = round((eligible[0]-width/2)*fs), round((eligible[-1]+width/2)*fs)
    f, psd = welch(values[start:stop], fs, window="hann", nperseg=round(width*fs),
                   noverlap=round((width-step)*fs), detrend="constant", scaling="density")
    np.testing.assert_allclose(result["pre_psd"], np.interp(result["frequency_hz"], f, psd), rtol=1e-11)
    assert result["pre_spectral_coverage"] == 1


def test_default_frequency_grid_has_no_artificial_point_one_hz_resolution():
    np.testing.assert_allclose(GroupParameters().frequency_grid(), np.arange(1, 10.1, .5))


def test_fractional_centers_and_boundary_coverage():
    p = GroupParameters(spectral_window_s=2, spectral_step_s=.5)
    result = spectral_series(np.ones(15000), 1000, 5.25, [(5.25, 6.25)],
                             dict(pre=(-10., 5.25), post=(6.25, 14.25)), p)
    assert np.allclose(result["time_s"]/.5, np.round(result["time_s"]/.5))
    assert result["pre_spectral_coverage"] < .8
    assert np.isnan(result["pre_power"])
    assert result["post_spectral_coverage"] == 1


def test_filter_gain_zero_phase_and_no_input_mutation():
    fs = 1000
    t = np.arange(60*fs)/fs
    raw = np.sin(2*np.pi*5*t) + np.sin(2*np.pi*150*t) + np.sin(2*np.pi*.1*t)
    before = raw.copy()
    filtered, info = filter_lfp(raw, fs, GroupParameters())
    segment, time = filtered[10000:50000], t[10000:50000]
    amplitude = lambda f: 2*abs(np.mean(segment*np.exp(-2j*np.pi*f*time)))
    assert amplitude(5) == pytest.approx(1, abs=.002)
    assert amplitude(150) < .001 and amplitude(.1) < .001
    assert abs(2*np.mean(segment*np.cos(2*np.pi*5*time))) < .001
    assert info["edge_guard_s"] == 3
    assert np.isnan(filtered[:3000]).all() and np.isnan(filtered[-3000:]).all()
    np.testing.assert_array_equal(raw, before)


def test_filter_segments_never_bridge_gaps_and_short_runs():
    fs = 1000
    raw = np.random.default_rng(2).normal(size=35000)
    raw[12000:13000] = np.nan
    raw[30000:31000] = np.nan  # Last 4 seconds are too short after guards.
    output, info = filter_lfp(raw, fs, GroupParameters())
    sos = butter(4, [1, 50], btype="bandpass", fs=fs, output="sos")
    np.testing.assert_allclose(output[3000:9000], sosfiltfilt(sos, raw[:12000])[3000:-3000])
    np.testing.assert_allclose(output[16000:27000], sosfiltfilt(sos, raw[13000:30000])[3000:-3000])
    assert np.isnan(output[9000:16000]).all() and np.isnan(output[27000:]).all()
    assert info["short_segments"] == [[31., 35.]]
    raw[13000:30000] *= 10000
    changed, _ = filter_lfp(raw, fs, GroupParameters())
    np.testing.assert_equal(changed[:12000], output[:12000])


def test_disabled_filter_and_nyquist_guard():
    raw = np.array([1., np.nan, 3.])
    output, info = filter_lfp(raw, 50, GroupParameters(lfp_filter_enabled=False))
    np.testing.assert_equal(raw, output)
    assert not info["enabled"] and info["edge_guard_s"] == 0
    with pytest.raises(ValueError, match="Nyquist"):
        filter_lfp(raw, 100, GroupParameters())


def test_population_sd_and_coverage():
    summary = window_summary(np.array([1., 2., np.nan, 4.]), 1, (0, 4), .7)
    assert summary["sd"] == pytest.approx(np.std([1, 2, 4], ddof=0))
    assert summary["valid_samples"] == 3 and summary["coverage"] == .75
    assert np.isnan(window_summary(np.array([1., 2., np.nan, 4.]), 1, (0, 4), .8)["sd"])


def test_lfp_sd_uses_filtered_data_and_power_uses_recorded_data():
    session = numerical_session()
    p = GroupParameters()
    filtered, _ = filter_lfp(session["wavesurfer"]["lfp_uV"], 1000, p)
    result = analyze_recording(session, metadata(), p)
    summary = result["signals"]["lfp"]["windows"]["pre"]
    assert summary["sd"] == pytest.approx(np.std(filtered[10000:70000], ddof=0))
    # Recorded 2/8 Hz sinusoids have powers 3²/2 and 2²/2, without filter attenuation.
    assert result["signals"]["lfp"]["spectrum"]["pre_power"] == pytest.approx(6.5, rel=.001)
    preview = lfp_preview(session, metadata(), p, (-60, -59))
    kept = np.isfinite(preview["filtered"]["time_s"])
    index = np.rint((preview["filtered"]["time_s"][kept]+70)*1000).astype(int)
    np.testing.assert_equal(preview["filtered"]["values"][kept], filtered[index])


def test_sd_repeats_are_averaged_as_metrics_not_pooled_samples():
    first = analyze_recording(numerical_session(), metadata(), GroupParameters())
    second = deepcopy(first)
    first["metadata"]["acquisition_start"] = "2026-09-14T10:00:00"
    second["metadata"]["acquisition_start"] = "2026-09-14T11:00:00"
    second["metadata"].update(session_id="recording2", source_recording_id="recording2")
    third = deepcopy(first)
    third["metadata"]["mouse_id"] = "M2"
    for r, pair in zip((first, second, third), ((1, 2), (3, 8), (10, 20))):
        for signal in r["signals"].values():
            for period, sd in zip(("pre", "post"), pair):
                signal["sd_windows"][period]["sd"] = sd
    for group in build_groups([first, second, third]):
        if group["signal"] == "vm":
            assert group["sd_statistics"]["n"] == 2
            np.testing.assert_equal(group["units"][0]["sd_pair"], [2, 5])
            assert group["units"][0]["paired_recordings"]["sd"] == 2
            assert group["sd_statistics"]["delta_mean"] == 6.5
        else:
            assert group["sd_statistics"]["n"] == 2
            np.testing.assert_equal([u["sd_pair"] for u in group["units"]], [[1, 2], [10, 20]])
            assert group["sd_statistics"]["delta_mean"] == pytest.approx(5.5)


def ramp_session(pre_count=2, post_count=3, pre=100., post=120.):
    def period(value, count):
        return dict(status="recorded", mean_pA=value, valid_count=count, expected_count=3,
                    method="reviewed_test_threshold", sweeps={})
    return dict(ramps=dict(pre=period(pre, pre_count), post=period(post, post_count)))


def ramp_record(session=None, strict=False, **meta):
    row = metadata(**meta)
    row.update(include_vm=False, include_lfp=False, include_ramp=True)
    return analyze_recording(session or ramp_session(), row, GroupParameters(ramp_require_three=strict, ramp_min_accepted_sweeps=1))


@pytest.mark.parametrize("pre_count,post_count,strict,eligible", [(2, 3, False, True), (1, 1, False, True),
    (2, 3, True, False), (3, 3, True, True), (0, 3, False, False)])
def test_ramp_policy_and_independent_analysis(pre_count, post_count, strict, eligible):
    record = ramp_record(ramp_session(pre_count, post_count), strict)
    assert not record["signals"]
    assert bool(np.isfinite(record["ramp"]["pair"]).all()) == eligible
    assert record["ramp"]["periods"]["pre"]["valid_count"] == pre_count
    assert build_ramp_groups([record])[0]["rheobase_statistics"]["n"] == int(eligible)


def test_ramp_missing_period_and_continuous_failure_are_independent():
    session = ramp_session()
    session["ramps"].pop("post")
    record = ramp_record(session)
    assert "POST: Ramp not recorded" in record["ramp"]["reason"]
    assert record["ramp"]["periods"]["pre"]["mean_pA"] == 100
    full = numerical_session()
    full.update(ramp_session(pre_count=3))
    full["infusions"]["measured_WS"] = dict(onset_s=[], offset_s=[])
    row = metadata(include_ramp=True)
    result = analyze_recording(full, row, GroupParameters())
    np.testing.assert_equal(result["ramp"]["pair"], [100, 120])
    assert result["issues"] and not result["signals"]


def test_ramp_cell_weighting_and_counting():
    records = [ramp_record(ramp_session(pre=100, post=120)), ramp_record(ramp_session(pre=200, post=240), source="second"),
               ramp_record(ramp_session(pre=300, post=360), cell="2")]
    group = build_ramp_groups(records)[0]
    np.testing.assert_equal(group["units"][0]["rheobase_pair"], [150, 180])
    assert group["rheobase_statistics"]["n"] == 2
    assert group["rheobase_statistics"]["delta_mean"] == 45
    assert group["units"][0]["paired_recordings"]["rheobase"] == 2


def test_filter_failure_preserves_raw_lfp_power_vm_and_ramps():
    session = numerical_session()
    session.update(ramp_session(pre_count=3))
    result = analyze_recording(session, metadata(include_ramp=True), GroupParameters(lfp_high_hz=600))
    assert set(result["signals"]) == {"vm", "lfp"}
    assert result["issues"][0]["signal"] == "lfp_voltage"
    assert np.isnan(result["signals"]["lfp"]["windows"]["pre"]["sd"])
    assert result["signals"]["lfp"]["spectrum"]["pre_power"] == pytest.approx(6.5)
    assert np.isfinite(result["ramp"]["pair"]).all()


def test_lfp_only_all_excluded_still_produces_auditable_unavailable_results():
    session = numerical_session()
    session["wavesurfer"].pop("vm_mV")
    session["wavesurfer"]["lfp_uV"][:] = np.nan
    row = metadata()
    row.update(raw_cell_id=None, include_vm=False, include_ramp=False, recording_mode="lfp_only")
    record = analyze_recording(session, row, GroupParameters())
    assert "ramp" not in record and set(record["signals"]) == {"lfp"}
    assert record["signals"]["lfp"]["windows"]["pre"]["reason"]
    group = build_groups([record])[0]
    assert group["sd_statistics"]["n"] == group["power_statistics"]["n"] == 0
    assert np.isnan(group["psd"]).all()


def test_ramp_version_conflicts_remain_explicit(saved_dataset, tmp_path):
    from sippylab_analysis.infusion_dataset import save_dataset
    dataset, path = saved_dataset
    second = save_dataset(dataset, tmp_path / "revision")
    rows = read_catalog([path, second])
    assert all(not row["include_ramp"] for row in rows)
    for row in rows:
        row["include_ramp"] = True
    with pytest.raises(ValueError, match="only one saved version"):
        validate_selection(rows)


def test_group_heatmap_retains_infusion_data_without_overlay():
    p = GroupParameters(spectral_step_s=.5)
    record = analyze_recording(numerical_session(), metadata(), p)
    result = dict(parameters=asdict(p), records=[record], groups=build_groups([record]))
    choice = next(c for c in figure_choices(result) if c["kind"] == "heatmap")
    fig = make_figure(result, choice)
    try:
        assert not fig.axes[0].patches
        assert fig.axes[0].get_legend() is None
        assert np.nanmax(result["groups"][choice["index"]]["infusion_fraction"]) > 0
    finally:
        fig.clear()


def test_metric_specific_pair_counts_do_not_discard_other_metrics():
    one = analyze_recording(numerical_session(), metadata(), GroupParameters())
    two = deepcopy(one)
    two["metadata"]["mouse_id"] = "M2"
    two["signals"]["lfp"]["sd_windows"]["post"]["sd"] = np.nan
    group = next(g for g in build_groups([one, two]) if g["signal"] == "lfp")
    assert group["sd_statistics"]["n"] == 1
    assert group["power_statistics"]["n"] == 2


def test_native_preview_retains_all_samples_and_missing_intervals():
    values = np.arange(3000, dtype=float)
    values[900:1300] = np.nan
    line = preview_line(values, 100, 10, max_bins=20)
    x, y = line["time_s"], line["values"]
    assert len(x) == len(values) and np.isfinite(x).all()
    np.testing.assert_equal(y, values)
    np.testing.assert_allclose(y[np.isfinite(y)], (x[np.isfinite(y)]+10)*100, atol=1e-10)


def test_catalog_ramp_only_and_lazy_source_preview(saved_dataset):
    _, path = saved_dataset
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = read_catalog([path])
    assert rows[0]["include_ramp"]
    rows[0].update(include_vm=False, include_lfp=False)
    assert len(validate_selection(rows)) == 1
    result = analyze_datasets(rows)
    assert result["groups"][0]["signal"] == "ramp"
    assert not result["records"][0]["signals"]
    data = load_lfp_preview(rows[0], GroupParameters(), (-1, 1))
    assert len(data["raw"]["time_s"]) and data["filter"]["enabled"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    rows[0]["file_size"] += 1
    with pytest.raises(ValueError, match="changed since selection"):
        load_lfp_preview(rows[0], GroupParameters())


def test_all_metrics_export_and_ramp_figures(tmp_path):
    result = synthetic_result()
    ramp = ramp_record()
    result["records"].append(ramp)
    result["groups"].extend(build_ramp_groups([ramp]))
    tables = export_tables(result)
    assert {s["metric"] for s in tables["statistics"]} == {"mean", "sd", "power", "rheobase", "comparison_power"}
    assert tables["ramps"][0]["pre_valid_count"] == 2
    assert tables["recordings"][0]["step_s"] == .5
    for choice in figure_choices(result):
        fig = make_figure(result, choice)
        assert fig.axes
        fig.clear()
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert "pre_sd" in pd.read_csv(folder / "units.csv")
    assert pd.read_csv(folder / "ramps.csv").iloc[0]["post_mean_pA"] == 120


def test_gui_editable_parameters_ramp_counts_and_background_trace(app, saved_dataset, monkeypatch):
    _, path = saved_dataset
    window = InfusionGroupWindow()
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        window.catalog_ready(read_catalog([path]))
        assert "75% overlap" in window.method_label.text()
        window.spins["spectral_step_s"].setValue(1.5)
        assert "25% overlap" in window.method_label.text()
        window.spins["spectral_step_s"].setValue(.5)
        window.spins["pre_start_s"].setValue(-10)
        window.spins["post_end_s"].setValue(12)
        window.analyze(category="intrinsic")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.ramp_table.rowCount() == 1
        assert "/3" in window.ramp_table.item(0, 3).text()
        window.trace_all.setChecked(False)
        window.trace_start.setValue(-1)
        window.trace_end.setValue(1)
        window.load_trace()
        wait_until(app, lambda: window.worker is None)
        assert not errors and len(window.figures["traces"].axes) == 2
        window.ramp_minimum.setValue(4)
        assert window.result is None and window.ramp_table.rowCount() == 0
        # Independent ramp-only selection does not require any continuous signal.
        window.table.item(0, 0).setCheckState(Qt.Unchecked)
        window.table.item(0, 1).setCheckState(Qt.Unchecked)
        window.analyze(category="intrinsic")
        wait_until(app, lambda: window.worker is None)
        assert not errors and window.selectors["ramp"].count() == 2  # DLS and DS.
        assert window.ramp_mouse.count() == 1 and window.ramp_neuron.count() == 1
        assert window.selectors["power"].count() == 0
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

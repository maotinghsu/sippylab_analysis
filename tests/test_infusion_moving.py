"""Centered moving summaries and cross-level comparison behavior."""
import json
from dataclasses import asdict

import numpy as np
import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QDoubleSpinBox

from sippylab_analysis.infusion_group import GroupParameters, moving_windows, spectral_series
from sippylab_analysis.infusion_group_plots import figure_choices, make_figure
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_settings import GroupSettings
from test_infusion_group import synthetic_result
from test_infusion_batch import app


def test_native_centered_windows_baseline_rate_and_qc_exclusion():
    fs = 100
    values = np.full(3000, -70.)
    values[1000:] = -60.
    p = GroupParameters(pre_start_s=-8, pre_end_s=-2, post_end_s=10,
                        lfp_filter_enabled=False, moving_window_s=4, moving_step_s=1,
                        spectral_window_s=2, spectral_step_s=1)
    spectrum = spectral_series(values, fs, 10, [(10, 11)],
        dict(pre=(2, 8), post=(11, 21)), p, signal="vm")
    moving = moving_windows(values, fs, 10, [(10, 11)], spectrum, p, values,
                            [900, 1000, 1200], [(12, 13)])
    np.testing.assert_equal(moving["time_s"], np.arange(-8, 19))
    np.testing.assert_allclose(moving["start_s"], moving["time_s"]-2)
    np.testing.assert_allclose(moving["end_s"], moving["time_s"]+2)
    index = lambda center: int(np.flatnonzero(moving["time_s"] == center)[0])
    assert moving["baseline_mean"] == -70
    assert moving["mean_delta"][index(-3)] == pytest.approx(0)
    assert moving["mean_delta"][index(0)] == pytest.approx(5)
    assert moving["spike_count"][index(0)] == 2  # [8, 12) includes peaks at 9 and 10.
    assert moving["firing_rate"][index(0)] == pytest.approx(.5)
    assert moving["mean_reason"][index(2)] == "Overlaps QC exclusion"
    assert "power" not in moving
    assert np.isnan(moving["firing_rate"][index(2)])
    assert moving["mean_delta"][index(5)] == pytest.approx(10)


def test_comparison_accepts_group_and_individual_matching_curves():
    result = synthetic_result()
    choices = figure_choices(result)
    group = next(c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["metric"] == "mean")
    individual = next(c for c in choices if c["kind"] == "individual_moving" and c["signal"] == "vm" and c["metric"] == "mean")
    fig = make_figure(result, dict(kind="moving_compare", first=group, second=individual))
    assert sum("(group)" in line.get_label() or "(individual)" in line.get_label()
               for line in fig.axes[0].lines) == 2
    fig.clear()
    wrong = next(c for c in choices if c["kind"] == "individual_moving" and c["signal"] == "lfp" and c["metric"] == "mean")
    with pytest.raises(ValueError, match="same signal and metric"):
        make_figure(result, dict(kind="moving_compare", first=group, second=wrong))
    with pytest.raises(ValueError, match="two different"):
        make_figure(result, dict(kind="moving_compare", first=group, second=group))


def test_gui_comparison_filters_second_curve(app):
    window = InfusionGroupWindow()
    try:
        window.analysis_ready(synthetic_result())
        first = window.moving_compare_first.currentData()
        assert first["kind"] == "moving"
        choices = [window.moving_compare_second.itemData(i)
                   for i in range(window.moving_compare_second.count())]
        assert choices and all((c["signal"], c["metric"]) ==
                               (first["signal"], first["metric"]) and c != first for c in choices)
        assert "vm_compare" in window.figures
        window.spins["moving_step_s"].setValue(.5)
        assert window.result is None and window.moving_compare_first.count() == 0
    finally:
        window.close()
        window.deleteLater()


def test_step_controls_and_shared_periods_are_synchronized(app):
    window = InfusionGroupWindow()
    try:
        pages = {key: layout.parentWidget() for key, layout in window.pages.items()}
        assert not pages["datasets"].findChildren(QDoubleSpinBox)
        for key in ("moving_window_s", "moving_step_s", "min_coverage", "lfp_low_hz", "lfp_high_hz"):
            assert pages["vm"].isAncestorOf(window.spins[key])
        for key in ("spectral_window_s", "spectral_step_s", "bin_power_low_hz", "bin_power_high_hz",
                    "vm_frequency_low_hz", "lfp_frequency_high_hz",
                    "comparison_power_low_hz"):
            assert pages["power"].isAncestorOf(window.spins[key])
        assert pages["vm"].isAncestorOf(window.filter_enabled)
        assert "APs retained" in window.method_label.text()
        assert "unfiltered LFP; no moving average" in window.method_label.text()
        assert pages["ramp"].isAncestorOf(window.ramp_minimum)
        for key in ("pre_start_s", "pre_end_s", "post_start_s", "post_end_s"):
            assert pages["vm"].isAncestorOf(window.period_spins["vm"][key])
            assert pages["power"].isAncestorOf(window.period_spins["power"][key])
            assert window.period_spins["vm"][key] is window.spins[key]
        window.analysis_ready(synthetic_result())
        for tab, key, value in (("power", "pre_start_s", -45),
                                ("vm", "pre_end_s", -5),
                                ("power", "post_start_s", 5),
                                ("vm", "post_end_s", 80)):
            window.period_spins[tab][key].setValue(value)
            assert window.period_spins["vm"][key].value() == value
            assert window.period_spins["power"][key].value() == value
            assert getattr(window.parameters(), key) == value
        assert window.result is None
    finally:
        window.close()
        window.deleteLater()


def test_legacy_short_interval_migrates_to_valid_moving_timing(tmp_path):
    store = QSettings(str(tmp_path / "legacy.ini"), QSettings.IniFormat)
    old = asdict(GroupParameters(interval_s=.5))
    old.pop("moving_window_s")
    old.pop("moving_step_s")
    store.setValue("setup_v3", json.dumps(dict(parameters=old)))
    settings, _ = GroupSettings(store).load()
    assert settings["moving_window_s"] == .5
    assert settings["moving_step_s"] == .5

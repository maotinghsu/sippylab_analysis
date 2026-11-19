"""Saved cell tests remain native, revision-specific and independent of analysis."""
from copy import deepcopy
import hashlib
import threading

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import QSettings, QCoreApplication, QEvent, Qt

from sippylab_analysis.infusion_dataset import _write_node
from sippylab_analysis.infusion_group import read_catalog
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_intrinsic import (
    load_saved_cell_test, saved_test_figure, test_summary as saved_summary)
from sippylab_analysis import infusion_group_intrinsic as preview_module
from sippylab_analysis import infusion_group_intrinsic_gui as preview_gui
from test_infusion_batch import app, wait_until


def source_data():
    fs = 2000.
    time = np.arange(3000) / fs
    current = np.where((time >= .5) & (time < 1.), -100., 0.)
    vm = -70 + current * .1 + .2 * np.sin(2*np.pi*5*time)
    vm[310:314] = np.nan
    sweep = dict(sampling_rate_hz=fs, vm_mV=vm, current_pA=current,
                 injection_window_s=np.array([.5, 1.]))
    optical = dict(sampling_rate_hz=fs, vm_mV=vm.copy(),
                   optical_stimulation=dict(voltage_V=np.where(current != 0, 5., 0.)))
    key = "steps__sweep_0001"
    cell = dict(metadata=dict(raw_cell_id="4", cell_type="D2", initial_cell_type="MSN",
                    brain_regions=dict(whole_cell="DLS", lfp="RSC")),
        characterization=dict(recordings={"steps": dict(sweeps={"sweep_0001": sweep, "sweep_0002": deepcopy(sweep)})}),
        intrinsic_properties=dict(
            characterization=dict(step_rheobase=dict(Rheobase_pA=125., confirmation_current_pA=150.),
                resting_Vm=dict(value_mV=-71.5), sag=dict(value_mV=2.5),
                F_I_curve={key: dict(current_pA=125., spike_count=4, rate_Hz=8.),
                           "steps__sweep_0002": dict(current_pA=150., spike_count=6, rate_Hz=12.)},
                rheobase_AP_properties=dict(amplitude_mV_mean=77., amplitude_mV_valid_count=4,
                    halfwidth_ms_mean=.8, halfwidth_ms_valid_count=3, detected_ap_count=4, sweep_count=1),
                parameters=dict(peak_height_mV=-15.)),
            membrane_resistance=dict(mean_MOhm=123., valid_level_count=7, expected_level_count=8,
                missing_levels_pA=np.array([-25.]), per_sweep_results={key: dict(accepted=False,
                    resistance_MOhm=np.nan, exclusion_reason="Rejected for noise",
                    baseline_samples=np.array([0, 1000]), injection_samples=np.array([1000, 2000]),
                    QC_decision=dict(accepted=False, reason="Rejected for noise"))})),
        optopatch=dict(recordings={"light": dict(sweeps={"sweep_0001": optical})},
            QC_decisions={"light__sweep_0001": dict(accepted=False, reason="Saved optical rejection")},
            classification=dict(on_mean_mV=-62., proposed_type="D2", final_type="D2", human_confirmed=True,
                ttl_threshold_V=1., delta_threshold_mV=5., status="files_agree", override=False,
                per_recording={"light": dict(on_mean_mV=-62., off_mean_mV=-70., delta_mV=8.,
                    on_sample_count=1000, off_sample_count=2000, accepted_sweeps=["sweep_0001"])}), skip_reason=""),
        sessions={})
    for name in ("saline", "cocaine"):
        cell["sessions"][name] = dict(metadata=dict(treatment=name, dose_mg_kg=0 if name == "saline" else 5,
            recording_date="2026-09-28", source_recording_id=name, lfp_region="RSC"))
    second = deepcopy(cell)
    second["metadata"].update(raw_cell_id="9", cell_type="D1")
    second["characterization"] = dict(recordings={})
    second["optopatch"] = dict(recordings={}, skip_reason="Optopatch not recorded")
    lfp = deepcopy(cell["sessions"]["saline"])
    lfp["metadata"]["source_recording_id"] = "lfp_only"
    return dict(metadata=dict(schema_version="infusion_intermediate_v3", mouse_information=dict(mouse_id="M1")),
                cells={"4": cell, "9": second}, lfp_sessions={"lfp_only": lfp})


def write_source(path, data=None):
    data = data if data is not None else source_data()
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_version"] = data["metadata"]["schema_version"]
        for name, value in data.items():
            _write_node(handle, name, value)
    return path


@pytest.fixture
def saved_tests(tmp_path):
    return write_source(tmp_path / "saved.h5")


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_read_only_selected_cell_loading_and_legacy_values(tmp_path, version, monkeypatch):
    data = source_data()
    data["metadata"]["schema_version"] = f"infusion_intermediate_{version}"
    if version != "v3":
        del data["cells"]["4"]["intrinsic_properties"]["characterization"]["rheobase_AP_properties"]
    path = write_source(tmp_path / "saved.h5", data)
    row = read_catalog([path])[0]
    before = hashlib.sha256(path.read_bytes()).digest()
    original = preview_module._read_node

    def checked_read(node):
        assert "/sessions" not in node.name and "/ramps" not in node.name
        assert "/cells/9" not in node.name
        return original(node)

    monkeypatch.setattr(preview_module, "_read_node", checked_read)
    for kind in ("intrinsic", "optopatch"):
        result = load_saved_cell_test(row, kind)
        assert result["metadata"]["cell_type"] == "D2"
        assert "sessions" not in result
    intrinsic = load_saved_cell_test(row, "intrinsic")
    text = saved_summary(intrinsic, "steps", "sweep_0001")
    assert "Membrane resistance (MOhm): 123" in text
    assert "Saved sweep QC accepted: No" in text and "Rejected for noise" in text
    assert "77" in text if version == "v3" else "Mean AP amplitude at step rheobase (mV): Not saved" in text
    assert hashlib.sha256(path.read_bytes()).digest() == before


def test_native_figures_gaps_saved_windows_and_fi_export(saved_tests, tmp_path):
    row = read_catalog([saved_tests])[0]
    for kind, recording in (("intrinsic", "steps"), ("optopatch", "light")):
        data = load_saved_cell_test(row, kind)
        fig = saved_test_figure(data, recording, "sweep_0001")
        assert len(fig.axes) == 2
        trace = data["recordings"][recording]["sweeps"]["sweep_0001"]
        np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(), trace["vm_mV"])
        np.testing.assert_equal(fig.axes[0].lines[0].get_xdata(), np.arange(3000)/2000.)
        assert not fig.axes[0].lines[0].get_path().should_simplify
        assert "sweep start" in fig.axes[1].get_xlabel()
        assert "Saved sweep QC: rejected" in fig.axes[0].get_title()
        if kind == "intrinsic":
            assert len(fig.axes[0].patches) == 2
            assert "Injected current" in fig.axes[1].get_ylabel()
        else:
            np.testing.assert_equal(fig.axes[1].lines[0].get_ydata(), trace["optical_stimulation"]["voltage_V"])
            assert "Saved optical rejection" in saved_summary(data, recording, "sweep_0001")
        fig.savefig(tmp_path/f"{kind}.svg")
        fig.savefig(tmp_path/f"{kind}.png")
        fig.clear()
    data = load_saved_cell_test(row, "intrinsic")
    fig = saved_test_figure(data, view="fi")
    np.testing.assert_equal(fig.axes[0].collections[0].get_offsets(), [[125., 8.], [150., 12.]])
    fig.clear()


def test_absent_tests_skip_reason_lfp_and_cancellation(saved_tests):
    rows = read_catalog([saved_tests])
    second = next(row for row in rows if row["raw_cell_id"] == "9")
    for kind in ("intrinsic", "optopatch"):
        data = load_saved_cell_test(second, kind)
        assert not data["recordings"]
        text = saved_summary(data)
        assert "No saved test recordings" in text
        if kind == "optopatch":
            assert "Optopatch not recorded" in text
        fig = saved_test_figure(data)
        assert "No saved test sweep" in fig.axes[0].texts[0].get_text()
        fig.clear()
    with pytest.raises(ValueError, match="LFP-only"):
        load_saved_cell_test(next(r for r in rows if r["raw_cell_id"] is None), "intrinsic")
    with pytest.raises(InterruptedError, match="Cancelled"):
        load_saved_cell_test(rows[0], "intrinsic", cancel=lambda: True)


def test_source_revision_checked_before_and_after_load(saved_tests, monkeypatch):
    row = read_catalog([saved_tests])[0]
    with pytest.raises(ValueError, match="changed"):
        load_saved_cell_test(dict(row, file_size=0), "intrinsic")
    check = preview_module.check_source
    calls = []

    def second_check(source):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("Dataset changed during loading")
        check(source)

    monkeypatch.setattr(preview_module, "check_source", second_check)
    with pytest.raises(ValueError, match="during loading"):
        load_saved_cell_test(row, "intrinsic")
    assert len(calls) == 2


@pytest.fixture
def preview_window(app, tmp_path, monkeypatch):
    window = InfusionGroupWindow(QSettings(str(tmp_path/"preview.ini"), QSettings.IniFormat))
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    window.test_errors = errors
    yield window
    window.stop()
    wait_until(app, lambda: window.worker is None)
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_gui_before_analysis_selectors_qc_and_invalidation(app, preview_window, saved_tests, tmp_path):
    window = preview_window
    second = write_source(tmp_path/"revision.h5")
    window.catalog_ready(read_catalog([saved_tests, second]))
    assert [k for k, c in window.page_categories.items() if c == "intrinsic"] == ["ramp", "resistance", "intrinsic", "optopatch", "traces"]
    browser = window.saved_test_previews["intrinsic"]
    assert browser.dataset.count() == 2 and browser.cell.count() == 2
    assert window.result is None
    browser.load()
    wait_until(app, lambda: window.worker is None)
    assert not window.test_errors
    assert browser.recording.count() == 1 and browser.sweep.count() == 2
    assert "Saved sweep QC accepted: No" in browser.summary.toPlainText()
    assert browser.summary.isReadOnly() and len(browser.figure.axes) == 2
    browser.view.setCurrentIndex(1)
    assert len(browser.figure.axes[0].collections[0].get_offsets()) == 2
    figure = browser.figure
    window.spins["min_coverage"].setValue(.75)
    assert browser.figure is figure and browser.data is not None
    window.table.item(0, 0).setCheckState(Qt.Checked)
    assert browser.data is not None
    browser.cell.setCurrentIndex(1)
    assert browser.data is None and browser.figure is None and browser.summary.toPlainText() == ""
    browser.load()
    wait_until(app, lambda: window.worker is None)
    assert browser.recording.count() == 0 and "No saved recordings" in browser.status.text()
    browser.dataset.setCurrentIndex(1)
    assert browser.data is None and browser.sweep.count() == 0
    optical = window.saved_test_previews["optopatch"]
    optical.load()
    wait_until(app, lambda: window.worker is None)
    assert "Saved ON minus OFF (mV): 8" in optical.summary.toPlainText()
    assert "TTL" in optical.figure.axes[1].get_ylabel()
    optical.cell.setCurrentIndex(1)
    optical.load()
    wait_until(app, lambda: window.worker is None)
    assert "Optopatch not recorded" in optical.summary.toPlainText()
    window.catalog_ready([r for r in read_catalog([saved_tests]) if r["raw_cell_id"] is None])
    assert browser.cell.count() == 0 and browser.data is None
    assert "LFP-only" in browser.status.text()


def test_gui_ignores_obsolete_load_and_clears_cancelled_load(app, preview_window, saved_tests, monkeypatch):
    window = preview_window
    window.catalog_ready(read_catalog([saved_tests]))
    browser = window.saved_test_previews["intrinsic"]
    gate = threading.Event()
    original = preview_gui.load_saved_cell_test

    def delayed(row, kind, cancel):
        while not gate.wait(.005):
            if cancel():
                raise InterruptedError("Cancelled saved test load")
        return original(row, kind, cancel)

    monkeypatch.setattr(preview_gui, "load_saved_cell_test", delayed)
    browser.load()
    browser.cell.setCurrentIndex(1)
    gate.set()
    wait_until(app, lambda: window.worker is None)
    assert browser.data is None and browser.figure is None
    gate.clear()
    browser.load()
    window.stop()
    wait_until(app, lambda: window.worker is None)
    assert browser.data is None and "Cancelled" in browser.status.text()
    assert window.test_errors and "Cancelled" in window.test_errors[-1]


def test_gui_source_change_clears_cached_preview(app, preview_window, saved_tests):
    window = preview_window
    window.catalog_ready(read_catalog([saved_tests]))
    browser = window.saved_test_previews["intrinsic"]
    browser.load()
    wait_until(app, lambda: window.worker is None)
    browser.data["source"]["file_size"] = 0
    browser.sweep.setCurrentIndex(1)
    assert browser.data is None and browser.figure is None
    assert browser.summary.toPlainText() == "" and "changed" in window.test_errors[-1]


def test_saved_test_figure_overlays_detected_ap_peaks_and_dvdt_summary(saved_tests):
    row = read_catalog([saved_tests])[0]
    data = load_saved_cell_test(row, "intrinsic")
    data["properties"]["characterization"]["parameters"]["dvdt_threshold_mV_ms"] = 22.5
    data["properties"]["characterization"]["rheobase_AP_properties"]["threshold_vm_mV_mean"] = -41.5
    data["properties"]["characterization"]["rheobase_AP_properties"]["threshold_vm_mV_valid_count"] = 2
    data["properties"]["characterization"]["rheobase_AP_properties"]["trough_vm_mV_mean"] = -68.5
    data["properties"]["characterization"]["rheobase_AP_properties"]["trough_vm_mV_valid_count"] = 2
    data["properties"]["characterization"]["sag"].update(
        sweep_key="steps__sweep_0001",
        sag_amplitude_mV=2.5,
        peak_window_s=np.array([0., .1]),
        steady_window_s=np.array([.4, .5]),
        peak_samples=np.array([1000, 1200]),
        steady_samples=np.array([1800, 2000]),
        trough_time_s=.55,
        trough_vm_mV=-82.5,
    )
    data["properties"]["characterization"]["F_I_curve"]["steps__sweep_0001"].update(
        dvdt_threshold_mV_ms=22.5,
        peak_times_s=np.array([.6, .75]),
        peak_vm_mV=np.array([25., 22.]),
        threshold_times_s=np.array([.599, .749]),
        threshold_vm_mV=np.array([-42., -41.]),
        trough_times_s=np.array([.604, .754]),
        trough_vm_mV=np.array([-69., -68.]),
        threshold_vm_mV_mean=-41.5,
        trough_vm_mV_mean=-68.5,
        amplitude_mV_mean=65.0,
        halfwidth_ms_mean=0.85,
    )
    fig_spikes = saved_test_figure(data, "steps", "sweep_0001")
    labels = [line.get_label() for line in fig_spikes.axes[0].lines]
    assert "Saved detected AP peaks (red circle)" in labels
    assert "Saved AP thresholds dV/dt (yellow triangle)" in labels
    assert "Saved AP troughs (green triangle)" in labels
    assert "Saved sag trough (cyan diamond)" in labels
    fig_spikes.clear()
    summary_text = saved_summary(data, "steps", "sweep_0001")
    assert "Saved characterization dV/dt threshold (mV/ms): 22.5" in summary_text
    assert "Sweep dV/dt threshold (mV/ms): 22.5" in summary_text
    assert "Mean AP threshold at step rheobase (mV): -41.5" in summary_text
    assert "Mean AP trough at step rheobase (mV): -68.5" in summary_text
    assert "Sag amplitude |Sag| (mV): 2.5" in summary_text
    assert "Sweep mean AP threshold (mV): -41.5" in summary_text
    assert "Sweep mean AP trough (mV): -68.5" in summary_text

    # Multiple characterization recordings produce separate F-I subplots filtered to [-200, +200] pA
    data["recordings"]["steps_post"] = deepcopy(data["recordings"]["steps"])
    data["properties"]["characterization"]["F_I_curve"]["steps__sweep_0003"] = dict(current_pA=300., rate_Hz=30.)
    data["properties"]["characterization"]["F_I_curve"]["steps_post__sweep_0001"] = dict(current_pA=100., rate_Hz=6.)
    data["properties"]["characterization"]["F_I_curve"]["steps_post__sweep_0002"] = dict(current_pA=250., rate_Hz=20.)
    fig_fi = saved_test_figure(data, view="fi")
    assert len(fig_fi.axes) == 2
    np.testing.assert_equal(fig_fi.axes[0].collections[0].get_offsets(), [[125., 8.], [150., 12.]])
    np.testing.assert_equal(fig_fi.axes[1].collections[0].get_offsets(), [[100., 6.]])
    fig_fi.clear()

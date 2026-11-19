"""Focused tests for the six user-requested workflow and group-analysis updates."""
from copy import deepcopy
from dataclasses import asdict
import hashlib

import pandas as pd
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings, Qt, QTimer
from PyQt5.QtWidgets import QDialog, QWidget

import run_gui
from sippylab_analysis.infusion_dataset import _write_node
from sippylab_analysis.infusion_group import (
    GroupParameters,
    analyze_followup,
    analyze_recording,
    build_groups,
    post_infusion_recording_interval,
    read_catalog,
)
from sippylab_analysis.infusion_group_categories_gui import CATEGORIES
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_membership import (
    FirstCharacterizationCriteria,
    cell_identity,
    evaluate_first_characterization,
    first_characterization_recording_id,
    read_first_characterization_metrics,
)
from sippylab_analysis.infusion_group_plots import (
    export_tables,
    figure_choices,
    make_figure,
    recording_interval_rows,
    save_group_results,
)
from test_infusion_batch import app, wait_until
from test_infusion_workflow import acquisition
from test_infusion_group import metadata, numerical_session, saved_dataset, synthetic_result
from test_infusion_saved_test_previews import source_data, write_source


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


# ---------------------------------------------------------------------------
# 1. Return to "sippylab — analysis type" launcher on window close
# ---------------------------------------------------------------------------

def test_mode_loop_returns_to_launcher_until_dialog_cancelled(app):
    events = []
    dialog_decisions = [("video", QDialog.Accepted), ("group", QDialog.Accepted), (None, QDialog.Rejected)]

    class FakeDialog:
        def __init__(self):
            self.mode, self._rc = dialog_decisions.pop(0)
            events.append(("dialog", self.mode))

        def exec_(self):
            return self._rc

    class DeferredCloseWindow(QWidget):
        """Simulates windows that defer close on first attempt while stopping a worker."""
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            self._deferred_once = False
            events.append(("open", mode))

        def show(self):
            super().show()
            QTimer.singleShot(5, self.close)

        def closeEvent(self, event):
            if self.mode == "video" and not self._deferred_once:
                self._deferred_once = True
                events.append(("defer_close", self.mode))
                event.ignore()
                QTimer.singleShot(5, self.close)
                return
            events.append(("closed", self.mode))
            event.accept()

    rc = run_gui.run_mode_loop(
        app,
        fixed_mode=None,
        dialog_factory=FakeDialog,
        window_factory=DeferredCloseWindow,
    )
    assert rc == 0
    assert events == [
        ("dialog", "video"),
        ("open", "video"),
        ("defer_close", "video"),
        ("closed", "video"),
        ("dialog", "group"),
        ("open", "group"),
        ("closed", "group"),
        ("dialog", None),
    ]


def test_fixed_mode_exits_without_reopening_launcher(app):
    dialog_called = []

    class QuickWindow(QWidget):
        def show(self):
            super().show()
            QTimer.singleShot(5, self.close)

    rc = run_gui.run_mode_loop(
        app,
        fixed_mode="group",
        dialog_factory=lambda: dialog_called.append(True),
        window_factory=lambda mode: QuickWindow(),
    )
    assert rc == 0
    assert not dialog_called


# ---------------------------------------------------------------------------
# 2. Inline LFP band-pass controls on Intrinsic > Vm / LFP preview ("traces")
# ---------------------------------------------------------------------------

def test_traces_tab_inline_lfp_bandpass_controls_and_preview(app, saved_dataset, tmp_path, monkeypatch):
    _, path = saved_dataset
    window = InfusionGroupWindow(QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        pages = {key: layout.parentWidget() for key, layout in window.pages.items()}
        assert pages["traces"].isAncestorOf(window.trace_filter_enabled)
        assert pages["traces"].isAncestorOf(window.trace_lfp_low_spin)
        assert pages["traces"].isAncestorOf(window.trace_lfp_high_spin)

        window.catalog_ready(read_catalog([path]))
        window.trace_lfp_low_spin.setValue(1.5)
        window.trace_lfp_high_spin.setValue(45.0)
        assert window.spins["lfp_low_hz"].value() == pytest.approx(1.5)
        assert window.spins["lfp_high_hz"].value() == pytest.approx(45.0)

        # Toggle LFP filter OFF directly on Vm / LFP preview tab
        window.trace_filter_enabled.setChecked(False)
        assert not window.filter_enabled.isChecked()
        assert not window.parameters().lfp_filter_enabled
        window.load_trace()
        wait_until(app, lambda: window.worker is None)
        assert not errors and "traces" in window.figures
        assert "filter disabled" in window.figures["traces"]._suptitle.get_text()

        # Toggle LFP filter ON directly on Vm / LFP preview tab
        window.trace_filter_enabled.setChecked(True)
        assert window.filter_enabled.isChecked()
        assert "traces" not in window.figures  # Toggling invalidates stale trace preview
        window.load_trace()
        wait_until(app, lambda: window.worker is None)
        assert not errors and "traces" in window.figures
        assert "1.5–45 Hz" in window.figures["traces"]._suptitle.get_text()

        # Invalid cutoff ordering (low >= high) reports clear error when enabled
        window.trace_lfp_low_spin.setValue(60.0)
        window.load_trace()
        assert errors and "0 < low < high" in errors[-1]
    finally:
        dispose(window)


# ---------------------------------------------------------------------------
# 3. Automatic cell exclusion from 1st characterization (AP amp >= 25 mV, etc.)
# ---------------------------------------------------------------------------

def _multi_cell_dataset(tmp_path):
    base = source_data()
    template = deepcopy(base["cells"]["4"])

    def make_cell(raw_id, first_amp, first_thr, first_rtot, *, second_bad=False):
        c = deepcopy(template)
        c["metadata"]["raw_cell_id"] = str(raw_id)
        c["characterization"]["recordings"] = {
            "char_0001": dict(
                clock_at_run_start=np.array([2026, 9, 28, 10, 0, 0.0]),
                sweeps=deepcopy(template["characterization"]["recordings"]["steps"]["sweeps"]),
            )
        }
        per_rec_char = {
            "char_0001": dict(
                rheobase_AP_properties=dict(
                    amplitude_mV_mean=first_amp,
                    threshold_vm_mV_mean=first_thr,
                    reason="" if np.isfinite(first_amp) else "No detected rheobase AP",
                )
            )
        }
        per_rec_res = {"char_0001": dict(total_MOhm=first_rtot)}
        if second_bad:
            c["characterization"]["recordings"]["char_0002"] = dict(
                clock_at_run_start=np.array([2026, 9, 28, 10, 30, 0.0]),
                sweeps=deepcopy(template["characterization"]["recordings"]["steps"]["sweeps"]),
            )
            per_rec_char["char_0002"] = dict(
                rheobase_AP_properties=dict(amplitude_mV_mean=10.0, threshold_vm_mV_mean=-15.0)
            )
            per_rec_res["char_0002"] = dict(total_MOhm=900.0)
        c["intrinsic_properties"]["characterization"]["per_recording"] = per_rec_char
        c["intrinsic_properties"]["characterization"]["rheobase_AP_properties"] = dict(
            per_rec_char["char_0001"]["rheobase_AP_properties"], recording_id="char_0001"
        )
        c["intrinsic_properties"]["resistance_analysis"] = dict(
            per_recording=per_rec_res,
            summary=dict(total_MOhm=first_rtot),
        )
        return c

    base["cells"] = {
        "1": make_cell("1", 62.0, -42.0, 180.0, second_bad=True),  # Passes 1st char despite bad 2nd char
        "2": make_cell("2", 21.0, -42.0, 180.0),                   # Fails AP amplitude < 25 mV
        "3": make_cell("3", 55.0, -28.0, 180.0),                   # Fails AP threshold > -35 mV
        "4": make_cell("4", 55.0, -40.0, 620.0),                   # Fails Rtotal > 500 MOhm
        "5": make_cell("5", np.nan, np.nan, 210.0),                # Fails NaN AP metrics when enabled
        "6": make_cell("6", 48.0, -44.0, 220.0),                   # Passes; used to test manual exclusion preservation
    }
    return write_source(tmp_path / "multi_cells.h5", base)


def test_first_characterization_criteria_defaults_and_gui_auto_exclusion(app, tmp_path, monkeypatch):
    defaults = FirstCharacterizationCriteria()
    assert defaults.min_ap_amplitude_mV == pytest.approx(25.0)
    assert defaults.max_ap_threshold_mV == pytest.approx(-35.0)
    assert defaults.min_total_resistance_MOhm == pytest.approx(50.0)
    assert defaults.max_total_resistance_MOhm == pytest.approx(500.0)

    assert first_characterization_recording_id(
        {
            "rec_0002": dict(clock_at_run_start=[2026, 9, 28, 10, 5, 0]),
            "rec_0001": dict(clock_at_run_start=[2026, 9, 28, 10, 0, 0]),
        }
    ) == "rec_0001"

    path = _multi_cell_dataset(tmp_path)
    before_hash = hashlib.sha256(path.read_bytes()).digest()
    rows = read_catalog([path])
    entries = read_first_characterization_metrics(rows)
    by_cell = {entry["raw_cell_id"]: entry for entry in entries}
    assert by_cell["1"]["recording_id"] == "char_0001"
    assert evaluate_first_characterization(by_cell["1"], defaults)[0] is True
    assert evaluate_first_characterization(by_cell["2"], defaults)[0] is False
    assert evaluate_first_characterization(by_cell["3"], defaults)[0] is False
    assert evaluate_first_characterization(by_cell["4"], defaults)[0] is False
    assert evaluate_first_characterization(by_cell["5"], defaults)[0] is False

    window = InfusionGroupWindow(QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        assert window.exclusions_box.isChecked() is True
        assert window.auto_excl_ap_amp_spin.value() == pytest.approx(25.0)
        window.catalog_ready(rows)
        # Manually exclude passing cell "6" before running auto-exclusion
        for i in range(window.excluded_cells.count()):
            item = window.excluded_cells.item(i)
            if item.data(Qt.UserRole)[2] == "6":
                item.setCheckState(Qt.Checked)
        assert ("M1", "2026-09-28", "6") in window._group_exclusions.excluded_cells

        window.apply_first_characterization_exclusions()
        wait_until(app, lambda: window.worker is None)
        assert not errors
        excluded_ids = {cell[2] for cell in window._group_exclusions.excluded_cells}
        # Cell "1" passes; cells "2", "3", "4", "5" auto-excluded; cell "6" preserved from manual check
        assert excluded_ids == {"2", "3", "4", "5", "6"}
        assert "4/6 cells auto-excluded" in window.auto_exclusion_status.text()

        # Disable AP amplitude & AP threshold checks -> cell "2", "3", "5" now pass; only "4" auto-excluded + "6" manual
        window.auto_excl_ap_amp_check.setChecked(False)
        window.auto_excl_ap_thr_check.setChecked(False)
        window.apply_first_characterization_exclusions()
        wait_until(app, lambda: window.worker is None)
        assert {cell[2] for cell in window._group_exclusions.excluded_cells} == {"4", "6"}
        assert hashlib.sha256(path.read_bytes()).digest() == before_hash
    finally:
        dispose(window)


# ---------------------------------------------------------------------------
# 4. Post-infusion cell recording intervals under Infusion-aligned analysis
# ---------------------------------------------------------------------------

def test_post_infusion_recording_intervals_calculation_gui_and_export(app, tmp_path):
    assert ("recording_intervals", "Post-infusion recording intervals") in CATEGORIES["infusion"][1]

    fs = 100.0
    # 150 s recording starting at -70 s from onset -> [-70, +80] s; infusion [0, 10] s
    vm = np.full(15000, -68.0)
    # 5 s QC gap at [20, 25) s from onset (indices 9000..9500)
    vm[9000:9500] = np.nan
    info = post_infusion_recording_interval(vm, fs, start_from_onset_s=-70.0, infusion_end_from_onset_s=10.0)
    assert info["post_onset_start_s"] == pytest.approx(0.0)
    assert info["post_onset_end_s"] == pytest.approx(80.0)
    assert info["post_onset_span_s"] == pytest.approx(80.0)
    assert info["valid_post_onset_duration_s"] == pytest.approx(75.0)
    assert info["valid_post_end_duration_s"] == pytest.approx(65.0)

    session1 = numerical_session()
    session1["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 28, 10, 0, 0.0]))
    p = GroupParameters(lfp_filter_enabled=False)
    meta1 = metadata(source="R1")
    meta1.update(raw_cell_id="1", session_id="R1_2026-09-28T10-00-00")
    primary1 = analyze_recording(session1, meta1, p)

    # Cell 2 infused 30 minutes (1800 s) after Cell 1
    session2 = numerical_session()
    session2["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 28, 10, 30, 0.0]))
    meta2 = metadata(source="R2")
    meta2.update(raw_cell_id="2", session_id="R2_2026-09-28T10-30-00")
    primary2 = analyze_recording(session2, meta2, p)

    # Cell 3 infused 45 minutes (2700 s) after Cell 2 (must compare ONLY against Cell 2, not Cell 1)
    session3 = numerical_session()
    session3["metadata"] = dict(ws_clock_at_run_start=np.array([2026, 9, 28, 11, 15, 0.0]))
    meta3 = metadata(source="R3")
    meta3.update(raw_cell_id="3", session_id="R3_2026-09-28T11-15-00")
    primary3 = analyze_recording(session3, meta3, p)

    later = deepcopy(session1)
    later["metadata"] = dict(
        baseline_reference=dict(role="followup", session_id=meta1["session_id"], elapsed_from_infusion_s=300.0)
    )
    later["infusions"]["measured_WS"] = dict(onset_s=[], offset_s=[])
    followup = analyze_followup(later, metadata(source="later"), p, primary1, session1)

    result = dict(
        analysis_category="infusion",
        parameters=asdict(p),
        selection=[primary1["metadata"], primary2["metadata"], primary3["metadata"], followup["metadata"]],
        records=[primary1, primary2, primary3, followup],
        skipped=[],
        groups=build_groups([primary1, primary2, primary3, followup]),
    )
    rows = recording_interval_rows(result)
    primary_rows = [r for r in rows if r["role"] == "infusion"]
    assert len(primary_rows) == 3
    # Cell 1 is first cell on date -> no previous cell
    assert primary_rows[0]["raw_cell_id"] == "1"
    assert primary_rows[0]["previous_cell_id"] == ""
    assert np.isnan(primary_rows[0]["interval_onset_to_onset_s"])
    # Cell 2 compares against Cell 1: 1800 s (30 min) onset-to-onset; 1790 s (29.833 min) after Cell 1 10-s infusion end
    assert primary_rows[1]["raw_cell_id"] == "2"
    assert primary_rows[1]["previous_cell_id"] == "1"
    assert primary_rows[1]["interval_onset_to_onset_s"] == pytest.approx(1800.0)
    assert primary_rows[1]["interval_onset_to_onset_min"] == pytest.approx(30.0)
    assert primary_rows[1]["interval_prev_offset_to_onset_s"] == pytest.approx(1790.0)
    # Cell 3 compares ONLY against Cell 2 (not Cell 1): 2700 s (45 min) onset-to-onset; 2690 s after Cell 2 infusion end
    assert primary_rows[2]["raw_cell_id"] == "3"
    assert primary_rows[2]["previous_cell_id"] == "2"
    assert primary_rows[2]["interval_onset_to_onset_s"] == pytest.approx(2700.0)
    assert primary_rows[2]["interval_onset_to_onset_min"] == pytest.approx(45.0)
    assert primary_rows[2]["interval_prev_offset_to_onset_s"] == pytest.approx(2690.0)

    followup_row = next(r for r in rows if r["role"] == "followup")
    assert followup_row["valid_post_onset_start_s"] == pytest.approx(300.0)
    assert followup_row["valid_post_onset_end_s"] == pytest.approx(450.0)
    assert followup_row["valid_post_onset_duration_s"] == pytest.approx(150.0)

    window = InfusionGroupWindow(QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
    try:
        window.analysis_ready(result)
        assert "recording_intervals" in window.figures
        assert window.recording_interval_table.rowCount() == 4
        assert window.recording_interval_table.item(2, 4).text() == "cell 1"
        assert window.recording_interval_table.item(2, 8).text() == "30.00"
        assert window.recording_interval_table.item(3, 4).text() == "cell 2"
        assert window.recording_interval_table.item(3, 8).text() == "45.00"
        folder = save_group_results(result, tmp_path, save_figures=False)
        exported = pd.read_csv(folder / "post_infusion_intervals.csv")
        assert len(exported) == 4
        assert "interval_onset_to_onset_min" in exported.columns
        assert "previous_cell_id" in exported.columns
    finally:
        dispose(window)


# ---------------------------------------------------------------------------
# 5. Moving summaries omit 10-s moving delta firing rate
# ---------------------------------------------------------------------------

def test_moving_summaries_omit_delta_firing_rate():
    result = synthetic_result()
    vm_moving = result["records"][0]["signals"]["vm"]["moving"]
    assert "mean" in vm_moving and "mean_delta" in vm_moving
    assert "firing_rate" not in vm_moving
    assert "firing_rate_delta" not in vm_moving
    assert "spike_count" not in vm_moving
    # Fixed-interval firing rate remains available in bins
    assert "firing_rate" in result["records"][0]["signals"]["vm"]["bins"]
    choices = figure_choices(result)
    assert not any(c["tab"] == "vm" and c.get("metric") == "firing_rate" for c in choices)
    tables = export_tables(result)
    assert all(r["metric"] == "mean" for r in tables["moving_recordings"])
    assert all(r["metric"] in {"mean", "mean_delta"} for r in tables["moving_groups"])


# ---------------------------------------------------------------------------
# 6. Comparison function in Vm / firing-rate intervals ("intervals")
# ---------------------------------------------------------------------------

def test_interval_comparison_across_groups_individuals_and_display_modes(app, tmp_path):
    first_rec = analyze_recording(numerical_session(), metadata(), GroupParameters(lfp_filter_enabled=False))
    second_meta = metadata(source="rec2")
    second_meta.update(mouse_id="M2", treatment="Saline", dose_mg_kg=0.0)
    second_session = numerical_session()
    second_session["wavesurfer"]["vm_mV"] += 5.0
    second_rec = analyze_recording(second_session, second_meta, GroupParameters(lfp_filter_enabled=False))
    result = dict(
        analysis_category="infusion",
        parameters=asdict(GroupParameters(lfp_filter_enabled=False)),
        selection=[first_rec["metadata"], second_rec["metadata"]],
        records=[first_rec, second_rec],
        skipped=[],
        groups=build_groups([first_rec, second_rec]),
    )

    choices = figure_choices(result)
    g1 = next(c for c in choices if c["kind"] == "bins" and c["metric"] == "firing_rate")
    ind = next(c for c in choices if c["kind"] == "individual_bins" and c["metric"] == "firing_rate")
    wrong_metric = next(c for c in choices if c["kind"] == "bins" and c["metric"] == "mean")
    with pytest.raises(ValueError, match="same signal and metric"):
        make_figure(result, dict(kind="bins_compare", first=g1, second=wrong_metric))

    window = InfusionGroupWindow(QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
    try:
        window.analysis_ready(result)
        assert window.interval_compare_first.count() > 0
        assert window.interval_compare_second.count() > 0
        assert "intervals_compare" in window.figures
        abs_ylabel = window.figures["intervals_compare"].axes[0].get_ylabel()
        assert not abs_ylabel.startswith("Δ ")

        # Switch to Subtract recording PRE baseline -> comparison figure updates automatically
        window.interval_mode.setCurrentIndex(window.interval_mode.findData("delta"))
        delta_ylabel = window.figures["intervals_compare"].axes[0].get_ylabel()
        assert delta_ylabel.startswith("Δ ")
    finally:
        dispose(window)

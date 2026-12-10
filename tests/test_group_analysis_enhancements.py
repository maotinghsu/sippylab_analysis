"""Comprehensive tests for the 5 Infusion Group Analysis enhancements."""
from copy import deepcopy
from dataclasses import asdict
import math

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings, Qt
from scipy.stats import mannwhitneyu

from sippylab_analysis.infusion_dataset import add_session, missing_ramp, save_dataset
from sippylab_analysis.infusion_figure_gui import FigurePopup
from sippylab_analysis.infusion_figure_layout import capture_scales, save_exact_figure
from sippylab_analysis.infusion_group import (
    GroupParameters,
    analyze_datasets,
    analyze_recording,
    build_groups,
    read_catalog,
    validate_selection,
)
from sippylab_analysis.infusion_group_ap import APRemovalParameters
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_identity import resolve_lfp_regions, select_lfp_trials
from sippylab_analysis.infusion_group_membership import (
    FirstCharacterizationCriteria,
    GroupExclusions,
    has_valid_group_metadata,
    is_none_group_value,
)
from sippylab_analysis.infusion_group_movement import (
    MOVEMENT_TYPES,
    MovementGroupParameters,
    MovementParameters,
    build_movement_bin_groups,
    build_movement_groups,
    review_signature,
)
from sippylab_analysis.infusion_group_plots import (
    build_recording_interval_groups,
    export_tables,
    figure_choices,
    make_figure,
    nonparametric_two_group_stats,
    recording_interval_rows,
)
from sippylab_analysis.infusion_group_ramps import build_ramp_groups
from sippylab_analysis.infusion_group_resistance import (
    analyze_resistance_rows,
    build_resistance_groups,
    discover_resistance_rows,
)
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_membrane import MembraneParameters, analyze_membrane
from sippylab_analysis.infusion_pupil_comparison import PupilComparisonParameters
from sippylab_analysis.infusion_resistance import ResistanceParameters, analyze_resistance
from test_infusion_batch import app, wait_until
from test_infusion_group import metadata, numerical_session
from test_infusion_membrane import rc_waveform, recording
from test_infusion_saved_test_previews import source_data, write_source
from test_infusion_workflow import acquisition, aligned_session, dataset_for, ramp


def _meta(mouse="M1", cell="1", source="recording", **updates):
    return {**metadata(mouse=mouse, cell=cell, source=source), **updates}


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _select_choice(combo, target):
    for i in range(combo.count()):
        if combo.itemData(i) == target:
            combo.setCurrentIndex(i)
            return
    raise AssertionError(f"Target choice not found in combo: {target}")


def _timed_vm_lfp_session(
    fs=1000.0,
    vm_shift=0.0,
    lfp_amp=3.0,
    sweep_start_iso="2026-09-14T10:00:00",
    onset_s=70.0,
    offset_s=80.0,
    duration_s=150.0,
):
    n = round(duration_s * fs)
    time = np.arange(n) / fs
    vm = -68.0 + 0.3 * np.sin(2 * np.pi * 2.0 * time) + vm_shift * (time >= offset_s)
    lfp = lfp_amp * np.sin(2 * np.pi * 4.0 * time) + 0.5 * np.sin(2 * np.pi * 10.0 * time)
    ws = dict(vm_mV=vm, lfp_uV=lfp, sampling_rate_hz=fs)
    return dict(
        wavesurfer=ws,
        analysis_data=dict(wavesurfer=ws),
        qc_exclusions=dict(intervals=[]),
        infusions=dict(measured_WS=dict(onset_s=np.array([onset_s]), offset_s=np.array([offset_s]))),
        acquisition_start=sweep_start_iso,
        sweep_start_iso=sweep_start_iso,
    )


def _attach_movement(record, *, base_rate=0.2, post_rate=0.6, vm_delta=2.0, lfp_delta=1.5):
    t_trace = np.linspace(-0.5, 0.5, 21)
    early_vm = vm_delta * np.exp(-((t_trace - 0.1) ** 2) / 0.02)
    late_vm = 0.7 * vm_delta * np.exp(-((t_trace - 0.1) ** 2) / 0.02)
    early_lfp = lfp_delta * np.exp(-((t_trace - 0.1) ** 2) / 0.02)
    late_lfp = 0.7 * lfp_delta * np.exp(-((t_trace - 0.1) ** 2) / 0.02)
    t_bins = np.array([-15.0, -5.0, 5.0, 15.0, 25.0])
    rates = np.array([base_rate, base_rate, post_rate, post_rate, post_rate])
    record["metadata"]["include_movement"] = True
    record["movement"] = dict(
        events=[],
        trace_time_s=t_trace,
        baseline_window_s=(-0.5, -0.2),
        approvals={"whisker": {"signature": "sig"}},
        types={
            "whisker": dict(
                review="approved",
                candidate_count=14,
                periods=dict(
                    pre=dict(
                        count=4,
                        valid_duration_s=20.0,
                        coverage=1.0,
                        rate_hz=base_rate,
                        reason="",
                        traces=dict(
                            vm=dict(count=4, mean=0.2 * early_vm, events=np.tile(0.2 * early_vm, (4, 1)), n_samples=len(t_trace)),
                            lfp=dict(count=4, mean=0.2 * early_lfp, events=np.tile(0.2 * early_lfp, (4, 1)), n_samples=len(t_trace)),
                        ),
                    ),
                    early=dict(
                        count=6,
                        valid_duration_s=20.0,
                        coverage=1.0,
                        rate_hz=base_rate,
                        reason="",
                        traces=dict(
                            vm=dict(count=6, mean=early_vm, events=np.tile(early_vm, (6, 1)), n_samples=len(t_trace)),
                            lfp=dict(count=6, mean=early_lfp, events=np.tile(early_lfp, (6, 1)), n_samples=len(t_trace)),
                        ),
                    ),
                    late=dict(
                        count=8,
                        valid_duration_s=20.0,
                        coverage=1.0,
                        rate_hz=post_rate,
                        reason="",
                        traces=dict(
                            vm=dict(count=8, mean=late_vm, events=np.tile(late_vm, (8, 1)), n_samples=len(t_trace)),
                            lfp=dict(count=8, mean=late_lfp, events=np.tile(late_lfp, (8, 1)), n_samples=len(t_trace)),
                        ),
                    ),
                ),
                bins=dict(
                    start_s=t_bins - 5.0,
                    end_s=t_bins + 5.0,
                    time_s=t_bins,
                    interval_s=10.0,
                    count=np.round(rates * 10.0).astype(int),
                    valid_duration_s=np.full_like(t_bins, 10.0),
                    coverage=np.ones_like(t_bins),
                    rate_hz=rates,
                    reason=[""] * len(t_bins),
                ),
            )
        },
    )


def _rich_multi_condition_result():
    params = GroupParameters(
        interval_s=10.0,
        moving_window_s=6.0,
        moving_step_s=3.0,
        spectral_window_s=4.0,
        spectral_step_s=2.0,
        pre_start_s=-20.0,
        pre_end_s=0.0,
        post_start_s=0.0,
        post_end_s=30.0,
        sd_pre_start_s=-20.0,
        sd_pre_end_s=0.0,
        sd_post_start_s=0.0,
        sd_post_end_s=20.0,
    )
    configs = [
        # Cocaine DLS D1 (Mouse M1 has two consecutive cells on same day; M2 has one cell)
        ("M1", "1", "S1", "2026-09-14", "Cocaine", "10", "D1", "DLS", "DLS", 4.0, 2.5, "2026-09-14T10:00:00", 0.3, 0.9),
        ("M1", "2", "S2", "2026-09-14", "Cocaine", "10", "D1", "DLS", "DLS", 5.0, 3.0, "2026-09-14T10:20:00", 0.35, 0.95),
        ("M2", "3", "S3", "2026-09-15", "Cocaine", "10", "D1", "DLS", "DLS", 4.5, 2.8, "2026-09-15T11:00:00", 0.25, 0.85),
        # Saline DMS D2 (M3 has two consecutive cells; M4 has two consecutive cells)
        ("M3", "4", "S4", "2026-09-16", "Saline", "0", "D2", "DMS", "DMS", -0.5, 1.5, "2026-09-16T09:00:00", 0.2, 0.25),
        ("M3", "5", "S5", "2026-09-16", "Saline", "0", "D2", "DMS", "DMS", -0.3, 1.4, "2026-09-16T09:40:00", 0.2, 0.25),
        ("M4", "6", "S6", "2026-09-17", "Saline", "0", "D2", "DMS", "DMS", -0.4, 1.6, "2026-09-17T10:00:00", 0.15, 0.20),
        ("M4", "7", "S7", "2026-09-17", "Saline", "0", "D2", "DMS", "DMS", -0.2, 1.5, "2026-09-17T10:50:00", 0.15, 0.20),
    ]
    records = []
    selection = []
    for idx, (mouse, cell, sid, date, trt, dose, ctype, vreg, lreg, vm_s, lfp_a, iso, r0, r1) in enumerate(configs):
        meta = _meta(
            mouse=mouse,
            cell=cell,
            source=f"{sid}.h5",
            path=f"{sid}.h5",
            recording_date=date,
            acquisition_start=iso,
            treatment=trt,
            dose_mg_kg=dose,
            cell_type=ctype,
            vm_region=vreg,
            lfp_region=lreg,
            include_movement=False,
        )
        sess = _timed_vm_lfp_session(vm_shift=vm_s, lfp_amp=lfp_a, sweep_start_iso=iso)
        rec = analyze_recording(sess, meta, params)
        rec["metadata"]["trial_id"] = f"T{idx + 1}"
        rec["metadata"]["trial_label"] = f"{mouse} / {sid} [T{idx + 1}]"
        _attach_movement(rec, base_rate=r0, post_rate=r1, vm_delta=vm_s, lfp_delta=lfp_a)
        records.append(rec)
        selection.append(dict(rec["metadata"]))
    groups = build_groups(records)
    mv_params = MovementGroupParameters(min_events_per_unit_period=2)
    mv_groups = build_movement_groups(records, mv_params)
    mv_bins = build_movement_bin_groups(records)
    return dict(
        parameters=asdict(params),
        selection=selection,
        records=records,
        groups=groups,
        movement_groups=mv_groups,
        movement_bin_groups=mv_bins,
        movement_group_parameters=asdict(mv_params),
        skipped=[],
    )


# ---------------------------------------------------------------------------
# 1. Skip the None group across catalog, LFP resolution, and group builders
# ---------------------------------------------------------------------------

def test_none_groups_are_skipped_everywhere(acquisition, tmp_path):
    assert is_none_group_value("None")
    assert is_none_group_value(" none ")
    assert is_none_group_value("")
    assert not is_none_group_value("Cocaine")

    assert not has_valid_group_metadata(_meta(treatment="None"), "vm")
    assert not has_valid_group_metadata(_meta(vm_region="None"), "vm")
    assert not has_valid_group_metadata(_meta(cell_type="None"), "vm")
    assert not has_valid_group_metadata(_meta(lfp_region="None"), "lfp")
    assert has_valid_group_metadata(_meta(vm_region="None", lfp_region="RSC"), "lfp")

    # Saved dataset with explicit "None" treatment/region initializes unchecked in catalog
    ds_none = dataset_for(aligned_session(acquisition))
    cell = ds_none["cells"]["4"]
    sess = next(iter(cell["sessions"].values()))
    sess["metadata"]["treatment"] = "None"
    sess["metadata"]["vm_region"] = "None"
    sess["metadata"]["lfp_region"] = "None"
    none_path = save_dataset(ds_none, tmp_path / "none_ds")
    with h5py.File(none_path, "r+") as handle:
        handle.require_group("cells/4/characterization/recordings/char_001")

    rows = read_catalog([none_path])
    assert len(rows) == 1
    assert rows[0]["include_vm"] is False
    assert rows[0]["include_lfp"] is False
    assert rows[0]["include_ramp"] is False
    assert rows[0]["include_movement"] is False

    # Multi-session LFP region conflict ignores explicit "None" LFP without failing or backfilling
    resolved = resolve_lfp_regions([
        _meta(mouse="M1", cell="1", source="S1", treatment="Cocaine", lfp_region="RSC"),
        _meta(mouse="M1", cell="2", source="S2", treatment="Cocaine", lfp_region="None"),
    ])
    assert [r["lfp_region"] for r in resolved] == ["RSC", ""]
    selected = select_lfp_trials(resolved)
    assert len(selected) == 1 and selected[0]["source_recording_id"] == "S1"

    # build_groups / movement / ramp / resistance all exclude None metadata rows
    params = GroupParameters(interval_s=10.0, moving_window_s=6.0, moving_step_s=3.0)
    rec_valid = analyze_recording(numerical_session(), _meta(mouse="M1", cell="1", source="S1", vm_region="DLS", lfp_region="RSC"), params)
    rec_none_trt = analyze_recording(numerical_session(), _meta(mouse="M2", cell="2", source="S2", treatment="None", vm_region="DLS", lfp_region="RSC"), params)
    rec_none_reg = analyze_recording(numerical_session(), _meta(mouse="M3", cell="3", source="S3", treatment="Saline", vm_region="None", lfp_region="None"), params)
    for r in (rec_valid, rec_none_trt, rec_none_reg):
        _attach_movement(r)
        r["ramp"] = dict(
            reason="",
            pair=np.array([100.0, 140.0]),
            minimum_sweeps=1,
            periods=dict(
                pre=dict(status="recorded", eligible=True, reason="", mean_pA=100.0, valid_count=3, expected_count=3, required_count=1, sweep_values={}),
                post=dict(status="recorded", eligible=True, reason="", mean_pA=140.0, valid_count=3, expected_count=3, required_count=1, sweep_values={}),
            ),
        )

    groups = build_groups([rec_valid, rec_none_trt, rec_none_reg])
    assert all(g["treatment"] == "Cocaine" and g["region"] in {"DLS", "DS", "RSC"} for g in groups)

    ramp_groups = build_ramp_groups([rec_valid, rec_none_trt, rec_none_reg])
    assert all(g["treatment"] == "Cocaine" for g in ramp_groups)

    mv_groups = build_movement_groups([rec_valid, rec_none_trt, rec_none_reg], MovementGroupParameters(min_events_per_unit_period=2))
    assert mv_groups and all(g["treatment"] != "None" for g in mv_groups)
    assert all(g["treatment"] == "Cocaine" for g in mv_groups if g["signal"] in {"vm", "lfp"})

    mv_bins = build_movement_bin_groups([rec_valid, rec_none_trt, rec_none_reg])
    assert mv_bins and all(g["treatment"] != "None" for g in mv_bins)

    res_rows = discover_resistance_rows(rows)
    assert res_rows and res_rows[0]["included"] is False
    assert build_resistance_groups([]) == []
    assert build_resistance_groups([dict(metadata=res_rows[0], group_exclusion_reason="", summary={})]) == []


# ---------------------------------------------------------------------------
# 2. 6-level cascading dropdown lists in Group and Compare tabs
# ---------------------------------------------------------------------------

def test_cascading_six_dropdowns_in_group_and_compare_tabs(app):
    result = _rich_multi_condition_result()
    win = InfusionGroupWindow()
    try:
        win.analysis_ready(dict(deepcopy(result), analysis_category="infusion"))
        win.analysis_ready(dict(deepcopy(result), analysis_category="movement"))

        # Check all expected cascade widgets exist with exact 6 dropdowns in order
        for tab_key in ("vm", "power", "variability", "intervals", "recording_intervals", "movement_rates", "movement_results"):
            cascade = win.group_cascades[tab_key]
            assert len(cascade.ordered_combos) == 6
            compare_pair = win.compare_pairs[tab_key + "_compare"]
            assert len(compare_pair.first_cascade.ordered_combos) == 6
            assert len(compare_pair.second_cascade.ordered_combos) == 6

        # Power Group cascade: Vm enables cell_type; LFP disables cell_type
        pwr = win.group_cascades["power"]
        rec_types = [pwr.recording_type_combo.itemText(i) for i in range(pwr.recording_type_combo.count())]
        assert "Vm" in rec_types and "LFP" in rec_types

        pwr.recording_type_combo.setCurrentIndex(rec_types.index("LFP"))
        assert not pwr.cell_type_combo.isEnabled()
        assert win.selectors["power"].currentData()["recording_type"] == "LFP"

        pwr.recording_type_combo.setCurrentIndex(rec_types.index("Vm"))
        assert pwr.cell_type_combo.isEnabled()
        regions = [pwr.region_combo.itemText(i) for i in range(pwr.region_combo.count())]
        assert "DLS" in regions and "DMS" in regions
        pwr.region_combo.setCurrentIndex(regions.index("DMS"))
        cell_types = [pwr.cell_type_combo.itemText(i) for i in range(pwr.cell_type_combo.count())]
        assert cell_types == ["D2"]
        assert win.selectors["power"].currentData()["treatment"] == "Saline"

        # Drill down to specific analysis in Type of analysis
        analyses = [pwr.analysis_combo.itemText(i) for i in range(pwr.analysis_combo.count())]
        assert "Pre/post PSD" in analyses
        pwr.analysis_combo.setCurrentIndex(analyses.index("Pre/post PSD"))
        assert win.selectors["power"].currentData()["kind"] == "psd"
        assert "power" in win.figures

        # Compare cascade in power_compare mirrors selection and updates power_compare figure
        pc = win.compare_pairs["power_compare"]
        fc_types = [pc.first_cascade.recording_type_combo.itemText(i) for i in range(pc.first_cascade.recording_type_combo.count())]
        assert "Vm" in fc_types and "LFP" in fc_types
        pc.first_cascade.recording_type_combo.setCurrentIndex(fc_types.index("Vm"))
        fa = [pc.first_cascade.analysis_combo.itemText(i) for i in range(pc.first_cascade.analysis_combo.count())]
        pc.first_cascade.analysis_combo.setCurrentIndex(fa.index("Pre/post PSD"))
        assert win.power_compare_first.currentData()["kind"] == "psd"
        assert win.power_compare_second.count() >= 1
        assert win.power_compare_second.currentData()["kind"] == "psd"
        assert "power_compare" in win.figures
    finally:
        dispose(win)


# ---------------------------------------------------------------------------
# 3. Grouped post-infusion recording intervals (Mean ± SEM + points)
# ---------------------------------------------------------------------------

def test_grouped_post_infusion_recording_intervals_plot_and_export():
    result = _rich_multi_condition_result()
    grouped = build_recording_interval_groups(result)
    by_key = {(g["region"], g["cell_type"], g["treatment"], str(g["dose_mg_kg"]), g["infusion_subgroup"]): g for g in grouped}
    assert ("DLS", "D1", "Cocaine", "10", "first_drug") in by_key
    assert ("DLS", "D1", "Cocaine", "10", "subsequent_drug") in by_key
    assert ("DMS", "D2", "Saline", "0", "saline") in by_key

    # DLS Cocaine: M1 Cell1 and M2 Cell3 are First drug infusion (~0.833 min valid post-onset Vm each, no prior interval)
    dls_first = by_key[("DLS", "D1", "Cocaine", "10", "first_drug")]
    assert dls_first["metrics"]["interval_onset_to_onset_min"]["n"] == 0
    assert dls_first["metrics"]["valid_post_onset_duration_min"]["n"] == 2
    assert np.isfinite(dls_first["metrics"]["valid_post_onset_duration_min"]["sem"])

    # DLS Cocaine: M1 Cell2 is Subsequent drug infusion (20 min onset-to-onset)
    dls_sub = by_key[("DLS", "D1", "Cocaine", "10", "subsequent_drug")]
    assert dls_sub["metrics"]["interval_onset_to_onset_min"]["n"] == 1
    assert np.isclose(dls_sub["metrics"]["interval_onset_to_onset_min"]["mean"], 20.0, atol=0.1)
    assert dls_sub["metrics"]["valid_post_onset_duration_min"]["n"] == 1

    # DMS Saline remains unsplit and has 2 consecutive pairs: M3 (40 min) and M4 (50 min) -> mean 45.0, SEM 5.0
    dms = by_key[("DMS", "D2", "Saline", "0", "saline")]
    assert dms["metrics"]["interval_onset_to_onset_min"]["n"] == 2
    assert np.isclose(dms["metrics"]["interval_onset_to_onset_min"]["mean"], 45.0, atol=0.1)
    assert np.isclose(dms["metrics"]["interval_onset_to_onset_min"]["sem"], 5.0, atol=0.1)

    choice = next(c for c in figure_choices(result) if c["kind"] == "recording_intervals" and c["index"] is None)
    fig = make_figure(result, choice)
    try:
        assert len(fig.axes) == 3
        for ax in fig.axes:
            assert ax.patches, "Expected Mean bars on interval plot"
            assert any(getattr(col, "_hover_labels", None) for col in ax.collections), "Expected individual scatter points"
            legend_text = " | ".join(t.get_text() for t in ax.get_legend().get_texts())
            assert "n = " in legend_text
    finally:
        fig.clear()

    tables = export_tables(result)
    assert "post_infusion_interval_groups" in tables
    assert any(
        r["region"] == "DMS" and r["infusion_subgroup"] == "saline"
        and r["metric"] == "interval_onset_to_onset_min" and np.isclose(r["mean"], 45.0, atol=0.1)
        for r in tables["post_infusion_interval_groups"]
    )
    assert any(
        r["region"] == "DLS" and r["infusion_subgroup"] == "subsequent_drug"
        and r["infusion_subgroup_label"] == "Subsequent drug infusion"
        and r["metric"] == "interval_onset_to_onset_min" and np.isclose(r["mean"], 20.0, atol=0.1)
        for r in tables["post_infusion_interval_groups"]
    )


# ---------------------------------------------------------------------------
# 4. 2x2 non-parametric comparison figures & stats across all group analyses
# ---------------------------------------------------------------------------

def test_nonparametric_two_group_stats_and_all_compare_figures(app):
    # Direct unit test of independent vs paired selection
    ind = nonparametric_two_group_stats([1.0, 2.0, 3.0], [("M1",), ("M2",), ("M3",)],
                                        [4.0, 5.0, 6.0], [("M4",), ("M5",), ("M6",)], unit_type="cell")
    assert ind["test"] == "Two-sided Mann–Whitney U"
    assert np.isclose(ind["p_value"], 0.1)

    paired = nonparametric_two_group_stats([1.0, 2.0, 3.0, 4.0], [("M1",), ("M2",), ("M3",), ("M4",)],
                                           [2.0, 4.0, 6.0, 8.0], [("M1",), ("M2",), ("M3",), ("M4",)],
                                           unit_type="mouse", allow_paired=True)
    assert "Wilcoxon" in paired["test"]
    assert np.isfinite(paired["p_value"])

    result = _rich_multi_condition_result()
    win = InfusionGroupWindow()
    try:
        win.analysis_ready(dict(deepcopy(result), analysis_category="infusion"))
        win.analysis_ready(dict(deepcopy(result), analysis_category="movement"))

        # Every newly wired Compare tab populates a valid figure with non-parametric stats
        for ck in ("vm_compare", "intervals_compare", "power_compare", "variability_compare",
                   "recording_intervals_compare", "movement_rates_compare", "movement_results_compare"):
            assert ck in win.figures, f"Missing initial compare figure for {ck}"
            fig = win.figures[ck]
            title_and_suptitle = " ".join(
                [fig._suptitle.get_text() if fig._suptitle else ""] + [ax.get_title() for ax in fig.axes]
            )
            assert ("Mann–Whitney" in title_and_suptitle or "Wilcoxon" in title_and_suptitle or "stat" in title_and_suptitle.lower() or "heatmap" in title_and_suptitle.lower())

        # Also explicitly check every power sub-analysis compare kind and movement sub-analysis compare kind
        all_inf = figure_choices(result)
        for kind in ("power", "psd", "power_series", "heatmap"):
            c1 = next(c for c in all_inf if c["kind"] == kind and c.get("treatment") == "Cocaine" and c.get("signal") == "vm")
            c2 = next(c for c in all_inf if c["kind"] == kind and c.get("treatment") == "Saline" and c.get("signal") == "vm")
            _select_choice(win.power_compare_first, c1)
            _select_choice(win.power_compare_second, c2)
            assert "power_compare" in win.figures

        # Check Pre/post Vm (kind == "mean") in vm_compare
        vm1 = next(c for c in all_inf if c["kind"] == "mean" and c.get("treatment") == "Cocaine")
        vm2 = next(c for c in all_inf if c["kind"] == "mean" and c.get("treatment") == "Saline")
        _select_choice(win.moving_compare_first, vm1)
        _select_choice(win.moving_compare_second, vm2)
        assert "vm_compare" in win.figures

        # Check movement_rate, movement_trace, movement_heatmap in movement_results_compare
        all_mv = [c for c in all_inf if c["tab"] == "movement_results" and c["index"] is not None]
        for mv_kind in ("movement_rate", "movement_trace", "movement_heatmap"):
            m_list = [c for c in all_mv if c["kind"] == mv_kind and c.get("signal") in {"rate", "vm"}]
            assert len(m_list) >= 2
            m1 = next(c for c in m_list if c["treatment"] == "Cocaine")
            m2 = next(c for c in m_list if c["treatment"] == "Saline")
            _select_choice(win.movement_results_compare_first, m1)
            _select_choice(win.movement_results_compare_second, m2)
            assert "movement_results_compare" in win.figures
    finally:
        dispose(win)


# ---------------------------------------------------------------------------
# 5. User-adjustable graph scales (X, Y, Colorbar) in FigurePopup
# ---------------------------------------------------------------------------

def test_figure_popup_scale_controls_adjust_reset_and_persist(app, tmp_path):
    result = _rich_multi_condition_result()
    settings = GroupSettings(QSettings(str(tmp_path / "scales.ini"), QSettings.IniFormat))
    layout_updates = []
    popup = FigurePopup(settings, lambda: layout_updates.append(True))
    try:
        # 1) Line / errorbar figure: X & Y scale adjustment, Auto reset, Reset figure layout
        vm_choice = next(c for c in figure_choices(result) if c["kind"] == "moving" and c["signal"] == "vm")
        fig = make_figure(result, vm_choice)
        popup.set_figure(fig, "moving|vm|mean|", "Moving Vm")
        popup.canvas.draw()
        orig_scales = capture_scales(fig)
        assert not popup.cmin_edit.isEnabled()

        popup.xmin_edit.setText("-15")
        popup.xmax_edit.setText("25")
        popup.ymin_edit.setText("-10")
        popup.ymax_edit.setText("12")
        popup.apply_scale_changed()
        assert fig.axes[0].get_xlim() == (-15.0, 25.0)
        assert fig.axes[0].get_ylim() == (-10.0, 12.0)

        # Persists to layout store & restores on subsequent prepare_figure
        saved_layouts = settings.load_figure_layouts()
        assert saved_layouts[fig._layout_key]["scales"][0]["xlim"] == [-15.0, 25.0]
        assert saved_layouts[fig._layout_key]["scales"][0]["ylim"] == [-10.0, 12.0]
        result["display_settings"] = dict(figure_layouts=saved_layouts)
        fig2 = make_figure(result, vm_choice)
        try:
            assert fig2.axes[0].get_xlim() == (-15.0, 25.0)
            assert fig2.axes[0].get_ylim() == (-10.0, 12.0)
        finally:
            fig2.clear()

        # Export preserves adjusted scale
        out_png = tmp_path / "scaled_vm.png"
        out_svg = tmp_path / "scaled_vm.svg"
        save_exact_figure(fig, out_png)
        save_exact_figure(fig, out_svg)
        assert out_png.stat().st_size > 0 and out_svg.stat().st_size > 0

        # Auto X restores default xlim only; Reset figure layout restores everything
        popup.auto_x_button.click()
        assert np.allclose(fig.axes[0].get_xlim(), orig_scales[0]["xlim"])
        assert fig.axes[0].get_ylim() == (-10.0, 12.0)
        popup.reset_layout()
        assert np.allclose(fig.axes[0].get_ylim(), orig_scales[0]["ylim"])

        # 2) Heatmap figure: Colorbar clim adjustment + Auto Color
        hm_choice = next(c for c in figure_choices(result) if c["kind"] == "heatmap" and c["signal"] == "vm")
        hm_fig = make_figure(result, hm_choice)
        popup.set_figure(hm_fig, "heatmap|vm||", "Group Heatmap")
        popup.canvas.draw()
        assert popup.cmin_edit.isEnabled()
        orig_hm = capture_scales(hm_fig)
        popup.cmin_edit.setText("0.1")
        popup.cmax_edit.setText("5.0")
        popup.apply_scale_changed()
        mappable = hm_fig.axes[0].collections[0]
        assert mappable.get_clim() == (0.1, 5.0)
        popup.auto_c_button.click()
        assert np.allclose(mappable.get_clim(), orig_hm[0]["clim"])
    finally:
        dispose(popup)


# ---------------------------------------------------------------------------
# 6. First drug infusion after Saline separation in post-infusion intervals
# ---------------------------------------------------------------------------

def test_post_infusion_first_drug_after_saline_subgroup_and_compare(app):
    params = GroupParameters(
        interval_s=10.0,
        moving_window_s=6.0,
        moving_step_s=3.0,
        spectral_window_s=4.0,
        spectral_step_s=2.0,
        pre_start_s=-20.0,
        pre_end_s=0.0,
        post_start_s=0.0,
        post_end_s=30.0,
        sd_pre_start_s=-20.0,
        sd_pre_end_s=0.0,
        sd_post_start_s=0.0,
        sd_post_end_s=20.0,
        lfp_filter_enabled=False,
    )
    # Sequence tests:
    # M1: Saline -> Cocaine (first_drug, keeps 25 min interval from Saline) -> Cocaine (subsequent_drug, 40 min)
    # M2: Saline -> Saline -> Cocaine (first_drug, keeps 30 min interval from Saline) -> Cocaine (subsequent_drug, 45 min)
    # M3: Cocaine (first_drug) -> Saline (saline) -> Cocaine (subsequent_drug, prior drug occurred!)
    specs = [
        ("M1", "1", "S1", "2026-09-20", "Saline", "0", "2026-09-20T10:00:00", 150.0),
        ("M1", "2", "S2", "2026-09-20", "Cocaine", "10", "2026-09-20T10:25:00", 190.0),
        ("M1", "3", "S3", "2026-09-20", "Cocaine", "10", "2026-09-20T11:05:00", 130.0),
        ("M2", "4", "S4", "2026-09-21", "Saline", "0", "2026-09-21T09:00:00", 150.0),
        ("M2", "5", "S5", "2026-09-21", "Saline", "0", "2026-09-21T09:20:00", 150.0),
        ("M2", "6", "S6", "2026-09-21", "Cocaine", "10", "2026-09-21T09:50:00", 190.0),
        ("M2", "7", "S7", "2026-09-21", "Cocaine", "10", "2026-09-21T10:35:00", 130.0),
        ("M3", "8", "S8", "2026-09-22", "Cocaine", "10", "2026-09-22T10:00:00", 190.0),
        ("M3", "9", "S9", "2026-09-22", "Saline", "0", "2026-09-22T10:20:00", 150.0),
        ("M3", "10", "S10", "2026-09-22", "Cocaine", "10", "2026-09-22T10:50:00", 130.0),
    ]
    records = []
    selection = []
    for idx, (mouse, cell, sid, date, trt, dose, iso, dur_s) in enumerate(specs):
        meta = _meta(
            mouse=mouse,
            cell=cell,
            source=f"{sid}.h5",
            path=f"{sid}.h5",
            recording_date=date,
            acquisition_start=iso,
            treatment=trt,
            dose_mg_kg=dose,
            cell_type="D1",
            vm_region="DLS",
            lfp_region="DLS",
            include_movement=False,
        )
        sess = _timed_vm_lfp_session(sweep_start_iso=iso, duration_s=dur_s)
        rec = analyze_recording(sess, meta, params)
        rec["metadata"]["trial_id"] = f"T{idx + 1}"
        rec["metadata"]["trial_label"] = f"{mouse} / {sid} [T{idx + 1}]"
        records.append(rec)
        selection.append(dict(rec["metadata"]))

    result = dict(
        analysis_category="infusion",
        parameters=asdict(params),
        selection=selection,
        records=records,
        groups=build_groups(records),
        skipped=[],
    )

    rows = recording_interval_rows(result)
    by_cell = {r["raw_cell_id"]: r for r in rows}
    # Saline -> Cocaine and Saline -> Saline -> Cocaine classify as first_drug and keep elapsed interval from Saline
    assert by_cell["2"]["infusion_subgroup"] == "first_drug"
    assert by_cell["2"]["infusion_subgroup_label"] == "First drug infusion"
    assert by_cell["2"]["previous_treatment"] == "Saline"
    assert np.isclose(by_cell["2"]["interval_onset_to_onset_min"], 25.0, atol=1e-6)
    assert np.isclose(by_cell["2"]["interval_prev_offset_to_onset_min"], 24.0 + 50.0 / 60.0, atol=1e-6)

    assert by_cell["6"]["infusion_subgroup"] == "first_drug"
    assert by_cell["6"]["previous_treatment"] == "Saline"
    assert np.isclose(by_cell["6"]["interval_onset_to_onset_min"], 30.0, atol=1e-6)

    assert by_cell["8"]["infusion_subgroup"] == "first_drug"
    assert by_cell["9"]["infusion_subgroup"] == "saline"
    # Cocaine -> Saline -> Cocaine is still subsequent_drug because a prior drug occurred
    assert by_cell["10"]["infusion_subgroup"] == "subsequent_drug"
    assert by_cell["3"]["infusion_subgroup"] == "subsequent_drug"
    assert by_cell["7"]["infusion_subgroup"] == "subsequent_drug"

    grouped = build_recording_interval_groups(result)
    by_grp = {(g["region"], g["treatment"], g["infusion_subgroup"]): g for g in grouped}
    dls_first = by_grp[("DLS", "Cocaine", "first_drug")]
    dls_sub = by_grp[("DLS", "Cocaine", "subsequent_drug")]
    assert dls_first["metrics"]["interval_onset_to_onset_min"]["n"] == 2
    assert np.isclose(dls_first["metrics"]["interval_onset_to_onset_min"]["mean"], 27.5, atol=0.1)
    assert dls_first["metrics"]["valid_post_onset_duration_min"]["n"] == 3
    assert np.isclose(dls_first["metrics"]["valid_post_onset_duration_min"]["mean"], 2.0, atol=0.05)
    assert dls_sub["metrics"]["interval_onset_to_onset_min"]["n"] == 3
    assert np.isclose(dls_sub["metrics"]["interval_onset_to_onset_min"]["mean"], (40.0 + 45.0 + 30.0) / 3.0, atol=0.1)
    assert dls_sub["metrics"]["valid_post_onset_duration_min"]["n"] == 3
    assert np.isclose(dls_sub["metrics"]["valid_post_onset_duration_min"]["mean"], 1.0, atol=0.05)

    # Compare First drug infusion vs Subsequent drug infusion within DLS Cocaine
    choices = figure_choices(result)
    c_first = next(
        c for c in choices
        if c["kind"] == "recording_intervals" and c.get("subgroup") == "first_drug"
        and result["groups"][c["index"]]["region"] == "DLS"
    )
    c_sub = next(
        c for c in choices
        if c["kind"] == "recording_intervals" and c.get("subgroup") == "subsequent_drug"
        and result["groups"][c["index"]]["region"] == "DLS"
    )
    cmp_fig = make_figure(result, dict(kind="recording_intervals_compare", first=c_first, second=c_sub))
    try:
        assert len(cmp_fig.axes) == 3
        titles = " ".join(ax.get_title() for ax in cmp_fig.axes)
        assert "Mann–Whitney" in titles
        assert "p=" in titles
    finally:
        cmp_fig.clear()

    win = InfusionGroupWindow()
    try:
        win.analysis_ready(dict(deepcopy(result), analysis_category="infusion"))
        assert win.recording_interval_table.columnCount() == 14
        assert win.recording_interval_table.horizontalHeaderItem(12).text() == "Infusion group"
        assert win.recording_interval_table.horizontalHeaderItem(13).text() == "Previous condition"
        assert win.recording_interval_table.rowCount() == 10

        # Filtering Group selector to First drug infusion filters the table too
        _select_choice(win.selectors["recording_intervals"], c_first)
        assert win.recording_interval_table.rowCount() == 3
        assert all(win.recording_interval_table.item(r, 12).text() == "First drug infusion" for r in range(3))

        # Compare selectors allow pairing First drug infusion vs Subsequent drug infusion
        _select_choice(win.recording_intervals_compare_first, c_first)
        _select_choice(win.recording_intervals_compare_second, c_sub)
        assert "recording_intervals_compare" in win.figures
    finally:
        dispose(win)


# ---------------------------------------------------------------------------
# 7. Shortest-recording-matched Compare option for intervals & moving summaries
# ---------------------------------------------------------------------------

def _unequal_length_session(
    *,
    duration_s,
    vm_pre,
    vm_early,
    vm_late,
    lfp_pre,
    lfp_early,
    lfp_late,
    spike_times_s=(),
    fs=1000.0,
    onset_s=20.0,
    offset_s=30.0,
):
    n = round(duration_s * fs)
    time = np.arange(n) / fs
    t_rel = time - onset_s
    vm = np.where(t_rel < 0.0, vm_pre, np.where(t_rel < 60.0, vm_early, vm_late)).astype(float)
    for spk_t in spike_times_s:
        if 0.0 <= spk_t < duration_s:
            vm += 90.0 * np.exp(-((time - spk_t) / 0.001) ** 2)
    lfp = np.where(t_rel < 0.0, lfp_pre, np.where(t_rel < 60.0, lfp_early, lfp_late)).astype(float)
    ws = dict(vm_mV=vm, lfp_uV=lfp, sampling_rate_hz=fs)
    return dict(
        wavesurfer=ws,
        analysis_data=dict(wavesurfer=ws),
        qc_exclusions=dict(intervals=[]),
        infusions=dict(measured_WS=dict(onset_s=np.array([onset_s]), offset_s=np.array([offset_s]))),
    )


def test_shortest_recording_compare_mode_for_intervals_and_moving(app):
    params = GroupParameters(
        interval_s=10.0,
        moving_window_s=6.0,
        moving_step_s=3.0,
        spectral_window_s=4.0,
        spectral_step_s=2.0,
        pre_start_s=-20.0,
        pre_end_s=0.0,
        post_start_s=0.0,
        post_end_s=30.0,
        sd_pre_start_s=-20.0,
        sd_pre_end_s=0.0,
        sd_post_start_s=0.0,
        sd_post_end_s=20.0,
        lfp_filter_enabled=False,
    )
    # Shortest recording across both groups ends at 60 s post-onset (M4, total duration 80 s with onset=20 s).
    # PRE (t_rel < 0) differs sharply so pointwise PRE bins would be significant if mistakenly tested.
    # Early post-onset (0..60 s): Cocaine > Saline for Vm/LFP and Cocaine < Saline for firing rate.
    # Late post-onset (60..150 s): signs flip strongly on longer recordings to shift full-length stats.
    records = []
    selection = []
    onset_s = 20.0

    def add_spikes(start_rel, end_rel, count_per_10s):
        spikes = []
        t0 = start_rel
        while t0 < end_rel - 1e-6:
            if count_per_10s > 0:
                offsets = np.linspace(0.5, 9.5, count_per_10s)
                spikes.extend((onset_s + t0 + off) for off in offsets if t0 + off < end_rel)
            t0 += 10.0
        return spikes

    cocaine_specs = [
        ("M1", "1", "C1", 110.0, -75.0, -64.0, -90.0, -10.0, 4.0, -20.0),
        ("M2", "2", "C2", 170.0, -74.5, -63.5, -92.0, -10.5, 4.5, -22.0),
        ("M3", "3", "C3", 170.0, -74.0, -63.0, -94.0, -11.0, 5.0, -24.0),
    ]
    saline_specs = [
        ("M4", "4", "S1", 80.0, -64.0, -70.0, -40.0, 10.0, -4.0, 20.0),
        ("M5", "5", "S2", 170.0, -63.5, -69.5, -38.0, 10.5, -3.5, 22.0),
        ("M6", "6", "S3", 170.0, -63.0, -69.0, -36.0, 11.0, -3.0, 24.0),
    ]
    for idx, (mouse, cell, sid, dur_s, vp, ve, vl, lp, le, ll) in enumerate(cocaine_specs):
        spikes = add_spikes(-20.0, 0.0, 5) + add_spikes(0.0, 60.0, 1) + add_spikes(60.0, dur_s - onset_s, 15)
        sess = _unequal_length_session(
            duration_s=dur_s, vm_pre=vp, vm_early=ve, vm_late=vl,
            lfp_pre=lp, lfp_early=le, lfp_late=ll, spike_times_s=spikes, onset_s=onset_s,
        )
        meta = _meta(mouse=mouse, cell=cell, source=f"{sid}.h5", path=f"{sid}.h5",
                     treatment="Cocaine", dose_mg_kg="10", cell_type="D1", vm_region="DLS", lfp_region="DLS")
        rec = analyze_recording(sess, meta, params)
        rec["metadata"]["trial_id"] = f"TC{idx + 1}"
        rec["metadata"]["trial_label"] = f"{mouse} / {sid} [TC{idx + 1}]"
        records.append(rec)
        selection.append(dict(rec["metadata"]))

    for idx, (mouse, cell, sid, dur_s, vp, ve, vl, lp, le, ll) in enumerate(saline_specs):
        spikes = add_spikes(-20.0, 0.0, 0) + add_spikes(0.0, 60.0, 8) + add_spikes(60.0, dur_s - onset_s, 0)
        sess = _unequal_length_session(
            duration_s=dur_s, vm_pre=vp, vm_early=ve, vm_late=vl,
            lfp_pre=lp, lfp_early=le, lfp_late=ll, spike_times_s=spikes, onset_s=onset_s,
        )
        meta = _meta(mouse=mouse, cell=cell, source=f"{sid}.h5", path=f"{sid}.h5",
                     treatment="Saline", dose_mg_kg="0", cell_type="D1", vm_region="DLS", lfp_region="DLS")
        rec = analyze_recording(sess, meta, params)
        rec["metadata"]["trial_id"] = f"TS{idx + 1}"
        rec["metadata"]["trial_label"] = f"{mouse} / {sid} [TS{idx + 1}]"
        records.append(rec)
        selection.append(dict(rec["metadata"]))

    result = dict(
        analysis_category="infusion",
        parameters=asdict(params),
        selection=selection,
        records=records,
        groups=build_groups(records),
        skipped=[],
    )
    choices = figure_choices(result)

    # 1) Vm / firing-rate intervals Compare: mean & firing_rate in absolute & delta modes
    for metric in ("mean", "firing_rate"):
        c_coc = next(
            c for c in choices
            if c["kind"] == "bins" and c["metric"] == metric and c["treatment"] == "Cocaine"
            and result["groups"][c["index"]]["region"] == "DLS"
        )
        c_sal = next(
            c for c in choices
            if c["kind"] == "bins" and c["metric"] == metric and c["treatment"] == "Saline"
            and result["groups"][c["index"]]["region"] == "DLS"
        )
        for mode_name in ("absolute", "delta"):
            test_res = dict(result, display_settings=dict(interval_mode=mode_name))
            full_fig = make_figure(test_res, dict(kind="bins_compare", first=c_coc, second=c_sal))
            short_fig = make_figure(test_res, dict(kind="bins_compare", first=c_coc, second=c_sal, length_mode="shortest"))
            try:
                assert max(full_fig.axes[0].lines[0].get_xdata()) > 60.0
                for line in short_fig.axes[0].lines[:2]:
                    xdata = np.asarray(line.get_xdata(), float)
                    assert np.min(xdata) < 0.0  # full PRE retained
                    assert np.max(xdata) == pytest.approx(55.0)  # last 10-s bin [50, 60)
                title = short_fig.axes[0].get_title()
                assert "matched ≤ 60 s" in title
                # Pointwise tested count must equal ONLY the 6 post-onset bins in [0, 60): 5, 15, 25, 35, 45, 55
                assert "/6" in title
                assert short_fig._layout_family == full_fig._layout_family + "|shortest"
                assert short_fig._layout_key != full_fig._layout_key

                # Verify exact Mann-Whitney U p-value matches [0, 55] post-onset slice (unaffected by >60s reversal)
                field = metric + "_delta" if mode_name == "delta" else metric
                ga = result["groups"][c_coc["index"]]["bins"]
                gb = result["groups"][c_sal["index"]]["bins"]
                ta = np.asarray(ga["time_s"], float)
                tb = np.asarray(gb["time_s"], float)
                vals_a = [float(np.nanmean(np.asarray(u["metrics"][field]["values"], float)[(ta >= 0) & (ta <= 55.0)])) for u in ga["units"]]
                vals_b = [float(np.nanmean(np.asarray(u["metrics"][field]["values"], float)[(tb >= 0) & (tb <= 55.0)])) for u in gb["units"]]
                expected_p = float(mannwhitneyu(vals_a, vals_b, alternative="two-sided", method="auto").pvalue)
                assert f"p={expected_p:.4g}" in title
            finally:
                full_fig.clear()
                short_fig.clear()

    # 2) Moving summaries Compare: Vm & LFP
    for signal in ("vm", "lfp"):
        m_coc = next(
            c for c in choices
            if c["kind"] == "moving" and c["signal"] == signal and c["treatment"] == "Cocaine"
            and result["groups"][c["index"]]["region"] == "DLS"
        )
        m_sal = next(
            c for c in choices
            if c["kind"] == "moving" and c["signal"] == signal and c["treatment"] == "Saline"
            and result["groups"][c["index"]]["region"] == "DLS"
        )
        full_fig = make_figure(result, dict(kind="moving_compare", first=m_coc, second=m_sal))
        short_fig = make_figure(result, dict(kind="moving_compare", first=m_coc, second=m_sal, length_mode="shortest"))
        try:
            assert max(full_fig.axes[0].lines[0].get_xdata()) > 60.0
            for line in short_fig.axes[0].lines[:2]:
                xdata = np.asarray(line.get_xdata(), float)
                assert np.min(xdata) < 0.0  # full PRE retained
                assert np.max(xdata) == pytest.approx(57.0)  # last complete [54, 60] 6-s window
            title = short_fig.axes[0].get_title()
            assert "(matched ≤ 60 s)" in title
            # Post-onset centers at 0, 3, ..., 57 -> 20 bins (zero PRE bins tested)
            assert "/20" in title
            assert short_fig._layout_family == full_fig._layout_family + "|shortest"
            assert short_fig._layout_key != full_fig._layout_key
        finally:
            full_fig.clear()
            short_fig.clear()

    # 3) GUI CascadingComparePair integration in intervals_compare and vm_compare
    win = InfusionGroupWindow()
    try:
        win.analysis_ready(dict(deepcopy(result), analysis_category="infusion"))

        ic = win.compare_pairs["intervals_compare"]
        ic.first_cascade.region_combo.setCurrentText("DLS")
        ic.first_cascade.treatment_combo.setCurrentText("Cocaine")
        ic_analyses = [ic.first_cascade.analysis_combo.itemText(i) for i in range(ic.first_cascade.analysis_combo.count())]
        assert "Fixed-interval mean" in ic_analyses
        assert "Fixed-interval mean (shortest recording)" in ic_analyses
        assert "Fixed-interval firing rate" in ic_analyses
        assert "Fixed-interval firing rate (shortest recording)" in ic_analyses

        ic.first_cascade.analysis_combo.setCurrentIndex(ic_analyses.index("Fixed-interval mean (shortest recording)"))
        assert win.interval_compare_first.currentData()["length_mode"] == "shortest"
        second_analyses = [ic.second_cascade.analysis_combo.itemText(i) for i in range(ic.second_cascade.analysis_combo.count())]
        assert second_analyses and all("(shortest recording)" in text for text in second_analyses)
        ic.second_cascade.region_combo.setCurrentText("DLS")
        ic.second_cascade.treatment_combo.setCurrentText("Saline")
        assert win.interval_compare_second.currentData()["length_mode"] == "shortest"
        assert max(win.figures["intervals_compare"].axes[0].lines[0].get_xdata()) == pytest.approx(55.0)

        # Switching to delta display mode retains shortest-recording comparison
        win.interval_mode.setCurrentIndex(win.interval_mode.findData("delta"))
        assert win.figures["intervals_compare"].axes[0].get_ylabel().startswith("Δ ")
        assert max(win.figures["intervals_compare"].axes[0].lines[0].get_xdata()) == pytest.approx(55.0)

        vc = win.compare_pairs["vm_compare"]
        vc.first_cascade.recording_type_combo.setCurrentText("Vm")
        vc.first_cascade.region_combo.setCurrentText("DLS")
        vc.first_cascade.treatment_combo.setCurrentText("Cocaine")
        vc_analyses = [vc.first_cascade.analysis_combo.itemText(i) for i in range(vc.first_cascade.analysis_combo.count())]
        assert "6-s moving Δmean" in vc_analyses
        assert "6-s moving Δmean (shortest recording)" in vc_analyses
        vc.first_cascade.analysis_combo.setCurrentIndex(vc_analyses.index("6-s moving Δmean (shortest recording)"))
        assert win.moving_compare_first.currentData()["length_mode"] == "shortest"
        v_second_analyses = [vc.second_cascade.analysis_combo.itemText(i) for i in range(vc.second_cascade.analysis_combo.count())]
        assert v_second_analyses and all("(shortest recording)" in text for text in v_second_analyses)
        vc.second_cascade.region_combo.setCurrentText("DLS")
        vc.second_cascade.treatment_combo.setCurrentText("Saline")
        assert win.moving_compare_second.currentData()["length_mode"] == "shortest"
        assert max(win.figures["vm_compare"].axes[0].lines[0].get_xdata()) == pytest.approx(57.0)
    finally:
        dispose(win)


# ---------------------------------------------------------------------------
# 8. Approve all movements in Movement detection QC
# ---------------------------------------------------------------------------

def test_approve_all_movements_in_movement_qc(app, tmp_path, monkeypatch):
    source_path = tmp_path / "mv_source.h5"
    with h5py.File(source_path, "w") as handle:
        handle.attrs["schema_version"] = "infusion_intermediate_v4"
    stat = source_path.stat()

    def make_row(mouse, cell, session_id):
        return _meta(
            mouse=mouse,
            cell=cell,
            source=session_id,
            session_id=session_id,
            path=str(source_path),
            file_size=stat.st_size,
            file_mtime_ns=stat.st_mtime_ns,
            recording_date="2026-09-25",
            treatment="Cocaine",
            dose_mg_kg="10",
            cell_type="D1",
            vm_region="DLS",
            lfp_region="RSC",
            ramp_pre="not_recorded",
            ramp_post="not_recorded",
            version_conflict=False,
            include_vm=True,
            include_lfp=True,
            include_ramp=False,
            include_movement=False,
        )

    rows = [make_row("M1", "1", "R1"), make_row("M2", "2", "R2"), make_row("M3", "3", "R3")]
    settings = QSettings(str(tmp_path / "mv_ui.ini"), QSettings.IniFormat)
    win = InfusionGroupWindow(settings)
    errors = []
    monkeypatch.setattr(win, "show_error", errors.append)
    try:
        win.catalog_ready(rows)
        assert win.approve_all_movements_button.text() == "Approve all movements"

        # Clicking when no recordings have Movement checked reports a clear error
        win.approve_all_movements_button.click()
        assert errors and "Select Movement for at least one recording" in errors[-1]
        errors.clear()

        # Check Movement on R1 and R2, leaving R3 unchecked
        win.table.item(0, 3).setCheckState(Qt.Checked)
        win.table.item(1, 3).setCheckState(Qt.Checked)
        assert win.movement_record.count() == 2

        # Invalid movement criteria block bulk approval without persisting any reviews
        win.movement_spins["epoch_baseline_start_s"].setValue(-0.1)
        win.approve_all_movements_button.click()
        assert errors and "Epoch baseline" in errors[-1]
        errors.clear()
        win.movement_spins["epoch_baseline_start_s"].setValue(-1.0)

        # Before approval, Movement analysis stops at Movement QC pending
        task_calls = []
        monkeypatch.setattr(win, "task", lambda fn, cb: task_calls.append((fn, cb)))
        win.analyze(category="movement")
        assert errors and "Movement QC pending" in errors[-1]
        assert not task_calls
        errors.clear()

        # Click Approve all movements without calling load_movement_qc first
        win.approve_all_movements_button.click()
        assert not errors

        params = win.movement_parameters()
        expected_sig = review_signature(win.rows[0], params)
        for idx in (0, 1):
            row = win.rows[idx]
            sig = review_signature(row, params)
            assert set(row["movement_reviews"]) == set(MOVEMENT_TYPES)
            saved = win.settings.load_movement_reviews(row, params)
            assert set(saved) == set(MOVEMENT_TYPES)
            for mtype in MOVEMENT_TYPES:
                assert row["movement_reviews"][mtype] == dict(status="approved", signature=sig)
                assert saved[mtype] == dict(status="approved", signature=sig)
            item_data = win.movement_record.itemData(idx)
            assert item_data["movement_reviews"] == row["movement_reviews"]
        assert expected_sig == review_signature(win.rows[0], params)

        # Unchecked recording R3 remains unapproved
        assert win.settings.load_movement_reviews(win.rows[2], params) == {}
        assert win.movement_note.text() == "whisker: approved | face: approved"

        # Movement analysis now clears the Movement QC gate cleanly
        win.analyze(category="movement")
        assert not errors
        assert len(task_calls) == 1
    finally:
        dispose(win)


def test_default_movement_selection_and_parameter_persistence_across_analyses(app, acquisition, tmp_path, monkeypatch):
    # 1. read_catalog selects Movement by default (unless version_conflict), and GUI checks Movement column
    ds_coc5 = dataset_for(aligned_session(acquisition))
    cell = ds_coc5["cells"]["4"]
    cell["metadata"]["brain_regions"] = dict(whole_cell="DLS", lfp="RSC")
    sess_key = next(iter(cell["sessions"]))
    sess_coc5 = cell["sessions"][sess_key]
    sess_coc5["metadata"].update(treatment="Cocaine", dose_mg_kg="5", source_recording_id="coc5")

    sess_coc10 = deepcopy(sess_coc5)
    sess_coc10["metadata"].update(treatment="Cocaine", dose_mg_kg="10", source_recording_id="coc10")
    sess_sal0 = deepcopy(sess_coc5)
    sess_sal0["metadata"].update(treatment="Saline", dose_mg_kg="0", source_recording_id="sal0")
    cell["sessions"]["2026-09-14T16-00-00"] = sess_coc10
    cell["sessions"]["2026-09-14T17-00-00"] = sess_sal0

    path = save_dataset(ds_coc5, tmp_path / "primary")
    duplicate_path = save_dataset(ds_coc5, tmp_path / "duplicate")

    rows = read_catalog([path])
    assert len(rows) == 3
    assert all(r["include_movement"] is True for r in rows)

    conflict_rows = read_catalog([path, duplicate_path])
    assert all(r["version_conflict"] and not r["include_movement"] for r in conflict_rows)

    store = QSettings(str(tmp_path / "persist.ini"), QSettings.IniFormat)
    win1 = InfusionGroupWindow(store)
    errors = []
    monkeypatch.setattr(win1, "show_error", errors.append)
    try:
        win1.catalog_ready(rows)
        for i in range(len(rows)):
            assert win1.table.item(i, 3).checkState() == Qt.Checked
        assert win1.movement_record.count() == 3

        # Customize parameters across all analysis categories
        win1.spins["pre_start_s"].setValue(-10.0)
        win1.spins["post_end_s"].setValue(12.0)
        win1.spins["interval_s"].setValue(8.5)
        win1.spins["moving_window_s"].setValue(6.0)
        win1.spins["moving_step_s"].setValue(0.5)
        win1.spins["movement_interval_s"].setValue(7.5)
        win1.ramp_minimum.setValue(2)

        win1.movement_spins["threshold_z"].setValue(4.25)
        win1.movement_spins["min_iti_s"].setValue(2.5)
        win1.movement_min_events.setValue(2)

        win1.auto_excl_ap_amp_check.setChecked(True)
        win1.auto_excl_ap_amp_spin.setValue(31.0)
        win1.auto_excl_ap_thr_check.setChecked(True)
        win1.auto_excl_ap_thr_spin.setValue(-38.0)
        win1.auto_excl_res_check.setChecked(True)
        win1.auto_excl_res_min_spin.setValue(60.0)
        win1.auto_excl_res_max_spin.setValue(420.0)

        win1.ap_spins["dvdt_threshold"].setValue(9.0)
        win1.ap_spins["post_buffer_ms"].setValue(3.5)

        # Approve movements and run each category sequentially (confirming non-active category
        # runs do not reset other categories' customized parameters back to defaults).
        win1.approve_all_movements()
        assert not errors

        win1.analyze(category="movement")
        wait_until(app, lambda: win1.worker is None)
        assert not errors

        win1.analyze(category="infusion")
        wait_until(app, lambda: win1.worker is None)
        assert not errors
        assert win1.spins["movement_interval_s"].value() == pytest.approx(7.5)
        assert win1.ramp_minimum.value() == 2
        assert win1.movement_min_events.value() == 2

        win1.analyze(category="intrinsic")
        wait_until(app, lambda: win1.worker is None)
        assert not errors
        assert win1.spins["moving_window_s"].value() == pytest.approx(6.0)
        assert win1.spins["interval_s"].value() == pytest.approx(8.5)
        assert win1.movement_min_events.value() == 2

        # Run Pupil comparison with explicit dose (5 vs 10 cocaine available), interval & coverage
        pupil_panel = win1.pupil_comparison
        idx_5 = pupil_panel.cocaine_dose.findData(5.0)
        assert idx_5 >= 1
        pupil_panel.cocaine_dose.setCurrentIndex(idx_5)
        pupil_panel.interval.setValue(2.5)
        pupil_panel.coverage.setValue(70.0)
        pupil_panel.run()
        wait_until(app, lambda: win1.worker is None)
        assert pupil_panel.result is not None
    finally:
        dispose(win1)

    # 2. Reopen in a new InfusionGroupWindow with the same store: previous parameters apply
    win2 = InfusionGroupWindow(store)
    try:
        reloaded_rows = read_catalog([path])
        win2.catalog_ready(reloaded_rows)

        p2 = win2.parameters()
        assert p2.pre_start_s == pytest.approx(-10.0)
        assert p2.post_end_s == pytest.approx(12.0)
        assert p2.interval_s == pytest.approx(8.5)
        assert p2.moving_window_s == pytest.approx(6.0)
        assert p2.moving_step_s == pytest.approx(0.5)
        assert p2.movement_interval_s == pytest.approx(7.5)
        assert win2.ramp_minimum.value() == 2

        mp2 = win2.movement_parameters()
        assert mp2.threshold_z == pytest.approx(4.25)
        assert mp2.min_iti_s == pytest.approx(2.5)
        assert win2.movement_min_events.value() == 2

        fc2 = win2.first_characterization_criteria()
        assert fc2.min_ap_amplitude_mV == pytest.approx(31.0)
        assert fc2.max_ap_threshold_mV == pytest.approx(-38.0)
        assert fc2.min_total_resistance_MOhm == pytest.approx(60.0)
        assert fc2.max_total_resistance_MOhm == pytest.approx(420.0)

        assert win2.ap_spins["dvdt_threshold"].value() == pytest.approx(9.0)
        assert win2.ap_spins["post_buffer_ms"].value() == pytest.approx(3.5)

        pupil2 = win2.pupil_comparison
        assert pupil2.cocaine_dose.currentData() == pytest.approx(5.0)
        assert pupil2.interval.value() == pytest.approx(2.5)
        assert pupil2.coverage.value() == pytest.approx(70.0)
    finally:
        dispose(win2)

    # 3. Resistance/Membrane analysis & ResistancePanel reuse saved previous parameters when none in settings
    res_data = source_data()
    res_cell = res_data["cells"]["4"]
    recs = {"before": recording(a=rc_waveform(tau_ms=15.0))}
    res_cell["characterization"]["recordings"] = recs
    res_cell["metadata"].update(QC_decisions=dict(accepted=True), selected_current_pA=-100)
    custom_res = ResistanceParameters(total_start_s=0.3, total_end_s=0.45)
    custom_mem = MembraneParameters(fit_delay_s=0.002, min_r_squared=0.85)
    saved_res = analyze_resistance(recs, "D2", selected_current_pA=-100, parameters=custom_res)
    saved_mem = analyze_membrane(recs, "D2", saved_res, parameters=custom_mem)
    res_cell["intrinsic_properties"]["resistance_analysis"] = saved_res
    res_cell["intrinsic_properties"]["membrane_analysis"] = saved_mem
    res_path = write_source(tmp_path / "saved_res.h5", res_data)

    discovered = discover_resistance_rows(read_catalog([res_path]))
    for r in discovered:
        r.update(treatment="Saline", dose_mg_kg="0", period="PRE")
    reused = analyze_resistance_rows(discovered, force=False)
    assert reused["records"][0]["origin"] == "saved"
    assert reused["records"][0]["membrane_origin"] == "saved"
    assert reused["parameters"]["total_start_s"] == pytest.approx(0.3)
    assert reused["membrane_parameters"]["fit_delay_s"] == pytest.approx(0.002)
    assert reused["membrane_parameters"]["min_r_squared"] == pytest.approx(0.85)

    fresh_store = QSettings(str(tmp_path / "fresh_res.ini"), QSettings.IniFormat)
    win3 = InfusionGroupWindow(fresh_store)
    try:
        win3.resistance_panel.populate(discovered)
        assert win3.resistance_panel.timing["total_start_s"].value() == pytest.approx(300.0)
        assert win3.resistance_panel.timing["total_end_s"].value() == pytest.approx(450.0)
        assert win3.resistance_panel.membrane_timing["fit_delay_s"].value() == pytest.approx(2.0)
        assert win3.resistance_panel.membrane_timing["min_r_squared"].value() == pytest.approx(0.85)
    finally:
        dispose(win3)


# ---------------------------------------------------------------------------
# 9. Movement Mean ± SEM comparisons, multi-panel stages, PRE restoration, & editable Early/Late periods
# ---------------------------------------------------------------------------

def test_movement_early_late_hover_no_post_pre_baseline_and_switched_intervals(app, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from sippylab_analysis.infusion_figure_interactive import individual_trace_artists
    from sippylab_analysis.infusion_group_movement import analyze_movement
    from sippylab_analysis.infusion_pupil_comparison import (
        analyze_pupil_pairs,
        comparison_figure as pupil_comparison_figure,
    )
    from test_infusion_pupil_comparison import mocked_load as pupil_mocked_load, pairs as pupil_pairs, params as pupil_params

    # Build 245 s sessions (infusion 60..65 s; PRE 0..60 s; post 65..245 s = 3 min)
    def _long_mv_session(vm_slope=1.0, lfp_slope=2.0, rate_scale=1.0):
        n = 245 * 30
        cam = np.arange(n) / 30.0
        whisker = np.zeros(n)
        # Pre (30 s), Early 0-1 min (80 s, 95 s), Early 1-1.5 min (145 s), Late (200 s, 220 s)
        early_frames = [2400, 2850, 4350] if rate_scale >= 1.0 else [2400, 4350]
        late_frames = [6000, 6600] if rate_scale >= 1.0 else [6000]
        for idx in [900] + early_frames + late_frames:
            whisker[idx] = 5.0
        face = np.zeros(n)
        metrics = pd.DataFrame(dict(
            ws_time_s=cam, in_ws_coverage=np.ones(n, bool),
            pupil_px=np.full(n, 10.0), eye_closed=np.zeros(n, bool),
            acquisition_gap_before=np.zeros(n, bool), whisker_z=whisker, face_z=face,
        ))
        fs = 1000
        wt = np.arange(245 * fs) / fs
        vm = -70.0 + vm_slope * wt
        lfp = lfp_slope * wt
        ws = dict(sampling_rate_hz=fs, vm_mV=vm, lfp_uV=lfp)
        return dict(
            wavesurfer=ws, analysis_data=dict(wavesurfer=ws, video_metrics=metrics),
            qc_exclusions=dict(intervals=[]),
            infusions=dict(measured_WS=dict(onset_s=np.array([60.0]), offset_s=np.array([65.0]))),
        )

    crit = MovementParameters(epoch_baseline_start_s=-1.0, epoch_baseline_end_s=-0.5)
    gp = GroupParameters(lfp_filter_enabled=False, movement_interval_s=10.0)

    specs = [
        ("M1", "1", "R1", "Saline", "0", "2026-09-25T10:00:00", 1.0, 2.0, 1.0),
        # M1 switches from Saline -> Cocaine in next cell (allowed for intervals!)
        ("M1", "2", "R2", "Cocaine", "10", "2026-09-25T10:40:00", 2.0, 4.0, 1.0),
        # M1 gets a 2nd Cocaine in cell 3 (excluded from intervals!)
        ("M1", "3", "R3", "Cocaine", "10", "2026-09-25T11:20:00", 3.0, 6.0, 0.5),
        # M2 gets Cocaine in cell 4
        ("M2", "4", "R4", "Cocaine", "10", "2026-09-26T10:00:00", 2.5, 5.0, 1.0),
    ]
    records = []
    for mouse, cell, sid, trt, dose, iso, v_sl, l_sl, r_sc in specs:
        sess = _long_mv_session(vm_slope=v_sl, lfp_slope=l_sl, rate_scale=r_sc)
        meta = _meta(mouse=mouse, cell=cell, source=sid, session_id=sid,
                     treatment=trt, dose_mg_kg=dose, acquisition_start=iso,
                     cell_type="D1", vm_region="DLS", lfp_region="RSC", include_movement=True,
                     file_size=123, file_mtime_ns=456)
        sig = review_signature(meta, crit)
        approvals = {name: dict(status="approved", signature=sig) for name in MOVEMENT_TYPES}
        mv = analyze_movement(sess, meta, crit, gp,
                              {"vm": sess["wavesurfer"]["vm_mV"], "lfp": sess["wavesurfer"]["lfp_uV"]}, approvals)
        records.append(dict(metadata=meta, signals={}, movement=mv, infusion_intervals_s=np.array([[0.0, 5.0]])))

    mv_gp = MovementGroupParameters(min_events_per_unit_period=1)
    mv_groups = build_movement_groups(records, mv_gp)
    mv_bins = build_movement_bin_groups(records)

    # Under whisker/face intervals: M1 keeps R1 (Saline) and R2 (first switched Cocaine), excludes R3 (2nd Cocaine)
    sal_bins = next(g for g in mv_bins if g["movement_type"] == "whisker" and g["treatment"] == "Saline")
    coc_bins = next(g for g in mv_bins if g["movement_type"] == "whisker" and g["treatment"] == "Cocaine")
    assert [u["mouse_id"] for u in sal_bins["units"]] == ["M1"]
    assert [u["mouse_id"] for u in coc_bins["units"]] == ["M1", "M2"]
    m1_coc_unit = next(u for u in coc_bins["units"] if u["mouse_id"] == "M1")
    assert np.all(m1_coc_unit["contributing_recordings"] <= 1)

    # PRE (0..60 s), Early (0-1.5 min), and Late (1.5 min-end) are separated
    coc_vm = next(g for g in mv_groups if g["signal"] == "vm" and g["movement_type"] == "whisker" and g["treatment"] == "Cocaine")
    assert "pre_mean" in coc_vm and "early_mean" in coc_vm and "late_mean" in coc_vm
    assert coc_vm["included_event_counts"] == [3, 8, 5]  # R2(1/3/2)+R3(1/2/1)+M2(1/3/2)

    result = dict(
        analysis_category="movement",
        parameters=asdict(gp),
        movement_parameters=asdict(crit),
        movement_group_parameters=asdict(mv_gp),
        selection=[r["metadata"] for r in records],
        records=records,
        groups=[],
        movement_groups=mv_groups,
        movement_bin_groups=mv_bins,
        skipped=[],
    )

    # Group comparison plots under Movement-related analysis default to Mean ± SEM only (no individual traces visible)
    choices = figure_choices(result)
    sal_rate_c = next(c for c in choices if c["kind"] == "movement_rate" and c["movement_type"] == "whisker" and c["treatment"] == "Saline")
    coc_rate_c = next(c for c in choices if c["kind"] == "movement_rate" and c["movement_type"] == "whisker" and c["treatment"] == "Cocaine")
    rate_cmp = make_figure(result, dict(kind="movement_rate_compare", first=sal_rate_c, second=coc_rate_c))
    try:
        assert len(rate_cmp.axes) == 1
        assert "POST − PRE" not in rate_cmp.axes[0].get_title()
        assert [t.get_text() for t in rate_cmp.axes[0].get_xticklabels()] == ["PRE", "Early (0–1.5 min)", "Late (1.5 min–end)"]
        rate_indiv = individual_trace_artists(rate_cmp)
        assert rate_indiv and all(not a.get_visible() for a in rate_indiv)
    finally:
        rate_cmp.clear()

    sal_vm_c = next(c for c in choices if c["kind"] == "movement_trace" and c["signal"] == "vm" and c["treatment"] == "Saline" and c["region"] == "DLS")
    coc_vm_c = next(c for c in choices if c["kind"] == "movement_trace" and c["signal"] == "vm" and c["treatment"] == "Cocaine" and c["region"] == "DLS")
    trace_cmp = make_figure(result, dict(kind="movement_trace_compare", first=sal_vm_c, second=coc_vm_c))
    try:
        assert len(trace_cmp.axes) == 7
        assert sum(bool(getattr(ax, "_is_pvalue_strip", False)) for ax in trace_cmp.axes) == 3
        assert sum(bool(getattr(ax, "_is_pvalue_colorbar", False)) for ax in trace_cmp.axes) == 1
        titles = [" ".join(ax.get_title().split()) for ax in trace_cmp.axes]
        assert "PRE event-aligned trace" in titles[0]
        assert "Early (0–1.5 min) event-aligned trace" in titles[1]
        assert "Late (1.5 min–end) event-aligned trace" in titles[2]
        assert all("POST − PRE" not in t for t in titles)
        cmp_indiv = individual_trace_artists(trace_cmp)
        assert cmp_indiv and all(not a.get_visible() for a in cmp_indiv)
        popup_cmp = FigurePopup(GroupSettings(QSettings(str(tmp_path / "mv_cmp_pop.ini"), QSettings.IniFormat)))
        try:
            popup_cmp.set_figure(trace_cmp, "mv_trace_cmp", "Compare movement trace")
            popup_cmp.canvas.draw()
            assert not popup_cmp.show_individuals.isChecked()
            popup_cmp.show_individuals.setChecked(True)
            assert all(a.get_visible() for a in cmp_indiv)
        finally:
            popup_cmp.invalidate()
            dispose(popup_cmp)
    finally:
        trace_cmp.clear()

    sal_bins_c = next(c for c in choices if c["kind"] == "movement_bins" and c["movement_type"] == "whisker" and c["treatment"] == "Saline")
    coc_bins_c = next(c for c in choices if c["kind"] == "movement_bins" and c["movement_type"] == "whisker" and c["treatment"] == "Cocaine")
    bins_cmp = make_figure(result, dict(kind="movement_bins_compare", first=sal_bins_c, second=coc_bins_c))
    try:
        bins_indiv = individual_trace_artists(bins_cmp)
        assert bins_indiv and all(not a.get_visible() for a in bins_indiv)
    finally:
        bins_cmp.clear()

    # Extreme hidden outlier must not stretch default Mean ± SEM Y-limits on movement comparison figures
    outlier_result = deepcopy(result)
    outlier_result["movement_groups"][coc_vm_c["index"]]["units"][0]["early"][:] = 1000.0
    coc_rate_units = outlier_result["movement_groups"][coc_rate_c["index"]]["units"]
    coc_rate_units[0]["early"] = 1000.0
    coc_rate_units.append(dict(coc_rate_units[1], unit=["M3", "2026-09-26"], mouse_id="M3"))
    outlier_result["movement_bin_groups"][coc_bins_c["index"]]["units"][0]["rate_hz"][:] = 1000.0
    for cmp_choice, check_fn in (
        (dict(kind="movement_trace_compare", first=sal_vm_c, second=coc_vm_c), lambda f: abs(f.axes[1].get_ylim()[1]) < 900.0),
        (dict(kind="movement_rate_compare", first=sal_rate_c, second=coc_rate_c), lambda f: f.axes[0].get_ylim()[1] < 900.0),
        (dict(kind="movement_bins_compare", first=sal_bins_c, second=coc_bins_c), lambda f: f.axes[0].get_ylim()[1] < 900.0),
    ):
        o_fig = make_figure(outlier_result, cmp_choice)
        try:
            assert check_fn(o_fig)
        finally:
            o_fig.clear()

    # Pupil Cocaine - Saline comparison also hides individual mice by default and scales Y to Mean ± SEM
    from unittest.mock import patch
    import sippylab_analysis.infusion_pupil_comparison as pupil_cmp_mod
    from test_infusion_pupil_comparison import row as pupil_row
    from sippylab_analysis.infusion_pupil_cleanup import PupilCleanupParameters
    extra_pairs = pupil_pairs() + [
        dict(mouse_id="M3", included=True, cocaine=pupil_row("M3"), saline=pupil_row("M3", "saline"),
             cleanup={s: asdict(PupilCleanupParameters()) for s in ("cocaine", "saline")}),
        dict(mouse_id="M4", included=True, cocaine=pupil_row("M4"), saline=pupil_row("M4", "saline"),
             cleanup={s: asdict(PupilCleanupParameters()) for s in ("cocaine", "saline")}),
    ]
    def _outlier_load(source, cancel=lambda: False, cleanup=None):
        val = 1003.0 if (source["mouse_id"] == "M1" and source["treatment"].lower() == "cocaine") else 3.0
        times = np.arange(-20, 31) / 10.0
        return dict(time_s=times, pupil_z=np.full(len(times), val), gaps=np.zeros(len(times), bool),
                    interpolated_pupil_z=np.zeros(len(times), bool), exclusion_intervals_s=[],
                    measured_onset_s=10.0, infusion_intervals_s=np.array([[0.0, 1.0]]),
                    parameters={}, outcomes=[])
    with patch.object(pupil_cmp_mod, "load_pupil_dynamics", _outlier_load), \
         patch.object(pupil_cmp_mod, "check_source", lambda s: None):
        pupil_res = analyze_pupil_pairs(extra_pairs, pupil_params())
    p_fig = pupil_comparison_figure(pupil_res, mouse_id=None)
    try:
        p_indiv = individual_trace_artists(p_fig)
        assert p_indiv and all(not a.get_visible() for a in p_indiv)
        assert p_fig.axes[0].get_ylim()[1] < 900.0
    finally:
        p_fig.clear()

    # Individual movement trace has separate stage panels (3 without follow-up, 4 with linked follow-up)
    indiv_vm_c = next(c for c in choices if c["kind"] == "movement_individual_trace" and c["movement_type"] == "whisker" and c["signal"] == "vm" and c["index"] == 1)
    indiv_fig = make_figure(result, indiv_vm_c)
    try:
        assert len(indiv_fig.axes) == 3
        assert [" ".join(ax.get_title().split()).rsplit(" (", 1)[0] for ax in indiv_fig.axes] == ["PRE", "Early (0–1.5 min)", "Late (1.5 min–end)"]
    finally:
        indiv_fig.clear()

    fu_rec = deepcopy(records[1])
    fu_rec["linked_followup"] = True
    fu_rec["metadata"] = dict(fu_rec["metadata"], session_id="R2_fu", source_recording_id="R2_fu",
                              baseline_reference=dict(role="followup", session_id="R2", elapsed_from_infusion_s=300.0))
    fu_rec["movement"]["types"]["whisker"]["periods"] = dict(followup=deepcopy(fu_rec["movement"]["types"]["whisker"]["periods"]["early"]))
    fu_result = deepcopy(result)
    fu_result["records"].append(fu_rec)
    indiv_fig_fu = make_figure(fu_result, indiv_vm_c)
    try:
        assert len(indiv_fig_fu.axes) == 4
        assert indiv_fig_fu.axes[3].get_title().startswith("Later follow-up")
    finally:
        indiv_fig_fu.clear()

    # GUI controls for Early/Late periods, Vm/LFP baseline, in-memory Apply, and multi-panel group trace hover
    win = InfusionGroupWindow(QSettings(str(tmp_path / "mv_gui.ini"), QSettings.IniFormat))
    try:
        win.analysis_ready(deepcopy(result))
        assert win.movement_post_mode.currentData() == "early_late"
        assert win.movement_early_start.isEnabled()
        assert win.movement_early_start.value() == pytest.approx(0.0)
        assert win.movement_early_end.value() == pytest.approx(1.5)
        assert win.movement_late_start.value() == pytest.approx(1.5)
        assert win.movement_late_to_end.isChecked()
        assert not win.movement_late_end.isEnabled()

        # Edit baseline to [-0.4, 0.0] and periods to Early=0..1.0 min, Late=2.0..3.0 min, then apply in memory
        win.movement_baseline_start.setValue(-0.4)
        win.movement_baseline_end.setValue(0.0)
        win.movement_early_end.setValue(1.0)
        win.movement_late_to_end.setChecked(False)
        assert win.movement_late_end.isEnabled()
        win.movement_late_start.setValue(2.0)
        win.movement_late_end.setValue(3.0)
        win.apply_movement_group_minimum()
        updated = win.results["movement"]
        assert updated["movement_parameters"]["epoch_baseline_start_s"] == pytest.approx(-0.4)
        assert updated["movement_parameters"]["epoch_baseline_end_s"] == pytest.approx(0.0)
        assert updated["movement_group_parameters"]["early_end_min"] == pytest.approx(1.0)
        assert updated["movement_group_parameters"]["late_start_min"] == pytest.approx(2.0)
        assert updated["movement_group_parameters"]["late_end_min"] == pytest.approx(3.0)
        grp_vm = next(g for g in updated["movement_groups"] if g["signal"] == "vm" and g["treatment"] == "Cocaine" and g["region"] == "DLS")
        # Removing 1..1.5 min (145 s) from Early reduces Cocaine Early events from 8 -> 5
        assert grp_vm["included_event_counts"] == [3, 5, 5]
        t_arr = np.asarray(grp_vm["time_s"], float)
        mask_new = (t_arr >= -0.4 - 1e-9) & (t_arr <= 0.0 + 1e-9)
        assert np.mean(grp_vm["early_mean"][mask_new]) == pytest.approx(0.0, abs=1e-4)

        # Switch to Entire POST mode in-memory: disables Early/Late controls even across finished(), updates plots to 2 stages
        win.movement_post_mode.setCurrentIndex(win.movement_post_mode.findData("post"))
        assert win._movement_group_dirty
        for ctrl in (win.movement_early_start, win.movement_early_end, win.movement_late_start,
                     win.movement_late_to_end, win.movement_late_end):
            assert not ctrl.isEnabled()
        win.finished()
        for ctrl in (win.movement_early_start, win.movement_early_end, win.movement_late_start,
                     win.movement_late_to_end, win.movement_late_end):
            assert not ctrl.isEnabled()
        win.apply_movement_group_minimum()
        post_updated = win.results["movement"]
        assert post_updated["movement_group_parameters"]["post_mode"] == "post"
        post_choices = figure_choices(post_updated)
        post_sal_rate = next(c for c in post_choices if c["kind"] == "movement_rate" and c["movement_type"] == "whisker" and c["treatment"] == "Saline")
        post_coc_rate = next(c for c in post_choices if c["kind"] == "movement_rate" and c["movement_type"] == "whisker" and c["treatment"] == "Cocaine")
        post_rate_cmp = make_figure(post_updated, dict(kind="movement_rate_compare", first=post_sal_rate, second=post_coc_rate))
        try:
            assert [t.get_text() for t in post_rate_cmp.axes[0].get_xticklabels()] == ["PRE", "POST"]
        finally:
            post_rate_cmp.clear()
        post_sal_vm = next(c for c in post_choices if c["kind"] == "movement_trace" and c["signal"] == "vm" and c["treatment"] == "Saline" and c["region"] == "DLS")
        post_coc_vm = next(c for c in post_choices if c["kind"] == "movement_trace" and c["signal"] == "vm" and c["treatment"] == "Cocaine" and c["region"] == "DLS")
        post_trace_cmp = make_figure(post_updated, dict(kind="movement_trace_compare", first=post_sal_vm, second=post_coc_vm))
        try:
            assert len(post_trace_cmp.axes) == 5
            assert sum(bool(getattr(ax, "_is_pvalue_strip", False)) for ax in post_trace_cmp.axes) == 2
            assert sum(bool(getattr(ax, "_is_pvalue_colorbar", False)) for ax in post_trace_cmp.axes) == 1
        finally:
            post_trace_cmp.clear()
        post_hm_cmp = make_figure(post_updated, dict(kind="movement_heatmap_compare", first=post_sal_vm, second=post_coc_vm))
        try:
            assert len(post_hm_cmp.axes) == 4
        finally:
            post_hm_cmp.clear()

        # Switch back to Separate Early / Late POST: prior Early/Late values remain intact and 3-panel plots return
        win.movement_post_mode.setCurrentIndex(win.movement_post_mode.findData("early_late"))
        assert win.movement_early_end.isEnabled() and win.movement_late_end.isEnabled()
        assert win.movement_early_end.value() == pytest.approx(1.0)
        assert win.movement_late_start.value() == pytest.approx(2.0)
        assert win.movement_late_end.value() == pytest.approx(3.0)
        win.apply_movement_group_minimum()
        updated = win.results["movement"]
        coc_vm_c = next(c for c in figure_choices(updated) if c["kind"] == "movement_trace" and c["signal"] == "vm" and c["treatment"] == "Cocaine" and c["region"] == "DLS")

        # Hover on multi-panel Movement groups trace reveals Cell and Mouse info
        popup = FigurePopup(GroupSettings(QSettings(str(tmp_path / "mv_pop.ini"), QSettings.IniFormat)))
        try:
            mv_fig = make_figure(updated, coc_vm_c)
            assert len(mv_fig.axes) == 3
            assert mv_fig.axes[1].get_title().startswith("Early (0–1 min)")
            assert mv_fig.axes[2].get_title().startswith("Late (2–3 min)")
            popup.set_figure(mv_fig, "mv_trace", "Cocaine Vm movement trace")
            popup.canvas.draw()
            assert popup.show_individuals.isChecked()
            indiv_lines = individual_trace_artists(mv_fig)
            assert indiv_lines and all(line.get_visible() for line in indiv_lines)
            ax = mv_fig.axes[0]
            x0, y0 = float(indiv_lines[0].get_xdata()[10]), float(indiv_lines[0].get_ydata()[10])
            px, py = ax.transData.transform((x0, y0))
            popup.motion(SimpleNamespace(x=px, y=py, inaxes=ax, xdata=x0, ydata=y0))
            assert popup.hover._annotation is not None
            tip = popup.hover._annotation.get_text()
            assert "Mouse: M" in tip and "Cell:" in tip
        finally:
            dispose(popup)

        # Event pre/post onset controls in Movement groups sync with Movement detection QC, preserve QC, and rebuild on apply
        assert win.movement_epoch_pre.value() == pytest.approx(1.0)
        assert win.movement_epoch_post.value() == pytest.approx(2.0)
        win.movement_epoch_pre.setValue(0.6)
        win.movement_epoch_post.setValue(1.5)
        assert win.movement_spins["epoch_pre_s"].value() == pytest.approx(0.6)
        assert win.movement_spins["epoch_post_s"].value() == pytest.approx(1.5)
        assert win._movement_group_dirty
        win.movement_spins["epoch_pre_s"].setValue(0.8)
        win.movement_spins["epoch_post_s"].setValue(2.5)
        assert win.movement_epoch_pre.value() == pytest.approx(0.8)
        assert win.movement_epoch_post.value() == pytest.approx(2.5)
        assert "movement" in win.results  # epoch pre/post edits do not discard movement QC or require re-approval

        # Applying changed pre/post extents when movement rows are selected triggers category="movement" re-analysis
        from PyQt5.QtCore import QSignalBlocker
        from PyQt5.QtWidgets import QTableWidgetItem
        with QSignalBlocker(win.table):
            win.rows = [dict(records[0]["metadata"], include_vm=False, include_lfp=False, include_ramp=False, include_movement=True)]
            win.table.setRowCount(1)
            for col, checked in enumerate((False, False, False, True)):
                item = QTableWidgetItem()
                item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
                win.table.setItem(0, col, item)
        called = []
        monkeypatch.setattr(win, "analyze", lambda category="all": called.append(category))
        win.apply_movement_group_minimum()
        assert called == ["movement"]
        win.reset_defaults()
        assert win.movement_epoch_pre.value() == pytest.approx(1.0)
        assert win.movement_epoch_post.value() == pytest.approx(2.0)
    finally:
        dispose(win)

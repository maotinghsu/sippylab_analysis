"""Tests for Fiber Photometry group analysis, comparisons, movement epochs, dual-channel, and GUI."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings, Qt

from sippylab_analysis.infusion_dataset import add_fp_session, new_dataset, save_dataset
from sippylab_analysis.infusion_fp import FPDemodParameters
from sippylab_analysis.infusion_group import category_selection_rows, read_catalog
from sippylab_analysis.infusion_group_fp import (
    FPAnalysisParameters,
    analyze_fp_datasets,
    analyze_fp_dual_channel,
    build_fp_groups,
    compare_fp_groups,
)
from sippylab_analysis.infusion_group_fp_plots import fp_movement_figure, save_fp_group_results
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_membership import GroupExclusions
from sippylab_analysis.infusion_group_movement import MovementGroupParameters, MovementParameters


def _make_fp_dataset(
    tmp_path: Path,
    mouse_id: str,
    sessions_spec: list[dict],
) -> Path:
    ds = new_dataset(
        mouse_id,
        dict(mouse_id=mouse_id, strain="C57BL/6J", genotype="D1-Cre", sex="M", date_of_birth="2026-01-01",
             acquisition_sheet=dict(path=str(tmp_path / f"{mouse_id}.xlsx"))),
    )
    rate = 100.0
    t = np.arange(int(rate * 150.0), dtype=float) / rate
    for spec in sessions_spec:
        sid = spec["session_id"]
        fp_channels = {}
        demod_red = spec.get("red_bump") is not None
        demod_green = spec.get("green_bump") is not None
        if demod_red:
            b = spec["red_bump"]
            env = 2.0 + 0.1 * np.exp(-t / 120.0) + b * ((t >= 62.0) & (t <= 110.0)) + spec.get("red_extra", np.zeros_like(t))
            fp_channels["red"] = dict(
                time_s=t, envelope=env, output_hz=rate, edge_margin_s=0.3,
                carrier_hz=531.0, lowpass_hz=10.0, acquisition_fs_hz=20000.0,
                virus=spec.get("red_virus", "GRAB-rDA3m"), brain_region=spec.get("red_region", "DMS"),
                channel=5, channel_name="FP_Red_Sig", terminal_id=4, native_unit="V",
            )
        if demod_green:
            b = spec["green_bump"]
            env = 1.5 + 0.05 * np.exp(-t / 140.0) + b * ((t >= 62.0) & (t <= 110.0)) + spec.get("green_extra", np.zeros_like(t))
            fp_channels["green"] = dict(
                time_s=t, envelope=env, output_hz=rate, edge_margin_s=0.3,
                carrier_hz=331.0, lowpass_hz=10.0, acquisition_fs_hz=20000.0,
                virus=spec.get("green_virus", "GCaMP8m"), brain_region=spec.get("green_region", "DMS"),
                channel=6, channel_name="FP_Green_Sig", terminal_id=5, native_unit="V",
            )
        has_vid = bool(spec.get("with_video", False))
        session = dict(
            metadata=dict(
                mouse_id=mouse_id,
                raw_cell_id=None,
                session_id=sid,
                recording_date="2026-10-01",
                treatment=spec["treatment"],
                dose_mg_kg=str(spec["dose"]),
                recording_mode="fp_only",
                source_recording_id=f"{mouse_id}_{sid}",
                source_pairing=dict(wavesurfer=f"{mouse_id}_{sid}.h5"),
            ),
            wavesurfer=dict(
                recording_mode="fp_only",
                sampling_rate_hz=20000.0,
                sample_count=int(20000.0 * 150.0),
                acquisition_timestamp=0.0,
            ),
            fiber_photometry=dict(channels=fp_channels, parameters=dict(red_enabled=demod_red, green_enabled=demod_green)),
            alignment=dict(
                mode="twocamera_logs_no_video" if not has_vid else "twocamera_video",
                DO2_validation=dict(review_required=False, review_accepted=False, review_note=""),
                QC_status="accepted",
            ),
            piezo=dict(available=False),
            infusions=dict(
                measured_WS=dict(
                    onset_s=np.array([60.0]),
                    offset_s=np.array([62.0]),
                    onset_samples=np.array([1200000]),
                    offset_samples=np.array([1240000]),
                    width_s=np.array([2.0]),
                ),
            ),
        )
        if has_vid:
            import pandas as pd
            n_frames = 3000
            vt = np.arange(n_frames, dtype=float) * 0.05  # 20 Hz from 0..149.95 s
            w_val = np.zeros(n_frames, dtype=float)
            # Movement onsets in PRE (20 s, 35 s), Early (75 s, 90 s -> 13 s & 28 s after 62 s offset), Late (155->no, need inside; put early 0-1.5m)
            for t0 in (20.0, 35.0, 75.0, 90.0):
                idx = int(t0 / 0.05)
                w_val[idx:idx + 4] = 5.0
            frames = pd.DataFrame(dict(frame_index=np.arange(n_frames), camera_timestamp_ns=np.arange(n_frames, dtype=np.int64) * 50_000_000, ws_time_s=vt))
            metrics = pd.DataFrame(dict(
                ws_time_s=vt,
                whisker_px=w_val,
                whisker_z=w_val,
                face_px=w_val * 0.8,
                face_z=w_val * 0.8,
                pupil_diameter_px=np.full(n_frames, 20.0),
                pupil_px=np.full(n_frames, 20.0),
                pupil_z=np.zeros(n_frames, dtype=float),
                in_ws_coverage=np.ones(n_frames, dtype=bool),
                acquisition_gap_before=np.zeros(n_frames, dtype=bool),
            ))
            tracking = pd.DataFrame(dict(x=np.zeros(n_frames)))
            base_stats = {
                k: dict(available=True, mean=0.0 if k != "pupil" else 20.0, std=1.0)
                for k in ("whisker", "face", "pupil")
            }
            session["video"] = dict(
                available=True,
                cam0=dict(frames=frames, metrics=metrics, tracking=tracking,
                          baseline_statistics=base_stats, source_paths=dict(source_video="synthetic_cam0.mp4")),
            )
        else:
            session["video"] = dict(available=False, source_folder="")
        add_fp_session(ds, sid, session)
    return save_dataset(ds, tmp_path / mouse_id)


def test_fp_group_mouse_weighting_compare_and_dual_xcorr(tmp_path):
    t = np.arange(int(100.0 * 150.0), dtype=float) / 100.0
    # Dual-channel lagged signal: green is red shifted +1.5 s (150 samples)
    burst = 0.3 * np.exp(-((t - 40.0) / 1.5) ** 2) + 0.4 * np.exp(-((t - 85.0) / 1.5) ** 2)
    burst_delayed = np.roll(burst, 150)

    p1 = _make_fp_dataset(tmp_path, "M1", [
        # Two Meth sessions in M1 (should be averaged within M1 first -> post bump mean=(0.2+0.6)/2=0.4)
        dict(session_id="S1", treatment="Meth", dose="1", red_bump=0.2, green_bump=0.1,
             red_extra=burst, green_extra=burst_delayed, with_video=True),
        dict(session_id="S2", treatment="Meth", dose="1", red_bump=0.6),
        dict(session_id="S3", treatment="Saline", dose="0", red_bump=0.05),
    ])
    p2 = _make_fp_dataset(tmp_path, "M2", [
        dict(session_id="S1", treatment="Meth", dose="1", red_bump=0.2),
        dict(session_id="S2", treatment="Saline", dose="0", red_bump=0.04),
    ])

    rows = category_selection_rows(read_catalog([p1, p2]), "fp")
    params = FPAnalysisParameters(
        bleach_model="mean", pre_start_s=-20.0, pre_end_s=0.0, post_start_s=0.0, post_end_s=45.0,
        bin_s=10.0, movement_pre_s=1.0, movement_post_s=2.0, xcorr_max_lag_s=5.0,
    )
    res = analyze_fp_datasets(rows, params, movement_group_parameters=MovementGroupParameters(min_events_per_unit_period=2))

    red_meth = next(g for g in res["groups"] if g["fp_color"] == "red" and g["treatment"] == "Meth")
    red_sal = next(g for g in res["groups"] if g["fp_color"] == "red" and g["treatment"] == "Saline")
    assert red_meth["mouse_count"] == 2 and red_meth["session_count"] == 3
    # Equal mouse weight check: M1 mean bump is +20% dFF ((0.2+0.6)/2 / 2.0 = +20%), M2 is +10% -> group mean ~15%
    m1_unit = next(u for u in red_meth["units"] if u["mouse_id"] == "M1")
    m2_unit = next(u for u in red_meth["units"] if u["mouse_id"] == "M2")
    assert m1_unit["session_count"] == 2 and m2_unit["session_count"] == 1
    assert m1_unit["post_mean"] > m2_unit["post_mean"]
    assert len(red_meth["bin_centers_s"]) > 5

    # Paired comparison (M1 and M2 shared between Meth and Saline)
    cmp_paired = compare_fp_groups(red_meth, red_sal, params)
    assert cmp_paired["paired"] is True and cmp_paired["shared_mice"] == ["M1", "M2"]
    assert np.nanmean(cmp_paired["diff_mean"][(cmp_paired["time_s"] >= 5.0) & (cmp_paired["time_s"] <= 40.0)]) > 5.0

    # Movement-aligned FP generated for M1 S1 (which has video)
    assert res["movement_groups"]
    assert any(m["movement_type"] in {"whisker", "face"} and m["periods"]["pre"]["mouse_count"] >= 1 for m in res["movement_groups"])

    # Entire POST mode in FP movement groups produces 2-period (PRE / POST) figures
    res_post = analyze_fp_datasets(
        rows, params,
        movement_group_parameters=MovementGroupParameters(min_events_per_unit_period=2, post_mode="post"),
    )
    assert res_post["movement_groups"]
    for mgrp in res_post["movement_groups"]:
        assert mgrp["periods_order"] == ["pre", "post"]
        assert set(mgrp["periods"]) == {"pre", "post"}
        fig_m = fp_movement_figure(mgrp, params)
        try:
            assert len(fig_m.axes) == 2
        finally:
            fig_m.clear()

    # Dual channel lagged xcorr on M1 S1: green shifted right (+1.5s) => red(t) ~ green(t + 1.5) -> positive lag ~ +1.5 s
    assert len(res["dual_channels"]) == 1
    dual = res["dual_channels"][0]
    assert dual["peak_r_all"] > 0.7
    assert abs(dual["peak_lag_all_s"] - 1.5) < 0.35

    # Export CSVs, HDF5, and figures
    out_dir = save_fp_group_results(res, tmp_path / "exports", save_figures=True)
    assert (out_dir / "fp_sessions_summary.csv").is_file()
    assert (out_dir / "fp_group_mouse_summary.csv").is_file()
    assert (out_dir / "fp_group_results.h5").is_file()
    assert (out_dir / "complete.json").is_file()
    assert list((out_dir / "figures").glob("*.png"))


def test_infusion_group_window_fp_category_flow(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    p1 = _make_fp_dataset(tmp_path, "M1", [
        dict(session_id="S1", treatment="Meth", dose="1", red_bump=0.25, green_bump=0.1, with_video=True),
    ])
    p2 = _make_fp_dataset(tmp_path, "M2", [
        dict(session_id="S1", treatment="Saline", dose="0", red_bump=0.05),
    ])

    win = InfusionGroupWindow(QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    try:
        rows = read_catalog([p1, p2])
        win.catalog_ready(rows)
        assert win.table.columnCount() == 18
        assert "R:GRAB-rDA3m/DMS" in win.table.item(0, 17).text()

        # Switch to Fiber photometry category
        win.show_page("fp_individual")
        assert win.active_category() == "fp"
        # Run synchronously via analyze_fp_datasets and emit result to GUI handler
        result = analyze_fp_datasets(category_selection_rows(win.rows, "fp"), win.fp_controller.parameters())
        assert result["analysis_category"] == "fp"
        win.analysis_ready(result)
        app.processEvents()

        ctrl = win.fp_controller
        assert ctrl.ind_selector.count() == 3
        assert ctrl.grp_selector.count() == 3
        assert ctrl.dual_selector.count() == 1
        assert "fp_individual" in win.figures and "fp_group" in win.figures and "fp_dual" in win.figures
        # Switch group view between continuous and bins
        ctrl.grp_view_mode.setCurrentIndex(1)
        app.processEvents()
        # Switch bleaching model invalidates fp result
        ctrl.bleach_model.setCurrentIndex(1)
        app.processEvents()
        assert "fp" not in win.results
    finally:
        win.close()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

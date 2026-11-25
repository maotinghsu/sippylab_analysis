"""Tests for multi-modal infusion_intermediate_v5 storage, streaming, no-video, Excel, and MTH175."""
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QInputDialog, QMessageBox

from sippylab_analysis.infusion_batch import read_recording_sheet
from sippylab_analysis.infusion_alignment import AlignmentParameters, build_aligned_session
from sippylab_analysis.infusion_dataset import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMAS,
    add_fp_session,
    add_session,
    load_dataset,
    new_dataset,
    save_dataset,
    summary_rows,
    validate_dataset,
)
from sippylab_analysis.infusion_fp import FPDemodParameters
from sippylab_analysis.infusion_group import category_selection_rows, read_catalog
from sippylab_analysis.infusion_group_fp import FPAnalysisParameters, analyze_fp_datasets
from sippylab_analysis.infusion_group_fp_plots import save_fp_group_results
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_gui import InfusionQC
from sippylab_analysis.infusion_intrinsic import read_behavior_recording
from sippylab_analysis.infusion_signals import has_video
from sippylab_analysis.video_session import load_session
from test_infusion_workflow import acquisition, aligned_session, dataset_for
from test_mp4_support import _write_mp4_session
from test_video_session import app, predictions


def _write_synthetic_ws_fp_h5(
    path: Path,
    *,
    fs: float = 20000.0,
    duration_s: float = 40.0,
    do3_pulses: list[tuple[float, float]] | None = None,
    do2_pulses: list[tuple[float, float]] | None = None,
) -> Path:
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=float) / fs
    vm = -0.065 + 0.002 * np.sin(2.0 * np.pi * 4.0 * t)
    lfp = 0.0005 * np.sin(2.0 * np.pi * 8.0 * t)
    do3 = np.zeros(n, dtype=float)
    for on, off in (do3_pulses or [(2.0, 2.02), (10.0, 10.02), (20.0, 20.02), (30.0, 30.02)]):
        do3[(t >= on) & (t < off)] = 5.0
    do2 = np.zeros(n, dtype=float)
    for on, off in (do2_pulses or [(15.0, 18.0)]):
        do2[(t >= on) & (t < off)] = 5.0
    fp_red = (1.5 + 0.3 * (t >= 18.0)) * np.cos(2.0 * np.pi * 531.0 * t)
    fp_green = (1.2 + 0.1 * (t >= 18.0)) * np.sin(2.0 * np.pi * 331.0 * t)

    signals_v = np.vstack([vm, lfp, do3, do2, fp_red, fp_green])
    scales = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
    # 1 mV/count-like simple linear scaling
    adc_scale = 1000.0
    raw_counts = np.round(signals_v * adc_scale).astype(np.int16)
    coeffs = np.zeros((6, 2), dtype=float)
    coeffs[:, 1] = 1.0 / adc_scale

    with h5py.File(path, "w") as f:
        hdr = f.create_group("header")
        hdr.create_dataset("AcquisitionSampleRate", data=fs)
        hdr.create_dataset("AIChannelNames", data=np.array([b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"]))
        hdr.create_dataset("AIChannelUnits", data=np.array([b"V", b"V", b"V", b"V", b"V", b"V"]))
        hdr.create_dataset("AIChannelScales", data=scales)
        hdr.create_dataset("IsAIChannelActive", data=np.ones(6, dtype=np.uint8))
        hdr.create_dataset("AIChannelDeviceNames", data=np.array([b"Dev1"] * 6))
        hdr.create_dataset("AIChannelTerminalIDs", data=np.arange(6, dtype=int))
        hdr.create_dataset("AIScalingCoefficients", data=coeffs)
        hdr.create_dataset("ClockAtRunStart", data=np.array([2026, 11, 23, 10, 0, 0.0]))
        sw = f.create_group("sweep_0001")
        sw.create_dataset("analogScans", data=raw_counts)
        sw.create_dataset("timestamp", data=0.0)
    return path


def test_streaming_behavior_reader_and_fp_v5_variants(tmp_path, app, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Synthetic ok", True))
    do3_pulses = [(2.0, 2.02), (10.0, 10.02), (20.0, 20.02), (30.0, 30.02)]
    do2_pulses = [(15.0, 18.0)]
    ws_path = _write_synthetic_ws_fp_h5(tmp_path / "MTH200_FP_0001.h5", do3_pulses=do3_pulses, do2_pulses=do2_pulses)

    # Create TwoCamera logs folder WITHOUT video
    log_dir = tmp_path / "MTH200_Meth0100_2026-11-23T10-00-00"
    log_dir.mkdir()
    pd.DataFrame({"rising_host_elapsed_s": [p[0] for p in do3_pulses], "falling_host_elapsed_s": [p[1] for p in do3_pulses]}).to_csv(log_dir / "DO3Pulses.csv", index=False)
    pd.DataFrame({"rising_host_elapsed_s": [p[0] for p in do2_pulses], "falling_host_elapsed_s": [p[1] for p in do2_pulses]}).to_csv(log_dir / "DO2Pulses.csv", index=False)
    pd.DataFrame({"harp_elapsed_s": np.linspace(1.0, 35.0, 350), "voltage_v": np.zeros(350)}).to_csv(log_dir / "PiezoTrace.csv", index=False)

    # 1. FP-only without video (stream-read skips Vm/LFP!)
    fp_cfg = FPDemodParameters(red_enabled=True, red_virus="GRAB-rDA3m", red_region=" rsp ")
    rec = read_behavior_recording(ws_path, include_vm=False, include_lfp=False, fp_params=fp_cfg, require_do3=True, require_do2=False)
    sweep = next(iter(rec["sweeps"].values()))
    assert "vm_mV" not in sweep and "lfp_uV" not in sweep
    assert sweep["recording_mode"] == "fp_only"
    assert sweep["fiber_photometry"]["channels"]["red"]["brain_region"] == "RSC"

    aligned_novid = build_aligned_session(
        None, None, sweep, None,
        dict(mouse_id="MTH200", raw_cell_id=None, session_id="S_fp_only",
             recording_date="2026-11-23", treatment="Meth", dose_mg_kg="1",
             source_pairing=dict(wavesurfer=str(ws_path))),
        session_folder=log_dir,
    )
    aligned_novid["alignment"]["QC_status"] = "accepted"
    assert not has_video(aligned_novid)
    assert aligned_novid["piezo"]["available"] is True

    # Inspect headless InfusionQC trace-only layout (no video)
    qc = InfusionQC(aligned_novid, allow_accept=True)
    try:
        assert not qc._has_video
        assert "fp_red" in qc.plots
        qc.trim_editor.set_selection(5.0, 7.0)
        qc.trim_editor.reason.setText("Movement artifact")
        qc.trim_editor.scope.setCurrentIndex(max(0, qc.trim_editor.scope.findData("fp_red")))
        qc.trim_editor.add_interval()
        assert qc.trim_editor.apply()
        qc.accept_qc()
    finally:
        qc.close()
        qc.deleteLater()

    # 2. WS-only (no TwoCamera folder at all)
    rec_ws = read_behavior_recording(
        ws_path, include_vm=False, include_lfp=True,
        fp_params=FPDemodParameters(red_enabled=True, red_virus="rDA", red_region="DMS",
                                   green_enabled=True, green_virus="GCaMP", green_region="DLS"),
        require_do3=False, require_do2=False,
    )
    sweep_ws = next(iter(rec_ws["sweeps"].values()))
    assert "lfp_uV" in sweep_ws and "vm_mV" not in sweep_ws
    aligned_ws = build_aligned_session(
        None, None, sweep_ws, None,
        dict(mouse_id="MTH200", raw_cell_id=None, session_id="S_lfp_fp_wsonly",
             recording_date="2026-11-23", treatment="Meth", dose_mg_kg="1", lfp_region="DMS",
             source_recording_id="MTH200_FP_0002",
             source_pairing=dict(wavesurfer=str(ws_path))),
        session_folder=None,
    )
    aligned_ws["alignment"]["QC_status"] = "accepted"
    assert aligned_ws["alignment"]["mode"] == "wavesurfer_only"

    # 3. Save & reload both in v5 dataset; assert unused Vm/LFP omitted and virus/region persisted
    ds = new_dataset("MTH200", dict(mouse_id="MTH200", acquisition_sheet=dict(path=str(tmp_path / "sheet.xlsx"))))
    add_fp_session(ds, "S_fp_only", aligned_novid)
    add_fp_session(ds, "S_lfp_fp_wsonly", aligned_ws)
    saved = save_dataset(ds, tmp_path / "out")

    assert SCHEMA_VERSION == "infusion_intermediate_v5"
    with h5py.File(saved, "r") as handle:
        assert handle.attrs["schema_version"] == "infusion_intermediate_v5"
        assert "vm_mV" not in handle["fp_sessions/S_fp_only/wavesurfer"]
        assert "lfp_uV" not in handle["fp_sessions/S_fp_only/wavesurfer"]
        assert "lfp_uV" in handle["fp_sessions/S_lfp_fp_wsonly/wavesurfer"]
        assert "vm_mV" not in handle["fp_sessions/S_lfp_fp_wsonly/wavesurfer"]

    reloaded = load_dataset(saved)
    validate_dataset(reloaded)
    assert summary_rows(reloaded) == []
    import csv
    with (saved.parent / "session_summary.csv").open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    fp_row = next(r for r in csv_rows if r["session_id"] == "S_fp_only")
    assert fp_row["fp_red_virus"] == "GRAB-rDA3m" and fp_row["fp_red_region"] == "RSC"
    assert fp_row["has_video"] == "False"

    catalog = read_catalog([saved])
    assert len(catalog) == 2
    assert all(r["include_fp"] and not r["include_vm"] and not r["include_movement"] for r in catalog)


def test_excel_sheet_reads_brain_region_fp_and_v4_compat(acquisition, tmp_path):
    xlsx = tmp_path / "MTH200_Recording.xlsx"
    pd.DataFrame([{
        "Mouse Name": "MTH200",
        "Date": "2026-11-23",
        "Brain Region_Vm": "DLS",
        "Brain Region_LFP": "RSC",
        "Brain Region_FP": "DMS",
        "Treatment": "Meth",
        "Dose(mg/kg)": 1.0,
    }]).to_excel(xlsx, sheet_name="Information", index=False)
    sheet = read_recording_sheet(xlsx)
    assert sheet[0]["values"]["fp_region_default"] == "DMS"
    assert sheet[0]["values"]["lfp_region_default"] == "RSC"
    assert sheet[0]["values"]["whole_cell_region_default"] == "DLS"

    # Backward compatibility check for v1..v4 schemas in SUPPORTED_SCHEMAS and catalog load
    assert {"infusion_intermediate_v1", "infusion_intermediate_v2", "infusion_intermediate_v3", "infusion_intermediate_v4", "infusion_intermediate_v5"} == set(SUPPORTED_SCHEMAS)
    ds_v4 = dataset_for(aligned_session(acquisition))
    p_v4 = save_dataset(ds_v4, tmp_path / "v4_compat")
    with h5py.File(p_v4, "r+") as h:
        h.attrs["schema_version"] = "infusion_intermediate_v4"
        h["metadata/schema_version"][()] = "infusion_intermediate_v4".encode("utf-8")
    loaded_v4 = load_dataset(p_v4)
    assert loaded_v4["metadata"]["schema_version"] == "infusion_intermediate_v4"
    assert read_catalog([p_v4])[0]["schema"] == "infusion_intermediate_v4"


def test_real_data_mth175_readonly_end_to_end(tmp_path, app):
    root = Path(r"C:\Agents\example\MTH175")
    if not root.is_dir():
        pytest.skip("C:\\Agents\\example\\MTH175 example folder not present")

    def _snapshot(base: Path):
        return {
            str(p.relative_to(base)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(base.rglob("*")) if p.is_file()
        }

    pre_snap = _snapshot(root)

    xlsx_path = next(root.glob("*.xlsx"))
    ws_path = next(root.glob("*.h5"))
    folder_path = next(p for p in root.iterdir() if p.is_dir())

    sheet = read_recording_sheet(xlsx_path)
    fp_region = sheet[0]["values"].get("fp_region_default", "DMS")
    assert fp_region == "DMS"

    fp_cfg = FPDemodParameters(red_enabled=True, red_channel=5, red_carrier_hz=531.0,
                               red_virus="GRAB-rDA3m", red_region=fp_region, green_enabled=False)
    rec = read_behavior_recording(ws_path, include_vm=False, include_lfp=False,
                                  fp_params=fp_cfg, require_do3=True, require_do2=True)
    sweep = next(iter(rec["sweeps"].values()))
    assert sweep["recording_mode"] == "fp_only"
    assert "vm_mV" not in sweep and "lfp_uV" not in sweep

    aligned = build_aligned_session(
        None, None, sweep, None,
        dict(mouse_id="MTH175", raw_cell_id=None, session_id=folder_path.name,
             recording_date="2026-11-23", treatment="Meth", dose_mg_kg="1",
             source_recording_id=ws_path.stem,
             source_pairing=dict(wavesurfer=str(ws_path), session_folder=str(folder_path))),
        parameters=AlignmentParameters(),
        session_folder=folder_path,
    )
    assert aligned["alignment"]["DO3_matches"]["matched_count"] == 361
    assert len(aligned["infusions"]["measured_WS"]["onset_s"]) == 1
    assert aligned["infusions"]["measured_WS"]["onset_s"][0] == pytest.approx(906.5214, abs=0.2)
    assert not has_video(aligned)
    aligned["alignment"]["QC_status"] = "accepted"

    ds = new_dataset("MTH175", dict(mouse_id="MTH175", acquisition_sheet=dict(path=str(xlsx_path))))
    add_fp_session(ds, folder_path.name, aligned)
    saved = save_dataset(ds, tmp_path / "mth175_v5")
    with h5py.File(saved, "r") as handle:
        assert handle.attrs["schema_version"] == "infusion_intermediate_v5"
        assert "vm_mV" not in handle[f"fp_sessions/{folder_path.name}/wavesurfer"]
        assert "lfp_uV" not in handle[f"fp_sessions/{folder_path.name}/wavesurfer"]

    rows = category_selection_rows(read_catalog([saved]), "fp")
    win = InfusionGroupWindow(QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    try:
        win.catalog_ready(rows)
        win.show_page("fp_individual")
        for bleach_model in ("exp2_offset", "linear", "mean"):
            idx = win.fp_controller.bleach_model.findData(bleach_model)
            win.fp_controller.bleach_model.setCurrentIndex(idx)
            app.processEvents()
            res = analyze_fp_datasets(category_selection_rows(win.rows, "fp"), win.fp_controller.parameters())
            win.analysis_ready(res)
            app.processEvents()
            assert len(res["records"]) == 1
            assert np.any(np.isfinite(res["records"][0]["values"]))
        out_dir = save_fp_group_results(res, tmp_path / "mth175_exports", save_figures=True)
        assert (out_dir / "fp_sessions_summary.csv").is_file()
        assert list((out_dir / "figures").glob("*.png"))
    finally:
        win.close()
        win.deleteLater()

    assert _snapshot(root) == pre_snap

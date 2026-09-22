"""Render temporary exclusion examples using existing real data, without DLC.

Only PNG diagnostic artifacts are written. No exclusions are accepted and no
numerical dataset, acquisition, labels, or model weights are overwritten.
"""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lstsq
lstsq(np.eye(2), np.ones(2))  # Workstation: initialize LAPACK before OpenCV.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication
from sippylab_analysis.infusion_alignment import build_aligned_session
from sippylab_analysis.infusion_gui import InfusionQC
from sippylab_analysis.infusion_intrinsic import read_recording
from sippylab_analysis.video_session import load_session, validate_tracking
from sippylab_analysis.video_storage import read_json


def main():
    cache = Path(r"C:\DLC\VideoCache\Cocaine\10mg_kg\2026-09-14_MTH146")
    video = cache / "source/run_001/MTH146_Cocaine10_2026-09-14T15-03-20_cam0.avi"
    tracking_path = cache / "tracking/run_001/cleaned.h5"
    recording = Path(r"C:\CodexWorkspace\example\Data\MTH146_4_0042.h5")
    # This pre-infusion-workflow cache predates DO3 sidecar copying. Read the
    # explicitly paired acquisition's sync CSV, without changing the cache.
    source_folder = Path(r"C:\CodexWorkspace\example\Videos\WithWavesurfer\MTH146_Cocaine10_2026-09-14T15-03-20")
    sync_path = source_folder / "DO3Pulses.csv"
    sources = [video, tracking_path, recording, sync_path, *video.parent.glob("*.csv")]
    stamps = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in sources}
    print("Reading existing WS, local cam0, and cleaned DLC (no inference/training)…", flush=True)
    ws = next(iter(read_recording(recording, "behavior")["sweeps"].values()))
    native = load_session(video, log=print)
    tracking = validate_tracking(tracking_path, native)
    pd.testing.assert_frame_equal(native.frames, pd.read_csv(source_folder / "VideoTimestamps_cam0.csv"))
    pd.testing.assert_frame_equal(native.piezo, pd.read_csv(source_folder / "PiezoTrace.csv"))
    session = build_aligned_session(native, tracking, ws, pd.read_csv(sync_path),
        dict(validation_only=True), tracking_metadata=read_json(tracking_path.parent / "complete.json"))
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase().families():
        import matplotlib
        QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
        app.setFont(QFont("DejaVu Sans", 10))
    output = Path(".validation_infusion_trim_views_01")
    output.mkdir(exist_ok=True)
    qc = InfusionQC(session, allow_accept=True)
    qc.resize(1800, 1040)
    qc.show()
    qc.edit_exclusions_button.setChecked(True)
    app.processEvents()
    onset = float(session["infusions"]["measured_WS"]["onset_s"][0])
    editor = qc.trim_editor
    editor.reason.setText("Validation demo ONLY: cell instability")
    editor.set_selection(onset + 5, onset + 15)
    editor.add_interval()
    editor.scope.setCurrentIndex(editor.scope.findData("all"))
    editor.reason.setText("Validation demo ONLY: common artifact")
    editor.set_selection(onset - 3, onset - 2)
    editor.add_interval()
    assert editor.apply()
    qc.plots["pupil"].setXRange(onset - 5, onset + 20, padding=0)
    qc.seek(int(np.searchsorted(qc.times, onset + 8)))
    app.processEvents()
    assert qc.grab().save(str(output / "exclusion_editor.png"))
    editor.raw_overlay.setChecked(True)
    qc.units.setCurrentIndex(1)
    editor.select_region.setChecked(True)
    app.processEvents()
    assert qc.grab().save(str(output / "raw_overlay_selection.png"))
    analysis = session["analysis_data"]
    for name, counts in analysis["sample_counts"].items():
        print(name, counts, flush=True)
    print("Pre-first-infusion baseline:", analysis["baseline_statistics"]["pupil"], flush=True)
    assert np.isfinite(session["wavesurfer"]["vm_mV"]).any()
    assert session["alignment"]["QC_status"] != "accepted"
    assert len(tracking) == 72008
    qc.close()
    qc.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in sources} == stamps
    print(f"Raw sources unchanged. Validation-only PNGs: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

"""Read-only real-example validation; no inference, training, or dataset approval.

Optionally renders full-recording QC from explicitly selected existing tracking.
Run from the package root in the analysis environment, e.g.:
  python tests/infusion_example_smoke.py --render-qc
Images are diagnostic artifacts, not human-approved scientific results.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lstsq
if sys.platform == "win32":
    lstsq(np.eye(2), np.ones(2))  # Same SciPy-before-OpenCV initialization as GUI.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pandas as pd

from sippylab_analysis.infusion_dataset import prepare_cell, prepare_ramps
from sippylab_analysis.infusion_intrinsic import read_recording
from sippylab_analysis.infusion_alignment import align_clocks, build_aligned_session
from sippylab_analysis.video_session import load_session, validate_tracking
from sippylab_analysis.video_storage import read_json, video_identity


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--render-qc", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(r"C:\CodexWorkspace\example\Data"))
    parser.add_argument("--videos", type=Path, default=Path(r"C:\CodexWorkspace\example\Videos\WithWavesurfer"))
    parser.add_argument("--tracking", type=Path, default=Path(r"C:\DLC\VideoCache\Cocaine\10mg_kg\2026-09-14_MTH146\tracking\run_001\cleaned.h5"))
    parser.add_argument("--local-video", type=Path, default=Path(r"C:\DLC\VideoCache\Cocaine\10mg_kg\2026-09-14_MTH146\source\run_001\MTH146_Cocaine10_2026-09-14T15-03-20_cam0.avi"))
    args = parser.parse_args()
    for cell, char, opto, pre, behavior, post, folder in (
        ("3", "0001-0031", "0032-0036", "0037-0039", "0040", "0041-0043", "MTH146_Saline_2026-09-14T14-14-08"),
        ("4", "0001-0033", "0034-0038", "0039-0041", "0042", "0043-0045", "MTH146_Cocaine10_2026-09-14T15-03-20"),
    ):
        def path(suffix):
            return args.data / f"MTH146_{cell}_{suffix}.h5"
        data = prepare_cell("MTH146", cell, "MSN", {}, [path(char)], [path(opto)])
        resistance = data["intrinsic_properties"]["membrane_resistance"]
        print(f"Cell {cell}: R={resistance['mean_MOhm']:.6f} MOhm, {resistance['valid_level_count']}/8 levels", flush=True)
        for period, suffix in (("pre", pre), ("post", post)):
            ramps = prepare_ramps([path(suffix)], "MTH146", cell)
            print(f"  {period}: {ramps['mean_pA']:.6f} pA, {ramps['valid_count']}/3 sweeps", flush=True)
            for key, sweep in ramps["sweeps"].items():
                print(f"    {key}: threshold={sweep['threshold_sample']}, current={sweep['rheobase_pA']:.6f} pA, accepted={sweep['accepted']}", flush=True)
        ws = next(iter(read_recording(path(behavior), "behavior")["sweeps"].values()))
        source = args.videos / folder
        frames = pd.read_csv(source / "VideoTimestamps_cam0.csv")
        piezo = pd.read_csv(source / "PiezoTrace.csv")
        do3, do2 = pd.read_csv(source / "DO3Pulses.csv"), pd.read_csv(source / "DO2Pulses.csv")
        alignment = align_clocks(ws, frames, piezo, do3, do2)
        matches = alignment["DO3_matches"]
        print(f"  DO3: {matches['inlier_count']}/{matches['matched_count']}, RMS={1000*matches['accepted_rms_s']:.6f} ms", flush=True)
        print(f"  DO2 max={1000*alignment['DO2_validation']['max_abs_residual_s']:.6f} ms; review_required={alignment['DO2_validation']['review_required']}", flush=True)
        if cell == "4" and args.render_qc:
            metadata = read_json(args.tracking.parent / "complete.json")
            expected = metadata["video_identity"]
            for video in (args.local_video, source / f"{folder}_cam0.avi"):
                identity = video_identity(video)
                assert identity["size"] == expected["size"] and identity["edge_sha256"] == expected["edge_sha256"]
            video_session = load_session(args.local_video, log=print)
            pd.testing.assert_frame_equal(video_session.frames, frames)
            pd.testing.assert_frame_equal(video_session.piezo, piezo)
            tracking = validate_tracking(args.tracking, video_session)
            session = build_aligned_session(video_session, tracking, ws, do3,
                                            dict(validation_only=True), tracking_metadata=metadata)
            from PyQt5.QtWidgets import QApplication
            from PyQt5.QtGui import QFont, QFontDatabase
            from sippylab_analysis.infusion_gui import InfusionQC, IntrinsicQC
            from sippylab_analysis.infusion_dataset import flatten_sweeps
            app = QApplication.instance() or QApplication([])
            if not QFontDatabase().families():
                import matplotlib
                QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
                app.setFont(QFont("DejaVu Sans", 10))
            output = Path(".validation_infusion_real")
            output.mkdir(exist_ok=True)
            qc = InfusionQC(session)
            qc.show()
            app.processEvents()
            onset = session["infusions"]["measured_WS"]["onset_s"][0]
            qc.seek(int(np.searchsorted(qc.times, onset)))
            qc.plots["pupil"].setXRange(onset-10, onset+15, padding=0)
            app.processEvents()
            assert qc.grab().save(str(output / "combined_qc.png"))
            qc.close()
            preview = IntrinsicQC(flatten_sweeps(data["characterization"]["recordings"]), "resistance")
            preview.show()
            app.processEvents()
            assert preview.grab().save(str(output / "msn_resistance_qc.png"))
            preview.close()
            print(f"  Full video/tracking QC validated: {len(tracking):,} frames. Screenshots: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

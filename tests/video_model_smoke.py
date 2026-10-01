"""Opt-in real-model validation; creates a short clip in a NEW test directory.

Run in ephys_behavior_analysis with --video SOURCE --output NEW_DIRECTORY.
This is a smoke test, not an analysis of the full source recording. No ROI
restrictions are used here; interactive production runs collect the user's ROIs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import pandas as pd
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont, QFontDatabase
from sippylab_analysis.video_session import (
    atomic_json, load_session, validate_tracking, analyze_session, save_result, RISE, FALL,
)
from sippylab_analysis.video_gui import VideoQC
from sippylab_analysis.video_storage import (
    parse_recording_info, stage_recording, reserve_session_folder, reserve_run, publish_tracking,
)
from dataclasses import asdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--cache-root", type=Path, help="Defaults to a cache inside this test's output directory")
    parser.add_argument("--config", type=Path, help="Current trained DLC project config.yaml")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    clip = args.output / "ModelSmoke_cam0.avi"
    capture = cv2.VideoCapture(str(args.video))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), capture.get(cv2.CAP_PROP_FPS), (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not create smoke-test clip")
    for _ in range(args.frames):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError("Source ended before requested frame count")
        writer.write(image)
    capture.release()
    writer.release()
    frames = pd.read_csv(args.video.parent / "VideoTimestamps_cam0.csv", nrows=args.frames)
    frames.to_csv(args.output / "VideoTimestamps_cam0.csv", index=False)
    # Retain real pulse timing: the clip is entirely pre-infusion.
    pd.read_csv(args.video.parent / "DO2Pulses.csv").to_csv(args.output / "DO2Pulses.csv", index=False)
    piezo = pd.read_csv(args.video.parent / "PiezoTrace.csv")
    piezo = piezo[(piezo.harp_elapsed_s >= frames.host_elapsed_s.iloc[0]) &
                  (piezo.harp_elapsed_s <= frames.host_elapsed_s.iloc[-1])]
    piezo.to_csv(args.output / "PiezoTrace.csv", index=False)
    info = parse_recording_info(args.video.parent.name)
    cache_root = args.cache_root or args.output / "cache"
    local_video, cache, source_identity = stage_recording(clip, cache_root, info, log=print)
    session = load_session(local_video, log=print, source_identity=source_identity,
                           cache_dir=cache, recording_info=asdict(info))
    durable_output = reserve_session_folder(args.output / "results", info, source_identity)
    request = args.output / "request.json"
    destination = reserve_run(cache / "tracking")
    request_data = dict(video=str(local_video), destination=str(destination), cache_dir=str(cache),
                        bounds={}, frames=args.frames, video_identity=session.identity)
    if args.config:
        request_data["config"] = str(args.config.resolve())
    atomic_json(request, request_data)
    root = Path(__file__).resolve().parents[1]
    python = Path(sys.prefix).parent / "DEEPLABCUT" / "python.exe"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with (args.output / "worker.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(python), "-u", str(root / "run_video_tracking.py"), str(request.resolve())],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if completed.returncode:
        raise RuntimeError((args.output / "worker.log").read_text(encoding="utf-8"))
    tracking_path, metadata = publish_tracking(destination, durable_output, log=print)
    tracking = validate_tracking(tracking_path, session)
    result = analyze_session(session, tracking)
    save_result(result, durable_output, tracking_path, metadata)
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase().families():
        import matplotlib
        QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
        app.setFont(QFont("DejaVu Sans", 10))
    qc = VideoQC(result)
    qc.show()
    app.processEvents()
    qc.seek(args.frames // 2)
    app.processEvents()
    qc.grab().save(str(args.output / "qc.png"))
    qc.close()
    print(f"REAL MODEL SMOKE PASSED: {args.frames} frames; scorer {metadata['scorer']}; {args.output}")


if __name__ == "__main__":
    main()

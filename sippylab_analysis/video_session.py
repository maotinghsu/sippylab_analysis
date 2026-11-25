"""Standalone cam0 infusion analysis. All times are recorded session seconds.

This path deliberately does not synthesize a WaveSurfer clock or resample video.
"""
from dataclasses import dataclass, field
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from .dlc_kinematics import (compute_pupil_diameter, PUPIL_CLOSE_P,
                             PUPIL_MIN_OPEN_POINTS, PUPIL_CLOSE_MIN_FRAMES,
                             PUPIL_AXIS_RATIO_THRESH)
from .video_storage import atomic_json, read_json, video_identity, reserve_run, check_cancel, is_cam0_video

BODY_PARTS = ("Pupil_up", "Pupil_down", "Pupil_left", "Pupil_right",
              "face_1", "face_2", "face_3", "Whisker_1")
RISE = "rising_host_elapsed_s"
FALL = "falling_host_elapsed_s"


@dataclass
class VideoSession:
    video: Path
    frames: pd.DataFrame
    piezo: pd.DataFrame
    infusions: pd.DataFrame
    report: dict
    identity: dict
    source_video: Path = None
    cache_dir: Path = None
    recording_info: dict = field(default_factory=dict)
    local_identity: dict = field(default_factory=dict)


@dataclass
class VideoResult:
    session: VideoSession
    tracking: pd.DataFrame
    metrics: pd.DataFrame
    piezo: pd.DataFrame
    baseline: dict
    pupil_settings: dict
    output: Path = None


def _read_csv(path, columns):
    data = pd.read_csv(path)
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
    for col in columns:
        data[col] = pd.to_numeric(data[col], errors="raise")
    return data


def _ordered(values, label):
    values = np.asarray(values)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{label}: timestamps must be nonempty and finite.")
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"{label}: timestamps must be strictly increasing; no rows were reordered.")


def interval_report(values, gap_factor=1.5):
    values = np.asarray(values, dtype=float)
    delta = np.diff(values)
    if not len(delta):
        return dict(count=len(values), median_interval_s=None, max_interval_s=None,
                    gaps=[])
    median = float(np.median(delta))
    gaps = [dict(after_row=int(i), start_s=float(values[i]),
                 end_s=float(values[i + 1]), interval_s=float(delta[i]),
                 estimated_missing=max(1, int(round(delta[i] / median)) - 1))
            for i in np.flatnonzero(delta > gap_factor * median)]
    return dict(count=len(values), median_interval_s=median,
                max_interval_s=float(delta.max()), gaps=gaps)


def _read_harp_csv(path, columns, label):
    """Remove only exact replayed rows, retaining native values and source lines.

    Harp serial logs can repeat a block of already recorded messages. Every
    column must match an earlier row, and the remaining clock must be strictly
    increasing. Conflicting samples, unique out-of-order samples and clock
    resets are errors; never sort rows or infer replacement timestamps.
    """
    source = _read_csv(path, columns)
    if not len(source):
        return source, None
    duplicate = source.duplicated(keep="first").to_numpy()
    samples = source.loc[~duplicate].copy()
    times = samples.harp_elapsed_s.to_numpy()
    source_lines = np.flatnonzero(~duplicate) + 2  # CSV header is line 1.
    try:
        _ordered(times, label)
    except ValueError as error:
        bad = np.flatnonzero(np.diff(times) <= 0)
        detail = ""
        if len(bad):
            i = bad[0]
            detail = (f" First unresolved CSV lines {source_lines[i]} and {source_lines[i + 1]}: "
                      f"{times[i]:.9g} -> {times[i + 1]:.9g} s.")
        raise ValueError(f"{path}: {error}{detail} "
                         "Only exact duplicate rows can be skipped automatically; "
                         "review the source recording for conflicting samples or a clock reset.") from error
    audit = interval_report(times)
    audit.update(source_count=len(source), removed_duplicate_count=int(duplicate.sum()),
                 duplicate_csv_line_ranges=[])
    if duplicate.any():
        # Record both copies' original CSV lines so every omitted row can be
        # recovered from its retained identical row without embedding a raw copy.
        duplicate_lines = np.flatnonzero(duplicate) + 2
        retained_lines = source_lines[pd.Index(times).get_indexer(source.loc[duplicate, "harp_elapsed_s"])]
        starts = np.r_[0, np.flatnonzero((np.diff(duplicate_lines) != 1)
                                        | (np.diff(retained_lines) != 1)) + 1]
        stops = np.r_[starts[1:], len(duplicate_lines)]
        audit["duplicate_csv_line_ranges"] = [
            dict(first_csv_line=int(duplicate_lines[start]), last_csv_line=int(duplicate_lines[stop - 1]),
                 retained_first_csv_line=int(retained_lines[start]),
                 retained_last_csv_line=int(retained_lines[stop - 1]))
            for start, stop in zip(starts, stops)]
        samples["source_csv_line"] = source_lines
        audit.update(source_path=str(path), duplicate_policy="Exact full-row match; first occurrence retained",
                     duplicate_warning=(f"{Path(path).name}: skipped {int(duplicate.sum()):,} exact duplicate Harp rows "
                                        "in memory; retained first occurrences and recorded the source CSV lines. "
                                        "Source file and recorded timestamps are unchanged."))
    return samples.reset_index(drop=True), audit


def load_session(video, log=lambda message: None, cancel=lambda: False,
                 source_identity=None, cache_dir=None, recording_info=None):
    """Decode local video using local sidecars, retaining original source identity."""
    video = Path(video).resolve()
    if not is_cam0_video(video):
        raise ValueError("Select a *_cam0.avi or *_cam0.mp4 video.")
    folder = video.parent
    identity = video_identity(video)
    frames = _read_csv(folder / "VideoTimestamps_cam0.csv",
                       ["host_elapsed_s", "camera_timestamp_ns"])
    frame_index_source = "recorded" if "frame_index" in frames else "row_order"
    if frame_index_source == "recorded":
        frames["frame_index"] = pd.to_numeric(frames.frame_index, errors="raise")
    else:
        # An omitted frame_index means saved-frame row order, not acquisition
        # continuity. Only the camera hardware clock can diagnose missed frames.
        frames.insert(0, "frame_index", np.arange(len(frames), dtype=np.int64))
        log("VideoTimestamps_cam0.csv has no frame_index; using saved-frame row order.")
    if not np.array_equal(frames.frame_index.to_numpy(), np.arange(len(frames))):
        raise ValueError("VideoTimestamps_cam0.csv: frame_index must be consecutive from 0.")
    _ordered(frames.host_elapsed_s, "Video host clock")
    _ordered(frames.camera_timestamp_ns, "Camera clock")
    # Only the camera hardware clock determines potential missing acquisitions.
    # Subtract origin in integer nanoseconds before conversion to preserve precision.
    camera_s = (frames.camera_timestamp_ns - frames.camera_timestamp_ns.iloc[0]).to_numpy() / 1e9
    camera = interval_report(camera_s)
    camera["timestamp_column"] = "camera_timestamp_ns"
    camera["frame_index_source"] = frame_index_source
    # PC intervals are reported as jitter diagnostics, never as missing frames.
    host = interval_report(frames.host_elapsed_s)
    host["long_interval_count"] = len(host.pop("gaps"))
    for gap in camera["gaps"]:
        i = gap["after_row"]
        # Map the already-detected frame pair to the existing session display axis.
        # These PC timestamps do not affect gap detection or the missing-frame estimate.
        gap.update(host_start_s=float(frames.host_elapsed_s.iloc[i]),
                   host_end_s=float(frames.host_elapsed_s.iloc[i + 1]))
    check_cancel(cancel)
    piezo_path = folder / "PiezoTrace.csv"
    piezo, piezo_audit = (_read_harp_csv(piezo_path, ["harp_elapsed_s", "voltage_v"], "Piezo clock")
                         if piezo_path.exists() else
                         (pd.DataFrame(columns=["harp_elapsed_s", "voltage_v"]), None))
    pulse_path = folder / "DO2Pulses.csv"
    infusions = (_read_csv(pulse_path, [RISE, FALL]) if pulse_path.exists()
                 else pd.DataFrame(columns=[RISE, FALL]))
    if len(infusions):
        if not np.isfinite(infusions[[RISE, FALL]].to_numpy()).all():
            raise ValueError("DO2Pulses.csv contains missing/nonfinite pulse edges.")
        if np.any(infusions[FALL] <= infusions[RISE]):
            raise ValueError("DO2Pulses.csv: falling edges must follow rising edges.")
        infusions = infusions.sort_values(RISE).reset_index(drop=True)
    pulse_audit = None
    camera_pulses = folder / "CameraPulses_cam0.csv"
    if camera_pulses.exists():
        pulses, pulse_audit = _read_harp_csv(camera_pulses, ["harp_elapsed_s"], "Camera pulse clock")
        if len(pulses):
            if "pulse_index" in pulses:
                pulses["pulse_index"] = pd.to_numeric(pulses.pulse_index, errors="raise")
                pulse_audit["index_discontinuities"] = int(np.sum(np.diff(pulses.pulse_index) != 1))
            else:
                # A missing index cannot establish whether pulses were skipped.
                pulse_audit["index_discontinuities"] = None
    replay_warnings = [audit["duplicate_warning"] for audit in (piezo_audit, pulse_audit)
                       if audit and audit.get("removed_duplicate_count")]
    for warning in replay_warnings:
        log(warning)
    log("Decoding every cam0 frame to verify video/timestamp correspondence...")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video}")
    header_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    header_fps = float(cap.get(cv2.CAP_PROP_FPS))
    decoded = 0
    try:
        while True:
            check_cancel(cancel)
            ok, image = cap.read()
            if not ok:
                break
            decoded += 1
            if decoded % 20000 == 0:
                log(f"Decoded {decoded:,} / {len(frames):,} frames")
    finally:
        cap.release()
    if decoded != len(frames):
        raise ValueError(f"Frame mismatch: decoded {decoded:,}, timestamps {len(frames):,}, "
                         f"Video header {header_count:,}. Analysis stopped; no truncation applied.")
    if video_identity(video) != identity:
        raise ValueError("The source video changed during validation. Stop acquisition before analyzing.")
    warnings = list(replay_warnings)
    missing = sum(g["estimated_missing"] for g in camera["gaps"])
    if missing:
        warnings.append(f"Camera clock: {len(camera['gaps'])} gaps consistent with {missing} "
                        "missing acquisition frames (estimate, not a saved-frame mismatch).")
    if header_count != decoded:
        warnings.append(f"Video header reports {header_count} frames; actual decode has {decoded}.")
    if pulse_audit and pulse_audit["count"] != decoded:
        warnings.append(f"Camera pulses: {pulse_audit['count']}; saved frames: {decoded}. "
                        "Pulse-count differences alone do not identify dropped frames.")
    if not len(piezo):
        warnings.append("Piezo trace is absent or empty.")
    elif piezo_audit["gaps"]:
        warnings.append(f"Piezo clock: {len(piezo_audit['gaps'])} sample gaps.")
    if not len(infusions):
        warnings.append("No DO2 infusion onset: baseline normalization is unavailable.")
    summary = read_json(folder / "recording_summary.json", {})
    acquisition = summary.get("cameras", {}).get("0", {})
    if missing and acquisition.get("dropped") == 0:
        warnings.append("Recording summary reports zero drops despite camera-clock gaps.")
    for field in ("saved", "captured"):
        if acquisition.get(field) is not None and acquisition[field] != decoded:
            warnings.append(f"Recording summary {field}={acquisition[field]}, decoded={decoded}.")
    report = dict(decoded_frames=decoded, timestamp_rows=len(frames),
                  header_frames=header_count, header_fps=header_fps,
                  camera=camera, host=host, camera_pulses=pulse_audit,
                  piezo=piezo_audit, acquisition=acquisition, warnings=warnings,
                  timebase="Recorded session elapsed seconds; piezo shares session zero.")
    log(f"Verified {decoded:,} frames. Estimated missing acquisition frames: {missing}.")
    for warning in warnings:
        if warning not in replay_warnings:
            log(warning)
    original_identity = source_identity or identity
    return VideoSession(video, frames, piezo, infusions, report, original_identity,
                        source_video=Path(original_identity["path"]), cache_dir=cache_dir,
                        recording_info=recording_info or {}, local_identity=identity)


def validate_tracking(path, session):
    data = pd.read_hdf(path)
    if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels != 3:
        raise ValueError("Tracking needs DLC (scorer, bodypart, coordinate) columns.")
    scorers = data.columns.get_level_values(0).unique()
    if len(scorers) != 1:
        raise ValueError("Tracking must contain exactly one scorer.")
    expected = {(scorers[0], bp, coord) for bp in BODY_PARTS for coord in ("x", "y", "likelihood")}
    missing = expected - set(data.columns)
    if missing:
        raise ValueError(f"Tracking is missing required columns: {sorted(missing)}")
    if len(data) != len(session.frames) or not np.array_equal(data.index, session.frames.frame_index):
        raise ValueError(f"Tracking frame mismatch: {len(data):,} rows; video has "
                         f"{len(session.frames):,}. Indices must match exactly.")
    if data.columns.duplicated().any():
        raise ValueError("Tracking has duplicate columns.")
    data = data.astype(float)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("Tracking contains infinite coordinates or likelihoods.")
    return data


def tracking_candidates(output, session, legacy_output=None):
    """Completed managed tracking plus explicitly selected legacy cleaned files."""
    output = Path(output)
    candidates, problems = [], []
    roots = [output]
    if legacy_output is not None and Path(legacy_output) != output:
        roots.append(Path(legacy_output))
    if session.cache_dir is not None:
        roots.append(Path(session.cache_dir))
    manifests = [manifest for root in roots for manifest in root.glob("tracking/*/complete.json")]
    for manifest in sorted(manifests):
        try:
            published = read_json(manifest.parent / "published.json", {})
            if published and (Path(published["destination"]) / "complete.json").is_file():
                continue  # the durable copy is already in the candidate list
            meta = read_json(manifest)
            if meta["video_identity"] != session.identity:
                continue
            path = manifest.parent / meta["cleaned_file"]
            if not path.is_file():
                raise ValueError("completed tracking file is missing")
            candidates.append((path, meta))
        except (ValueError, KeyError, OSError) as exc:
            problems.append(f"{manifest}: {exc}")
    # Legacy good-tracking files are never automatically assumed to be cleaned.
    for parent in dict.fromkeys(roots + [root.parent for root in roots]):
        for path in sorted(parent.glob("*.h5")):
            if session.video.stem in path.stem:
                candidates.append((path, None))
    return candidates, problems


def baseline_z(values, times, onset):
    """Normalize all samples with the PRE-INFUSION mean and population SD.

    For pupil/face/whisker, values are measured pixels (diameter/displacement).
    Piezo uses volts. Each signal is normalized separately in its native clock.
    Closed-eye and invalid/gap-crossing samples arrive as NaN and stay NaN.
    """
    pixel_values = np.asarray(values, dtype=float)
    sample_times_s = np.asarray(times, dtype=float)
    baseline_values = np.array([])
    if onset is not None:
        baseline_mask = np.isfinite(pixel_values) & (sample_times_s < onset)
        baseline_values = pixel_values[baseline_mask]

    baseline_count = len(baseline_values)
    baseline_mean = float(np.mean(baseline_values)) if baseline_count else None
    baseline_std = float(np.std(baseline_values, ddof=0)) if baseline_count else None
    reason = None
    if onset is None:
        reason = "No infusion onset"
    elif baseline_count < 2:
        reason = "Fewer than two valid pre-infusion samples"
    elif baseline_std == 0:
        reason = "Zero baseline variability"

    z_scores = np.full(len(pixel_values), np.nan)
    if reason is None:
        z_scores = (pixel_values - baseline_mean) / baseline_std
    return z_scores, dict(n=baseline_count, mean=baseline_mean, std=baseline_std,
                          ddof=0, onset_s=onset, available=reason is None, reason=reason)


def analyze_session(session, tracking, pupil_settings=None):
    validate_count = len(session.frames)
    if len(tracking) != validate_count:
        raise ValueError("Tracking and timestamp rows differ.")
    settings = dict(pupil_close_p=PUPIL_CLOSE_P, pupil_min_open=PUPIL_MIN_OPEN_POINTS,
                    pupil_close_min_frames=PUPIL_CLOSE_MIN_FRAMES,
                    pupil_geometry_fix=True,
                    pupil_axis_ratio_thresh=PUPIL_AXIS_RATIO_THRESH)
    settings.update({key: value for key, value in (pupil_settings or {}).items()
                     if key in settings and value is not None})
    pupil = compute_pupil_diameter(tracking, p_thresh=float(settings["pupil_close_p"]),
                                   min_open=int(settings["pupil_min_open"]),
                                   min_close_frames=int(settings["pupil_close_min_frames"]),
                                   geometry_fix=bool(settings["pupil_geometry_fix"]),
                                   axis_ratio_thresh=float(settings["pupil_axis_ratio_thresh"]))
    metrics = session.frames.copy()
    metrics["pupil_px"] = pupil.diameter.to_numpy()
    metrics["pupil_v_px"] = pupil.pupil_v.to_numpy()
    metrics["pupil_h_px"] = pupil.pupil_h.to_numpy()
    metrics["axis_mismatch"] = pupil.axis_mismatch.to_numpy(dtype=bool)
    metrics["eye_closed"] = pupil.eye_closed.to_numpy()
    gap_before = np.zeros(len(metrics), dtype=bool)
    for gap in session.report["camera"]["gaps"]:
        gap_before[gap["after_row"] + 1] = True
    metrics["acquisition_gap_before"] = gap_before
    scorer = tracking.columns[0][0]
    for name, bodypart in (("whisker", "Whisker_1"), ("face", "face_2")):
        coordinates_px = tracking[scorer][bodypart][["x", "y"]].to_numpy()
        coordinate_changes_px = np.diff(coordinates_px, axis=0)
        displacement_px = np.sqrt(np.sum(coordinate_changes_px ** 2, axis=1))
        distance = np.r_[np.nan, displacement_px]
        distance[gap_before] = np.nan
        metrics[name + "_px"] = distance
    onset = float(session.infusions[RISE].min()) if len(session.infusions) else None
    baseline = {}
    for name in ("pupil", "whisker", "face"):
        metrics[name + "_z"], baseline[name] = baseline_z(
            metrics[name + "_px"], metrics.host_elapsed_s, onset)
    metrics["infusion_on"] = ttl_mask(metrics.host_elapsed_s.to_numpy(), session.infusions)
    piezo = session.piezo.copy()
    piezo["piezo_z"], baseline["piezo"] = baseline_z(piezo.voltage_v, piezo.harp_elapsed_s, onset)
    piezo["infusion_on"] = ttl_mask(piezo.harp_elapsed_s.to_numpy(), session.infusions)
    return VideoResult(session, tracking, metrics, piezo, baseline, settings)


def recompute_video_result_pupil(result, pupil_settings=None):
    """Recompute pupil diameter, z-score, and eye_closed in-place on a VideoResult."""
    settings = dict(pupil_close_p=PUPIL_CLOSE_P, pupil_min_open=PUPIL_MIN_OPEN_POINTS,
                    pupil_close_min_frames=PUPIL_CLOSE_MIN_FRAMES,
                    pupil_geometry_fix=True,
                    pupil_axis_ratio_thresh=PUPIL_AXIS_RATIO_THRESH)
    settings.update(result.pupil_settings or {})
    settings.update({key: value for key, value in (pupil_settings or {}).items()
                     if key in settings and value is not None})
    pupil = compute_pupil_diameter(result.tracking, p_thresh=float(settings["pupil_close_p"]),
                                   min_open=int(settings["pupil_min_open"]),
                                   min_close_frames=int(settings["pupil_close_min_frames"]),
                                   geometry_fix=bool(settings["pupil_geometry_fix"]),
                                   axis_ratio_thresh=float(settings["pupil_axis_ratio_thresh"]))
    result.metrics["pupil_px"] = pupil.diameter.to_numpy()
    result.metrics["pupil_v_px"] = pupil.pupil_v.to_numpy()
    result.metrics["pupil_h_px"] = pupil.pupil_h.to_numpy()
    result.metrics["axis_mismatch"] = pupil.axis_mismatch.to_numpy(dtype=bool)
    result.metrics["eye_closed"] = pupil.eye_closed.to_numpy()
    onset = float(result.session.infusions[RISE].min()) if len(result.session.infusions) else None
    result.metrics["pupil_z"], result.baseline["pupil"] = baseline_z(
        result.metrics["pupil_px"], result.metrics.host_elapsed_s, onset)
    result.pupil_settings = settings
    return result


def ttl_mask(times, infusions):
    mask = np.zeros(len(times), dtype=bool)
    for _, pulse in infusions.iterrows():
        mask |= (times >= pulse[RISE]) & (times < pulse[FALL])
    return mask


def save_result(result, output, tracking_path, tracking_metadata, cancel=lambda: False):
    """Keep each result in a separate run; publish its completion marker last."""
    output = Path(output)
    run = reserve_run(output / "analysis")
    for filename, data in (("frames.csv", result.metrics), ("piezo.csv", result.piezo),
                           ("infusions.csv", result.session.infusions)):
        check_cancel(cancel)
        data.to_csv(run / filename, index=False)
    check_cancel(cancel)
    atomic_json(run / "baseline.json", result.baseline)
    atomic_json(run / "timing_qc.json", result.session.report)
    parameters = dict(video_identity=result.session.identity, tracking=str(Path(tracking_path).resolve()),
                      local_video=str(result.session.video), recording=result.session.recording_info,
                      tracking_metadata=tracking_metadata, baseline="finite samples before first DO2 rise",
                      normalization="(value - pre-infusion mean) / pre-infusion population std",
                      pupil="diameter, closed=NaN",
                      pupil_settings=result.pupil_settings,
                      movement="frame-to-frame pixels; first frame and gap-crossings=NaN",
                      timebase="host_elapsed_s; piezo harp_elapsed_s shares session zero")
    atomic_json(run / "parameters.json", parameters)
    (run / "analysis_parameters.txt").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    check_cancel(cancel)
    atomic_json(run / "complete.json", dict(schema=1, video_identity=result.session.identity))
    atomic_json(output / "latest_analysis.json", dict(run=str(run.relative_to(output))))
    result.output = run
    return run

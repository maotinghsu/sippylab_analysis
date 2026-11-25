"""Explicit, auditable Harp/video -> WaveSurfer alignment for infusion sessions.

DO3 CSV edges are PC timestamps. They calibrate session elapsed time, NOT an
independently measured Harp hardware clock. This limitation is saved with every
session and displayed in QC. No auditory event files are used in this workflow.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pathlib import Path
from .dlc_kinematics import (compute_pupil_diameter, PUPIL_CLOSE_P,
                             PUPIL_MIN_OPEN_POINTS, PUPIL_CLOSE_MIN_FRAMES,
                             PUPIL_AXIS_RATIO_THRESH)
from .video_session import (RISE, FALL, VideoResult, VideoSession, _ordered,
                            _read_csv, _read_harp_csv,
                            baseline_z, analyze_session, interval_report, ttl_mask)


@dataclass(frozen=True)
class AlignmentParameters:
    ttl_threshold_V: float = 2.5
    huber_scale_s: float = .001
    pair_tolerance_s: float = .005
    min_inlier_fraction: float = .8
    max_rms_s: float = .002
    do2_tolerance_s: float = .005

    def __post_init__(self):
        if (not np.isfinite(list(asdict(self).values())).all()
                or self.ttl_threshold_V <= 0 or self.huber_scale_s <= 0
                or self.pair_tolerance_s <= 0 or self.max_rms_s <= 0
                or self.do2_tolerance_s <= 0 or not 0 < self.min_inlier_fraction <= 1):
            raise ValueError("Alignment thresholds/tolerances must be positive; accepted fraction must be in (0, 1]")


def ttl_edges(voltage, fs, threshold=2.5):
    voltage = np.asarray(voltage, dtype=float)
    if voltage.ndim != 1 or not len(voltage) or not np.isfinite(voltage).all():
        raise ValueError("TTL voltage must be a nonempty finite vector")
    high = voltage >= threshold
    if high[0] or high[-1]:
        raise ValueError("TTL starts or ends HIGH: incomplete boundary pulse; review the selected sweep")
    onset = np.flatnonzero(~high[:-1] & high[1:]) + 1
    offset = np.flatnonzero(high[:-1] & ~high[1:]) + 1
    if len(onset) != len(offset) or np.any(offset <= onset):
        raise ValueError("Unpaired TTL edges")
    return dict(onset_samples=onset, offset_samples=offset, onset_s=onset / fs,
                offset_s=offset / fs, width_s=(offset - onset) / fs)


def validate_csv_pulses(pulses, label):
    if RISE not in pulses or FALL not in pulses:
        raise ValueError(f"{label}: missing {RISE}/{FALL}")
    edges = pulses[[RISE, FALL]].to_numpy(dtype=float)
    if len(edges):
        _ordered(edges[:, 0], label)
        if not np.isfinite(edges).all() or np.any(edges[:, 1] <= edges[:, 0]):
            raise ValueError(f"{label}: missing, incomplete, or invalid pulse widths")
        if np.any(edges[1:, 0] <= edges[:-1, 1]):
            raise ValueError(f"{label}: overlapping or unordered pulses")
    return edges


def robust_affine(x, y, scale=.001):
    x, y = np.asarray(x, float), np.asarray(y, float)
    _ordered(x, "Fit source clock")
    if len(x) != len(y) or len(x) < 3 or not np.isfinite(y).all() or scale <= 0:
        raise ValueError("Clock fit needs at least three finite corresponding samples and positive Huber scale")
    origin = float(x[0])
    centered = x - origin
    design = np.column_stack([centered, np.ones(len(x))])
    initial = np.linalg.lstsq(design, y, rcond=None)[0]
    fit = least_squares(lambda p: design @ p - y, initial, loss="huber", f_scale=scale,
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    slope, centered_offset = fit.x
    if not fit.success or slope <= 0:
        raise ValueError("Clock fit failed or reversed time")
    residual = y - (slope * centered + centered_offset)
    return dict(slope=float(slope), offset_s=float(centered_offset - slope * origin),
                drift_ppm=float((slope - 1) * 1e6), huber_scale_s=scale,
                residual_s=residual, max_abs_residual_s=float(np.max(np.abs(residual))),
                rms_s=float(np.sqrt(np.mean(residual ** 2))), source_range_s=np.asarray([x[0], x[-1]]))


def transform(times, fit):
    return fit["slope"] * np.asarray(times, dtype=float) + fit["offset_s"]


def align_clocks(wavesurfer, frames, piezo, do3_csv, do2_csv, parameters=None):
    from .infusion_signals import waveform_sample_count
    sample_count = waveform_sample_count(wavesurfer)
    p = parameters or AlignmentParameters()
    fs = wavesurfer["sampling_rate_hz"]
    sync = ttl_edges(wavesurfer["do3_sync_V"], fs, p.ttl_threshold_V)
    infusions = ttl_edges(wavesurfer["do2_syringe_V"], fs, p.ttl_threshold_V)
    host_edges = validate_csv_pulses(do3_csv, "DO3Pulses.csv")
    syringe_edges = validate_csv_pulses(do2_csv, "DO2Pulses.csv")
    if len(host_edges) != len(sync["onset_s"]) or len(host_edges) < 3:
        raise ValueError(f"DO3 pairing stopped: CSV has {len(host_edges)} complete pulses; "
                         f"WaveSurfer has {len(sync['onset_s'])}. Require equal counts and at least 3; "
                         "check the explicit recording pair. No pulses were guessed or discarded.")
    # Chronological pairing is permitted only after complete pulse/count checks.
    session_fit = robust_affine(host_edges[:, 0], sync["onset_s"], p.huber_scale_s)
    on_residual = sync["onset_s"] - transform(host_edges[:, 0], session_fit)
    off_residual = sync["offset_s"] - transform(host_edges[:, 1], session_fit)
    inliers = np.maximum(abs(on_residual), abs(off_residual)) <= p.pair_tolerance_s
    rms = float(np.sqrt(np.mean(np.r_[on_residual[inliers], off_residual[inliers]] ** 2))) if inliers.any() else np.inf
    if inliers.sum() < 3 or inliers.mean() < p.min_inlier_fraction or rms > p.max_rms_s:
        raise ValueError(f"DO3 alignment failed: {inliers.sum()}/{len(inliers)} within "
                         f"{1000*p.pair_tolerance_s:g} ms; accepted-edge RMS {1000*rms:.3f} ms. "
                         "Review pulse counts/widths and recording pairing.")
    if len(syringe_edges) != len(infusions["onset_s"]):
        raise ValueError(f"DO2 pairing stopped: CSV {len(syringe_edges)}, WS {len(infusions['onset_s'])} pulses")
    do2_on = infusions["onset_s"] - transform(syringe_edges[:, 0], session_fit)
    do2_off = infusions["offset_s"] - transform(syringe_edges[:, 1], session_fit)
    do2_max = float(np.max(np.abs(np.r_[do2_on, do2_off]))) if len(do2_on) else 0.
    camera_ns = frames.camera_timestamp_ns.to_numpy()
    _ordered(camera_ns, "Camera hardware timestamp")
    _ordered(frames.host_elapsed_s, "Camera PC timestamp")
    # Subtract integer ns before float conversion to avoid loss of precision.
    relative_camera_s = (camera_ns - camera_ns[0]) / 1e9
    camera_fit = robust_affine(relative_camera_s, frames.host_elapsed_s, p.huber_scale_s)
    camera_to_ws = dict(slope=session_fit["slope"] * camera_fit["slope"],
                        offset_s=session_fit["slope"] * camera_fit["offset_s"] + session_fit["offset_s"],
                        camera_origin_ns=int(camera_ns[0]))
    video_ws = transform(relative_camera_s, camera_to_ws)
    if not len(piezo):
        raise ValueError("This workflow requires native Harp PiezoTrace.csv samples")
    _ordered(piezo.harp_elapsed_s, "Harp piezo timestamp")
    piezo_ws = transform(piezo.harp_elapsed_s, session_fit)
    last_ws_s = (sample_count - 1) / fs

    def coverage(times):
        available = (times >= 0) & (times <= last_ws_s)
        return dict(in_ws_coverage=available, available_count=int(available.sum()),
                    unavailable_count=int((~available).sum()),
                    ws_sample_position=np.where(available, times * fs, np.nan))

    return dict(parameters=asdict(p), clock_transforms=dict(session_to_ws=session_fit,
                camera_to_session=camera_fit, camera_to_ws=camera_to_ws),
                DO3_matches=dict(csv=do3_csv, measured_WS=sync, onset_residual_s=on_residual,
                                 offset_residual_s=off_residual, inlier=inliers, accepted_rms_s=rms,
                                 matched_count=len(inliers), inlier_count=int(inliers.sum())),
                DO2_validation=dict(onset_residual_s=do2_on, offset_residual_s=do2_off,
                                    max_abs_residual_s=do2_max, review_required=do2_max > p.do2_tolerance_s,
                                    review_accepted=False, review_note=""),
                coverage=dict(video=coverage(video_ws), piezo=coverage(piezo_ws)),
                video_ws_time_s=video_ws, piezo_ws_time_s=piezo_ws,
                measured_infusions=infusions, QC_status="pending_review",
                limitation="DO3 uses PC host timestamps. Harp elapsed time shares the established session zero; "
                           "Harp hardware-to-WaveSurfer offset is not independently calibrated. "
                           "Camera-to-PC fit residuals include transport jitter/latency.")


def _align_few_do3_pulses(host_edges, sync_onset, sync_offset, tolerance_s=0.02):
    """Width-verified fallback for 1- or 2-pulse sessions without video."""
    n = len(host_edges)
    if n not in (1, 2) or len(sync_onset) != n or len(sync_offset) != n:
        return None
    host_on, host_off = host_edges[:, 0], host_edges[:, 1]
    host_w = host_off - host_on
    ws_w = sync_offset - sync_onset
    if not (np.all(ws_w > 0) and np.all(host_w > 0)) or float(np.max(np.abs(ws_w - host_w))) > tolerance_s:
        return None
    if n == 1:
        slope = 1.0
        offset = float(sync_onset[0] - host_on[0])
    else:
        host_span = float(host_on[1] - host_on[0])
        ws_span = float(sync_onset[1] - sync_onset[0])
        if host_span >= 10.0:
            slope = ws_span / host_span
            if abs(slope - 1.0) > 0.002:
                return None
        else:
            if abs(ws_span - host_span) > tolerance_s:
                return None
            slope = 1.0
        offset = float(np.mean(sync_onset - slope * host_on))
    fit = dict(
        slope=float(slope),
        offset_s=float(offset),
        drift_ppm=float((slope - 1.0) * 1e6),
        huber_scale_s=0.001,
        residual_s=sync_onset - (slope * host_on + offset),
        max_abs_residual_s=float(np.max(np.abs(np.r_[sync_onset - (slope * host_on + offset), ws_w - slope * host_w]))),
        rms_s=float(np.sqrt(np.mean(np.r_[sync_onset - (slope * host_on + offset), ws_w - slope * host_w] ** 2))),
        source_range_s=np.asarray([host_on[0], host_on[-1]]),
    )
    return fit


def _empty_ttl():
    return dict(
        onset_samples=np.empty(0, dtype=int),
        offset_samples=np.empty(0, dtype=int),
        onset_s=np.empty(0, dtype=float),
        offset_s=np.empty(0, dtype=float),
        width_s=np.empty(0, dtype=float),
    )


def align_without_video(wavesurfer, session_folder=None, parameters=None):
    """Align WaveSurfer + optional TwoCamera logs (DO3/DO2/Piezo) when no video file was saved."""
    from .infusion_signals import recording_mode, waveform_sample_count

    mode = recording_mode({"wavesurfer": wavesurfer, "metadata": {}})
    sample_count = waveform_sample_count(wavesurfer, mode)
    p = parameters or AlignmentParameters()
    fs = float(wavesurfer["sampling_rate_hz"])
    infusions = (ttl_edges(wavesurfer["do2_syringe_V"], fs, p.ttl_threshold_V)
                 if "do2_syringe_V" in wavesurfer else _empty_ttl())

    if session_folder is None:
        return dict(
            alignment=dict(
                mode="wavesurfer_only",
                parameters=asdict(p),
                clock_transforms={},
                DO3_matches=dict(matched_count=0, inlier_count=0, accepted_rms_s=0.0),
                DO2_validation=dict(
                    onset_residual_s=np.empty(0), offset_residual_s=np.empty(0),
                    max_abs_residual_s=0.0, review_required=False, review_accepted=False, review_note="",
                ),
                coverage={},
                QC_status="pending_review",
                limitation="WaveSurfer-only session (no TwoCamera folder). Infusion timing uses measured WS channel 4.",
            ),
            piezo=dict(available=False),
            measured_infusions=infusions,
            original_do2=pd.DataFrame(columns=[RISE, FALL]),
        )

    folder = Path(session_folder)
    do3_path = folder / "DO3Pulses.csv"
    if not do3_path.is_file():
        raise ValueError(f"Missing DO3Pulses.csv in session folder: {folder}")
    do3_csv = pd.read_csv(do3_path)
    host_edges = validate_csv_pulses(do3_csv, "DO3Pulses.csv")
    if "do3_sync_V" not in wavesurfer:
        raise ValueError("Selected WaveSurfer file has no DO3 sync channel to match DO3Pulses.csv.")
    sync = ttl_edges(wavesurfer["do3_sync_V"], fs, p.ttl_threshold_V)

    if len(host_edges) != len(sync["onset_s"]) or len(host_edges) < 1:
        raise ValueError(
            f"DO3 pairing stopped: CSV has {len(host_edges)} complete pulses; "
            f"WaveSurfer has {len(sync['onset_s'])}."
        )
    if len(host_edges) >= 3:
        session_fit = robust_affine(host_edges[:, 0], sync["onset_s"], p.huber_scale_s)
        on_residual = sync["onset_s"] - transform(host_edges[:, 0], session_fit)
        off_residual = sync["offset_s"] - transform(host_edges[:, 1], session_fit)
        inliers = np.maximum(np.abs(on_residual), np.abs(off_residual)) <= p.pair_tolerance_s
        rms = float(np.sqrt(np.mean(np.r_[on_residual[inliers], off_residual[inliers]] ** 2))) if inliers.any() else np.inf
        if inliers.sum() < 3 or inliers.mean() < p.min_inlier_fraction or rms > p.max_rms_s:
            raise ValueError(
                f"DO3 alignment failed: {inliers.sum()}/{len(inliers)} within "
                f"{1000*p.pair_tolerance_s:g} ms; accepted-edge RMS {1000*rms:.3f} ms."
            )
    else:
        session_fit = _align_few_do3_pulses(host_edges, sync["onset_s"], sync["offset_s"])
        if session_fit is None:
            raise ValueError("1- or 2-pulse DO3 alignment failed pulse-width or span verification.")
        on_residual = sync["onset_s"] - transform(host_edges[:, 0], session_fit)
        off_residual = sync["offset_s"] - transform(host_edges[:, 1], session_fit)
        inliers = np.ones(len(host_edges), dtype=bool)
        rms = float(session_fit["rms_s"])

    do2_path = folder / "DO2Pulses.csv"
    do2_csv = _read_csv(do2_path, [RISE, FALL]) if do2_path.is_file() else pd.DataFrame(columns=[RISE, FALL])
    syringe_edges = validate_csv_pulses(do2_csv, "DO2Pulses.csv")
    if len(syringe_edges) != len(infusions["onset_s"]):
        raise ValueError(f"DO2 pairing stopped: CSV {len(syringe_edges)}, WS {len(infusions['onset_s'])} pulses")
    do2_on = infusions["onset_s"] - transform(syringe_edges[:, 0], session_fit)
    do2_off = infusions["offset_s"] - transform(syringe_edges[:, 1], session_fit)
    do2_max = float(np.max(np.abs(np.r_[do2_on, do2_off]))) if len(do2_on) else 0.0

    last_ws_s = (sample_count - 1) / fs
    piezo_path = folder / "PiezoTrace.csv"
    piezo_data = dict(available=False)
    piezo_cov = dict(available_count=0, unavailable_count=0)
    if piezo_path.is_file():
        piezo_df, piezo_audit = _read_harp_csv(piezo_path, ["harp_elapsed_s", "voltage_v"], "Piezo clock")
        if len(piezo_df):
            _ordered(piezo_df.harp_elapsed_s, "Harp piezo timestamp")
            piezo_ws = transform(piezo_df.harp_elapsed_s, session_fit)
            available = (piezo_ws >= 0) & (piezo_ws <= last_ws_s)
            piezo_cov = dict(
                in_ws_coverage=available,
                available_count=int(available.sum()),
                unavailable_count=int((~available).sum()),
                ws_sample_position=np.where(available, piezo_ws * fs, np.nan),
            )
            onset = float(infusions["onset_s"][0]) if len(infusions["onset_s"]) else None
            piezo_df = piezo_df.copy()
            piezo_df["ws_time_s"] = piezo_ws
            values = np.where(available, piezo_df["voltage_v"].to_numpy(float), np.nan)
            piezo_df["piezo_z"], p_base = baseline_z(values, piezo_df["ws_time_s"], onset)
            piezo_df["ws_sample_position"] = piezo_cov["ws_sample_position"]
            piezo_df["in_ws_coverage"] = available
            events = pd.DataFrame({RISE: infusions["onset_s"], FALL: infusions["offset_s"]})
            piezo_df["infusion_on"] = ttl_mask(piezo_df["ws_time_s"].to_numpy(), events)
            piezo_data = dict(
                available=True,
                source="Harp PiezoTrace.csv",
                samples=piezo_df,
                baseline_statistics=p_base,
                gap_QC=deepcopy(piezo_audit or interval_report(piezo_df.harp_elapsed_s)),
            )

    return dict(
        alignment=dict(
            mode="twocamera_logs_no_video",
            parameters=asdict(p),
            clock_transforms=dict(session_to_ws=session_fit),
            DO3_matches=dict(
                csv=do3_csv, measured_WS=sync, onset_residual_s=on_residual,
                offset_residual_s=off_residual, inlier=inliers, accepted_rms_s=rms,
                matched_count=len(inliers), inlier_count=int(inliers.sum()),
            ),
            DO2_validation=dict(
                onset_residual_s=do2_on, offset_residual_s=do2_off,
                max_abs_residual_s=do2_max, review_required=do2_max > p.do2_tolerance_s,
                review_accepted=False, review_note="",
            ),
            coverage=dict(piezo=piezo_cov),
            QC_status="pending_review",
            limitation="DO3 uses PC host timestamps; no video file was saved in this session. "
                       "Harp elapsed time shares the established session zero.",
        ),
        piezo=piezo_data,
        measured_infusions=infusions,
        original_do2=do2_csv,
    )


def build_aligned_session(video_session, tracking, wavesurfer, do3_csv, metadata,
                          parameters=None, tracking_metadata=None, pupil_settings=None,
                          *, session_folder=None, fiber_photometry=None):
    """Preserve native data and recompute baselines against measured WS DO2."""
    from .infusion_signals import recording_mode
    ws_clean = dict(wavesurfer)
    fp_data = ws_clean.pop("fiber_photometry", None)
    if fiber_photometry is not None:
        fp_data = fiber_photometry
    mode = recording_mode(dict(metadata=metadata, wavesurfer=ws_clean))
    metadata = dict(metadata, recording_mode=mode)

    if video_session is None:
        aligned = align_without_video(ws_clean, session_folder=session_folder, parameters=parameters)
        session = dict(
            metadata=metadata,
            wavesurfer=ws_clean,
            alignment=aligned["alignment"],
            video=dict(available=False, source_folder=str(session_folder or "")),
            piezo=aligned["piezo"],
            infusions=dict(measured_WS=aligned["measured_infusions"], original_DO2_CSV_events=aligned["original_do2"]),
        )
        if fp_data is not None:
            session["fiber_photometry"] = fp_data
        return session

    alignment = align_clocks(ws_clean, video_session.frames, video_session.piezo,
                             do3_csv, video_session.infusions, parameters)
    merged_pupil = dict((tracking_metadata or {}).get("cleanup") or {})
    if pupil_settings:
        merged_pupil.update({k: v for k, v in pupil_settings.items() if v is not None})
    result = analyze_session(video_session, tracking, merged_pupil)
    onset = float(alignment["measured_infusions"]["onset_s"][0]) if len(alignment["measured_infusions"]["onset_s"]) else None
    metrics = result.metrics.copy()
    metrics["ws_time_s"] = alignment.pop("video_ws_time_s")
    piezo = result.piezo.copy()
    piezo["ws_time_s"] = alignment.pop("piezo_ws_time_s")
    baseline = {}
    for name in ("pupil", "whisker", "face", "piezo"):
        data = piezo if name == "piezo" else metrics
        raw = "voltage_v" if name == "piezo" else name + "_px"
        coverage = alignment["coverage"]["piezo" if name == "piezo" else "video"]
        available = coverage["in_ws_coverage"]
        # Uncovered samples remain native raw values, but not baseline contributors.
        values = np.where(available, data[raw].to_numpy(), np.nan)
        data[name + "_z"], baseline[name] = baseline_z(values, data.ws_time_s, onset)
        data["ws_sample_position"] = coverage["ws_sample_position"]
        data["in_ws_coverage"] = available
    measured = alignment.pop("measured_infusions")
    events = pd.DataFrame({RISE: measured["onset_s"], FALL: measured["offset_s"]})
    for data in (metrics, piezo):
        data["infusion_on"] = ttl_mask(data.ws_time_s.to_numpy(), events)
    session = dict(metadata=metadata, wavesurfer=ws_clean, alignment=alignment,
                video=dict(available=True, cam0=dict(source_paths=dict(local_video=str(video_session.video),
                    source_video=str(video_session.source_video or video_session.video),
                    cache_dir=str(video_session.cache_dir or "")),
                    source_identity=video_session.identity, local_identity=video_session.local_identity,
                    recording_info=video_session.recording_info, frames=video_session.frames,
                    tracking=tracking, tracking_provenance=tracking_metadata or {}, metrics=metrics,
                    baseline_statistics={n: baseline[n] for n in ("pupil", "whisker", "face")},
                    pupil_settings=result.pupil_settings, gap_QC=video_session.report)),
                piezo=dict(available=True, source="Harp PiezoTrace.csv", samples=piezo,
                           baseline_statistics=baseline["piezo"],
                           gap_QC=deepcopy(video_session.report.get("piezo")
                                           or interval_report(piezo.harp_elapsed_s))),
                infusions=dict(measured_WS=measured, original_DO2_CSV_events=video_session.infusions))
    if fp_data is not None:
        session["fiber_photometry"] = fp_data
    return session


def recompute_aligned_session_pupil(session, pupil_settings=None):
    """Recompute pupil_px, pupil_z, eye_closed, and axis_mismatch on an aligned session."""
    from .infusion_trimming import apply_exclusions
    camera = session["video"]["cam0"]
    settings = dict(pupil_close_p=PUPIL_CLOSE_P, pupil_min_open=PUPIL_MIN_OPEN_POINTS,
                    pupil_close_min_frames=PUPIL_CLOSE_MIN_FRAMES,
                    pupil_geometry_fix=True,
                    pupil_axis_ratio_thresh=PUPIL_AXIS_RATIO_THRESH)
    settings.update(camera.get("pupil_settings") or {})
    settings.update({key: value for key, value in (pupil_settings or {}).items()
                     if key in settings and value is not None})
    pupil = compute_pupil_diameter(camera["tracking"],
                                   p_thresh=float(settings["pupil_close_p"]),
                                   min_open=int(settings["pupil_min_open"]),
                                   min_close_frames=int(settings["pupil_close_min_frames"]),
                                   geometry_fix=bool(settings["pupil_geometry_fix"]),
                                   axis_ratio_thresh=float(settings["pupil_axis_ratio_thresh"]))
    metrics = camera["metrics"].copy()
    metrics["pupil_px"] = pupil.diameter.to_numpy()
    metrics["pupil_v_px"] = pupil.pupil_v.to_numpy()
    metrics["pupil_h_px"] = pupil.pupil_h.to_numpy()
    metrics["axis_mismatch"] = pupil.axis_mismatch.to_numpy(dtype=bool)
    metrics["eye_closed"] = pupil.eye_closed.to_numpy()
    available = metrics.in_ws_coverage.to_numpy(dtype=bool)
    values = np.where(available, metrics["pupil_px"].to_numpy(dtype=float), np.nan)
    measured_onsets = session["infusions"]["measured_WS"]["onset_s"]
    onset = float(measured_onsets[0]) if len(measured_onsets) else None
    linked = session.get("metadata", {}).get("baseline_reference", {})
    if linked.get("role") == "followup":
        stat = camera["baseline_statistics"].get("pupil", {})
        metrics["pupil_z"] = ((values - stat["mean"]) / stat["std"]
                              if stat.get("available") else np.full(len(values), np.nan))
    elif linked.get("role") == "reference" and onset is not None and "window_s" in linked:
        start, end = linked["window_s"]
        times = metrics.ws_time_s.to_numpy(dtype=float)
        selected = values[(times >= onset + start) & (times < onset + end) & np.isfinite(values)]
        mean = float(np.mean(selected)) if len(selected) else None
        std = float(np.std(selected, ddof=0)) if len(selected) else None
        reason = ("Fewer than two valid reference samples" if len(selected) < 2 else
                  "Zero reference variability" if std == 0 else None)
        camera["baseline_statistics"]["pupil"] = dict(
            n=len(selected), mean=mean, std=std, ddof=0, onset_s=onset,
            window_s=list(linked["window_s"]), available=reason is None, reason=reason)
        metrics["pupil_z"] = ((values - mean) / std if reason is None else np.full(len(values), np.nan))
    else:
        metrics["pupil_z"], camera["baseline_statistics"]["pupil"] = baseline_z(
            values, metrics.ws_time_s, onset)
    camera["metrics"] = metrics
    camera["pupil_settings"] = settings
    if "qc_exclusions" in session:
        reviewed = session["qc_exclusions"].get("review_status") == "accepted"
        apply_exclusions(session, session["qc_exclusions"]["intervals"], reviewed=reviewed)
    return session


def qc_video_result(session, video_path=None):
    """Display-only adapter for existing video widget; never mutate saved clocks."""
    from pathlib import Path
    from .infusion_trimming import analysis_view
    analysis = analysis_view(session)
    camera = session["video"]["cam0"]
    metrics = analysis["video_metrics"].copy()
    frames = camera["frames"].copy()
    piezo = analysis["piezo_samples"].copy()
    metrics["host_elapsed_s"] = metrics.ws_time_s
    frames["host_elapsed_s"] = metrics.ws_time_s
    piezo["harp_elapsed_s"] = piezo.ws_time_s
    report = deepcopy(camera["gap_QC"])
    report["warnings"] = list(report.get("warnings", [])) + [session["alignment"]["limitation"]]
    link = session["metadata"].get("baseline_reference", {})
    if link.get("role") == "followup":
        report["warnings"] = [w for w in report["warnings"]
                              if not w.startswith("No DO2 infusion onset:")]
        report["warnings"].append(
            f"No DO2 in this sweep; z-scores use -60 to 0 s before measured DO2 in {link['session_id']}.")
    for gap in report["camera"]["gaps"]:
        index = gap["after_row"]
        gap["host_start_s"] = float(metrics.ws_time_s.iloc[index])
        gap["host_end_s"] = float(metrics.ws_time_s.iloc[index + 1])
    events = session["infusions"]["measured_WS"]
    infusions = pd.DataFrame({RISE: events["onset_s"], FALL: events["offset_s"]})
    paths = camera["source_paths"]
    source = paths.get("source_video") or paths.get("local_video")
    video = VideoSession(Path(video_path or source), frames, piezo, infusions, report,
                         camera["source_identity"], source_video=Path(paths["source_video"]),
                         cache_dir=Path(paths["cache_dir"]) if paths["cache_dir"] else None)
    baseline = analysis["baseline_statistics"]
    return VideoResult(video, camera["tracking"], metrics, piezo, baseline, camera["pupil_settings"])

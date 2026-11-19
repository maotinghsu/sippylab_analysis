# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""DLC kinematics + movement detection.

WARNING: these three were lifted from INLINE procedural code (not clean function
defs) by the earlier audit. Logic transcribed from the audit; verify once against
your original analysis loop before trusting downstream numbers.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from .config import (CAM0_FS, WS_FS, MOVEMENT_THRESHOLD_Z, MOVEMENT_MIN_ITI_SEC,
                     MOVEMENT_BASELINE_SEC, MOVEMENT_BASELINE_THRESHOLD,
                     SOUND_PRE_EXCLUSION_SEC, SOUND_POST_EXCLUSION_SEC)

# --- pupil eye-closed detection knobs ----------------------------------------
# A frame is "eye closed" when fewer than PUPIL_MIN_OPEN_POINTS of the 4 pupil
# points have likelihood >= PUPIL_CLOSE_P, sustained for >= PUPIL_CLOSE_MIN_FRAMES
# consecutive frames. Defaults match those validated in whisker_dlc/blinkcheck.
PUPIL_PARTS = ('Pupil_up', 'Pupil_down', 'Pupil_left', 'Pupil_right')
PUPIL_CLOSE_P = 0.5
PUPIL_MIN_OPEN_POINTS = 3
PUPIL_CLOSE_MIN_FRAMES = 2
PUPIL_AXIS_RATIO_THRESH = 0.80


@dataclass(frozen=True)
class CameraWSAlignment:
    """Robust affine mapping between cam0 frames and WaveSurfer samples.

    ``ws_sample = slope_ws_per_frame * cam_frame + offset_ws``.  The effective
    camera rate is derived from the WaveSurfer rate, so callers can continue to
    use the existing ``cam_fs``/``offset`` APIs without assuming the configured
    camera rate matches the stored timestamp alignment.
    """

    slope_ws_per_frame: float
    offset_ws: float
    cam_fs: float
    n_pairs: int
    n_inliers: int
    residual_mad_ws: float
    residual_p95_ws: float

    def cam_to_ws(self, cam_frame):
        return (np.asarray(cam_frame, dtype=float) * self.slope_ws_per_frame
                + self.offset_ws)

    def ws_to_cam(self, ws_sample):
        return ((np.asarray(ws_sample, dtype=float) - self.offset_ws)
                / self.slope_ws_per_frame)


def compute_bodypart_kinematics(df_dlc, bodypart, fs=CAM0_FS):
    """Per-frame distance moved + Z-score for one bodypart.

    Returns a DataFrame with columns x, y, likelihood, dt, dx, dy,
    ``distance (pixels)``, ``Z-score_Distance``. Works for any bodypart (whisker,
    face landmark, single pupil point); the z-score is computed across the whole
    sweep.
    """
    shuffle_name = df_dlc.columns[0][0]
    w1 = df_dlc[shuffle_name][bodypart].copy()
    w1['dt'] = 1 / fs
    w1['dx'] = w1['x'].diff()
    w1['dy'] = w1['y'].diff()
    w1['distance (pixels)'] = np.sqrt(w1['dx']**2 + w1['dy']**2).fillna(0)
    mean_dist = w1['distance (pixels)'].mean()
    std_dist = w1['distance (pixels)'].std(ddof=0)
    w1['Z-score_Distance'] = ((w1['distance (pixels)'] - mean_dist) / std_dist).fillna(0)
    return w1


def compute_whisker_kinematics(df_dlc, bodypart='Whisker_1', fs=CAM0_FS):
    """Frame-to-frame distance + Z-score for a bodypart (thin wrapper)."""
    return compute_bodypart_kinematics(df_dlc, bodypart, fs)


def _min_run(mask, min_len):
    """Zero out True-runs shorter than ``min_len`` in a boolean array."""
    m = np.asarray(mask, dtype=bool).copy()
    if min_len <= 1 or m.size == 0:
        return m
    i, n = 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if j - i < min_len:
                m[i:j] = False
            i = j
        else:
            i += 1
    return m


def compute_pupil_diameter(df_dlc, parts=PUPIL_PARTS, fs=CAM0_FS,
                           p_thresh=PUPIL_CLOSE_P, min_open=PUPIL_MIN_OPEN_POINTS,
                           min_close_frames=PUPIL_CLOSE_MIN_FRAMES,
                           geometry_fix=True,
                           axis_ratio_thresh=PUPIL_AXIS_RATIO_THRESH):
    """Per-frame pupil diameter + ``eye_closed`` mask + diameter-change Z-score.

    Pupil geometry: vertical (Pupil_up<->Pupil_down) + horizontal (Pupil_left<->
    Pupil_right) diameters; ``diameter`` is their mean (or ``max(pupil_v, pupil_h)``
    when ``geometry_fix=True`` detects a nictitating-membrane axis mismatch where
    ``min(pupil_v, pupil_h) / max(pupil_v, pupil_h) < axis_ratio_thresh``).
    Individual pupil points with ``likelihood < p_thresh`` have their coordinates
    masked to NaN before axis calculation so single-point dropouts on open-eye
    frames automatically fall back to the unoccluded axis.

    ``eye_closed`` is derived from the pupil-point likelihoods (consensus across
    points + minimum duration, so single-frame dropouts aren't called blinks).
    ``diameter`` is set to NaN on closed frames so downstream stats automatically
    exclude them.

    Returns a DataFrame indexed by camera frame with:
        x_*, y_*, lik_* (per pupil point), pupil_v, pupil_h, axis_ratio,
        axis_mismatch, n_visible, diameter, eye_closed, distance (pixels),
        Z-score_DiameterChange, Z-score_DiameterChange_signed.
    """
    shuffle = df_dlc.columns[0][0]
    present = [p for p in parts if p in df_dlc[shuffle].columns.get_level_values(0)]
    if len(present) < 2:
        raise ValueError(f"need at least 2 pupil points; found {present}")

    out = pd.DataFrame(index=df_dlc.index)
    for p in present:
        x_col = df_dlc[(shuffle, p, 'x')].astype(float).copy()
        y_col = df_dlc[(shuffle, p, 'y')].astype(float).copy()
        lik_col = df_dlc[(shuffle, p, 'likelihood')].astype(float).copy()
        if p_thresh is not None:
            low_pt = lik_col < float(p_thresh)
            x_col.loc[low_pt] = np.nan
            y_col.loc[low_pt] = np.nan
        out[f"x_{p}"] = x_col
        out[f"y_{p}"] = y_col
        out[f"lik_{p}"] = lik_col

    def _diam(a, b, axis):
        if a in present and b in present:
            return np.sqrt((out[f"x_{a}"] - out[f"x_{b}"])**2 +
                           (out[f"y_{a}"] - out[f"y_{b}"])**2)
        return np.full(len(out), np.nan)
    out['pupil_v'] = _diam('Pupil_up',   'Pupil_down', 'v')
    out['pupil_h'] = _diam('Pupil_left', 'Pupil_right','h')
    # diameter = mean of whichever axes are available
    diam_cols = [c for c in ('pupil_v', 'pupil_h') if not np.all(np.isnan(out[c]))]
    out['diameter'] = out[diam_cols].mean(axis=1) if diam_cols else np.nan

    # Nictitating-membrane / partial-occlusion geometry check:
    # When both axes are finite but one axis is compressed relative to the other
    # (min(v, h) / max(v, h) < axis_ratio_thresh), flag axis_mismatch and
    # optionally rescue diameter from the unoccluded (larger) axis.
    v_arr = out['pupil_v'].to_numpy(dtype=float)
    h_arr = out['pupil_h'].to_numpy(dtype=float)
    both_axes = np.isfinite(v_arr) & np.isfinite(h_arr) & (np.maximum(v_arr, h_arr) > 0)
    axis_ratio = np.full(len(out), np.nan, dtype=float)
    axis_ratio[both_axes] = np.minimum(v_arr[both_axes], h_arr[both_axes]) / np.maximum(v_arr[both_axes], h_arr[both_axes])
    out['axis_ratio'] = axis_ratio
    axis_mismatch = both_axes & (axis_ratio < float(axis_ratio_thresh))
    if geometry_fix and np.any(axis_mismatch):
        out.loc[axis_mismatch, 'diameter'] = np.maximum(v_arr[axis_mismatch], h_arr[axis_mismatch])

    # eye_closed: how many pupil points cleared p_thresh on each frame
    liks = out[[f"lik_{p}" for p in present]].to_numpy()
    n_visible = (liks >= p_thresh).sum(axis=1)
    out['n_visible'] = n_visible
    closed_raw = n_visible < min_open
    out['eye_closed'] = _min_run(closed_raw, min_close_frames)
    out['axis_mismatch'] = axis_mismatch & (~out['eye_closed'].to_numpy(dtype=bool))
    out.loc[out['eye_closed'], 'diameter'] = np.nan
    out.loc[out['eye_closed'], 'pupil_v'] = np.nan
    out.loc[out['eye_closed'], 'pupil_h'] = np.nan

    # Z-score of |Δdiameter| over open-eye frames; mirrors Z-score_Distance.
    # This MAGNITUDE signal (always >= 0) drives spontaneous-event detection and
    # is intrinsically mostly-positive (it measures how much the pupil changed,
    # not the direction).
    dchange = out['diameter'].diff().abs()
    out['distance (pixels)'] = dchange.fillna(0)   # same column name -> reusable detector
    open_d = dchange[~out['eye_closed']]
    mean_d = open_d.mean()
    std_d = open_d.std(ddof=0)
    if std_d and np.isfinite(std_d) and std_d > 0:
        z = (dchange - mean_d) / std_d
    else:
        z = pd.Series(0.0, index=dchange.index)
    # closed frames don't get to fire spontaneous events
    z = z.where(~out['eye_closed'], other=0.0)
    out['Z-score_DiameterChange'] = z.fillna(0)
    # alias so detect_movement_onsets works with its default datatype name
    out['Z-score_Distance'] = out['Z-score_DiameterChange']

    # SIGNED Δdiameter z-score (dilation > 0, constriction < 0) over open-eye
    # frames. Unlike the magnitude column above, this keeps direction so the
    # tone-aligned pupil trace can go negative, and so dilation vs constriction
    # onsets can be detected separately (signed-z > +thr vs signed-z < -thr).
    dsigned = out['diameter'].diff()
    open_s = dsigned[~out['eye_closed']]
    mean_s = open_s.mean()
    std_s = open_s.std(ddof=0)
    if std_s and np.isfinite(std_s) and std_s > 0:
        zs = (dsigned - mean_s) / std_s
    else:
        zs = pd.Series(0.0, index=dsigned.index)
    zs = zs.where(~out['eye_closed'], other=0.0)
    out['Z-score_DiameterChange_signed'] = zs.fillna(0)
    return out


def detect_movement_onsets(data, threshold=MOVEMENT_THRESHOLD_Z, datatype='Z-score_Distance',
                           fs=CAM0_FS, min_ITI=MOVEMENT_MIN_ITI_SEC,
                           baseline_dur=MOVEMENT_BASELINE_SEC, base_thres=MOVEMENT_BASELINE_THRESHOLD):
    """Z-score threshold crossing with baseline-quiescence requirement (was Movement_onset_filter)."""
    index = []
    i = 0
    while i < len(data):
        i += 1
        if i - 1 < len(data) and data[datatype].iloc[i - 1] > threshold:
            if i - 1 - (baseline_dur * fs) >= 0:
                i = int(i)
                base = data[datatype].iloc[int(i - 1 - baseline_dur * fs):i].mean()
                if base < base_thres:
                    index.append(int(i - 1))
                    i = i + int(min_ITI * fs)
    return index


def filter_spontaneous_movements(move_frames_cam, sound_ws_indices, cam_fs=CAM0_FS, ws_fs=WS_FS,
                                 pre_exclusion_sec=SOUND_PRE_EXCLUSION_SEC,
                                 post_exclusion_sec=SOUND_POST_EXCLUSION_SEC,
                                 offset=0.0):
    """Keep only movements NOT within a sound exclusion window; return WS indices.

    A movement onset is at camera frame ``cam_frame``; its WaveSurfer sample is
    ``cam_frame * (ws_fs/cam_fs) + offset``. ``offset`` (WS samples) is the
    camera<->WaveSurfer alignment recovered per sweep as
    ``median(tone_Wavesurfer - ratio * tone_cam0_index)`` (the two clocks can be
    offset by seconds). With ``offset=0`` this reduces to the old naive mapping.
    The returned WS indices are correct real-WaveSurfer samples (for Vm slicing),
    and the exclusion compares them against ``sound_ws_indices`` (real WS) in the
    same clock.
    """
    ratio = ws_fs / cam_fs
    pre = pre_exclusion_sec * ws_fs
    post = post_exclusion_sec * ws_fs
    out = []
    for cam_frame in move_frames_cam:
        idx = cam_frame * ratio + offset
        if all(not (s - pre <= idx <= s + post) for s in sound_ws_indices):
            out.append(int(idx))
    return out


def estimate_cam_ws_offset(aligned_events, cam_fs=CAM0_FS, ws_fs=WS_FS):
    """Estimate a sweep's camera-to-WaveSurfer offset from aligned events.

    ``aligned_events`` must contain the metadata columns ``Wavesurfer`` and
    ``cam0_index``.  For every usable paired row, the clocks obey

    ``Wavesurfer = cam0_index * (ws_fs / cam_fs) + offset``.

    The median residual is used because ``cam0_index`` is an integer camera
    frame selected from timestamps and individual rows can therefore differ by
    a fraction of a frame.  Rows clipped to camera frame zero are excluded: zero
    is also the alignment sentinel at the start of a sweep and cannot establish
    the clock origin reliably.

    Raises
    ------
    ValueError
        If the required columns or a usable aligned pair are missing.  Callers
        must not silently replace this with zero when mapping camera events to
        WaveSurfer for tone exclusion or Vm slicing.
    """
    required = {'Wavesurfer', 'cam0_index'}
    missing = required.difference(aligned_events.columns)
    if missing:
        raise ValueError(
            "camera/WaveSurfer alignment requires metadata column(s): "
            + ", ".join(sorted(missing)))

    ws = pd.to_numeric(aligned_events['Wavesurfer'], errors='coerce').to_numpy(float)
    cam = pd.to_numeric(aligned_events['cam0_index'], errors='coerce').to_numpy(float)
    valid = np.isfinite(ws) & np.isfinite(cam) & (cam > 0)
    if not np.any(valid):
        raise ValueError(
            "camera/WaveSurfer alignment has no paired finite rows with cam0_index > 0")

    return float(np.median(ws[valid] - (ws_fs / cam_fs) * cam[valid]))


def estimate_cam_ws_alignment(aligned_events, ws_fs=WS_FS, min_pairs=3):
    """Robustly fit the camera-frame to WaveSurfer-sample affine mapping.

    Unlike :func:`estimate_cam_ws_offset`, this estimates both the slope and
    origin.  This matters for recordings whose stored cam0 timestamps reveal an
    effective rate different from ``config.CAM0_FS`` (for example, MTH066 is
    approximately 100 Hz although its video header reports 200 FPS).

    A Theil-Sen fit supplies an outlier-resistant starting line.  Rows farther
    than four robust standard deviations (with a 1.5-frame floor for timestamp
    quantization) are removed before a final least-squares fit.  The fit is
    rejected when fewer than ``min_pairs`` distinct aligned rows remain, the
    slope is not positive, or the 95th-percentile residual exceeds 1.25 camera
    frames.
    """
    required = {'Wavesurfer', 'cam0_index'}
    missing = required.difference(aligned_events.columns)
    if missing:
        raise ValueError(
            "camera/WaveSurfer alignment requires metadata column(s): "
            + ", ".join(sorted(missing)))

    ws = pd.to_numeric(
        aligned_events['Wavesurfer'], errors='coerce').to_numpy(float)
    cam = pd.to_numeric(
        aligned_events['cam0_index'], errors='coerce').to_numpy(float)
    valid = np.isfinite(ws) & np.isfinite(cam) & (cam > 0)
    ws, cam = ws[valid], cam[valid]
    if len(ws) < int(min_pairs) or np.unique(cam).size < int(min_pairs):
        raise ValueError(
            f"camera/WaveSurfer alignment needs at least {int(min_pairs)} "
            "paired rows with distinct cam0_index values")

    # Bound Theil-Sen's quadratic work for unusually large transition tables
    # while retaining the full recording span deterministically.
    if len(cam) > 500:
        take = np.linspace(0, len(cam) - 1, 500, dtype=int)
        cam_seed, ws_seed = cam[take], ws[take]
    else:
        cam_seed, ws_seed = cam, ws
    try:
        from scipy.stats import theilslopes
        slope0, offset0, _, _ = theilslopes(ws_seed, cam_seed)
    except Exception:
        slope0, offset0 = np.polyfit(cam_seed, ws_seed, 1)
    if not np.isfinite(slope0) or slope0 <= 0:
        raise ValueError("camera/WaveSurfer alignment produced a non-positive slope")

    residual0 = ws - (slope0 * cam + offset0)
    center0 = float(np.median(residual0))
    mad0 = float(np.median(np.abs(residual0 - center0)))
    robust_sigma = 1.4826 * mad0
    threshold = max(4.0 * robust_sigma, 1.5 * abs(float(slope0)), 1.0)
    inlier = np.abs(residual0 - center0) <= threshold
    if int(inlier.sum()) < int(min_pairs) or np.unique(cam[inlier]).size < int(min_pairs):
        raise ValueError("camera/WaveSurfer alignment has too few robust inliers")

    slope, offset = np.polyfit(cam[inlier], ws[inlier], 1)
    if not np.isfinite(slope) or slope <= 0 or not np.isfinite(offset):
        raise ValueError("camera/WaveSurfer alignment fit is not finite and positive")
    residual = ws[inlier] - (slope * cam[inlier] + offset)
    center = float(np.median(residual))
    residual_abs = np.abs(residual - center)
    residual_mad = float(np.median(residual_abs))
    residual_p95 = float(np.percentile(residual_abs, 95))
    if residual_p95 > 1.25 * abs(float(slope)):
        raise ValueError(
            "camera/WaveSurfer alignment residual exceeds 1.25 camera frames "
            f"(p95={residual_p95:.1f} ws samples, slope={slope:.3f})")

    cam_fs = float(ws_fs) / float(slope)
    if not np.isfinite(cam_fs) or cam_fs <= 0:
        raise ValueError("camera/WaveSurfer alignment produced an invalid camera rate")
    return CameraWSAlignment(
        slope_ws_per_frame=float(slope), offset_ws=float(offset),
        cam_fs=cam_fs, n_pairs=int(len(ws)), n_inliers=int(inlier.sum()),
        residual_mad_ws=residual_mad, residual_p95_ws=residual_p95)


def ws_indices_to_cam_frames(ws_indices, cam_fs=CAM0_FS, ws_fs=WS_FS, offset=0.0):
    """Inverse of the cam->ws mapping used by :func:`filter_spontaneous_movements`.

    ``ws = cam_frame * (ws_fs/cam_fs) + offset``  =>  ``cam = (ws - offset)/ratio``.

    Use this to place WaveSurfer-clock events (e.g. the KEPT movement onsets) onto
    a CAMERA-native axis such as the DLC QC movement panels. Pass the SAME
    ``offset`` that produced the ws indices, or every frame lands seconds off.
    Returns a list of ints (rounded to the nearest camera frame).
    """
    ratio = ws_fs / cam_fs
    return [int(round((float(i) - offset) / ratio)) for i in (ws_indices or [])]


def filter_events_near_licks(event_ws_indices, lick_ws_indices, ws_fs=WS_FS,
                             window_sec=1.0, mode='exclude'):
    """Split movement onsets by proximity to licking (same WaveSurfer clock).

    Both ``event_ws_indices`` and ``lick_ws_indices`` are WaveSurfer samples (the
    same clock), so this is a pure same-clock comparison — no camera<->WaveSurfer
    conversion needed. An event is "near a lick" if it falls in
    ``[lick - window_sec, lick + window_sec]`` for ANY lick.

    Used by Section 3.1 Family B to build the three Vm@movement-onset variants:
    ``mode='exclude'`` (onsets NOT near a lick) and ``mode='keep'`` (onsets near a
    lick) are complementary — together they partition the full onset set.

    Parameters
    ----------
    event_ws_indices : iterable of int
        Event (movement-onset) WaveSurfer samples to filter.
    lick_ws_indices : iterable of int
        Lick-onset WaveSurfer samples (e.g. from ``detect_lick_events``).
    window_sec : float
        Half-width of the lick window (seconds).
    mode : {'exclude', 'keep'}
        ``'exclude'`` returns onsets that are NOT near any lick (default);
        ``'keep'`` returns only onsets that ARE near a lick.

    Returns
    -------
    list of int — the selected event WaveSurfer samples.
    """
    if mode not in ('exclude', 'keep'):
        raise ValueError(f"mode must be 'exclude' or 'keep', got {mode!r}")
    win = window_sec * ws_fs
    # Note: inputs may be numpy arrays; `x or []` raises on multi-element arrays,
    # so normalize with an explicit None check instead.
    _events = [] if event_ws_indices is None else list(event_ws_indices)
    _licks = [] if lick_ws_indices is None else list(lick_ws_indices)
    licks = [float(l) for l in _licks]
    if not licks:
        # No licks: nothing is "near a lick".
        return [] if mode == 'keep' else [int(e) for e in _events]
    out = []
    for e in _events:
        ef = float(e)
        near = any(l - win <= ef <= l + win for l in licks)
        if (near and mode == 'keep') or (not near and mode == 'exclude'):
            out.append(int(e))
    return out


def filter_onsets_clean_baseline(onset_ws_indices, baseline_window=(-1.0, -0.5),
                                 ws_fs=WS_FS):
    """Drop onsets whose pre-onset BASELINE window contains another onset.

    For a Vm@onset analysis that baselines each epoch to a pre-onset window
    (e.g. ``-1.0..-0.5`` s, matching the spontaneous-lick baseline), that window
    must be a QUIET reference. If a SECOND onset (of the same signal) falls inside
    it, the baseline is contaminated by that other event's response. This keeps
    only onsets whose baseline window ``[t + baseline_window[0],
    t + baseline_window[1]]`` contains NO other onset from the same list.

    All indices are WaveSurfer samples (same clock). ``baseline_window`` is in
    seconds relative to the onset (negative = before). Returns the kept subset.
    """
    _on = [] if onset_ws_indices is None else [float(o) for o in onset_ws_indices]
    if len(_on) <= 1:
        return [int(o) for o in _on]
    b0 = baseline_window[0] * ws_fs
    b1 = baseline_window[1] * ws_fs
    lo, hi = min(b0, b1), max(b0, b1)
    kept = []
    for o in _on:
        # window in absolute samples for THIS onset
        w_start, w_end = o + lo, o + hi
        contaminated = any(other is not o and w_start <= other <= w_end
                           for other in _on)
        if not contaminated:
            kept.append(int(o))
    return kept

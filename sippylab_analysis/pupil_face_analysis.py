# -*- coding: utf-8 -*-
"""Pupil + face + whisker analysis from a DLC tracking .h5 and a tone-event list.

For each cam0 sweep this produces:

- **Pupil diameter** (open-eye only) with two event sets:
    * ``tone_aligned_pupil``  — diameter epochs aligned to each tone event
      (closed-eye frames inside an epoch are NaN, so they don't contaminate
      averages). Use these to study the tone-evoked pupil response.
    * ``spontaneous_pupil_events`` — frames where the diameter changes by a
      large Z-score, EXCLUDING the tone window. Use these for spontaneous
      pupil dilations/constrictions.
- **face_2 movement** — Z-score-of-distance threshold crossings, excluding tone.
- **Whisker_1 movement** — same, with bodypart='Whisker_1'.

All movement detection reuses :func:`detect_movement_onsets` and the tone
exclusion uses :func:`filter_spontaneous_movements` from :mod:`dlc_kinematics`,
so the tone window (``SOUND_PRE_EXCLUSION_SEC`` / ``SOUND_POST_EXCLUSION_SEC``)
is the single source of truth.

Inputs match what ``run_analysis.py`` already produces:
    df_dlc            — pandas DataFrame from ``pd.read_hdf(<dlc.h5>)``.
    sound_ws_indices  — Wavesurfer-sample indices of tone events for this sweep
                        (from the Bonsai state-transition decode).

Sample-rate handling: tone events are in WaveSurfer samples (``WS_FS``); DLC
data is in camera frames (``CAM0_FS``). Conversions use ``ws_fs / cam_fs``,
identical to the existing whisker pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CAM0_FS, WS_FS,
                     MOVEMENT_THRESHOLD_Z, MOVEMENT_MIN_ITI_SEC,
                     MOVEMENT_BASELINE_SEC, MOVEMENT_BASELINE_THRESHOLD,
                     SOUND_PRE_EXCLUSION_SEC, SOUND_POST_EXCLUSION_SEC,
                     DEFAULT_BASELINE_SEC, DEFAULT_RECORD_SEC)
from .dlc_kinematics import (compute_bodypart_kinematics, compute_pupil_diameter,
                             detect_movement_onsets, filter_spontaneous_movements,
                             PUPIL_CLOSE_P, PUPIL_MIN_OPEN_POINTS, PUPIL_CLOSE_MIN_FRAMES)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ws_to_cam(sound_ws_indices, ws_fs=WS_FS, cam_fs=CAM0_FS):
    """Convert tone indices from WaveSurfer samples to camera frames."""
    ratio = ws_fs / cam_fs
    return np.asarray([int(round(s / ratio)) for s in (sound_ws_indices or [])], dtype=int)


# ---------------------------------------------------------------------------
# pupil — tone-aligned epochs
# ---------------------------------------------------------------------------

def pupil_tone_aligned_epochs(pupil_df, sound_ws_indices,
                              baseline_sec=DEFAULT_BASELINE_SEC,
                              record_sec=DEFAULT_RECORD_SEC,
                              ws_fs=WS_FS, cam_fs=CAM0_FS):
    """Slice pupil diameter around each tone event.

    Each row is one tone trial; columns are time samples in camera frames over
    ``[-baseline_sec, +record_sec]``. Closed-eye frames inside an epoch are NaN,
    so ``nanmean`` / ``nanstd`` across rows give an honest tone-evoked average
    that ignores blinks.

    Returns
    -------
    epochs : pd.DataFrame
        index = tone_frame (camera frame at the tone onset); columns = relative
        frame offsets; values = pupil diameter (NaN when eye_closed).
    """
    pre_n = int(round(baseline_sec * cam_fs))
    post_n = int(round(record_sec * cam_fs))
    width = pre_n + post_n
    diam = pupil_df['diameter'].to_numpy(dtype=float)
    closed = pupil_df['eye_closed'].to_numpy(dtype=bool)
    n = len(diam)
    tone_frames = _ws_to_cam(sound_ws_indices, ws_fs, cam_fs)

    rows, idx = [], []
    for tf in tone_frames:
        a, b = tf - pre_n, tf + post_n
        if a < 0 or b > n:
            continue   # skip incomplete epochs at the edges
        seg = diam[a:b].copy()
        seg[closed[a:b]] = np.nan
        rows.append(seg)
        idx.append(int(tf))

    offsets = np.arange(-pre_n, post_n)
    return pd.DataFrame(rows, index=pd.Index(idx, name='tone_cam_frame'),
                        columns=offsets)


# ---------------------------------------------------------------------------
# pupil — spontaneous change events (z-score, exclude tone, exclude closed)
# ---------------------------------------------------------------------------

def spontaneous_pupil_events(pupil_df, sound_ws_indices,
                             threshold=MOVEMENT_THRESHOLD_Z,
                             min_ITI=MOVEMENT_MIN_ITI_SEC,
                             baseline_dur=MOVEMENT_BASELINE_SEC,
                             base_thres=MOVEMENT_BASELINE_THRESHOLD,
                             cam_fs=CAM0_FS, ws_fs=WS_FS,
                             pre_exclusion_sec=SOUND_PRE_EXCLUSION_SEC,
                             post_exclusion_sec=SOUND_POST_EXCLUSION_SEC):
    """Detect large pupil-diameter changes outside the tone window.

    Operates on ``Z-score_DiameterChange`` (filled with 0 during closures), so
    detected events are guaranteed to be open-eye events; then runs the same
    sound-window exclusion as :func:`filter_spontaneous_movements`.

    Returns
    -------
    cam_frames : list[int]   — open-eye change-event frames before tone exclusion.
    ws_indices : list[int]   — same events, converted to ws-samples, AFTER tone exclusion.
    """
    onsets = detect_movement_onsets(
        pupil_df, threshold=threshold, datatype='Z-score_DiameterChange',
        fs=cam_fs, min_ITI=min_ITI, baseline_dur=baseline_dur, base_thres=base_thres)
    # (closures are zeroed in the z-score; this is belt-and-suspenders)
    closed = pupil_df['eye_closed'].to_numpy(dtype=bool)
    onsets = [f for f in onsets if 0 <= f < len(closed) and not closed[f]]
    spont = filter_spontaneous_movements(
        onsets, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
        pre_exclusion_sec=pre_exclusion_sec,
        post_exclusion_sec=post_exclusion_sec)
    return onsets, spont


# ---------------------------------------------------------------------------
# face / whisker — spontaneous movement (z-score, exclude tone)
# ---------------------------------------------------------------------------

def spontaneous_movement_events(df_dlc, bodypart, sound_ws_indices,
                                threshold=MOVEMENT_THRESHOLD_Z,
                                min_ITI=MOVEMENT_MIN_ITI_SEC,
                                baseline_dur=MOVEMENT_BASELINE_SEC,
                                base_thres=MOVEMENT_BASELINE_THRESHOLD,
                                cam_fs=CAM0_FS, ws_fs=WS_FS,
                                pre_exclusion_sec=SOUND_PRE_EXCLUSION_SEC,
                                post_exclusion_sec=SOUND_POST_EXCLUSION_SEC):
    """Z-score movement onsets for ``bodypart``, with tone exclusion.

    Same recipe used in run_analysis.py for Whisker_1, generalized so callers
    can analyze face_2 (or any other bodypart) with the same defaults.

    Returns
    -------
    kin        : pd.DataFrame — kinematics from :func:`compute_bodypart_kinematics`.
    cam_frames : list[int]    — onset frames before tone exclusion.
    ws_indices : list[int]    — onset ws-indices AFTER tone exclusion.
    """
    kin = compute_bodypart_kinematics(df_dlc, bodypart=bodypart, fs=cam_fs)
    onsets = detect_movement_onsets(
        kin, threshold=threshold, datatype='Z-score_Distance',
        fs=cam_fs, min_ITI=min_ITI, baseline_dur=baseline_dur, base_thres=base_thres)
    spont = filter_spontaneous_movements(
        onsets, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
        pre_exclusion_sec=pre_exclusion_sec,
        post_exclusion_sec=post_exclusion_sec)
    return kin, onsets, spont


# ---------------------------------------------------------------------------
# convenience: do everything for one sweep
# ---------------------------------------------------------------------------

def analyze_dlc_sweep(df_dlc, sound_ws_indices,
                      face_bodypart='face_2', whisker_bodypart='Whisker_1',
                      pupil_baseline_sec=DEFAULT_BASELINE_SEC,
                      pupil_record_sec=DEFAULT_RECORD_SEC,
                      cam_fs=CAM0_FS, ws_fs=WS_FS,
                      pupil_p_thresh=PUPIL_CLOSE_P,
                      pupil_min_open=PUPIL_MIN_OPEN_POINTS,
                      pupil_min_close_frames=PUPIL_CLOSE_MIN_FRAMES):
    """One-shot analyzer: pupil + face_2 + Whisker_1 for one DLC sweep.

    Pass the loaded ``df_dlc`` and the sweep's ``sound_ws_indices`` (same list
    ``run_analysis.py`` already builds from the Bonsai decode). Returns a dict
    with everything below; pass-through to plotting/stats from there.

    Returns dict with keys:
        pupil_df                  : per-frame diameter + eye_closed + change-Z
        tone_aligned_pupil        : trial-by-frame DataFrame (NaN on closed)
        pupil_onset_frames        : open-eye Z-crossings (before tone exclusion)
        pupil_spont_ws_indices    : ditto, AFTER tone exclusion (ws-samples)
        face_df                   : face_2 kinematics
        face_onset_frames         : face_2 Z-crossings (cam frames)
        face_spont_ws_indices     : ditto, AFTER tone exclusion
        whisker_df                : Whisker_1 kinematics
        whisker_onset_frames      : Whisker_1 Z-crossings (cam frames)
        whisker_spont_ws_indices  : ditto, AFTER tone exclusion
        sound_ws_indices          : the input tone list (echoed back)
    """
    pupil_df = compute_pupil_diameter(
        df_dlc, fs=cam_fs, p_thresh=pupil_p_thresh,
        min_open=pupil_min_open, min_close_frames=pupil_min_close_frames)

    tone_epochs = pupil_tone_aligned_epochs(
        pupil_df, sound_ws_indices,
        baseline_sec=pupil_baseline_sec, record_sec=pupil_record_sec,
        ws_fs=ws_fs, cam_fs=cam_fs)

    pupil_onsets, pupil_spont = spontaneous_pupil_events(
        pupil_df, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs)

    face_df, face_onsets, face_spont = spontaneous_movement_events(
        df_dlc, face_bodypart, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs)

    whisk_df, whisk_onsets, whisk_spont = spontaneous_movement_events(
        df_dlc, whisker_bodypart, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs)

    return {
        'pupil_df': pupil_df,
        'tone_aligned_pupil': tone_epochs,
        'pupil_onset_frames': pupil_onsets,
        'pupil_spont_ws_indices': pupil_spont,
        'face_df': face_df,
        'face_onset_frames': face_onsets,
        'face_spont_ws_indices': face_spont,
        'whisker_df': whisk_df,
        'whisker_onset_frames': whisk_onsets,
        'whisker_spont_ws_indices': whisk_spont,
        'sound_ws_indices': list(sound_ws_indices or []),
    }

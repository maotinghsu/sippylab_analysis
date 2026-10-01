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
                              ws_fs=WS_FS, cam_fs=CAM0_FS,
                              tone_cam_frames=None):
    """Slice pupil diameter around each tone event.

    Each row is one tone trial; columns are time samples in camera frames over
    ``[-baseline_sec, +record_sec]``. Closed-eye frames inside an epoch are NaN,
    so ``nanmean`` / ``nanstd`` across rows give an honest tone-evoked average
    that ignores blinks.

    ``tone_cam_frames`` (preferred): the tones' true CAMERA frames — i.e. the
    ``cam0_index`` values from the Bonsai state transitions, which are already
    video-aligned. When given, these are used directly. Only if it is ``None``
    do we fall back to the naive ``_ws_to_cam(sound_ws_indices)`` conversion,
    which assumes the camera and WaveSurfer clocks share an origin (they do NOT
    — they are offset by seconds per sweep), so the fallback is approximate.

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
    if tone_cam_frames is not None:
        tone_frames = np.asarray([int(round(f)) for f in tone_cam_frames
                                  if f is not None
                                  and not (isinstance(f, float) and np.isnan(f))],
                                 dtype=int)
    else:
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
                             post_exclusion_sec=SOUND_POST_EXCLUSION_SEC,
                             offset=0.0):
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
        post_exclusion_sec=post_exclusion_sec, offset=offset)
    return onsets, spont


def directional_pupil_onsets(pupil_df, sound_ws_indices,
                             threshold=MOVEMENT_THRESHOLD_Z,
                             min_ITI=MOVEMENT_MIN_ITI_SEC,
                             baseline_dur=MOVEMENT_BASELINE_SEC,
                             base_thres=MOVEMENT_BASELINE_THRESHOLD,
                             cam_fs=CAM0_FS, ws_fs=WS_FS,
                             pre_exclusion_sec=SOUND_PRE_EXCLUSION_SEC,
                             post_exclusion_sec=SOUND_POST_EXCLUSION_SEC,
                             offset=0.0):
    """Detect DILATION vs CONSTRICTION pupil onsets separately, tone-excluded.

    Uses the SIGNED z-score (``Z-score_DiameterChange_signed``), so direction is
    preserved:
      * dilation    — signed z crosses above ``+threshold``.
      * constriction — signed z crosses below ``-threshold`` (detected by running
        the same onset detector on the NEGATED signed signal, then it fires on
        ``> +threshold`` of the negation).
    Open-eye only; same sound-window exclusion as the magnitude detector.

    Returns
    -------
    dict with:
        dilation_frames / constriction_frames        — cam frames pre-exclusion.
        dilation_ws_indices / constriction_ws_indices — ws-samples AFTER exclusion.
    """
    closed = pupil_df['eye_closed'].to_numpy(dtype=bool)

    def _detect(col_df):
        on = detect_movement_onsets(
            col_df, threshold=threshold, datatype='Z-score_DiameterChange_signed',
            fs=cam_fs, min_ITI=min_ITI, baseline_dur=baseline_dur,
            base_thres=base_thres)
        on = [f for f in on if 0 <= f < len(closed) and not closed[f]]
        ws = filter_spontaneous_movements(
            on, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
            pre_exclusion_sec=pre_exclusion_sec,
            post_exclusion_sec=post_exclusion_sec, offset=offset)
        return on, ws

    # Dilation: positive crossings of the signed signal.
    dil_frames, dil_ws = _detect(pupil_df)
    # Constriction: negate the signed column so a large negative change becomes a
    # positive crossing the same detector can catch.
    neg_df = pupil_df.copy()
    neg_df['Z-score_DiameterChange_signed'] = -neg_df['Z-score_DiameterChange_signed']
    con_frames, con_ws = _detect(neg_df)

    return {
        'dilation_frames': dil_frames,
        'dilation_ws_indices': dil_ws,
        'constriction_frames': con_frames,
        'constriction_ws_indices': con_ws,
    }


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
                                post_exclusion_sec=SOUND_POST_EXCLUSION_SEC,
                                offset=0.0):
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
        post_exclusion_sec=post_exclusion_sec, offset=offset)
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
                      pupil_min_close_frames=PUPIL_CLOSE_MIN_FRAMES,
                      tone_cam_frames=None, offset=0.0):
    """One-shot analyzer: pupil + face_2 + Whisker_1 for one DLC sweep.

    Pass the loaded ``df_dlc`` and the sweep's ``sound_ws_indices`` (same list
    ``run_analysis.py`` already builds from the Bonsai decode). ``offset`` is
    the per-sweep camera-to-WaveSurfer offset in WS samples; it must be used for
    both tone exclusion and the returned WS onset indices. Returns a dict with
    everything below; pass-through to plotting/stats from there.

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
        ws_fs=ws_fs, cam_fs=cam_fs, tone_cam_frames=tone_cam_frames)

    pupil_onsets, pupil_spont = spontaneous_pupil_events(
        pupil_df, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs, offset=offset)

    face_df, face_onsets, face_spont = spontaneous_movement_events(
        df_dlc, face_bodypart, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
        offset=offset)

    whisk_df, whisk_onsets, whisk_spont = spontaneous_movement_events(
        df_dlc, whisker_bodypart, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
        offset=offset)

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
        'offset': float(offset),
        'cam_fs': float(cam_fs),
    }


# ---------------------------------------------------------------------------
# tone-aligned movement, SPLIT BY TRIAL OUTCOME  (Section 3.1)
# ---------------------------------------------------------------------------

# Outcome / state classification — lifted from behavior_alignment.extract_trial_epochs
# so the grouping is identical to the Vm path. Keep these in sync with that function.
_TRIAL_STATES = {
    'ITI', 'Go', 'NoGo', 'CatchGo', 'CatchNoGo',
    'Hit', 'Miss', 'Timeout', 'FalseAlarm',
    'CorrectRejection', 'CatchHit', 'CatchMiss',
}
_STIMULUS_STATES = {'Go', 'NoGo', 'CatchGo', 'CatchNoGo'}
_OUTCOME_STATES = {'Hit', 'Miss', 'Timeout', 'FalseAlarm',
                   'CorrectRejection', 'CatchHit', 'CatchMiss'}
# FalseAlarm shares the 'Timeout' bucket, exactly like extract_trial_epochs.
_OUTCOME_BUCKETS = ('Hit', 'Miss', 'Timeout', 'CorrectRejection',
                    'CatchHit', 'CatchMiss')


def signal_epochs_by_outcome(signal, bon_pd,
                             eye_closed=None,
                             baseline_sec=DEFAULT_BASELINE_SEC,
                             record_sec=DEFAULT_RECORD_SEC,
                             ws_fs=WS_FS, cam_fs=CAM0_FS,
                             baseline_subtract=True):
    """Slice a per-frame camera signal around each tone, grouped by trial OUTCOME.

    Generalizes the Vm-side ``extract_trial_epochs`` outcome grouping to any
    per-camera-frame 1-D signal — e.g. the z-scored pupil-diameter change
    (``Z-score_DiameterChange``) or a bodypart's ``Z-score_Distance``. Used by
    Section 3.1 to build tone-aligned movement epochs split into
    Hit/Miss/Timeout/CorrectRejection/CatchHit/CatchMiss.

    The trial grouping (filter to trial states, NaN-fill Wavesurfer by
    interpolating on elapsed_time_s, group by trial, find the stimulus row ->
    tone ws-index and the outcome row -> bucket) is identical to
    ``behavior_alignment.extract_trial_epochs``; only the slicing differs: each
    tone ws-index is converted to a camera frame via the SAME ``_ws_to_cam``
    convention used by :func:`pupil_tone_aligned_epochs` (DLC frame 0 == sweep
    start, NO Trimmed_time trim), and the camera-frame ``signal`` is sliced.

    Parameters
    ----------
    signal : 1-D array-like
        Per-camera-frame signal (length = #camera frames in the sweep).
    bon_pd : DataFrame
        Normalized Bonsai state transitions (columns state_id / Wavesurfer /
        trial / elapsed_time_s). Pass the CANONICAL frame (CatchGo/CatchNoGo not
        collapsed to CatchTrial) so stimulus rows are recognized.
    eye_closed : 1-D bool array-like or None
        If given (pupil), frames flagged closed are set to NaN inside each epoch.
    baseline_subtract : bool
        Subtract each epoch's pre-tone mean (``nanmean`` over the baseline
        window). Trials whose entire baseline window is NaN are dropped.

    Returns
    -------
    dict {outcome: list[np.ndarray]}
        One list of (pre_n + post_n)-length epoch arrays per outcome bucket.
    """
    sig = np.asarray(signal, dtype=float)
    n = len(sig)
    closed = (np.asarray(eye_closed, dtype=bool)
              if eye_closed is not None else None)

    pre_n = int(round(baseline_sec * cam_fs))
    post_n = int(round(record_sec * cam_fs))

    out = {oc: [] for oc in _OUTCOME_BUCKETS}

    # Filter to trial states, then NaN-fill the Wavesurfer column by
    # interpolating on elapsed_time_s (identical to extract_trial_epochs).
    df = bon_pd.loc[bon_pd['state_id'].isin(_TRIAL_STATES)].reset_index(drop=True)
    if df.empty or 'trial' not in df.columns:
        return out
    x_full = df['Wavesurfer'].to_numpy(dtype=float).copy()
    x_valid = df['elapsed_time_s'].to_numpy(dtype=float).copy()
    nan_mask = np.isnan(x_full)
    if nan_mask.any() and (~nan_mask).any():
        x_full[nan_mask] = np.interp(x_valid[nan_mask],
                                     x_valid[~nan_mask], x_full[~nan_mask])
    df = df.assign(Wavesurfer=x_full)

    # FalseAlarm folds into the Timeout bucket, like extract_trial_epochs.
    bucket_of = {oc: oc for oc in _OUTCOME_BUCKETS}
    bucket_of['FalseAlarm'] = 'Timeout'

    for _, trialdata in df.groupby('trial'):
        stim_rows = trialdata[trialdata['state_id'].isin(_STIMULUS_STATES)]
        if stim_rows.empty:
            continue
        ws_index = stim_rows.iloc[0]['Wavesurfer']
        outcome_rows = trialdata[trialdata['state_id'].isin(_OUTCOME_STATES)]
        if outcome_rows.empty:
            continue
        outcome = outcome_rows.iloc[-1]['state_id']
        bucket = bucket_of.get(outcome)
        if bucket is None:
            continue

        # Tone CAMERA frame: prefer the pre-computed, alignment-correct
        # 'cam0_index' (the true frame of this tone; the WaveSurfer clock is
        # offset from the camera). Fall back to the naive ws/ratio only if
        # cam0_index is absent.
        _c0 = stim_rows.iloc[0].get('cam0_index', np.nan) \
            if 'cam0_index' in stim_rows.columns else np.nan
        if np.isfinite(_c0):
            tf = int(_c0)
        else:
            tf = _ws_to_cam([ws_index], ws_fs, cam_fs)[0]
        a, b = tf - pre_n, tf + post_n
        if a < 0 or b > n:
            continue
        seg = sig[a:b].copy()
        if closed is not None:
            seg[closed[a:b]] = np.nan
        if baseline_subtract:
            base = np.nanmean(seg[:pre_n])
            if not np.isfinite(base):
                continue   # entire baseline window blinked / missing
            seg = seg - base
        out[bucket].append(seg)

    return out


def first_lick_times_by_outcome(lick_trace, bon_pd, ws_fs=WS_FS,
                                threshold=0.2, min_ili_sec=0.1,
                                record_sec=DEFAULT_RECORD_SEC):
    """First-lick time after each tone, RELATIVE to the tone, grouped by outcome.

    Companion to :func:`signal_epochs_by_outcome`: uses the SAME trial grouping
    (filter to trial states, NaN-fill Wavesurfer by interpolating on
    elapsed_time_s, group by trial, stimulus row -> tone ws-index, last outcome
    row -> bucket). For each trial it finds the first lick crossing in
    ``(tone, tone + record_sec]`` on the WaveSurfer-native ``lick_trace`` and
    records ``(first_lick_ws - tone_ws) / ws_fs`` — a positive time in seconds.

    Everything here is on the WaveSurfer clock (lick trace + tone ``Wavesurfer``
    column), so NO camera conversion is needed. This is why the tone frame uses
    ``Wavesurfer`` (not ``cam0_index``): the lick PSTH is drawn on the same
    "time from tone" axis as the movement panel, each measured against its own
    tone marker at t=0.

    Returns
    -------
    dict {outcome_bucket: list[float]} — first-lick times (s) per outcome. Trials
    with no lick in the window contribute nothing.
    """
    lick = np.asarray(lick_trace, dtype=float)
    n = len(lick)
    out = {oc: [] for oc in _OUTCOME_BUCKETS}
    if n == 0 or bon_pd is None or 'state_id' not in bon_pd.columns:
        return out

    df = bon_pd.loc[bon_pd['state_id'].isin(_TRIAL_STATES)].reset_index(drop=True)
    if df.empty or 'trial' not in df.columns:
        return out
    x_full = df['Wavesurfer'].to_numpy(dtype=float).copy()
    x_valid = df['elapsed_time_s'].to_numpy(dtype=float).copy()
    nan_mask = np.isnan(x_full)
    if nan_mask.any() and (~nan_mask).any():
        x_full[nan_mask] = np.interp(x_valid[nan_mask],
                                     x_valid[~nan_mask], x_full[~nan_mask])
    df = df.assign(Wavesurfer=x_full)

    bucket_of = {oc: oc for oc in _OUTCOME_BUCKETS}
    bucket_of['FalseAlarm'] = 'Timeout'

    # Rising-edge lick crossings over the whole trace (same recipe as
    # analysis_helpers.detect_lick_events), then per trial keep the first after
    # the tone within the record window.
    above = lick >= threshold
    rising = np.where(np.diff(above.astype(int)) == 1)[0] + 1
    if rising.size:
        min_samp = int(min_ili_sec * ws_fs)
        keep = [rising[0]]
        for idx in rising[1:]:
            if idx - keep[-1] >= min_samp:
                keep.append(idx)
        rising = np.asarray(keep, dtype=int)
    post = int(round(record_sec * ws_fs))

    for _, trialdata in df.groupby('trial'):
        stim_rows = trialdata[trialdata['state_id'].isin(_STIMULUS_STATES)]
        if stim_rows.empty:
            continue
        outcome_rows = trialdata[trialdata['state_id'].isin(_OUTCOME_STATES)]
        if outcome_rows.empty:
            continue
        bucket = bucket_of.get(outcome_rows.iloc[-1]['state_id'])
        if bucket is None:
            continue
        tone_ws = float(stim_rows.iloc[0]['Wavesurfer'])
        if not np.isfinite(tone_ws):
            continue
        win = rising[(rising > tone_ws) & (rising <= tone_ws + post)]
        if win.size:
            out[bucket].append((win[0] - tone_ws) / ws_fs)
    return out


# ---------------------------------------------------------------------------
# Vm sliced around spontaneous movement onsets  (Section 3.1)
# ---------------------------------------------------------------------------

def vm_around_onsets(vm_array, onset_ws_indices,
                     baseline_sec=DEFAULT_BASELINE_SEC,
                     record_sec=DEFAULT_RECORD_SEC, ws_fs=WS_FS,
                     delta=True, baseline_value=None, baseline_window=None):
    """Slice the Vm trace around each spontaneous movement onset.

    Movement-triggered Vm: for each onset (in WaveSurfer samples, already
    tone-excluded), take ``vm_array[center-pre : center+post+1]``. Mirrors the
    standalone "Spontaneous Movement" block in run_analysis.py.

    Parameters
    ----------
    delta : bool
        If True (default) return ΔVm — Vm minus a baseline. If False, return raw
        Vm clips.
    baseline_window : (start_sec, end_sec) or None
        When ``delta`` is True and this is given, it takes PRECEDENCE over
        ``baseline_value``: each epoch is baselined against the mean Vm over its
        OWN pre-event window ``[start_sec, end_sec]`` (seconds relative to the
        onset; negative = before). E.g. ``(-1.0, -0.5)`` zeros ΔVm to the
        Vm 1.0..0.5 s before each lick, so the deflection is purely event-locked.
        nan-safe; an all-NaN window leaves the epoch unsubtracted.
    baseline_value : float or None
        Used only when ``baseline_window`` is None. When ``delta`` is True:
          * if given, subtract this SINGLE value from every epoch — pass the mean
            of the ENTIRE (cleaned) recording so all of a cell's epochs share one
            whole-trace baseline.
          * if None, fall back to subtracting each epoch's OWN whole-epoch mean.

    Returns a list of 1-D Vm arrays (length pre + post + 1), skipping any onset
    whose window runs off either end of the recording. Missing HDF signals may
    arrive as scalar NaN values; invalid/non-1-D traces return an empty list.
    """
    try:
        vm = np.asarray(vm_array, dtype=float)
    except (TypeError, ValueError):
        return []
    if vm.ndim != 1 or vm.size == 0 or not np.isfinite(vm).any():
        return []
    pre = int(baseline_sec * ws_fs)
    post = int(record_sec * ws_fs)
    # Pre-event baseline window, expressed as sample offsets into each clip.
    # t=0 (the onset) sits at index `pre` within the clip, so a time `t_sec`
    # relative to onset maps to clip index `pre + t_sec*ws_fs`.
    bw_lo = bw_hi = None
    if baseline_window is not None:
        b0, b1 = baseline_window
        bw_lo = max(0, int(pre + b0 * ws_fs))
        bw_hi = max(bw_lo, int(pre + b1 * ws_fs))
    epochs = []
    for center in (onset_ws_indices or []):
        c = int(center)
        start, end = c - pre, c + post + 1
        if start >= 0 and end <= len(vm):
            clip = vm[start:end]
            if delta:
                if bw_lo is not None:
                    seg = clip[bw_lo:bw_hi]
                    base = np.nanmean(seg) if seg.size else np.nan
                    if not np.isfinite(base):
                        base = 0.0
                else:
                    base = (baseline_value if baseline_value is not None
                            else np.nanmean(clip))
                clip = clip - base
            epochs.append(clip)
    return epochs

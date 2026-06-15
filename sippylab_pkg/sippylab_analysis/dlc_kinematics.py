# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""DLC kinematics + movement detection.

WARNING: these three were lifted from INLINE procedural code (not clean function
defs) by the earlier audit. Logic transcribed from the audit; verify once against
your original analysis loop before trusting downstream numbers.
"""
import numpy as np
from .config import (CAM0_FS, WS_FS, MOVEMENT_THRESHOLD_Z, MOVEMENT_MIN_ITI_SEC,
                     MOVEMENT_BASELINE_SEC, MOVEMENT_BASELINE_THRESHOLD,
                     SOUND_PRE_EXCLUSION_SEC, SOUND_POST_EXCLUSION_SEC)


def compute_whisker_kinematics(df_dlc, bodypart='Whisker_1', fs=CAM0_FS):
    """Frame-to-frame distance + Z-score for a bodypart."""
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
                                 post_exclusion_sec=SOUND_POST_EXCLUSION_SEC):
    """Keep only movements NOT within a sound exclusion window."""
    ratio = ws_fs / cam_fs
    pre = pre_exclusion_sec * ws_fs
    post = post_exclusion_sec * ws_fs
    out = []
    for cam_frame in move_frames_cam:
        idx = cam_frame * ratio
        if all(not (s - pre <= idx <= s + post) for s in sound_ws_indices):
            out.append(int(idx))
    return out

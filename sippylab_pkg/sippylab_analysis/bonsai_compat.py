# -*- coding: utf-8 -*-
"""
Bonsai / behavior format compatibility layer.

Reads BOTH the old and new acquisition formats so the same ingestion code runs
on either, without renaming your raw files. Differences handled:

  video names   : old 'Camera0'/'Camera1'   vs  new 'cam0'/'cam1'
  sounds.csv    : old headerless (col 0)     vs  new header with 'sound_index'
  cam timestamps: old 'Timestamp_Camera{n}.csv' (col 0)
                  new 'VideoTimestamps_cam{n}.csv' ('host_elapsed_s')
  Bonsai states : old Id/ElapsedTime/CatchTrial vs new state_id/elapsed_time_s/CatchGo
                  (already normalized inside align_gostate_behavior)
"""
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv')
# match BOTH naming conventions
CAM_TOKENS = ['cam0', 'cam1', 'Camera0', 'Camera1']


def camera_sort_priority(path_string):
    """Sort cam0/Camera0 to top, cam1/Camera1 next, ties alphabetized. Handles both conventions."""
    s = path_string.lower()
    if 'cam0' in s or 'camera0' in s:
        return (0, path_string)
    if 'cam1' in s or 'camera1' in s:
        return (1, path_string)
    return (2, path_string)


def find_behavior_videos(bonsai_path):
    """Group behavior videos by folder, matching old AND new camera names."""
    base_folder = Path(bonsai_path)
    videos_by_folder = defaultdict(list)
    for item in base_folder.rglob('*'):
        if item.is_file() and item.suffix.lower() in VIDEO_EXTS:
            if any(tok in item.name for tok in CAM_TOKENS):
                videos_by_folder[str(item.parent)].append(str(item))
    for folder in videos_by_folder:
        videos_by_folder[folder].sort(key=camera_sort_priority)
    return dict(sorted(videos_by_folder.items()))


def read_sounds(folder):
    """Return the 1-D sound-index array from sounds.csv (old headerless OR new 'sound_index')."""
    path = os.path.join(folder, 'sounds.csv')
    raw = pd.read_csv(path, header=None)
    first = str(raw.iloc[0, 0]).strip()
    has_header = (first.lower() == 'sound_index') or \
                 (not first.replace('.', '', 1).lstrip('-').isdigit())
    if has_header:
        df = pd.read_csv(path)
        col = 'sound_index' if 'sound_index' in df.columns else df.columns[0]
        return df[col].to_numpy()
    return raw[0].to_numpy()


def read_cam_timestamps(folder, cam_index):
    """Return the 1-D camera timestamp array for cam 0 or 1 (old OR new filename/column)."""
    n = int(cam_index)
    new_path = os.path.join(folder, f'VideoTimestamps_cam{n}.csv')
    old_path = os.path.join(folder, f'Timestamp_Camera{n}.csv')
    if os.path.exists(new_path):
        df = pd.read_csv(new_path)
        if 'host_elapsed_s' in df.columns:
            return df['host_elapsed_s'].to_numpy()
        return df.to_numpy()[:, 0]
    if os.path.exists(old_path):
        return pd.read_csv(old_path).to_numpy()[:, 0]
    raise FileNotFoundError(
        f"No camera-{n} timestamps in {folder} "
        f"(looked for VideoTimestamps_cam{n}.csv and Timestamp_Camera{n}.csv)")


def detect_format(folder):
    """Return 'new' or 'old' for a behavior folder, by which files exist."""
    if os.path.exists(os.path.join(folder, 'VideoTimestamps_cam0.csv')):
        return 'new'
    if os.path.exists(os.path.join(folder, 'Timestamp_Camera0.csv')):
        return 'old'
    return 'unknown'

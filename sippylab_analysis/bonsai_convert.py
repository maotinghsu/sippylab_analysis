# -*- coding: utf-8 -*-
"""
Convert OLD-format Bonsai session folders to the NEW format, so the same
ingestion code (run_intermediate_structure.py) reads either version.

Three things differ between old and new Bonsai output:

  1. State-transitions CSV  (GoTone_StateTransitions.csv / StateTransitions.csv)
       old columns: Id, ElapsedTime, Trial          + value 'CatchTrial'
       new columns: state_id, elapsed_time_s, trial + value 'CatchGo'
     (Same filename in both versions; only headers/values change.)

  2. sounds.csv
       old: headerless, sound index in the first column
       new: has a header with a 'sound_index' column

  3. Camera timestamps
       old: Camera0.csv (+ Timestamp_Camera0.csv) and the Cam1 pair
       new: VideoTimestamps_cam0.csv / _cam1.csv with a 'host_elapsed_s' column

     The new 'host_elapsed_s' is exactly what the OLD code computed as
     cam_corrected_time:
         host_elapsed_s = hw*10e-10 + (host_time[0] - hw[0]*10e-10)
     where hw = Camera0.csv[:,1] and host_time = Timestamp_Camera0.csv[:,0].
     This formula is lifted verbatim from your old Intermediate_structure.py,
     so the converted timestamps drive identical alignment and fps.

Safety: the converter is idempotent (re-running is a no-op), backs up any file
it overwrites to '<name>.old_bonsai.bak', and never deletes your original
Camera*/Timestamp_* files.

Usage:
    from sippylab_analysis.bonsai_convert import convert_bonsai_session
    convert_bonsai_session(r"...\\Bonsai\\session_folder")

or from a terminal:
    python -m sippylab_analysis.bonsai_convert "FOLDER1" "FOLDER2" ...
"""
import os
import sys
import shutil
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication, QFileDialog

_STATE_FILES = ('GoTone_StateTransitions.csv', 'StateTransitions.csv')
_RENAME = {'Id': 'state_id', 'ElapsedTime': 'elapsed_time_s', 'Trial': 'trial'}
_TIME_SCALE = 10e-10  # == 1e-9; kept as the literal used in the original code


def _backup(path):
    bak = path + '.old_bonsai.bak'
    if not os.path.exists(bak):
        shutil.copy(path, bak)
    return bak


def convert_state_csv(path):
    """Rename old headers -> new and CatchTrial -> CatchGo. Idempotent."""
    df = pd.read_csv(path)
    if 'state_id' in df.columns:
        return f"  state: already new format ({os.path.basename(path)})"
    df = df.rename(columns=_RENAME)
    if 'state_id' in df.columns:
        df['state_id'] = df['state_id'].replace('CatchTrial', 'CatchGo')
    _backup(path)
    df.to_csv(path, index=False)
    return f"  state: converted {os.path.basename(path)} (backup made)"


def convert_sounds_csv(folder):
    """Old headerless sounds.csv -> new with a 'sound_index' column. Idempotent."""
    path = os.path.join(folder, 'sounds.csv')
    if not os.path.exists(path):
        return "  sounds.csv: not found (skipped)"
    # peek at the first line to detect whether a header already exists
    with open(path) as f:
        first = f.readline().strip()
    if 'sound_index' in first:
        return "  sounds.csv: already new format"
    col0 = pd.read_csv(path, header=None)[0]
    _backup(path)
    pd.DataFrame({'sound_index': col0.to_numpy()}).to_csv(path, index=False)
    return "  sounds.csv: converted (backup made)"


def build_video_timestamps(folder, cam):
    """Create VideoTimestamps_<cam>.csv from old Camera/Timestamp pair. Idempotent."""
    n = '0' if cam == 'cam0' else '1'
    out = os.path.join(folder, f'VideoTimestamps_{cam}.csv')
    cam_csv = os.path.join(folder, f'Camera{n}.csv')
    ts_csv = os.path.join(folder, f'Timestamp_Camera{n}.csv')
    if os.path.exists(out):
        return f"  {cam}: VideoTimestamps_{cam}.csv already exists (skipped)"
    if not (os.path.exists(cam_csv) and os.path.exists(ts_csv)):
        return f"  {cam}: source Camera{n}.csv/Timestamp_Camera{n}.csv missing (skipped)"
    hw = pd.read_csv(cam_csv).to_numpy()[:, 1]          # hardware counter (col index 1)
    host = pd.read_csv(ts_csv).to_numpy()[:, 0]          # host time (col index 0)
    offset = host[0] - hw[0] * _TIME_SCALE
    host_elapsed_s = hw * _TIME_SCALE + offset           # verbatim old-code formula
    pd.DataFrame({'host_elapsed_s': host_elapsed_s}).to_csv(out, index=False)
    return f"  {cam}: wrote VideoTimestamps_{cam}.csv ({len(host_elapsed_s)} frames)"


def convert_bonsai_session(folder):
    """Convert one old-format Bonsai session folder to new format, in place."""
    print(f"Converting: {folder}")
    for name in _STATE_FILES:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            print(convert_state_csv(p))
    print(convert_sounds_csv(folder))
    print(build_video_timestamps(folder, 'cam0'))
    print(build_video_timestamps(folder, 'cam1'))
    print("Done.\n")


def _is_bonsai_session(folder):
    """A folder is a convertible Bonsai session if it contains at least one
    of the state-transition CSVs (old or new format) [10]."""
    return any(os.path.exists(os.path.join(folder, name))
               for name in _STATE_FILES)


def convert_bonsai_tree(parent_folder):
    """Recursively find and convert every Bonsai session folder beneath
    parent_folder. A 'session folder' is detected by the presence of a
    state-transitions CSV (GoTone_StateTransitions.csv or
    StateTransitions.csv) [10]. Idempotent and safe to re-run."""
    session_folders = []

    # Include the parent itself if it is directly a session folder
    if _is_bonsai_session(parent_folder):
        session_folders.append(parent_folder)

    # Walk every subfolder looking for session folders
    for root, _dirs, _files in os.walk(parent_folder):
        if root == parent_folder:
            continue
        if _is_bonsai_session(root):
            session_folders.append(root)

    session_folders = sorted(set(session_folders))

    if len(session_folders) == 0:
        print(f"No Bonsai session folders found under:\n  {parent_folder}")
        print("(Looking for GoTone_StateTransitions.csv or "
              "StateTransitions.csv)")
        return []

    print(f"Found {len(session_folders)} Bonsai session folder(s) to convert:\n")
    for f in session_folders:
        print(f"  • {f}")
    print()

    for folder in session_folders:
        convert_bonsai_session(folder)

    print(f"✅ Batch conversion complete: {len(session_folders)} folder(s) processed.")
    return session_folders


def convert_bonsai_gui():
    """Pop up a folder-selection dialog, then recursively convert every Bonsai
    session folder inside the chosen parent folder."""
    app = QApplication.instance() or QApplication([])
    parent_folder = QFileDialog.getExistingDirectory(
        None,
        "Select the PARENT folder containing all Bonsai session folders to update",
        r"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu"
    )
    if not parent_folder:
        print("No folder selected. Exiting.")
        return []
    print(f"Selected parent folder:\n  {parent_folder}\n")
    return convert_bonsai_tree(parent_folder)


if __name__ == '__main__':
    # If folder paths are passed on the command line, convert each as before.
    # Otherwise, pop up the GUI folder picker for batch conversion.
    if len(sys.argv) >= 2:
        for folder in sys.argv[1:]:
            convert_bonsai_session(folder)
    else:
        convert_bonsai_gui()

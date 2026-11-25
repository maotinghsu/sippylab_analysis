# -*- coding: utf-8 -*-
"""PyQt-based QC preview for DLC pupil + face_2 + Whisker_1, with a session
runner that wraps :func:`analyze_dlc_sweep` and asks for preview ONCE per
session (declining suppresses future asks).

Usage in run_analysis.py (one-time setup near the top of a session, then per
cell):

    from sippylab_analysis import DLCQCRunner
    runner = DLCQCRunner()                                 # asks-once-then-quiet

    for cell_id, sweep_row in cells_to_analyze:
        df_dlc = pd.read_hdf(sweep_row['dlc_h5'])
        sound_ws_indices = ...                             # built as before
        behavior_df       = ...                            # Bonsai state-transitions df (optional)
        result = runner.analyze(df_dlc, sound_ws_indices,
                                behavior_df=behavior_df,
                                cell_id=cell_id)

The QC plot has 3 stacked panels (pupil-Z, face_2-Z, Whisker_1-Z) sharing an
x-axis in seconds, with **behavior events overlaid** as colored vertical bars
on every panel:

    Go              red
    NoGo            green
    CatchGo         purple
    Tone (generic)  grey
    Hit             gold (line)
    FalseAlarm      magenta (line)

Trial/tone states are drawn as filled `LinearRegionItem` bars (semi-transparent
short windows); outcome states (Hit / FalseAlarm) are drawn as crisp vertical
infinite-line items so they're visible at any zoom level.

The preview blocks until you close the window; closing returns control. The
runner then calls :func:`analyze_dlc_sweep` and returns its result.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import (CAM0_FS, WS_FS, SOUND_PLAYED_STATES,
                     SOUND_PRE_EXCLUSION_SEC, SOUND_POST_EXCLUSION_SEC)
from .dlc_kinematics import (compute_bodypart_kinematics, compute_pupil_diameter)
from .pupil_face_analysis import analyze_dlc_sweep

try:
    import pyqtgraph as pg
    from PyQt5.QtWidgets import (QApplication, QMessageBox, QWidget, QVBoxLayout,
                                 QHBoxLayout, QPushButton, QSlider, QLabel)
    from PyQt5.QtCore import Qt, QTimer
    _HAS_QT = True
except Exception:                # noqa: BLE001
    pg = None
    QApplication = None
    QMessageBox = None
    QWidget = QVBoxLayout = QHBoxLayout = QPushButton = QSlider = QLabel = None
    Qt = QTimer = None
    _HAS_QT = False

# cam0-video basename patterns (mirrors whisker_dlc.config.CAM0_PATTERNS).
_CAM0_PATTERNS = ("cam0", "camera0")

# One source of truth for body-part colors across movement traces, detected
# onset markers, the bottom-right video overlay, and both legends.
DLC_QC_BODY_COLORS = {
    'Whisker_1': (90, 180, 255),   # blue
    'face_2': (90, 230, 120),      # green
}


def pick_cam0_video(video_name_field, prefer_stem=None):
    """Resolve the cam0 .avi/.mp4 path from a sweep's ``Video_name`` field.

    ``Video_name`` in ``final_master_dataset`` is a ragged per-sweep list of
    video paths (bytes or str), sometimes wrapped one level deep like the other
    per-sweep object fields (``row['Video_name'][0]``).

    ``prefer_stem`` (recommended): a string — typically the DLC good-tracking h5
    basename (e.g. ``MTH055_cell1_GoNoGo_Camera0_2026-02-24T11_54_53``) — whose
    embedded video stem identifies the EXACT video the tracking came from. When
    given, the entry whose basename (minus extension) is contained in
    ``prefer_stem`` is returned first, so the QC video always matches the tracking
    (each sweep has its own video; a sweep-agnostic 'cam0' pick can grab the wrong
    sweep's video and misalign the playhead). Falls back to the first entry whose
    basename contains 'cam0' / 'camera0', then the first path. None if nothing
    usable is found.
    """
    import os as _os
    field = video_name_field
    # Unwrap a length-1 object wrapper (same pattern as Bonsai_StateTransitions).
    if isinstance(field, (list, tuple, np.ndarray)) and len(field) == 1 \
            and isinstance(field[0], (list, tuple, np.ndarray)):
        field = field[0]
    if field is None or (isinstance(field, float)):
        return None
    try:
        items = list(field)
    except TypeError:
        return None

    def _dec(x):
        return x.decode('utf-8', 'ignore') if isinstance(x, bytes) else str(x)

    paths = [_dec(v) for v in items if v is not None]
    paths = [p for p in paths if p and p.lower() != 'nan']
    # 1. Prefer the video whose basename matches the DLC-tracking stem, so the QC
    #    video is the exact one the tracking was produced from.
    if prefer_stem:
        _ps = str(prefer_stem).lower()
        for p in paths:
            _vb = _os.path.splitext(_os.path.basename(p))[0].lower()
            if _vb and _vb in _ps:
                return p
    # 2. Otherwise the first cam0/camera0 entry.
    for p in paths:
        if any(pat in _os.path.basename(p).lower() for pat in _CAM0_PATTERNS):
            return p
    return paths[0] if paths else None


# colors / patterns for the behavior overlays (BGRA-style alpha=90 = light)
_TRIAL_COLORS = {
    'Go':      (255, 0,   0,   90),    # red
    'NoGo':    (0,   200, 0,   90),    # green
    'CatchTrial': (160, 0, 200, 90),   # purple — single catch category for preview
    'CatchGo': (160, 0,   200, 90),    # purple (kept for back-compat)
    'CatchNoGo': (160, 0, 200, 90),    # purple (same family)
    'Tone':    (150, 150, 150, 90),    # grey (generic / non-classified tones)
}
_OUTCOME_LINES = {                     # crisp vertical lines (no fill)
    'Hit':        ((255, 200, 0), pg.QtCore.Qt.SolidLine   if _HAS_QT else None),  # gold
    'FalseAlarm': ((255, 0,   180), pg.QtCore.Qt.DashLine  if _HAS_QT else None),  # magenta
}
_TONE_BAR_SEC = 0.1                    # match Behavior_ephys_preview convention


def _ensure_qapp():
    """Get or create a QApplication so QMessageBox / pyqtgraph windows show."""
    if not _HAS_QT:
        raise RuntimeError("PyQt5 + pyqtgraph not available — install them or "
                           "use the runner with ask_via_qt=False (terminal input).")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _add_event_overlays(plot, behavior_df, ws_fs, cam_fs=CAM0_FS,
                        pre_exclusion_sec=None, post_exclusion_sec=None,
                        clock='auto'):
    """Add tone bars + outcome lines onto a pyqtgraph plot, time in seconds.

    The event time depends on the clock the underlying TRACE is drawn on — mixing
    the two clocks (which are offset by seconds per sweep) is the classic bug:

    * ``clock='cam'`` — the trace is CAMERA-native (DLC movement panels / video):
      each event's time = ``cam0_index / cam_fs`` (the true per-event camera
      frame, computed by the acquisition's timestamp alignment).
    * ``clock='ws'`` — the trace is WAVESURFER-native (lick / Vm panels): each
      event's time = ``Wavesurfer / ws_fs``.
    * ``clock='auto'`` (default) — use ``cam0_index`` if the column exists, else
      ``Wavesurfer``. Only correct when the trace is camera-native; callers with
      a WaveSurfer-native trace MUST pass ``clock='ws'``.

    When ``pre_exclusion_sec`` / ``post_exclusion_sec`` are given, also shade the
    spontaneous-movement TONE-EXCLUSION window ``[tone - pre, tone + post]`` —
    but ONLY around states where a sound actually played
    (``config.SOUND_PLAYED_STATES``). Catch trials still get their coloured bar
    (they ARE trials) yet are NOT shaded, because no sound plays on them and the
    analysis does not exclude around them. The QC must show what the analysis does.
    """
    if behavior_df is None or 'state_id' not in behavior_df.columns:
        return
    if clock == 'ws':
        _use_cam = False
    elif clock == 'cam':
        _use_cam = 'cam0_index' in behavior_df.columns
    else:  # 'auto'
        _use_cam = 'cam0_index' in behavior_df.columns
    if not _use_cam and 'Wavesurfer' not in behavior_df.columns:
        return
    _shade = (pre_exclusion_sec is not None) and (post_exclusion_sec is not None)
    tvals = list(behavior_df['cam0_index'] if _use_cam
                 else behavior_df['Wavesurfer'])
    states = list(behavior_df['state_id'])
    _divisor = float(cam_fs) if _use_cam else float(ws_fs)
    for tv, st in zip(tvals, states):
        if tv is None or (isinstance(tv, float) and np.isnan(tv)):
            continue
        t = float(tv) / _divisor
        if st in _TRIAL_COLORS:
            # Exclusion window first (behind the crisp tone bar). Only states
            # where a SOUND ACTUALLY PLAYED anchor a window — never catch trials.
            if _shade and st in SOUND_PLAYED_STATES:
                ex = pg.LinearRegionItem(
                    values=[t - pre_exclusion_sec, t + post_exclusion_sec],
                    brush=pg.mkBrush((150, 150, 150, 45)),
                    pen=pg.mkPen(None), hoverPen=pg.mkPen(None), movable=False)
                plot.addItem(ex)
            lr = pg.LinearRegionItem(
                values=[t, t + _TONE_BAR_SEC],
                brush=pg.mkBrush(_TRIAL_COLORS[st]),
                pen=pg.mkPen(None), hoverPen=pg.mkPen(None), movable=False)
            plot.addItem(lr)
        elif st in _OUTCOME_LINES:
            color, style = _OUTCOME_LINES[st]
            ln = pg.InfiniteLine(pos=t, angle=90, movable=False,
                                 pen=pg.mkPen(color, width=2, style=style))
            plot.addItem(ln)


def qc_preview_dlc_sweep(df_dlc, behavior_df=None, cam_fs=CAM0_FS, ws_fs=WS_FS,
                         title="DLC QC preview",
                         pupil_p_thresh=None, pupil_min_open=None,
                         pupil_min_close_frames=None,
                         pre_exclusion_sec=SOUND_PRE_EXCLUSION_SEC,
                         post_exclusion_sec=SOUND_POST_EXCLUSION_SEC,
                         video_path=None, onset_frames=None,
                         video_frame_offset=0):
    """PyQt QC preview of one sweep's DLC tracking, optionally with the video.

    Movement panels (z-score, x-axis in seconds, linked): Pupil ΔDiameter
    (signed), face_2 distance, Whisker_1 distance — each with a dashed
    ``MOVEMENT_THRESHOLD_Z`` line and the behavior overlays (Go/NoGo/Catch bars,
    Hit/FalseAlarm lines, shaded tone-exclusion windows).

    ``onset_frames`` (optional): mark the DETECTED MOVEMENT ONSETS on each panel,
    so you can check they are labeled correctly. Shape::

        {'Pupil':   {'Dilation': [...], 'Constriction': [...], 'kept': [...]},
         'Whisker': {'Onset': [...], 'kept': [...]},
         'Face':    {'Onset': [...], 'kept': [...]}}

    All values are **CAMERA FRAMES** (never WaveSurfer samples) — the panels are
    camera-native, so passing ws indices here would place every marker seconds off
    (the two clocks are offset per sweep). ``'kept'`` lists the onsets that SURVIVED
    tone exclusion; any onset not in ``'kept'`` is drawn hollow/dimmed, so a
    rejected onset is visibly one sitting inside a grey exclusion band.

    ``video_path`` (optional): a cam0 ``.avi``/``.mp4`` for this sweep. When given and
    openable, the layout becomes a **2×2 grid** — top-left Pupil, top-right
    Whisker, bottom-left face_2, bottom-right the video — with Play/Pause + a
    scrub slider + a frame readout beneath it. A vertical PLAYHEAD line on the
    three movement panels tracks the current video frame (frame ``f`` ↔ time
    ``f / cam_fs`` s, since DLC tracked the cam0 video at ``cam_fs``). Without a
    usable video it falls back to the original stacked 3-panel layout.
    ``video_frame_offset`` is the first original-video frame represented by
    ``df_dlc`` after applying ``Trimmed_time``.

    Blocks until the window is closed. Returns None.
    """
    _ensure_qapp()
    from .config import MOVEMENT_THRESHOLD_Z

    pupil_kwargs = {}
    if pupil_p_thresh is not None: pupil_kwargs['p_thresh'] = pupil_p_thresh
    if pupil_min_open is not None: pupil_kwargs['min_open'] = pupil_min_open
    if pupil_min_close_frames is not None: pupil_kwargs['min_close_frames'] = pupil_min_close_frames
    pupil_df = compute_pupil_diameter(df_dlc, fs=cam_fs, **pupil_kwargs)
    face_df = compute_bodypart_kinematics(df_dlc, 'face_2', fs=cam_fs)
    whisker_df = compute_bodypart_kinematics(df_dlc, 'Whisker_1', fs=cam_fs)

    # Pupil panel shows the SIGNED ΔDiameter z-score (dilation > 0,
    # constriction < 0) so direction is visible; face/whisker are non-negative
    # movement-speed z-scores.
    pupil_z = pupil_df['Z-score_DiameterChange_signed'].to_numpy()
    face_z = face_df['Z-score_Distance'].to_numpy()
    whisk_z = whisker_df['Z-score_Distance'].to_numpy()
    n = min(len(pupil_z), len(face_z), len(whisk_z))
    time_s = np.arange(n) / cam_fs

    _present_states = (set(behavior_df['state_id'])
                       if behavior_df is not None
                       and 'state_id' in behavior_df.columns else set())
    _legend_entries = [
        ('Go',         pg.mkPen((255, 0,   0  ), width=5)),
        ('NoGo',       pg.mkPen((0,   200, 0  ), width=5)),
        ('CatchTrial', pg.mkPen((160, 0,   200), width=5)),
        ('Tone',       pg.mkPen((150, 150, 150), width=5)),
        ('Hit',        pg.mkPen((255, 200, 0  ), width=2)),
        ('FalseAlarm', pg.mkPen((255, 0,   180), width=2,
                                style=pg.QtCore.Qt.DashLine)),
    ]

    # --- movement-onset markers (camera frames) ------------------------------
    # Panel display name -> key in `onset_frames`. Kept in one place so the
    # stacked and 2x2 layouts (which pass the same names) stay in sync.
    _onsets = onset_frames or {}
    _PANEL_KEY = {
        "Pupil ΔDiameter (signed)": 'Pupil',
        "Whisker_1 distance":       'Whisker',
        "face_2 distance":          'Face',
    }
    _ONSET_BODY_COLOR = {
        'Whisker': DLC_QC_BODY_COLORS['Whisker_1'],
        'Face': DLC_QC_BODY_COLORS['face_2'],
    }
    # Pupil event styles stay directional. Face/whisker ``Onset`` color is
    # selected from the panel/body-part mapping above.
    _ONSET_STYLE = {
        'Dilation':     ('t1', (255, 90,  90)),    # up triangle  — red
        'Constriction': ('t',  (90,  160, 255)),   # down triangle — blue
    }
    _ONSET_LABEL = {
        'Dilation':     'Pupil dilation',
        'Constriction': 'Pupil constriction',
    }

    def _onset_style(panel_key, event_type):
        if event_type == 'Onset' and panel_key in _ONSET_BODY_COLOR:
            return 'o', _ONSET_BODY_COLOR[panel_key]
        return _ONSET_STYLE.get(event_type)

    def _draw_onsets(p, name, signal):
        """Scatter the detected onsets for this panel at their own signal value.

        Filled+bright = SURVIVED tone exclusion; hollow+dim = rejected (it will be
        sitting inside a shaded exclusion window)."""
        panel_key = _PANEL_KEY.get(name, '')
        spec = _onsets.get(panel_key, None)
        if not spec:
            return
        kept = set(int(f) for f in spec.get('kept', []) or [])
        legend_done = set()
        for etype in ('Dilation', 'Constriction', 'Onset'):
            frames = spec.get(etype)
            if not frames:
                continue
            style = _onset_style(panel_key, etype)
            if style is None:
                continue
            symbol, rgb = style
            for _keep in (True, False):
                fr = [int(f) for f in frames
                      if 0 <= int(f) < n and ((int(f) in kept) == _keep)]
                if not fr:
                    continue
                xs = [time_s[f] for f in fr]
                ys = [float(signal[f]) for f in fr]
                if _keep:
                    brush, pen, sz = pg.mkBrush(rgb), pg.mkPen('k', width=1), 11
                else:
                    brush = pg.mkBrush(None)
                    pen, sz = pg.mkPen(rgb + (150,), width=2), 10
                p.addItem(pg.ScatterPlotItem(
                    x=xs, y=ys, symbol=symbol, size=sz, brush=brush, pen=pen,
                    name=None))
                legend_done.add((etype, _keep))
        return legend_done

    def _style_panel(p, name, signal, color, add_legend, add_xlabel):
        """Apply the shared movement-panel styling (signal, threshold, overlays,
        eye-closed shading, legend) to plot ``p``. Returns nothing."""
        p.setTitle(name)
        if add_legend:
            p.addLegend(offset=(10, 10))
            for _st, _pen in _legend_entries:
                if _st in _present_states:
                    p.plot([], [], pen=_pen, name=_st)
            if _present_states & set(SOUND_PLAYED_STATES):
                p.plot([], [], pen=pg.mkPen((150, 150, 150), width=8),
                       name=(f'excluded tone window '
                             f'(-{pre_exclusion_sec:g}..+{post_exclusion_sec:g} s)'))
            if _onsets:
                for _et, (_sym, _rgb) in _ONSET_STYLE.items():
                    if any(_et in s for s in _onsets.values() if s):
                        _label = _ONSET_LABEL[_et]
                        p.plot([], [], pen=None, symbol=_sym, symbolSize=10,
                               symbolBrush=pg.mkBrush(_rgb),
                               symbolPen=pg.mkPen('k', width=1),
                               name=f'{_label}: kept (filled)')
                        p.plot([], [], pen=None, symbol=_sym, symbolSize=10,
                               symbolBrush=pg.mkBrush(None),
                               symbolPen=pg.mkPen(_rgb + (150,), width=2),
                               name=(f'{_label}: rejected '
                                     '(hollow; tone window)'))
                for _key, _bodypart in (('Whisker', 'Whisker_1'),
                                        ('Face', 'face_2')):
                    if 'Onset' not in (_onsets.get(_key) or {}):
                        continue
                    _rgb = DLC_QC_BODY_COLORS[_bodypart]
                    _label = f'{_bodypart} onset'
                    p.plot([], [], pen=None, symbol='o', symbolSize=10,
                           symbolBrush=pg.mkBrush(_rgb),
                           symbolPen=pg.mkPen('k', width=1),
                           name=f'{_label}: kept (filled)')
                    p.plot([], [], pen=None, symbol='o', symbolSize=10,
                           symbolBrush=pg.mkBrush(None),
                           symbolPen=pg.mkPen(_rgb + (150,), width=2),
                           name=(f'{_label}: rejected '
                                 '(hollow; tone window)'))
        p.plot(time_s, signal[:n], pen=pg.mkPen(color, width=1))
        p.setLabel('left', 'Z-score')
        p.showGrid(x=True, y=True)
        p.addLine(y=MOVEMENT_THRESHOLD_Z, pen=pg.mkPen(
            (140, 140, 140), style=pg.QtCore.Qt.DashLine))
        is_pupil = (name.startswith('Pupil'))
        if is_pupil:
            p.addLine(y=-MOVEMENT_THRESHOLD_Z, pen=pg.mkPen(
                (140, 140, 140), style=pg.QtCore.Qt.DashLine))
            if 'eye_closed' in pupil_df:
                closed = pupil_df['eye_closed'].to_numpy(dtype=bool)[:n]
                if closed.any():
                    edges = np.diff(np.r_[0, closed.astype(int), 0])
                    for s, e in zip(np.where(edges == 1)[0],
                                    np.where(edges == -1)[0]):
                        p.addItem(pg.LinearRegionItem(
                            values=[time_s[s], time_s[min(e, n - 1)]],
                            brush=pg.mkBrush((80, 80, 80, 50)),
                            pen=pg.mkPen(None), hoverPen=pg.mkPen(None),
                            movable=False))
        # Movement panels are CAMERA-native → place events on the camera clock.
        _add_event_overlays(p, behavior_df, ws_fs, cam_fs=cam_fs,
                            pre_exclusion_sec=pre_exclusion_sec,
                            post_exclusion_sec=post_exclusion_sec, clock='cam')
        # Onset markers last so they sit on top of the trace + shaded windows.
        _draw_onsets(p, name, signal)
        if add_xlabel:
            p.setLabel('bottom', 'Time', units='s')

    # --- 2x2 layout with video, if a usable cam0 video was supplied ----------
    if video_path:
        # Per-frame (x, y) tracking points to overlay on the video: pupil points,
        # Whisker_1, face_2 (the bodyparts the movement panels use). Colored by
        # group. Coordinates are DLC pixels (x=col, y=row), which overlay the
        # row-major ImageItem directly.
        _scorer = df_dlc.columns[0][0] if len(df_dlc.columns) else None
        _track_groups = [
            ('Pupil', ['Pupil_up', 'Pupil_down', 'Pupil_left', 'Pupil_right'],
             (255, 80, 80)),    # pupil — red
            ('Whisker_1', ['Whisker_1'], DLC_QC_BODY_COLORS['Whisker_1']),
            ('face_2', ['face_2'], DLC_QC_BODY_COLORS['face_2']),
        ]
        _track = []            # list of (x_array, y_array, (r,g,b))
        _track_legend = []     # list of (label, (r,g,b)) for groups with data
        for _label, _bps, _col in _track_groups:
            _found = False
            for _bp in _bps:
                try:
                    _x = df_dlc[(_scorer, _bp, 'x')].to_numpy(dtype=float)
                    _y = df_dlc[(_scorer, _bp, 'y')].to_numpy(dtype=float)
                except (KeyError, TypeError, ValueError):
                    continue
                _track.append((_x, _y, _col))
                _found = True
            if _found:
                _track_legend.append((_label, _col))
        if _qc_video_layout(video_path, cam_fs, time_s, n,
                            pupil_z, whisk_z, face_z, _style_panel, title,
                            track_points=_track, track_legend=_track_legend,
                            video_frame_offset=video_frame_offset):
            return                                # video window shown + closed
        # else: fell through (video unopenable) -> stacked layout below

    # --- Fallback: stacked 3-panel layout (no video) -------------------------
    win = pg.GraphicsLayoutWidget(show=True, title=title)
    win.resize(1100, 800)
    panels = [
        ("Pupil ΔDiameter (signed)", pupil_z, (220, 130, 30)),
        ("face_2 distance", face_z, DLC_QC_BODY_COLORS['face_2']),
        ("Whisker_1 distance", whisk_z,
         DLC_QC_BODY_COLORS['Whisker_1']),
    ]
    plots = []
    for i, (name, signal, color) in enumerate(panels):
        p = win.addPlot()
        if i > 0:
            p.setXLink(plots[0])
        _style_panel(p, name, signal, color,
                     add_legend=(i == 0), add_xlabel=(i == len(panels) - 1))
        plots.append(p)
        win.nextRow()
    pg.exec()


def _qc_video_layout(video_path, cam_fs, time_s, n,
                     pupil_z, whisk_z, face_z, style_panel, title,
                     track_points=None, track_legend=None,
                     video_frame_offset=0):
    """2x2 QC layout with a draggable/playable video (bottom-right) synced to a
    playhead on the three movement panels. ``track_points`` (list of
    ``(x_array, y_array, (r,g,b))``) is overlaid on the video as scatter dots,
    updated to the current frame; ``track_legend`` (list of ``(label, (r,g,b))``)
    draws a color key on the video. Returns True if the video opened and the
    window was shown; False if the video could not be opened (caller then falls
    back to the stacked layout)."""
    try:
        import cv2
    except Exception as _e:
        print(f"   [QC video] OpenCV (cv2) import failed: {_e!r}\n"
              f"   -> install it in THIS env, e.g.  pip install opencv-python\n"
              f"   Using the 3-panel layout for now.")
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        print(f"   [QC video] could not open video ({video_path}); "
              f"using 3-panel layout.")
        return False
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    header_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    video_frame_offset = max(0, int(video_frame_offset or 0))
    if n_video <= 0:
        n_video = video_frame_offset + n          # trust tracking length
    available_video = max(0, n_video - video_frame_offset)
    n_frames = min(available_video, n) if n else available_video
    if n_frames <= 0:
        cap.release()
        print("   [QC video] zero frames; using 3-panel layout.")
        return False

    root = QWidget()
    root.setWindowTitle(title)
    vbox = QVBoxLayout(root)
    glw = pg.GraphicsLayoutWidget()
    vbox.addWidget(glw, stretch=1)

    # 2x2: TL pupil, TR whisker, BL face, BR video.
    p_pupil = glw.addPlot(row=0, col=0)
    p_whisk = glw.addPlot(row=0, col=1)
    p_face = glw.addPlot(row=1, col=0)
    vb_video = glw.addViewBox(row=1, col=1, lockAspect=True, invertY=True,
                              enableMouse=True)
    # axisOrder is an ImageItem option (NOT a setImage kwarg): array[row, col] ->
    # (y, x); with invertY on the ViewBox, row 0 sits at the top -> upright frame.
    img_item = pg.ImageItem(axisOrder='row-major')
    vb_video.addItem(img_item)
    # DLC tracking overlay (drawn on top of the frame; updated per frame).
    track_points = track_points or []
    track_scatter = pg.ScatterPlotItem(size=9, pen=pg.mkPen(None))
    vb_video.addItem(track_scatter)
    # Color key for the tracking dots, anchored top-left inside the video.
    if track_legend:
        vid_legend = pg.LegendItem(offset=(8, 8),
                                   brush=pg.mkBrush(0, 0, 0, 130),
                                   labelTextColor=(235, 235, 235))
        vid_legend.setParentItem(vb_video)
        for _lname, _lcol in track_legend:
            _sample = pg.ScatterPlotItem(size=10, brush=pg.mkBrush(_lcol),
                                         pen=pg.mkPen(None))
            vid_legend.addItem(_sample, _lname)

    style_panel(p_pupil, "Pupil ΔDiameter (signed)", pupil_z,
                (220, 130, 30), add_legend=True, add_xlabel=True)
    style_panel(p_whisk, "Whisker_1 distance", whisk_z,
                DLC_QC_BODY_COLORS['Whisker_1'],
                add_legend=False, add_xlabel=True)
    style_panel(p_face, "face_2 distance", face_z,
                DLC_QC_BODY_COLORS['face_2'],
                add_legend=False, add_xlabel=True)
    p_whisk.setXLink(p_pupil)
    p_face.setXLink(p_pupil)

    # Playhead lines (one per movement panel), synced to the video frame.
    playheads = []
    for p in (p_pupil, p_whisk, p_face):
        ln = pg.InfiniteLine(pos=0.0, angle=90, movable=False,
                             pen=pg.mkPen((255, 140, 0), width=2))
        p.addItem(ln)
        playheads.append(ln)

    # Controls: Play/Pause + scrub slider + frame readout.
    hbox = QHBoxLayout()
    btn = QPushButton("Play")
    slider = QSlider(Qt.Horizontal)
    slider.setRange(0, max(0, n_frames - 1))
    lbl = QLabel(
        f"frame 0 / {n_frames - 1} (source {video_frame_offset})   t=0.000 s")
    hbox.addWidget(btn)
    hbox.addWidget(slider, stretch=1)
    hbox.addWidget(lbl)
    vbox.addLayout(hbox)

    state = {'frame': -1, 'playing': False}

    def _display(frame_bgr, f):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_item.setImage(rgb, autoLevels=False, levels=(0, 255))
        # DLC tracking dots for THIS frame (skip NaN / out-of-range).
        spots = []
        for x_arr, y_arr, col in track_points:
            if f < len(x_arr):
                xv, yv = x_arr[f], y_arr[f]
                if np.isfinite(xv) and np.isfinite(yv):
                    spots.append({'pos': (float(xv), float(yv)),
                                  'brush': pg.mkBrush(col)})
        track_scatter.setData(spots)
        t = f / cam_fs
        for ln in playheads:
            ln.setValue(t)
        lbl.setText(
            f"frame {f} / {n_frames - 1} "
            f"(source {video_frame_offset + f})   t={t:.3f} s")
        state['frame'] = f

    def seek(f):
        f = int(max(0, min(f, n_frames - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_offset + f)
        ok, fr = cap.read()
        if ok:
            _display(fr, f)

    def advance():
        # Sequential read (fast; no per-frame seek) for smooth playback.
        ok, fr = cap.read()
        if not ok:
            seek(0)                               # loop back to the start
            return
        _display(fr, state['frame'] + 1)
        slider.blockSignals(True)
        slider.setValue(state['frame'])
        slider.blockSignals(False)
        if state['frame'] >= n_frames - 1:
            seek(0)

    if header_fps and abs(header_fps - cam_fs) / cam_fs > 0.01:
        print(f"   [QC video] header FPS {header_fps:.3f} differs from aligned "
              f"rate {cam_fs:.3f}; playback uses the aligned rate")
    timer = QTimer()
    timer.setInterval(max(1, int(round(1000.0 / cam_fs))))
    timer.timeout.connect(advance)

    def on_slider(v):                             # user drag (programmatic sets
        seek(v)                                   # are blocked, so only users)

    slider.valueChanged.connect(on_slider)

    def toggle():
        if state['playing']:
            timer.stop(); btn.setText("Play"); state['playing'] = False
        else:
            timer.start(); btn.setText("Pause"); state['playing'] = True

    btn.clicked.connect(toggle)

    seek(0)                                        # show first frame
    root.resize(1400, 950)
    root.show()
    pg.exec()
    timer.stop()
    cap.release()
    return True


def _ask_yes_no(question, default_yes=True, via_qt=True):
    """Yes/No prompt — QMessageBox if available, else terminal input."""
    if via_qt and _HAS_QT:
        _ensure_qapp()
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Question)
        msg.setWindowTitle("DLC QC")
        msg.setText(question)
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.Yes if default_yes else QMessageBox.No)
        return msg.exec_() == QMessageBox.Yes
    while True:
        ans = input(question + "  (y/n): ").strip().lower()
        if ans in ('y', 'yes'):
            return True
        if ans in ('n', 'no'):
            return False


def onset_frames_from_result(res, df_dlc=None, cam_fs=CAM0_FS, ws_fs=WS_FS,
                             offset=None):
    """Build the ``onset_frames`` dict for :func:`qc_preview_dlc_sweep` from an
    :func:`analyze_dlc_sweep` result.

    Everything returned is in CAMERA FRAMES. The ``*_onset_frames`` keys are
    already camera frames (all detected crossings, pre-exclusion); the KEPT sets
    come from the ``*_spont_ws_indices`` (WaveSurfer) mapped back through
    :func:`ws_indices_to_cam_frames` with the same ``offset`` the analysis used.

    Pupil is split into Dilation / Constriction via
    :func:`directional_pupil_onsets` (the magnitude detector in
    ``analyze_dlc_sweep`` does not distinguish direction).
    """
    from .dlc_kinematics import ws_indices_to_cam_frames
    from .pupil_face_analysis import directional_pupil_onsets

    if offset is None:
        offset = float(res.get('offset', 0.0))

    def _cam(ws):
        return ws_indices_to_cam_frames(ws, cam_fs=cam_fs, ws_fs=ws_fs,
                                        offset=offset)

    out = {}
    pupil_df = res.get('pupil_df')
    if pupil_df is not None:
        try:
            d = directional_pupil_onsets(
                pupil_df, res.get('sound_ws_indices') or [],
                cam_fs=cam_fs, ws_fs=ws_fs, offset=offset)
            out['Pupil'] = {
                'Dilation': list(d['dilation_frames']),
                'Constriction': list(d['constriction_frames']),
                'kept': _cam(d['dilation_ws_indices'])
                        + _cam(d['constriction_ws_indices']),
            }
        except Exception as _e:      # never let QC break the analysis
            print(f"   [QC onsets] pupil direction split failed: {_e!r}")
    if res.get('whisker_onset_frames') is not None:
        out['Whisker'] = {
            'Onset': list(res['whisker_onset_frames']),
            'kept': _cam(res.get('whisker_spont_ws_indices')),
        }
    if res.get('face_onset_frames') is not None:
        out['Face'] = {
            'Onset': list(res['face_onset_frames']),
            'kept': _cam(res.get('face_spont_ws_indices')),
        }
    return out


class DLCQCRunner:
    """Run DLC analysis with either explicit or legacy ask-once QC previewing.

    With ``preview=True`` or ``False`` on :meth:`analyze`, the caller explicitly
    selects randomized QC samples without another question. With ``preview=None``
    (the backward-compatible default), behavior remains:

    - First cell: ask **"Preview cell <id>?"**.
        - YES  → show :func:`qc_preview_dlc_sweep`, then analyze.
        - NO   → analyze without preview AND silence future asks for the
                 remaining cells in this session.
    - Each subsequent YES preview keeps the question alive on the next cell.
      Saying NO at any time flips the runner into silent mode for the rest
      of the session.

    Use :meth:`reset` to re-enable the question (e.g. between sessions or
    after a re-load).
    """

    def __init__(self, ask_via_qt=True):
        self._skip_preview = False
        self._ask_via_qt = ask_via_qt

    @property
    def previewing(self):
        return not self._skip_preview

    def reset(self):
        """Re-enable the preview question (asks again on the next call)."""
        self._skip_preview = False

    def analyze(self, df_dlc, sound_ws_indices, behavior_df=None, cell_id=None,
                cam_fs=CAM0_FS, ws_fs=WS_FS, video_path=None,
                offset=0.0, onset_offset=None, preview=None,
                video_frame_offset=0, **analyze_kwargs):
        """Run :func:`analyze_dlc_sweep`, then optionally preview it. Returns the dict.

        The analysis runs FIRST so the preview can mark the DETECTED MOVEMENT
        ONSETS it produced — that is the point of the QC: check the onsets are
        labeled correctly. (Previewing first would have nothing to mark.)

        ``video_path`` (optional cam0 .avi/.mp4) is forwarded to the preview, giving
        the 2×2 movement-panels + draggable/playable video layout.
        ``offset`` is the sweep's camera<->WaveSurfer offset (WS samples). The
        same value is used for tone exclusion, returned WS onset indices, and
        mapping the kept markers back onto the camera-native QC panels.
        ``onset_offset`` is retained as a backward-compatible alias.
        ``preview`` controls sampling-aware callers: ``True`` previews without
        another per-cell question, ``False`` skips preview, and ``None`` keeps
        the legacy ask-once behavior.
        """
        if onset_offset is not None:
            if offset != 0.0 and not np.isclose(offset, onset_offset):
                raise ValueError("offset and onset_offset must match")
            offset = onset_offset
        res = analyze_dlc_sweep(
            df_dlc, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
            offset=offset, **analyze_kwargs)
        want_preview = bool(preview) if preview is not None else False
        if preview is None and not self._skip_preview:
            label = f"cell {cell_id}" if cell_id is not None else "this cell"
            want_preview = _ask_yes_no(f"Preview DLC tracking for {label}?",
                                       default_yes=True, via_qt=self._ask_via_qt)
            if not want_preview:
                # decline silences future asks for this session
                self._skip_preview = True
                print("   (preview disabled for the rest of this session; "
                      "call runner.reset() to re-enable)")
        if want_preview:
            label = f"cell {cell_id}" if cell_id is not None else "this cell"
            qc_preview_dlc_sweep(
                df_dlc, behavior_df=behavior_df,
                cam_fs=cam_fs, ws_fs=ws_fs,
                title=f"DLC QC — {label}", video_path=video_path,
                video_frame_offset=video_frame_offset,
                onset_frames=onset_frames_from_result(
                    res, df_dlc=df_dlc, cam_fs=cam_fs, ws_fs=ws_fs,
                    offset=offset))
        return res


# =========================================================
# Spontaneous-lick QC (Section 2.2) — lick trace + detected events
# =========================================================
def qc_preview_spontaneous_licks(lick_trace, spont_lick_indices,
                                 sound_ws_indices=None, ws_fs=WS_FS,
                                 tone_pre_sec=0.3, tone_post_sec=1.0,
                                 threshold=None, behavior_df=None,
                                 vm_trace=None,
                                 title="Spontaneous-lick QC"):
    """PyQt preview of a lick trace with the detected spontaneous licks marked.

    pyqtgraph window (x-axis in seconds). The lick panel shows:
      * the raw lick voltage trace,
      * a green vertical line at each DETECTED spontaneous first-lick onset
        (``spont_lick_indices``, WaveSurfer samples),
      * light-grey shaded spans over each EXCLUDED tone window
        ``[tone - tone_pre_sec, tone + tone_post_sec]`` (the region the detector
        rejected as tone-evoked — any lick inside it is NOT counted spontaneous),
      * when ``behavior_df`` is given (a state-transitions df with ``Wavesurfer``
        + ``state_id``), the individual tone events colored by type — Go (red) /
        NoGo (green) / CatchTrial (purple) bars, Hit / FalseAlarm lines — via the
        same overlay the DLC QC uses, and
      * an optional dashed line at the lick detection ``threshold``.

    ``vm_trace`` (optional): the sweep's whole-trace Vm (same length/clock as the
    lick trace — WaveSurfer samples at ``ws_fs``). When given, a **Vm panel is
    stacked ABOVE the lick panel** with a LINKED x-axis, carrying the same tone
    windows / event bars / spontaneous-lick lines, so you can see the membrane
    potential around each detected spontaneous lick.

    Blocks until the window is closed. Returns None.
    """
    _ensure_qapp()
    lick = np.asarray(lick_trace, dtype=float)
    n = len(lick)
    time_s = np.arange(n) / ws_fs

    win = pg.GraphicsLayoutWidget(show=True, title=title)

    # Optional Vm panel on top (linked x). Both panels share the same overlays.
    p_vm = None
    vm = None
    if vm_trace is not None:
        vm = np.asarray(vm_trace, dtype=float)
        win.resize(1200, 750)
        p_vm = win.addPlot(row=0, col=0, title=title)
        p_vm.setLabel('left', 'Vm (mV)')
        p_vm.showGrid(x=True, y=True)
        win.nextRow()
        p = win.addPlot(row=1, col=0)
        p.setLabel('left', 'Lick (V)')
        p.setXLink(p_vm)
    else:
        win.resize(1200, 500)
        p = win.addPlot(title=title)
        p.setLabel('left', 'Lick (V)')
    p.setLabel('bottom', 'Time', units='s')
    p.showGrid(x=True, y=True)
    p.addLegend(offset=(10, 10))

    # Excluded tone windows (drawn first, behind the trace) — on BOTH panels.
    _n_excl = 0
    _panels = [p] + ([p_vm] if p_vm is not None else [])
    for i, s in enumerate(sound_ws_indices or []):
        try:
            t = float(s) / ws_fs
        except (TypeError, ValueError):
            continue
        for _pnl in _panels:
            lr = pg.LinearRegionItem(
                values=[t - tone_pre_sec, t + tone_post_sec],
                brush=pg.mkBrush((150, 150, 150, 45)),
                pen=pg.mkPen(None), hoverPen=pg.mkPen(None), movable=False)
            _pnl.addItem(lr)
        _n_excl += 1

    # Vm trace (top panel), then the lick trace (bottom / only panel).
    if p_vm is not None:
        m = min(len(vm), n)
        p_vm.plot(time_s[:m], vm[:m], pen=pg.mkPen((230, 160, 60), width=1),
                  name='Vm')
    # Lick trace.
    p.plot(time_s, lick, pen=pg.mkPen((60, 120, 220), width=1), name='lick')

    # Per-type tone events (Go/NoGo/Catch bars + Hit/FalseAlarm lines), same
    # overlay style as the DLC QC. Only the states present in this sweep appear.
    _present = (set(behavior_df['state_id'])
                if behavior_df is not None
                and 'state_id' in behavior_df.columns else set())
    for _st, _pen in [
        ('Go',         pg.mkPen((255, 0,   0),   width=5)),
        ('NoGo',       pg.mkPen((0,   200, 0),   width=5)),
        ('CatchTrial', pg.mkPen((160, 0,   200), width=5)),
        ('Tone',       pg.mkPen((150, 150, 150), width=5)),
    ]:
        if _st in _present:
            p.plot([], [], pen=_pen, name=_st)
    # Lick/Vm trace is WaveSurfer-native → place events on the WS clock.
    # Draw the tone/outcome overlays on every panel (lick + optional Vm).
    for _pnl in _panels:
        _add_event_overlays(_pnl, behavior_df, ws_fs, clock='ws')

    # Detected spontaneous-lick onsets (green vertical lines) — on every panel.
    _spont = list(spont_lick_indices or [])
    for j, idx in enumerate(_spont):
        try:
            t = float(idx) / ws_fs
        except (TypeError, ValueError):
            continue
        for _pnl in _panels:
            ln = pg.InfiniteLine(
                pos=t, angle=90, movable=False,
                pen=pg.mkPen((0, 190, 0), width=2))
            _pnl.addItem(ln)
    # Legend proxies for the detected events and the excluded-window shading.
    if _spont:
        p.plot([], [], pen=pg.mkPen((0, 190, 0), width=2),
               name=f'spontaneous lick (n={len(_spont)})')
    if _n_excl:
        p.plot([], [], pen=pg.mkPen((150, 150, 150), width=8),
               name=f'excluded tone window '
                    f'(-{tone_pre_sec:g}..+{tone_post_sec:g} s)')

    if threshold is not None:
        p.addLine(y=float(threshold), pen=pg.mkPen(
            (140, 140, 140), style=pg.QtCore.Qt.DashLine))

    pg.exec()


class LickQCRunner:
    """QC preview gate for the Section 2.2 spontaneous-lick detection.

    With ``preview=True`` or ``False`` on :meth:`maybe_preview`, the caller
    explicitly controls randomized QC sampling without another question. With
    ``preview=None`` (the backward-compatible default), on the first cell it asks
    **"QC spontaneous licks for cell <id>?"**.
      * YES → show :func:`qc_preview_spontaneous_licks` (blocks), then continue.
      * NO  → continue AND silence future asks for the rest of the session.

    Unlike ``DLCQCRunner`` this runner does NO analysis itself — the caller
    already has the detected events; it only decides whether to preview. Call
    :meth:`maybe_preview` per cell. Use :meth:`reset` to re-enable the question.
    """

    def __init__(self, ask_via_qt=True):
        self._skip_preview = False
        self._ask_via_qt = ask_via_qt

    @property
    def previewing(self):
        return not self._skip_preview

    def reset(self):
        self._skip_preview = False

    def maybe_preview(self, lick_trace, spont_lick_indices,
                      sound_ws_indices=None, ws_fs=WS_FS, cell_id=None,
                      behavior_df=None, preview=None, **preview_kwargs):
        """Preview explicitly, or preserve the legacy ask-once behavior."""
        if preview is not None:
            if not preview:
                return
            label = f"cell {cell_id}" if cell_id is not None else "this cell"
            qc_preview_spontaneous_licks(
                lick_trace, spont_lick_indices,
                sound_ws_indices=sound_ws_indices, ws_fs=ws_fs,
                behavior_df=behavior_df,
                title=f"Spontaneous-lick QC — {label}", **preview_kwargs)
            return
        if self._skip_preview:
            return
        label = f"cell {cell_id}" if cell_id is not None else "this cell"
        if _ask_yes_no(f"QC spontaneous licks for {label}?",
                       default_yes=True, via_qt=self._ask_via_qt):
            qc_preview_spontaneous_licks(
                lick_trace, spont_lick_indices,
                sound_ws_indices=sound_ws_indices, ws_fs=ws_fs,
                behavior_df=behavior_df,
                title=f"Spontaneous-lick QC — {label}", **preview_kwargs)
        else:
            self._skip_preview = True
            print("   (spontaneous-lick QC disabled for the rest of this "
                  "session; call runner.reset() to re-enable)")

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

from .config import (CAM0_FS, WS_FS,
                     SOUND_PRE_EXCLUSION_SEC, SOUND_POST_EXCLUSION_SEC)
from .dlc_kinematics import (compute_bodypart_kinematics, compute_pupil_diameter)
from .pupil_face_analysis import analyze_dlc_sweep

try:
    import pyqtgraph as pg
    from PyQt5.QtWidgets import QApplication, QMessageBox
    _HAS_QT = True
except Exception:                # noqa: BLE001
    pg = None
    QApplication = None
    QMessageBox = None
    _HAS_QT = False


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


def _add_event_overlays(plot, behavior_df, ws_fs,
                        pre_exclusion_sec=None, post_exclusion_sec=None):
    """Add tone bars + outcome lines onto a pyqtgraph plot, time in seconds.

    When ``pre_exclusion_sec`` / ``post_exclusion_sec`` are given, also shade the
    spontaneous-movement TONE-EXCLUSION window ``[tone - pre, tone + post]`` (in
    light grey, behind the tone bar) around each stimulus tone, so the QC shows
    which frames the detector rejects as tone-evoked.
    """
    if behavior_df is None or 'state_id' not in behavior_df.columns:
        return
    if 'Wavesurfer' not in behavior_df.columns:
        return
    _shade = (pre_exclusion_sec is not None) and (post_exclusion_sec is not None)
    wsamps = list(behavior_df['Wavesurfer'])
    states = list(behavior_df['state_id'])
    for ws, st in zip(wsamps, states):
        if ws is None or (isinstance(ws, float) and np.isnan(ws)):
            continue
        t = float(ws) / ws_fs
        if st in _TRIAL_COLORS:
            # Exclusion window first (behind the crisp tone bar).
            if _shade:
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
                         post_exclusion_sec=SOUND_POST_EXCLUSION_SEC):
    """Show a 3-panel PyQt preview of the DLC tracking for one sweep.

    Panels (all in z-score, x-axis in seconds, linked):
        1) Pupil ΔDiameter (signed) — `Z-score_DiameterChange_signed`
           (dilation > 0, constriction < 0; open-eye only). A dashed line is
           drawn at both +thr and -thr.
        2) face_2 distance    — `Z-score_Distance`.
        3) Whisker_1 distance — `Z-score_Distance`.

    ``behavior_df`` is the per-sweep state-transitions DataFrame with
    `Wavesurfer` (sample index) and `state_id` columns (same format the
    existing `Behavior_ephys_preview` uses). When given, Go / NoGo / CatchGo /
    Tone are shown as filled vertical bars and Hit / FalseAlarm as vertical
    lines, on every panel.

    Blocks until the window is closed. Returns None.
    """
    _ensure_qapp()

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

    win = pg.GraphicsLayoutWidget(show=True, title=title)
    win.resize(1100, 800)

    panels = [
        ("Pupil ΔDiameter (signed)", pupil_z[:n], (220, 130, 30)),  # orange
        ("face_2 distance",   face_z[:n],  (60,  170, 220)),  # cyan
        ("Whisker_1 distance", whisk_z[:n], (180, 220, 80)),  # green-yellow
    ]
    # Build the legend from the states ACTUALLY present in this sweep, so e.g.
    # GoNoGo shows Go/NoGo/CatchTrial (no 'Tone'), while Whitenoise/Chords show
    # 'Tone' (their tone state). Order is fixed; only present entries are drawn.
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

    plots = []
    for i, (name, signal, color) in enumerate(panels):
        p = win.addPlot(title=name)
        if i == 0:
            p.addLegend(offset=(10, 10))
            for _st, _pen in _legend_entries:
                if _st in _present_states:
                    p.plot([], [], pen=_pen, name=_st)
            # Exclusion-window legend proxy (only if there are stimulus tones).
            if _present_states & set(_TRIAL_COLORS):
                p.plot([], [], pen=pg.mkPen((150, 150, 150), width=8),
                       name=(f'excluded tone window '
                             f'(-{pre_exclusion_sec:g}..+{post_exclusion_sec:g} s)'))
        if i > 0:
            p.setXLink(plots[0])
        p.plot(time_s, signal, pen=pg.mkPen(color, width=1))
        p.setLabel('left', 'Z-score')
        p.showGrid(x=True, y=True)
        # threshold reference line (movement detector default). The pupil panel
        # is signed, so mark both +thr (dilation) and -thr (constriction); the
        # magnitude panels (face/whisker) only need +thr.
        from .config import MOVEMENT_THRESHOLD_Z
        p.addLine(y=MOVEMENT_THRESHOLD_Z, pen=pg.mkPen((140, 140, 140),
                                                       style=pg.QtCore.Qt.DashLine))
        if i == 0:
            p.addLine(y=-MOVEMENT_THRESHOLD_Z, pen=pg.mkPen((140, 140, 140),
                                                           style=pg.QtCore.Qt.DashLine))
        # mark closed-eye frames on the pupil panel with light shading
        if i == 0 and 'eye_closed' in pupil_df:
            closed = pupil_df['eye_closed'].to_numpy(dtype=bool)[:n]
            if closed.any():
                # find contiguous runs of closed frames
                edges = np.diff(np.r_[0, closed.astype(int), 0])
                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]
                for s, e in zip(starts, ends):
                    lr = pg.LinearRegionItem(
                        values=[time_s[s], time_s[min(e, n - 1)]],
                        brush=pg.mkBrush((80, 80, 80, 50)),
                        pen=pg.mkPen(None), hoverPen=pg.mkPen(None), movable=False)
                    p.addItem(lr)
        _add_event_overlays(p, behavior_df, ws_fs,
                            pre_exclusion_sec=pre_exclusion_sec,
                            post_exclusion_sec=post_exclusion_sec)
        if i == len(panels) - 1:
            p.setLabel('bottom', 'Time', units='s')
        plots.append(p)
        win.nextRow()

    pg.exec()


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


class DLCQCRunner:
    """Wraps :func:`analyze_dlc_sweep` with an ask-once preview gate.

    Behavior:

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
                cam_fs=CAM0_FS, ws_fs=WS_FS, **analyze_kwargs):
        """Optionally preview, then run :func:`analyze_dlc_sweep`. Returns its dict."""
        if not self._skip_preview:
            label = f"cell {cell_id}" if cell_id is not None else "this cell"
            want_preview = _ask_yes_no(f"Preview DLC tracking for {label}?",
                                       default_yes=True, via_qt=self._ask_via_qt)
            if want_preview:
                qc_preview_dlc_sweep(
                    df_dlc, behavior_df=behavior_df,
                    cam_fs=cam_fs, ws_fs=ws_fs,
                    title=f"DLC QC — {label}")
            else:
                # decline silences future asks for this session
                self._skip_preview = True
                print("   (preview disabled for the rest of this session; "
                      "call runner.reset() to re-enable)")
        return analyze_dlc_sweep(
            df_dlc, sound_ws_indices, cam_fs=cam_fs, ws_fs=ws_fs,
            **analyze_kwargs)


# =========================================================
# Spontaneous-lick QC (Section 2.2) — lick trace + detected events
# =========================================================
def qc_preview_spontaneous_licks(lick_trace, spont_lick_indices,
                                 sound_ws_indices=None, ws_fs=WS_FS,
                                 tone_pre_sec=0.3, tone_post_sec=1.0,
                                 threshold=None, behavior_df=None,
                                 title="Spontaneous-lick QC"):
    """PyQt preview of a lick trace with the detected spontaneous licks marked.

    Single-panel pyqtgraph window (x-axis in seconds):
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

    Blocks until the window is closed. Returns None.
    """
    _ensure_qapp()
    lick = np.asarray(lick_trace, dtype=float)
    n = len(lick)
    time_s = np.arange(n) / ws_fs

    win = pg.GraphicsLayoutWidget(show=True, title=title)
    win.resize(1200, 500)
    p = win.addPlot(title=title)
    p.setLabel('left', 'Lick (V)')
    p.setLabel('bottom', 'Time', units='s')
    p.showGrid(x=True, y=True)
    p.addLegend(offset=(10, 10))

    # Excluded tone windows (drawn first, behind the trace).
    _n_excl = 0
    for i, s in enumerate(sound_ws_indices or []):
        try:
            t = float(s) / ws_fs
        except (TypeError, ValueError):
            continue
        lr = pg.LinearRegionItem(
            values=[t - tone_pre_sec, t + tone_post_sec],
            brush=pg.mkBrush((150, 150, 150, 45)),
            pen=pg.mkPen(None), hoverPen=pg.mkPen(None), movable=False)
        p.addItem(lr)
        _n_excl += 1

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
    _add_event_overlays(p, behavior_df, ws_fs)

    # Detected spontaneous-lick onsets (green vertical lines).
    _spont = list(spont_lick_indices or [])
    for j, idx in enumerate(_spont):
        try:
            t = float(idx) / ws_fs
        except (TypeError, ValueError):
            continue
        ln = pg.InfiniteLine(
            pos=t, angle=90, movable=False,
            pen=pg.mkPen((0, 190, 0), width=2))
        p.addItem(ln)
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
    """Ask-once preview gate for the Section 2.2 spontaneous-lick detection.

    Mirrors :class:`DLCQCRunner`: on the first cell it asks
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
                      behavior_df=None, **preview_kwargs):
        """Ask (once) whether to QC this cell; if yes, show the lick preview."""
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
